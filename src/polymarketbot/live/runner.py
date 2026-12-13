"""Operator runner for the real-money Polymarket reward market-making engine.

This runner does exactly one job: connect the CLOB/CTF clients and the live
market feed to ``RealMoneyTradingEngine`` and supervise the loop. It does not
compound capital or derive APR from a single sample. An auto-selected rewards
market is re-scanned on the market-lifecycle cadence and migrated only when the
measured yield improvement clears ``rewards.switching``'s own switching cost
(crossing friction); a pinned ``--condition-id`` never moves.

Safety model:
1. Real orders are placed only when ``--live`` is supplied. Without it the run
   is a dry-run even when credentials are configured.
2. ``--live`` without ``--yes`` requires an interactive TTY and the exact
   confirmation string ``START LIVE``; anything else aborts with exit code 2.
3. After startup reconciliation and preflight, a live run aborts with exit
   code 1 when preflight is not ready. The runner never downgrades to dry-run.
4. The CLOB collateral balance is the wallet. ``--budget-pct``/``--max-budget``
   only produce a sizing cap, never cash. On-chain USDC/POL reads are
   diagnostics only.
5. Token ids are never fabricated. A market that cannot be resolved aborts.
6. Quoting halts when the feed goes stale or the market stops accepting orders;
   resting orders are reported as still live because a halt does not cancel them.
7. A market migration is refused unless the old market's quotes are confirmed
   cancelled and its outcome-token inventory is verified flat after a complete-set
   merge; the single-market engine would otherwise misattribute those shares.

Exit codes: 0 = clean shutdown with cancellation confirmed by the venue;
1 = aborted (configuration, balance, preflight or API failure); 2 = live
confirmation or market gate refused; 3 = shutdown cancellation could NOT be
confirmed, so orders may still be live.

The pieces live next to this module: ``runner_cli`` parses the flags and holds
the live gate, ``runner_market`` resolves/switches the market, ``runner_ui``
renders the terminal, and the ``supervisor`` package runs the phases of one
supervision run (startup, sizing, feed, switching, lifecycle, loop/shutdown).
This module is the entry point and the façade: it parses the flags, holds the
live gate, binds the collaborators the phases may be overridden on, and calls
the phases in the order the single-coroutine runner always used.

Usage::

    uv run python -m polymarketbot.live.runner --live --yes --budget-pct 0.20
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import sys
import time
from typing import Any

from polymarketbot import profiling as _profiling
from polymarketbot.gamma import GammaClient
from polymarketbot.live.engine import RealMoneyTradingEngine
from polymarketbot.live.runner_cli import parse_args, require_live_confirmation
from polymarketbot.live.runner_market import (
    MARKET_STATUS_INTERVAL,
    MarketSwitchBlocked,
    _coerce_float,
    _settlement_available,
    build_switching_engine,
    rebind_engine_to_market,
)
from polymarketbot.live.runner_market import (
    resolve_market_details as _resolve_market_details,
)
from polymarketbot.live.runner_ui import (
    render_dashboard,
    write_banner,
    write_final_summary,
)
from polymarketbot.live.supervisor import feed as _feed_phases
from polymarketbot.live.supervisor import loop as _loop
from polymarketbot.live.supervisor import sizing as _sizing
from polymarketbot.live.supervisor import startup as _startup
from polymarketbot.live.supervisor import switch as _switch
from polymarketbot.live.supervisor.context import Deps, RunContext
from polymarketbot.live.supervisor.helpers import (
    _close_engine_quietly,
    _thread_optional,
)
from polymarketbot.live.supervisor.lifecycle import REDEEM_RETRY_INTERVAL
from polymarketbot.live.supervisor.loop import (
    BALANCE_SYNC_INTERVAL,
    EXIT_ORDERS_UNCONFIRMED,
    LOOP_SLEEP_SECONDS,
    ORDERS_SYNC_INTERVAL,
)
from polymarketbot.live.supervisor.markets import (
    _compute_competing_score,
    _format_open_order_ids,
)
from polymarketbot.logs import get_logger, set_console_min_level
from polymarketbot.strategy.onchain.ctf import PolygonCtfClient
from polymarketbot.strategy.reward.scanner import (
    find_optimal_lp_markets,
    get_real_l2_score,
)
from polymarketbot.strategy.reward.switching import (
    OpportunisticSwitchingEngine,
    SwitchDecision,
    SwitchEvent,
)
from polymarketbot.strategy.sizing import derive_quote_size, optimize_spread_offset
from polymarketbot.strategy.venue.clob import ClobAuthCredentials, LiveClobClient
from polymarketbot.strategy.venue.feed import LivePolymarketFeed

log = get_logger("real_money_trader")

# The phases moved; these names did not. Operator harnesses and the gating tests
# import them from this module (and override the collaborators right here), so
# the façade keeps exactly the surface the single-coroutine runner had.
__all__ = [
    "BALANCE_SYNC_INTERVAL",
    "CANCEL_RETRY_ATTEMPTS",
    "CANCEL_RETRY_BACKOFF_SECONDS",
    "EXIT_ORDERS_UNCONFIRMED",
    "LOOP_SLEEP_SECONDS",
    "MARKET_STATUS_INTERVAL",
    "MIN_APR_SAMPLES",
    "ORDERS_SYNC_INTERVAL",
    "REDEEM_RETRY_INTERVAL",
    "ClobAuthCredentials",
    "LiveClobClient",
    "LivePolymarketFeed",
    "MarketSwitchBlocked",
    "OpportunisticSwitchingEngine",
    "PolygonCtfClient",
    "RealMoneyTradingEngine",
    "SwitchDecision",
    "SwitchEvent",
    "_close_engine_quietly",
    "_coerce_float",
    "_compute_competing_score",
    "_format_open_order_ids",
    "_settlement_available",
    "_thread_optional",
    "build_switching_engine",
    "derive_quote_size",
    "find_optimal_lp_markets",
    "get_real_l2_score",
    "log",
    "main",
    "optimize_spread_offset",
    "parse_args",
    "rebind_engine_to_market",
    "render_dashboard",
    "require_live_confirmation",
    "resolve_market_details",
    "run_live_runner_async",
    "write_banner",
    "write_final_summary",
]

# Shutdown cancellation must be proven; otherwise the operator gets exit code 3.
# Read into the phase dependencies at run entry, so an override here reaches the
# shutdown loop.
CANCEL_RETRY_ATTEMPTS = 3
CANCEL_RETRY_BACKOFF_SECONDS = 1.5
# APR is only shown once the reward sampler has at least this many epochs.
MIN_APR_SAMPLES = 60


# ---------------------------------------------------------------------------
# Market resolution
# ---------------------------------------------------------------------------
def resolve_market_details(
    feed: LivePolymarketFeed,
    clob: Any,
    requested_cid: str | None = None,
    requested_yes: str | None = None,
    requested_no: str | None = None,
    bankroll: float = 150.0,
    min_size: float | None = None,
    max_spread: float | None = None,
    daily_reward: float | None = None,
    gamma: Any | None = None,
    find_markets: Any | None = None,
    prefetched_market: Any | None = None,
    ctf_client: Any | None = None,
) -> dict[str, Any]:
    """Resolve the market, real token ids and execution metadata.

    Delegates to :mod:`polymarketbot.live.runner_market`. The rewards-universe
    scan is passed explicitly so overriding ``find_optimal_lp_markets`` on this
    module still redirects the scan. ``ctf_client`` carries the account's real
    settlement paths so neg-risk admission is decided on the client, not on a
    guess from CLOB credentials.
    """
    return _resolve_market_details(
        feed,
        clob,
        requested_cid,
        requested_yes,
        requested_no,
        bankroll,
        min_size,
        max_spread,
        daily_reward,
        find_markets=find_markets or find_optimal_lp_markets,
        # The fee curve, the venue order minimum and the reward campaign config
        # are Gamma-only; the live path refuses rather than price them at zero.
        gamma=gamma if gamma is not None else GammaClient(),
        prefetched_market=prefetched_market,
        ctf_client=ctf_client,
    )


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
_FACADE_RESOLVE_MARKET = resolve_market_details


def _phase_deps() -> Deps:
    """Bind the collaborators this module may be overridden on, at run entry.

    The phases call through this record instead of importing the classes
    directly, so ``runner.LiveClobClient``/``runner.RealMoneyTradingEngine``/
    ``runner.resolve_market_details`` overrides keep redirecting them.
    """
    return Deps(
        credentials_cls=ClobAuthCredentials,
        clob_cls=LiveClobClient,
        ctf_cls=PolygonCtfClient,
        feed_cls=LivePolymarketFeed,
        engine_cls=RealMoneyTradingEngine,
        resolve_market_details=resolve_market_details,
        derive_quote_size=derive_quote_size,
        optimize_spread_offset=optimize_spread_offset,
        cancel_attempts=CANCEL_RETRY_ATTEMPTS,
        cancel_backoff=CANCEL_RETRY_BACKOFF_SECONDS,
        find_optimal_lp_markets=find_optimal_lp_markets,
        allow_multi_market=resolve_market_details is _FACADE_RESOLVE_MARKET,
    )


async def run_live_runner_async(args: argparse.Namespace) -> int:
    """Async supervision loop for the real-money engine."""
    from polymarketbot.netdns import install_doh_fallback

    install_doh_fallback()
    is_paper = bool(getattr(args, "paper", False))
    dry_run = (not bool(args.live)) and (not is_paper)
    if getattr(args, "verbose_ui", False):
        # Verbose UI: console (stdout) floor drops to INFO. File logs are
        # always TRACE regardless — see polymarketbot.logs.
        set_console_min_level("INFO")
    from polymarketbot.strategy.reward.allocator import set_force_max_lr_path_b

    set_force_max_lr_path_b(bool(getattr(args, "max_lr_path_b", False)))
    if getattr(args, "max_lr_path_b", False):
        log.log(
            "NOTIFY",
            "allocator mode: PATH B forced (--max-lr-path-b): pure max-LR, risk ignored",
        )
    from polymarketbot.live.supervisor.portfolio import set_run_db_path

    set_run_db_path(getattr(args, "db_path", None) or getattr(args, "db", None))
    if args.live and args.dry_run:
        log.warning("Both --live and --dry-run were supplied: forcing dry-run. No real orders.")
        dry_run = True
        is_paper = False

    ctx = RunContext(args=args, deps=_phase_deps(), dry_run=dry_run)
    # The run's clock starts at process launch, not when the loop starts: a
    # 600 s run whose startup takes 346 s must stop at 600 s, or the harness
    # cap kills it mid-shutdown.
    ctx.start_time = time.time()

    if bool(getattr(args, "profile", False)):
        _profiling.enable_profiling(
            interval_s=float(getattr(args, "profile_interval_ms", 10.0)) / 1000.0,
            flush_every_s=float(getattr(args, "profile_flush_s", 60.0)),
        )
    try:
        return await _run_phases(ctx)
    finally:
        _profiling.stop_profiling()


async def _run_phases(ctx: RunContext) -> int:
    """Run the startup phases and stop the evidence collectors on every exit."""
    try:
        return await _run_supervision(ctx)
    finally:
        await _startup.stop_calibration_collection(ctx)


@contextlib.contextmanager
def _startup_phase(name: str):
    """Time one startup phase and log it at INFO; startup cost must be visible."""
    started = time.perf_counter()
    try:
        with _profiling.phase(name):
            yield
    finally:
        log.info(f"[STARTUP] phase={name} {time.perf_counter() - started:.2f}s")


async def _run_supervision(ctx: RunContext) -> int:
    """Startup phases in order, each timed and logged."""
    phase = _startup_phase
    startup_t0 = time.perf_counter()
    with phase("startup"):
        with phase("prepare_venue"):
            abort = await _startup.prepare_venue(ctx)
        if abort is not None:
            return abort
        with phase("resolve_wallet"):
            abort = await _startup.resolve_wallet(ctx)
        if abort is not None:
            return abort
        with phase("ensure_ctf_approvals"):
            await _startup.ensure_ctf_approvals(ctx)
        with phase("apply_sizing_cap"):
            abort = _sizing.apply_sizing_cap(ctx)
        if abort is not None:
            return abort
        with phase("create_feed"):
            _feed_phases.create_feed(ctx)
        # The scanner prices its L2 stage from the feed's maintained books; the
        # REST batch is only for tokens the feed does not hold fresh.
        try:
            from polymarketbot.strategy.reward.scanner.venue import set_live_book_source

            cached_book = getattr(ctx.feed, "cached_book", None)
            if callable(cached_book):
                set_live_book_source(cached_book)
        except Exception as exc:  # noqa: BLE001 - REST book pulls remain the fallback
            log.warning(f"scanner live-book source not installed: {exc}")
        from polymarketbot.live.supervisor.portfolio import set_market_url_enabled

        set_market_url_enabled(not bool(getattr(ctx.args, "no_market_url", False)))
        with phase("resolve_and_build_portfolio"):
            await _startup.resolve_and_build_portfolio(ctx)
        with phase("cancel_preexisting_orders"):
            abort = await _startup.cancel_preexisting_open_orders(ctx)
        if abort is not None:
            return abort
        with phase("run_startup_check"):
            abort = await _startup.run_startup_check(ctx)
        if abort is not None:
            return abort
        with phase("start_recorder"):
            await _startup.start_recorder(ctx)
        with phase("start_calibration_collection"):
            await _startup.start_calibration_collection(ctx)
        with phase("resolve_order_version"):
            await _startup.resolve_order_version(ctx)
        _startup.write_run_banner(ctx)
        with phase("wire_feed"):
            _feed_phases.wire_feed(ctx)
        with phase("seed_books"):
            await _feed_phases.seed_books(ctx)
        with phase("finalize_equity_baseline"):
            abort = await _feed_phases.finalize_equity_baseline(ctx)
        if abort is not None:
            return abort
        with phase("init_state"):
            _loop.init_state(ctx)
        with phase("init_switcher"):
            _switch.init_switcher(ctx)
        _feed_phases.install_signal_handlers(ctx)
    log.info(f"[STARTUP] Phases complete in {time.perf_counter() - startup_t0:.1f}s; entering run loop.")
    with phase("run_loop"):
        return await _loop.run_loop(ctx)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    is_paper = bool(getattr(args, "paper", False))
    if args.yes and not args.live:
        log.warning("--yes has no effect without --live; running simulated mode.")
    live_requested = bool(args.live) and not bool(args.dry_run) and not is_paper
    if not require_live_confirmation(live_requested, args.yes, sys.stdin.isatty()):
        log.critical("Live trading aborted: live confirmation was not given.")
        return 2
    return asyncio.run(run_live_runner_async(args))


if __name__ == "__main__":
    sys.exit(main())
