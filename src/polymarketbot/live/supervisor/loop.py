"""The supervision tick loop and the proven-cancel shutdown."""

from __future__ import annotations

import asyncio
import concurrent.futures
import math
import sys
import time
from contextlib import nullcontext, suppress
from typing import TYPE_CHECKING, Any

from polymarketbot import profiling as _profiling
from polymarketbot.live.base import reload_fit_artifacts
from polymarketbot.live.runner_ui import render_dashboard, write_final_summary
from polymarketbot.live.store import database_write_lock, resolve_catalyst_db_path
from polymarketbot.live.supervisor import feed, lifecycle, refit, switch
from polymarketbot.live.supervisor.helpers import (
    _close_engine_quietly,
    _thread_optional,
)
from polymarketbot.live.supervisor.milp_cache import (
    DEFAULT_MILP_CACHE_REFRESH_INTERVAL_S,
    DEFAULT_WAITLIST_CATALYST_LIMIT,
    build_prioritized_catalyst_targets,
    create_pooled_http_session,
)
from polymarketbot.live.supervisor.markets import (
    _compute_competing_score,
    _format_open_order_ids,
)
from polymarketbot.live.supervisor.portfolio import sync_engine_capital_limits
from polymarketbot.live.supervisor.sizing import (
    fit_pair_to_budget,
    matched_pair_quote_size,
    sync_dynamic_sizing_cap,
)
from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.catalyst_researcher import CatalystQueueCoordinator

if TYPE_CHECKING:  # the run record only appears in annotations
    from polymarketbot.live.supervisor.context import RunContext

log = get_logger("real_money_trader")

# Seconds between blocking maintenance tasks (all executed off the event loop).
ORDERS_SYNC_INTERVAL = 5.0
BALANCE_SYNC_INTERVAL = 15.0
LOOP_SLEEP_SECONDS = 0.2
# Shutdown cancellation must be proven; otherwise the operator gets exit code 3.
EXIT_ORDERS_UNCONFIRMED = 3
# Per-signer Standard cancellation bucket: 80 cancel tokens/s (CLOB rate-limits
# docs, order endpoints). At the persisted measured CLOB p50 (183.71 ms) that is
# 80 * 0.18371 = 14.7 concurrent cancels, so 16 is the widest fan-out that stays
# inside the venue's own rate budget. It is also the supervisor's established
# venue fan-out cap (sync_orders, rewards refresh, market lifecycle, feed wiring).
SHUTDOWN_CONCURRENCY = 16
CANCEL_TOKENS_PER_SECOND = 80.0

# Executor sizing.  Every default-executor stage the supervisor awaits is
# blocking I/O (venue HTTP, SQLite, file writes), so the binding constraint is
# the venue's own rate budget, not CPU.  Two pools keep the 5 s order sync from
# queueing behind a scan that was measured at 9-46 s:
#  * VENUE_POOL_WORKERS matches the per-signer cancel bucket (same derivation as
#    SHUTDOWN_CONCURRENCY): 80 cancel tokens/s * the measured CLOB p50
#    (183.71 ms) = 14.7 in flight, so 16 is the widest fan-out inside budget.
#    Order/fill sync and quote evaluation run here, and nowhere else.
#  * BACKGROUND_POOL_WORKERS is the default pool (so unmodified ``to_thread``
#    call sites land on it) and equals the largest background fan-out the
#    supervisor schedules at once: the 12-way waitlist micro validation plus the
#    single scan worker, the single MILP solve worker and two telemetry reads.
VENUE_POOL_WORKERS = SHUTDOWN_CONCURRENCY
BACKGROUND_POOL_WORKERS = 16


def init_state(ctx: RunContext) -> None:
    """Reset the per-run session and every timer/latch before the first tick."""
    ctx.l2_session = create_pooled_http_session(64)
    if not float(getattr(ctx, "start_time", 0.0) or 0.0):
        ctx.start_time = time.time()
    ctx.last_orders_sync = 0.0
    ctx.last_balance_sync = 0.0
    # Startup sizing just measured competing_score; avoid repeating an L2 book
    # sweep on tick 1 before the first order is placed.
    ctx.last_reward_refresh = ctx.start_time if getattr(ctx, "comp_score", None) is not None else 0.0
    ctx.last_market_check = 0.0
    # The rewards re-scan is scheduled with the market-lifecycle floor interval
    # and waits one full interval before its first pass so startup selection is
    # not redone.  The floor is not a cadence promise: scans measured 9-46 s and
    # were observed at 30-77 s gaps, and a running scan is never stacked on.
    ctx.last_market_switch_scan = ctx.start_time
    ctx.rescan_task = None
    ctx._rescan_started_ts = None
    ctx._last_rescan_finished_ts = None
    ctx.venue_pool = None
    ctx.milp_cache_task = None
    ctx.last_milp_cache_refresh = ctx.start_time
    ctx.rescan_plan_budget_usd = None
    ctx.budget_rebalance_needed = False
    ctx.last_render = 0.0
    ctx.last_quote_eval = 0.0
    ctx.last_redeem_attempt = 0.0
    ctx.last_refit_at = 0.0
    ctx.refit_task = None
    ctx.refit_process = None
    ctx.refit_failures = 0
    ctx.feed_halt_active = False
    ctx.market_halt_done = False
    ctx.quotes_cancelled = False
    ctx._micro_pulled = False
    ctx.redeem_done = False
    ctx.redeem_skip_warned = False
    ctx.awaiting_ws_ready = False
    ctx.running = True
    ctx.final_telemetry = None
    ctx.exit_code = 0


def _current_engines(ctx: RunContext) -> list[Any]:
    """The engines this tick quotes through (multi-market slots or one engine)."""
    slots = getattr(ctx, "slots", None)
    if slots:
        return [slot.engine for slot in slots]
    engine = getattr(ctx, "engine", None)
    return [engine] if engine is not None else []


async def sync_orders(ctx: RunContext, now: float) -> None:
    """Sync orders and fills from the venue concurrently across slots."""
    # -- Orders & fills (every 5 s) ------------------------------------
    if now - ctx.last_orders_sync >= ORDERS_SYNC_INTERVAL:
        engines = [s.engine for s in ctx.slots] if getattr(ctx, "slots", None) else [ctx.engine]
        if len(engines) <= 1:
            for eng in engines:
                try:
                    await feed.venue_call(ctx, eng.sync_live_orders_and_fills, timestamp=now)
                except Exception as exc:  # noqa: BLE001 - keep the last confirmed state and keep looping
                    log.error(f"Order/fill sync failed; keeping the last confirmed state: {exc}")
        else:
            sem = asyncio.Semaphore(16)

            async def _sync_one(eng: Any) -> None:
                async with sem:
                    try:
                        await feed.venue_call(ctx, eng.sync_live_orders_and_fills, timestamp=now)
                    except Exception as exc:  # noqa: BLE001 - keep the last confirmed state and keep looping
                        log.error(f"Order/fill sync failed; keeping the last confirmed state: {exc}")

            await asyncio.gather(*[_sync_one(eng) for eng in engines])
        ctx.last_orders_sync = now


def _interrupt_stale_rescan_on_budget_shift(
    ctx: RunContext, old_cap: float, new_cap: float
) -> None:
    """Cancel any in-flight trade planning task if deployable USD budget shifted."""
    task = getattr(ctx, "rescan_task", None)
    if task is not None and not task.done():
        task.cancel()
        ctx.rescan_task = None
        ctx.rescan_plan_budget_usd = None
        log.info(
            f"[PORTFOLIO BUDGET] Portfolio budget shifted (${old_cap:.2f} -> ${new_cap:.2f}); "
            "interrupted in-flight trade scan to re-plan."
        )
    else:
        log.info(
            f"[PORTFOLIO BUDGET] Portfolio budget shifted (${old_cap:.2f} -> ${new_cap:.2f}); "
            "triggering immediate rebalance."
        )
    ctx.last_market_switch_scan = 0.0
    ctx.budget_rebalance_needed = True


def _rebalance_single_engine_to_budget(ctx: RunContext, now: float) -> None:
    """Scale single-market symmetric pair size when portfolio equity changes."""
    eng = getattr(ctx, "engine", None)
    mkt = getattr(ctx, "market", None) or {}
    if eng is None or not mkt or getattr(ctx.args, "quote_size", None) is not None:
        return
    mid = float(mkt.get("mid_price") or 0.0)
    tick_usd = float(mkt.get("tick_size") or 0.0)
    min_sz = float(mkt.get("min_size") or 0.0)
    order_min = float(mkt.get("order_min_usd") or 0.0)
    if not 0.0 < mid < 1.0 or tick_usd <= 0.0 or min_sz <= 0.0:
        return
    raw_sz = ctx.deps.derive_quote_size(
        initial_cash=float(ctx.trading_bankroll),
        mid_price=mid,
        min_size=min_sz,
        order_min_usd=order_min,
    )
    if raw_sz <= 0.0:
        return
    spread_off = float(getattr(ctx, "spread_off", getattr(eng, "spread_offset_cents", 0.0)) or 0.0)
    pair_size, pair_cost = matched_pair_quote_size(
        configured_size=raw_sz,
        mid_price=mid,
        spread_offset_cents=spread_off,
        tick_size=tick_usd,
        min_order_usd=order_min,
    )
    min_floor_size, _ = matched_pair_quote_size(
        configured_size=max(1.0, min_sz),
        mid_price=mid,
        spread_offset_cents=spread_off,
        tick_size=tick_usd,
        min_order_usd=order_min,
    )
    pair_size, _pair_cost, _eff = fit_pair_to_budget(
        pair_size=pair_size,
        pair_cost=pair_cost,
        budget_usd=float(ctx.trading_bankroll),
        total_wallet_usd=float(ctx.total_wallet),
        min_floor_size=min_floor_size,
        allow_resize=True,
    )
    # ``fit_pair_to_budget`` returns zero when the slice cannot fund the
    # reward-eligible lot.  Installing that as ``quote_sz`` would re-introduce a
    # sub-lot quote, which startup sizing already refuses (a sub-lot earns no
    # reward and can still pay fees), so the single-engine path must drain
    # instead: stop new quoting, keep resting orders and the inventory exit
    # reachable (``halt_trading(cancel=False)`` is the drain idiom).
    reward_lot = float(getattr(ctx, "min_sz", None) or min_floor_size or min_sz)
    if pair_size <= 0.0 or pair_size + 1e-9 < reward_lot:
        drain_reason = (
            "budget rebalance: the slice cannot fund the reward lot "
            f"(${float(ctx.trading_bankroll):.2f} slice, {reward_lot:.2f}-share lot, "
            f"pair mid {mid:.4f}, spread {spread_off:.1f}c)"
        )
        ctx._budget_drain_halt = drain_reason
        halt = getattr(eng, "halt_trading", None)
        if callable(halt):
            halt(drain_reason, cancel=False)
        log.error(
            f"[BUDGET REBALANCE] {drain_reason}; stopping new quotes (drain) "
            "instead of quoting below the reward lot."
        )
        return
    previous_drain = getattr(ctx, "_budget_drain_halt", None)
    if previous_drain:
        # Only clear the drain this function set; a feed-stale or operator halt
        # has its own resume path and must not be undone from here.
        if str(getattr(eng, "halt_reason", "") or "") == str(previous_drain):
            resume = getattr(eng, "resume_trading", None)
            if callable(resume) and resume():
                log.info("[BUDGET REBALANCE] the slice funds the reward lot again; quoting resumed.")
        ctx._budget_drain_halt = None
    ctx.quote_sz = float(pair_size)
    mkt["quote_size"] = float(pair_size)
    sync_engine_capital_limits(
        eng,
        allocated_cap_usd=float(ctx.trading_bankroll),
        total_wallet_usd=float(ctx.total_wallet),
        quote_size=float(pair_size),
        spread_offset_cents=spread_off,
        now=now,
        # The risk gate sums portfolio inventory across every slot on the
        # wallet, so the ceiling is the account book (the deployable budget),
        # not one slice's allocation.
        account_portfolio_cap_usd=float(ctx.trading_bankroll),
    )


async def sync_balances(ctx: RunContext, now: float) -> None:
    """Sync balances from the venue and dynamically refresh percentage-based budgets."""
    # -- Balances (every 15 s) -----------------------------------------
    if now - ctx.last_balance_sync >= BALANCE_SYNC_INTERVAL:
        portfolio = getattr(ctx, "portfolio", None)
        if portfolio is not None and getattr(ctx, "slots", None):
            try:
                await asyncio.to_thread(portfolio.sync_venue_balance, ctx.clob_client)
                if now - ctx._last_portfolio_rewards_sync >= 60.0:
                    await asyncio.to_thread(portfolio.sync_venue_rewards, ctx.clob_client)
                    ctx._last_portfolio_rewards_sync = now
            except Exception as exc:  # noqa: BLE001 - keep the last confirmed state and keep looping
                log.error(f"Balance/reward sync failed; keeping cached state: {exc}")
            telemetry = portfolio.get_portfolio_telemetry()
            live_equity = float(telemetry.get("equity") or 0.0)
            if live_equity > 0.0:
                changed, old_cap, new_cap = sync_dynamic_sizing_cap(ctx, live_equity)
                if changed:
                    _interrupt_stale_rescan_on_budget_shift(ctx, old_cap, new_cap)
        else:
            try:
                await asyncio.to_thread(ctx.engine.sync_live_balances)
            except Exception as exc:  # noqa: BLE001 - keep the last confirmed state and keep looping
                log.error(f"Balance sync failed; keeping the last confirmed state: {exc}")
            if getattr(ctx, "engine", None) is not None and hasattr(ctx.engine, "get_equity"):
                live_equity = float(ctx.engine.get_equity() or 0.0)
                if live_equity > 0.0:
                    changed, old_cap, new_cap = sync_dynamic_sizing_cap(ctx, live_equity)
                    if changed:
                        _interrupt_stale_rescan_on_budget_shift(ctx, old_cap, new_cap)
                        _rebalance_single_engine_to_budget(ctx, now)
                        ctx.budget_rebalance_needed = False
        ctx.last_balance_sync = now


def _process_reward_epoch(
    engine: Any, *, timestamp: float, competing_score: float
) -> dict[str, Any]:
    """Run one reward-epoch write under the database's process-wide writer lock.

    ``process_reward_epoch`` commits the epoch row on the engine's shared SQLite
    connection. The snapshot/flush writer commits on that same connection from
    another thread, and sibling slots commit on their own connections to the same
    file, so both writers must hold the one writer lock. That is what removes the
    2026-12-09 13:46:55 ``database is locked`` and ``SQL statements in progress``
    failures without swallowing the error.
    """
    with database_write_lock(getattr(engine, "db_path", None)):
        return engine.process_reward_epoch(
            timestamp=timestamp, competing_score=competing_score
        )


async def refresh_rewards(ctx: RunContext, now: float) -> None:
    """Refresh competing scores and book reward epochs concurrently across active slots."""
    # -- Rewards + competing score ---------------------------------------
    if now - ctx.last_reward_refresh >= ctx.args.reward_refresh_interval:
        slots = getattr(ctx, "slots", None)
        if slots and len(slots) > 1:
            sem = asyncio.Semaphore(16)

            async def _refresh_one(slot: Any) -> None:
                if slot.draining or slot.market_halt_done:
                    return
                async with sem:
                    if not ctx.competing_override:
                        refreshed = await asyncio.to_thread(
                            _compute_competing_score,
                            ctx.l2_session,
                            slot.market["token_yes"],
                            float(slot.market["max_spread"]),
                            slot.market.get("token_no"),
                        )
                        if refreshed is not None:
                            slot.comp_score = refreshed
                            if hasattr(slot.engine, "competing_score_override"):
                                slot.engine.competing_score_override = refreshed
                    try:
                        await asyncio.to_thread(
                            _process_reward_epoch,
                            slot.engine,
                            timestamp=now,
                            competing_score=float(slot.comp_score or 0.0),
                        )
                    except Exception as exc:  # noqa: BLE001 - one failed epoch must not stop supervision
                        log.error(f"Reward epoch processing failed for {slot.condition_id[:12]}: {exc}")

            await asyncio.gather(*[_refresh_one(slot) for slot in list(slots)])
        else:
            if not ctx.competing_override:
                refreshed = await asyncio.to_thread(
                    _compute_competing_score,
                    ctx.l2_session,
                    ctx.market["token_yes"],
                    ctx.max_spr,
                    ctx.market.get("token_no"),
                )
                if refreshed is not None:
                    ctx.comp_score = refreshed
                    if hasattr(ctx.engine, "competing_score_override"):
                        ctx.engine.competing_score_override = refreshed
            try:
                await asyncio.to_thread(
                    _process_reward_epoch,
                    ctx.engine,
                    timestamp=now,
                    competing_score=float(ctx.comp_score or 0.0),
                )
            except Exception as exc:  # noqa: BLE001 - one failed epoch must not stop supervision
                log.error(f"Reward epoch processing failed: {exc}")
        ctx.last_reward_refresh = now


def _compute_live_reward_projection(
    *,
    rew_mkt: float,
    rew_day: float,
    market: dict[str, Any],
    start_time: float,
    now_ts: float | None = None,
) -> tuple[float, float, float] | None:
    """Return ``(pace_per_day, est_mkt_at_reset, est_day_at_reset)`` from real accruals.

    Polymarket resets daily reward accrual at 00:00 UTC (05:30 IST). Uses only
    observed reward accrual gained since this market session started.
    """
    from datetime import UTC, datetime, timedelta
    from datetime import time as dt_time

    t_now = float(now_ts if now_ts is not None else time.time())
    if market.get("_rew_baseline_usd") is None:
        market["_rew_baseline_usd"] = float(rew_mkt)
    if market.get("_rew_session_start_ts") is None:
        market["_rew_session_start_ts"] = float(t_now)

    baseline = float(market["_rew_baseline_usd"])
    session_start = float(market["_rew_session_start_ts"])
    delta_rew = max(0.0, float(rew_mkt) - baseline)
    elapsed_s = max(1.0, t_now - session_start)
    if delta_rew <= 0.0 or elapsed_s < 1.0:
        return None
    rate_per_sec = delta_rew / elapsed_s
    utc_now = datetime.fromtimestamp(t_now, UTC)
    next_reset = datetime.combine(
        utc_now.date() + timedelta(days=1), dt_time(0, 0), tzinfo=UTC
    )
    secs_to_reset = max(0.0, (next_reset - utc_now).total_seconds())
    return (
        rate_per_sec * 86_400.0,
        float(rew_mkt) + rate_per_sec * secs_to_reset,
        float(rew_day) + rate_per_sec * secs_to_reset,
    )


def _wallet_accrual_until_reset(
    *,
    rew_day: float,
    rew_settled: float,
    market: dict[str, Any],
    start_time: float,
    now_ts: float | None = None,
) -> tuple[float, float, float, float] | None:
    """Return ``(accrued_total_now, est_day_until_reset, day_pace_per_day, window_s)`` from monotonic wallet accrual."""
    from datetime import UTC, datetime, timedelta
    from datetime import time as dt_time

    t_now = float(now_ts if now_ts is not None else time.time())
    if market.get("_rew_day_baseline_usd") is None:
        market["_rew_day_baseline_usd"] = float(rew_day)
    if market.get("_rew_day_start_ts") is None:
        market["_rew_day_start_ts"] = float(start_time)

    delta_day = max(0.0, float(rew_day) - float(market["_rew_day_baseline_usd"]))
    elapsed = max(1.0, t_now - float(market["_rew_day_start_ts"]))
    accrued_total_now = float(rew_settled) + float(rew_day)
    if delta_day <= 0.0 or elapsed < 1.0:
        return None
    rate_per_sec = delta_day / elapsed
    utc_now = datetime.fromtimestamp(t_now, UTC)
    next_reset = datetime.combine(utc_now.date() + timedelta(days=1), dt_time(0, 0), tzinfo=UTC)
    secs_to_reset = max(0.0, (next_reset - utc_now).total_seconds())
    return (
        accrued_total_now,
        float(rew_day) + rate_per_sec * secs_to_reset,
        rate_per_sec * 86_400.0,
        elapsed,
    )


def _duration_label(seconds: float) -> str:
    """A measurement window as seconds/minutes, or hours with one decimal past 1 h."""
    value = max(0.0, float(seconds))
    if value < 60.0:
        return f"{value:.0f}s"
    if value < 3600.0:
        return f"{value / 60.0:.0f}m"
    return f"{value / 3_600.0:.1f}h"


def _compute_net_daily_projection(
    *,
    rew_mkt: float,
    rew_day: float,
    market: dict[str, Any],
    start_time: float,
    day_summary: dict[str, Any] | None = None,
    session_trading_net_usd: float = 0.0,
    measured_daily_yield_usd: float = 0.0,
    expected_daily_net_usd: float | None = None,
    has_open_orders: bool = True,
    now_ts: float | None = None,
) -> tuple[float, float, float, str] | None:
    """Return ``(net_pace_per_day, est_mkt_lr_at_reset, est_net_day_at_reset, source)``.

    Uses same-UTC-day history in ``reward_market_sessions`` / ``fills`` across
    restarts and switches, falling back to measured expected yield while waiting
    for the first venue payout increment.
    """
    from datetime import UTC, datetime, timedelta
    from datetime import time as dt_time

    t_now = float(now_ts if now_ts is not None else time.time())
    if market.get("_rew_baseline_usd") is None:
        market["_rew_baseline_usd"] = float(rew_mkt)
    if market.get("_rew_session_start_ts") is None:
        market["_rew_session_start_ts"] = float(t_now)

    baseline = float(market["_rew_baseline_usd"])
    session_start = float(market["_rew_session_start_ts"])
    delta_rew = max(0.0, float(rew_mkt) - baseline)
    session_elapsed = max(1.0, t_now - session_start)

    summary = day_summary or {}
    mkt_elapsed_today = float(summary.get("mkt_elapsed_seconds") or 0.0)
    day_elapsed_today = float(summary.get("day_elapsed_seconds") or 0.0)
    prior_trading_net = float(summary.get("prior_trading_net_usd") or 0.0)
    day_trading_net = prior_trading_net + float(session_trading_net_usd)

    utc_now = datetime.fromtimestamp(t_now, UTC)
    next_reset = datetime.combine(
        utc_now.date() + timedelta(days=1), dt_time(0, 0), tzinfo=UTC
    )
    secs_to_reset = max(0.0, (next_reset - utc_now).total_seconds())

    exp_net = (
        float(expected_daily_net_usd)
        if expected_daily_net_usd is not None and float(expected_daily_net_usd) > 0.0
        else None
    )
    if exp_net is None:
        raw_exp = market.get("expected_payout_usd")
        if raw_exp is not None and float(raw_exp) > 0.0:
            exp_net = float(raw_exp)
    if exp_net is None and float(measured_daily_yield_usd) > 0.0:
        exp_net = float(measured_daily_yield_usd)

    if not has_open_orders:
        return None

    rate_rew_per_sec: float | None = None
    window_s = 0.0
    # A rate needs a measurement window before it is extrapolated: the venue
    # scores rewards per minute (1440/day), and 30 s of accrual (operator
    # directive 2026-12-13, replacing the 300 s gate) is enough for the
    # measured rate to supersede the modelled one. Zero accrual after 30 s
    # of quoting IS the measured estimate ($0/day) — requiring delta > 0
    # here left the display on the model forever for zero-accrual markets.
    if session_elapsed >= 30.0:
        rate_rew_per_sec = delta_rew / session_elapsed
        window_s = session_elapsed
    elif float(rew_mkt) > 0.0 and mkt_elapsed_today >= 30.0:
        rate_rew_per_sec = float(rew_mkt) / mkt_elapsed_today
        window_s = mkt_elapsed_today

    if rate_rew_per_sec is not None:
        # Numerator and denominator must cover the same period: this market's
        # accrual delta and this session's trading P&L over this session's
        # clock. Earlier losses belong to other markets and are not a rate.
        trading_rate = (
            float(session_trading_net_usd) / session_elapsed
            if session_elapsed >= 30.0
            else 0.0
        )
        rate_net_per_sec = rate_rew_per_sec + trading_rate
        return (
            rate_net_per_sec * 86_400.0,
            float(rew_mkt) + rate_rew_per_sec * secs_to_reset,
            float(rew_day) + day_trading_net + rate_net_per_sec * secs_to_reset,
            f"measured {_duration_label(window_s)}",
        )

    # Model fallback only: no measured window exists yet (the measured
    # branch above wins once a >=30s accrual window is available, so the
    # displayed pace converges to the realised rate instead of staying at
    # the allocation-time expectation forever).
    if has_open_orders and exp_net is not None and exp_net > 0.0:
        # Uniform modelled-data chop (operator directive 2026-12-13): modelled
        # expectations from snapshot D/pool systematically overpromise the
        # realised accrual, so model-branch pace/estimates are cut to 50%
        # until a measured window supersedes them.
        _model_chop = 0.50
        mkt_gross = (
            float(measured_daily_yield_usd)
            if float(measured_daily_yield_usd) > 0.0
            else exp_net
        ) * _model_chop
        pace_net = exp_net * _model_chop
        rate_net_per_sec = pace_net / 86_400.0
        return (
            pace_net,
            float(rew_mkt) + (mkt_gross / 86_400.0) * secs_to_reset,
            float(rew_day) + day_trading_net + rate_net_per_sec * secs_to_reset,
            "model",
        )

    if float(rew_day) > 0.0 and day_elapsed_today >= 60.0:
        rate_rew_per_sec = float(rew_day) / day_elapsed_today
        trading_rate = day_trading_net / day_elapsed_today
        rate_net_per_sec = rate_rew_per_sec + trading_rate
        return (
            rate_net_per_sec * 86_400.0,
            float(rew_mkt) + rate_rew_per_sec * secs_to_reset,
            float(rew_day) + day_trading_net + rate_net_per_sec * secs_to_reset,
            f"measured {_duration_label(day_elapsed_today)}",
        )
    return None


def _build_rich_status(
    telemetry: dict[str, Any],
    market: dict[str, Any],
    start_time: float,
) -> Any:
    """Build a compact single-panel live status display for the terminal."""
    from rich.panel import Panel
    from rich.text import Text

    now_ts = time.time()
    elapsed_s = max(0, int(now_ts - start_time))
    mins, secs = divmod(elapsed_s, 60)
    hrs, mins = divmod(mins, 60)
    elapsed_str = f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs else f"{mins:02d}:{secs:02d}"

    markets_list = telemetry.get("markets") or []
    is_multi = len(markets_list) > 1
    mkt = (
        f"{len(markets_list)} Markets (MILP)"
        if is_multi
        else str(market.get("question") or market.get("condition_id", ""))[:44]
    )
    age = market.get("feed_age_seconds")
    age_str = f"{float(age):.1f}s" if age is not None else "n/a"

    eq = float(telemetry.get("equity", 0.0))
    free = float(telemetry.get("cash", 0.0))
    lock = float(telemetry.get("locked_cash", 0.0))
    pos_y = float(telemetry.get("shares_yes", 0.0))
    pos_n = float(telemetry.get("shares_no", 0.0))
    q_count = len(telemetry.get("active_quotes") or {})
    rew_mkt = float(telemetry.get("actual_market_reward_usd") or 0.0)
    rew_day = float(
        telemetry.get("actual_daily_rewards_usd")
        or telemetry.get("actual_rewards_usd")
        or 0.0
    )
    rew_sim = float(telemetry.get("modelled_rewards") or telemetry.get("modelled_rewards_usd") or 0.0)
    pathway = str((telemetry.get("deskew") or {}).get("pathway", "HOLD_STABLE"))
    is_dry = str(telemetry.get("mode", "")).startswith("DRY")

    body = Text()
    body.append(f"{mkt} ", style="bold white")
    body.append(f"| up {elapsed_str} | feed {age_str}\n", style="dim")
    body.append(f"Eq ${eq:.2f} ", style="bold green")
    body.append(f"(Free ${free:.2f} Lock ${lock:.2f}) ", style="cyan")
    body.append(f"| Owned Shares Y={pos_y:.1f} N={pos_n:.1f} ", style="yellow")
    body.append(f"| OpenOrders={q_count} ", style="magenta")
    if rew_day > 0.0 or not is_dry:
        # No "Tot" figure: Day already falls back to actual_rewards_usd when
        # the daily field is absent, so Day+settled double-counted the same
        # money (printed exactly 2x Day on 2026-12-12 live runs). rew_settled
        # itself stays: _wallet_accrual_until_reset below consumes it.
        rew_settled = float(telemetry.get("actual_rewards_usd") or 0.0)
        body.append(f"| LR Mkt ${rew_mkt:.4f} Day ${rew_day:.4f} ", style="bold cyan")
        session_trading_net = float(telemetry.get("total_pnl") or 0.0)
        if is_dry:
            session_trading_net -= float(telemetry.get("total_rewards") or 0.0)
        exp_daily_net = telemetry.get("expected_payout_usd")
        if exp_daily_net is None:
            exp_daily_net = market.get("expected_payout_usd")
        wallet_proj = (
            _wallet_accrual_until_reset(
                rew_day=rew_day,
                rew_settled=rew_settled,
                market=market,
                start_time=start_time,
                now_ts=now_ts,
            )
            if is_multi
            else None
        )
        if wallet_proj is not None:
            _acc_now, est_reset, day_pace, window_s = wallet_proj
            body.append(
                f"| Pace ${day_pace:.2f}/d (measured {_duration_label(window_s)}) "
                f"| @05:30 Reset ${est_reset:.2f} ",
                style="green",
            )
        else:
            proj = _compute_net_daily_projection(
                rew_mkt=rew_mkt,
                rew_day=rew_day,
                market=market,
                start_time=start_time,
                day_summary=market.get("_day_summary"),
                session_trading_net_usd=session_trading_net,
                measured_daily_yield_usd=float(telemetry.get("daily_yield_usd") or 0.0),
                expected_daily_net_usd=exp_daily_net,
                has_open_orders=(q_count > 0),
                now_ts=now_ts,
            )
            if proj is not None:
                pace_day, est_mkt, est_net_day, tag = proj
                body.append(
                    f"| Pace ${pace_day:.2f}/d ({tag}) | @05:30 LR ${est_mkt:.2f} Net ${est_net_day:.2f} ",
                    style="cyan" if tag == "model" else "green",
                )
            else:
                body.append("| Pace waiting (reset 05:30 IST) ", style="dim cyan")
    else:
        body.append(f"| SimRew ${rew_sim:.4f} ", style="bold cyan")
    cat = telemetry.get("catalyst") or {}
    if cat:
        cat_eta = cat.get("eta_seconds")
        cat_eta_str = "n/a" if cat_eta is None else f"{float(cat_eta):.0f}s"
        cat_eta90 = cat.get("eta_capital_90_s")
        cat_eta90_str = "n/a" if cat_eta90 is None else f"{float(cat_eta90):.0f}s"
        body.append(
            f"| CAT {int(cat.get('pending') or 0)}/{int(cat.get('pending_cap') or 0)} "
            f"eta {cat_eta_str} cap90 {cat_eta90_str} "
            f"hit {float(cat.get('cache_hit_rate') or 0.0):.0%} "
            f"deferred {int(cat.get('deferred_markets') or 0)} ",
            style="dim white",
        )
    body.append(f"| {pathway}", style="bold white")
    for idx, row in enumerate(markets_list, start=1):
        q_short = str(row.get("question") or row.get("condition_id", ""))[:28]
        status_tag = (
            " [DRAIN]"
            if row.get("draining")
            else (f" [{row.get('state')}]" if row.get("state") else "")
        )
        body.append(
            f"\n  [{idx}] {q_short}{status_tag} | "
            f"Cap ${float(row.get('allocated_capital_usd') or 0.0):.2f} "
            f"Lock ${float(row.get('locked_cash') or 0.0):.2f} | "
            f"Sh Y={float(row.get('shares_yes') or 0.0):.1f} N={float(row.get('shares_no') or 0.0):.1f} | "
            f"Ord={int(row.get('open_orders') or 0)} | "
            f"LR ${float(row.get('actual_market_reward_usd') or 0.0):.4f}",
            style="dim white",
        )
    # A panel wider than the terminal wraps its own border and the live region
    # leaves fragments behind on every refresh; clamp it to the current width.
    from shutil import get_terminal_size

    width = max(40, min(get_terminal_size((100, 24)).columns - 1, 100))
    return Panel(
        body,
        title="Polymarket Live",
        border_style="cyan",
        expand=False,
        width=width,
    )


async def render_tick(ctx: RunContext, now: float) -> None:
    """Render the dashboard from the engine's latest telemetry."""
    # -- Dashboard ------------------------------------------------------
    rich_live = getattr(ctx, "_rich_live", None)
    interval = min(ctx.args.poll_interval, 1.0) if rich_live is not None else ctx.args.poll_interval
    if now - ctx.last_render >= interval:
        try:
            ctx.market["feed_age_seconds"] = ctx.feed.last_message_age_seconds
        except Exception:  # noqa: BLE001 - a dashboard field must not stop supervision
            ctx.market["feed_age_seconds"] = None
        portfolio = getattr(ctx, "portfolio", None)
        if portfolio is not None and getattr(ctx, "slots", None):
            telemetry = await asyncio.to_thread(portfolio.get_portfolio_telemetry)
        else:
            telemetry = await asyncio.to_thread(ctx.engine.get_telemetry)
            flush_fn = getattr(ctx.engine, "flush_ledger", None)
            if callable(flush_fn):
                await asyncio.to_thread(flush_fn, write_snapshot=True)
        cat_coord = getattr(ctx, "catalyst_coordinator", None)
        cat_snapshot_fn = getattr(cat_coord, "stats_snapshot", None) if cat_coord is not None else None
        if callable(cat_snapshot_fn):
            try:
                telemetry["catalyst"] = cat_snapshot_fn()
            except Exception as exc:  # noqa: BLE001 - a dashboard field must not stop supervision
                log.debug(f"Catalyst queue snapshot failed: {exc}")
        if hasattr(ctx.engine, "get_utc_day_reward_summary"):
            try:
                sess_mode = "dry_run" if ctx.dry_run else "live"
                slot_cids = (
                    [s.condition_id for s in ctx.slots]
                    if getattr(ctx, "slots", None)
                    else None
                )
                ctx.market["_day_summary"] = await asyncio.to_thread(
                    ctx.engine.get_utc_day_reward_summary,
                    str(ctx.market.get("condition_id", "")),
                    condition_ids=slot_cids,
                    mode=sess_mode,
                    now_ts=now,
                    session_start_ts=ctx.start_time,
                )
            except Exception as exc:  # noqa: BLE001 - a dashboard query must not stop supervision
                log.debug(f"Same-day reward summary read failed: {exc}")
        ctx.final_telemetry = telemetry
        # STATUS heartbeat in ALL UI modes (verbose/rich render to the panel
        # only and previously skipped this block: no STATUS lines in app.log
        # for entire verbose runs, 2026-12-13). Deduped on change, forced
        # every 60s so a flat book still proves liveness and pace.
        q_count = len(telemetry.get("active_quotes") or {})
        deskew = telemetry.get("deskew") or {}
        rew_mkt = float(telemetry.get("actual_market_reward_usd") or 0.0)
        rew_settled = float(telemetry.get("actual_rewards_usd") or 0.0)
        rew_day = float(
            telemetry.get("actual_daily_rewards_usd")
            or telemetry.get("actual_rewards_usd")
            or telemetry.get("modelled_rewards")
            or 0.0
        )
        wallet_proj = _wallet_accrual_until_reset(
            rew_day=rew_day,
            rew_settled=rew_settled,
            market=ctx.market,
            start_time=ctx.start_time,
            now_ts=now,
        )
        # The reset label must never show a projection as if it were money
        # already accrued. The engine persists the actual accrued-since-reset
        # figure and the projected run-rate as separate epoch fields; only
        # fall back to the venue daily accrual and measured wallet pace when
        # no epoch has been measured yet.
        epoch_accrued = float(telemetry.get("accrued_daily_usd") or 0.0)
        epoch_pace = float(
            telemetry.get("accrued_pace_usd")
            or telemetry.get("projected_daily_usd")
            or 0.0
        )
        if wallet_proj is not None:
            # Prefer the measured wallet pace: it integrates every market
            # and the real elapsed window. The epoch figures are one
            # market's, so on 2026-12-09 the epoch branch printed
            # "Accrued=$0.05 | Pace $0.00/d" after the wallet had already
            # measured $28.69/d for the same window.
            reset_str = f" Accrued=${rew_day:.2f} | Pace ${wallet_proj[2]:.2f}/d"
        elif epoch_pace > 0.0 or epoch_accrued > 0.0:
            reset_str = f" Accrued=${epoch_accrued:.2f} | Pace ${epoch_pace:.2f}/d"
        else:
            reset_str = ""
        settled_str = f" Settled=${rew_settled:.2f}" if rew_settled > 0.0 else ""
        mkts = telemetry.get("markets") or []
        mkt = (
            f"{len(mkts)} Markets"
            if len(mkts) > 1
            else str(ctx.market.get("question") or ctx.market.get("condition_id", ""))[:32]
        )
        cat = telemetry.get("catalyst") or {}
        cat_str = ""
        if cat:
            cat_eta = cat.get("eta_seconds")
            cat_eta_str = "n/a" if cat_eta is None else f"{float(cat_eta):.0f}s"
            cat_eta90 = cat.get("eta_capital_90_s")
            cat_eta90_str = "n/a" if cat_eta90 is None else f"{float(cat_eta90):.0f}s"
            cat_str = (
                f" | CAT q={int(cat.get('pending') or 0)}/{int(cat.get('pending_cap') or 0)}"
                f" eta={cat_eta_str} cap90={cat_eta90_str}"
                f" hit={float(cat.get('cache_hit_rate') or 0.0):.0%}"
                f" def={int(cat.get('deferred_markets') or 0)}"
            )
        line = (
            f"[STATUS] {mkt} | Eq=${float(telemetry.get('equity', 0.0)):.2f} "
            f"(Free=${float(telemetry.get('cash', 0.0)):.2f} "
            f"Lock=${float(telemetry.get('locked_cash', 0.0)):.2f}) | "
            f"Pos Y={float(telemetry.get('shares_yes', 0.0)):.1f} "
            f"N={float(telemetry.get('shares_no', 0.0)):.1f} | "
            f"Quotes={q_count} | LR Accrued=${rew_day:.4f} (Mkt=${rew_mkt:.4f}){settled_str}{reset_str} | "
            f"{deskew.get('pathway', 'HOLD_STABLE')}{cat_str}"
        )
        if line != getattr(ctx, "_last_status_line", None) or now - float(
            getattr(ctx, "_last_status_ts", 0.0) or 0.0
        ) >= 60.0:
            log.info(line)
            ctx._last_status_line = line
            ctx._last_status_ts = now
        if getattr(ctx.args, "verbose_ui", False):
            render_dashboard(
                telemetry,
                ctx.market,
                ctx.start_time,
                clear_screen=not ctx.args.no_clear,
            )
        elif rich_live is not None:
            # No console.clear() here: Rich reflows on resize itself, and
            # the old manual clear on size change wiped startup log
            # records from the operator's terminal (2026-12-12). Loguru's
            # stderr sink resolves sys.stderr dynamically, so records
            # route through Live's redirect and persist above the panel.
            rich_live.update(
                _build_rich_status(telemetry, ctx.market, ctx.start_time),
                refresh=True,
            )
        if getattr(ctx, "portfolio", None) is not None and getattr(ctx, "slots", None):
            # The snapshot writer does SQLite plus a full JSON dump of every slot
            # and quote; on the loop that stalls the feed and the quoting tick.
            try:
                await asyncio.to_thread(ctx.portfolio.flush_portfolio_ledger, force=True)
            except Exception as exc:  # noqa: BLE001
                log.warning(f"[PORTFOLIO] Periodic ledger flush failed: {exc}")
        ctx.last_render = now


async def _supervise_rewards_rescan(ctx: RunContext, now: float, feed_stale: bool) -> None:
    """Run ``switch.rewards_rescan`` in a background task so the UI and liveness never stall."""
    task = getattr(ctx, "rescan_task", None)
    if task is not None:
        if not task.done():
            # Never start a second full-universe scan on top of a running one.
            # Log the first skip of each episode with the measured elapsed time:
            # the refresh interval is a floor, not a promise (scans measured
            # 9-46 s, so 30-77 s gaps are the real cadence).
            if not getattr(ctx, "_rescan_busy_logged", False):
                ctx._rescan_busy_logged = True
                started = getattr(ctx, "_rescan_started_ts", None)
                running_for = f" ({now - started:.0f}s so far)" if started else ""
                log.info(
                    "[PORTFOLIO SCAN] Previous full-universe scan is still running"
                    f"{running_for}; this refresh is skipped until it finishes."
                )
            return
        ctx._rescan_busy_logged = False
        ctx.rescan_task = None
        ctx.rescan_plan_budget_usd = None
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                log.error(f"[MARKET SWITCH] Background rewards rescan failed: {exc}")
        finished_ts = time.time()
        started_ts = getattr(ctx, "_rescan_started_ts", None)
        previous_ts = getattr(ctx, "_last_rescan_finished_ts", None)
        duration_txt = f"{finished_ts - started_ts:.1f}s" if started_ts else "unknown"
        gap_txt = f"{finished_ts - previous_ts:.1f}s" if previous_ts else "first scan"
        log.info(
            f"[PORTFOLIO SCAN] Scan took {duration_txt}; measured gap since the "
            f"previous completion: {gap_txt}."
        )
        ctx._last_rescan_finished_ts = finished_ts
    slots = getattr(ctx, "slots", None)
    is_portfolio = getattr(ctx, "portfolio", None) is not None and bool(slots)
    has_draining_slot = bool(is_portfolio and any(getattr(s, "draining", False) for s in slots))
    has_unfundable_slot = bool(
        is_portfolio
        and any(
            bool(getattr(getattr(s, "engine", None), "_min_size_rotation_pending", False))
            for s in slots
        )
    )
    rebalance_due = bool(getattr(ctx, "budget_rebalance_needed", False))
    # Volatility-breaker trips set an instant-scan trigger on the engine:
    # a cancelled slot must face its rotate check now, not at the next
    # 60s cadence tick (operator rule 2026-12-12). Popping consumes it.
    instant_trigger = False
    for _eng in [s.engine for s in slots or ()] + [getattr(ctx, "engine", None)]:
        pop = getattr(_eng, "pop_instant_scan_trigger", None)
        if callable(pop) and bool(pop()):
            instant_trigger = True
    # Last-tracked-order resolution on a draining engine (venue record
    # caught up during listing lag): launch the finalize pass THIS tick
    # instead of waiting out the cadence (2026-12-12 live: 54s dead wait
    # between resolution and the next due pass). Consumed on pop; a
    # finalize that still cannot detach (inventory) falls back to cadence.
    drain_event_trigger = False
    for _eng in [s.engine for s in slots or ()] + [getattr(ctx, "engine", None)]:
        pop_ev = getattr(_eng, "pop_drain_finalize_kick", None)
        if callable(pop_ev) and bool(pop_ev()):
            drain_event_trigger = True
    # Floor interval only: `last_market_switch_scan` is stamped when a scan
    # *finishes* (switch.py), so the effective cadence is interval + duration.
    due = (now - ctx.last_market_switch_scan) >= switch.MARKET_STATUS_INTERVAL
    drain_kick = False
    epoch_kick = False
    epoch_kicks: list[tuple[Any, str, int]] = []
    if is_portfolio:
        # Triggered rescans (draining / unfundable slot, budget rebalance)
        # react immediately ONCE, then follow the measured scan cadence:
        # an unfundable slot that a rescan could not rescue (e.g. both
        # legs band-refused) otherwise relaunches a full rescan every
        # loop tick — measured 0.2s scan/supervise spin with log spam
        # (2026-12-12 paper run tail). Decisions still price on the 60s
        # scan the operator endorsed; the trigger only removes the
        # first-reaction latency, not the cadence.
        triggered = has_draining_slot or has_unfundable_slot or rebalance_due
        last_finished = getattr(ctx, "_last_rescan_finished_ts", None)
        trigger_ok = last_finished is None or (
            now - float(last_finished) >= switch.MARKET_STATUS_INTERVAL
        )
        # Instant (breaker) triggers bypass the cadence gate once: the
        # flag is consumed by popping above, so this cannot spin.
        # A freshly draining slot gets ONE immediate finalize pass on the
        # next tick (cancel/confirm/detach/deploy), bypassing the 60s
        # cadence: the rotation decision is already made and priced, so
        # waiting a full scan cycle only idles the freed capital
        # (2026-12-12 live: ROTATE->deploy measured 70s). Consumed per
        # drain episode (slot.drain_finalize_kicked, reset at every drain
        # marking), so a slot that cannot finalize yet (filled, awaiting
        # lot maturity) falls back to the cadence gate and cannot spin.
        drain_kick = has_draining_slot and any(
            not getattr(s, "drain_finalize_kicked", False)
            for s in slots or ()
            if getattr(s, "draining", False)
        )
        # Strict 5-minute epoch architecture (operator rule 2026-12-12):
        # at T-40s before a slot's epoch mark, kick ONE pass that
        # precomputes its planned rotation target; at the mark itself,
        # kick ONE pass that executes the flip check sharp — instead of
        # waiting for scan phase. Consumed per epoch per slot (anti-spin
        # like the drain kick); forced evictions (volatility instant
        # trigger, draining finalize) keep their own bypasses above.
        from polymarketbot.live.supervisor.portfolio import (
            MIN_DEPLOY_HOLD_S,
            PRECOMPUTE_LEAD_S,
        )

        for s in slots or ():
            if getattr(s, "draining", False) or getattr(s, "market_halt_done", False):
                continue
            if float(getattr(s, "allocated_capital_usd", 0.0) or 0.0) <= 0.0:
                continue
            dep = float(getattr(s, "deployed_at", 0.0) or 0.0)
            if dep <= 0.0:
                continue
            nxt = float(getattr(s, "next_flip_at", 0.0) or 0.0)
            if nxt <= dep:
                nxt = dep + MIN_DEPLOY_HOLD_S
            k = int(round((nxt - dep) / MIN_DEPLOY_HOLD_S))
            if (
                nxt - PRECOMPUTE_LEAD_S <= float(now) < nxt
                and int(getattr(s, "precompute_kicked_epoch", 0) or 0) < k
            ):
                epoch_kick = True
                epoch_kicks.append((s, "pre", k))
            elif float(now) >= nxt and int(
                getattr(s, "maturity_kicked_epoch", 0) or 0
            ) < k:
                epoch_kick = True
                epoch_kicks.append((s, "mat", k))
        should_run = (
            due
            or instant_trigger
            or drain_kick
            or epoch_kick
            or drain_event_trigger
            or (triggered and trigger_ok)
        )
    else:
        should_run = ctx.switcher is not None and (
            due or rebalance_due or instant_trigger or drain_event_trigger
        )
    if should_run and ctx.running:
        if drain_kick:
            for s in slots or ():
                if getattr(s, "draining", False):
                    s.drain_finalize_kicked = True  # type: ignore[attr-defined]
        if epoch_kick:
            for s, kind, k in epoch_kicks:
                if kind == "pre":
                    s.precompute_kicked_epoch = k  # type: ignore[attr-defined]
                else:
                    s.maturity_kicked_epoch = k  # type: ignore[attr-defined]
        ctx.rescan_plan_budget_usd = float(ctx.trading_bankroll)
        ctx._rescan_started_ts = now
        ctx._rescan_busy_logged = False
        ctx.rescan_task = asyncio.create_task(switch.rewards_rescan(ctx, now, feed_stale))


async def _supervise_milp_cache(ctx: RunContext, now: float) -> None:
    """Control plane: continuously refresh full-universe MILP cache + Top-N Bonsai queue off-loop."""
    is_portfolio = getattr(ctx, "portfolio", None) is not None and bool(getattr(ctx, "slots", None))
    if not is_portfolio:
        return
    task = getattr(ctx, "milp_cache_task", None)
    if task is not None:
        if not task.done():
            return
        ctx.milp_cache_task = None
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                log.warning(f"[MILP CACHE] Background cache refresh failed: {exc}")
    last_refresh = float(getattr(ctx, "last_milp_cache_refresh", 0.0) or 0.0)
    if (now - last_refresh) >= DEFAULT_MILP_CACHE_REFRESH_INTERVAL_S and ctx.running:
        ctx.last_milp_cache_refresh = now
        ctx.milp_cache_task = asyncio.create_task(switch.refresh_milp_cache_once(ctx, now))


def _shutdown_concurrency(rtt_s: float | None) -> int:
    """In-flight venue calls allowed: the per-signer cancel bucket at this RTT."""
    if rtt_s is None or float(rtt_s) <= 0.0:
        return SHUTDOWN_CONCURRENCY
    by_venue_rate = int(CANCEL_TOKENS_PER_SECOND * float(rtt_s))
    return max(1, min(SHUTDOWN_CONCURRENCY, by_venue_rate))


def _shutdown_measured_rtt_s(engines: list[Any]) -> float | None:
    """This run's measured CLOB round trip, else the persisted measured p50."""
    for eng in engines:
        reader = getattr(eng, "_measured_clob_rtt_s", None)
        if callable(reader):
            try:
                value = reader()
            except Exception:  # noqa: BLE001 - an unreadable engine is not a measurement
                value = None
            if isinstance(value, (int, float)) and float(value) > 0.0:
                return float(value)
    try:
        from polymarketbot.live.engine.deskew import persisted_clob_rtt_s

        return persisted_clob_rtt_s()
    except Exception:  # noqa: BLE001 - fall back to a REST-timeout-only bound
        return None


def _residual_inventory_text(engines: list[Any]) -> str:
    """Per-engine residual inventory for a refused or deadline-bound flatten."""
    parts: list[str] = []
    for engine in engines:
        try:
            yes = float(getattr(engine, "shares_yes", 0.0) or 0.0)
            no = float(getattr(engine, "shares_no", 0.0) or 0.0)
        except (TypeError, ValueError):
            yes = no = 0.0
        parts.append(
            f"{str(getattr(engine, 'condition_id', '?'))[:12]} "
            f"YES {yes:.2f} NO {no:.2f}"
        )
    return "; ".join(parts) if parts else "none"


def _flatten_exit_levels(engine: Any) -> int:
    """Displayed bid levels one engine's flatten may have to sweep, both sides.

    The shutdown flatten plans each measured exit against the displayed book:
    it sells into every level inside the market's measured depth band that the
    residual needs, and a later exit may only walk strictly below the deepest
    price already swept (a SELL limit matches every bid at or above it). So the
    number of exits is bounded by the number of displayed bid levels, and that
    is a measurement of the book the exit prices against - not an assumed
    attempt count.

    ``0`` means the engine carries no readable depth snapshot; the caller then
    budgets a fixed conservative timeout bound
    (:data:`SHUTDOWN_FLATTEN_FALLBACK_EXIT_LEVELS`) rather than inventing a
    book, and that number only sizes the deadline, never a trade.
    """
    try:
        yes = abs(float(getattr(engine, "shares_yes", 0.0) or 0.0))
        no = abs(float(getattr(engine, "shares_no", 0.0) or 0.0))
    except (TypeError, ValueError):
        return 0
    depth = getattr(engine, "_book_depth", None)
    if not isinstance(depth, dict):
        return 0
    total = 0
    for side, own, other in (("YES", yes, no), ("NO", no, yes)):
        remaining = own - other
        if remaining <= 1e-9:
            continue
        try:
            levels = depth.get(side, ([], []))[0]
        except (AttributeError, IndexError, TypeError):
            return 0
        absorbed = 0.0
        for level in levels or []:
            try:
                price = float(level[0])
                size = float(level[1])
            except (TypeError, ValueError, IndexError):
                continue
            if not (0.0 < price < 1.0) or size <= 0.0:
                continue
            absorbed += size
            total += 1
            if absorbed >= remaining - 1e-9:
                break
    return total


# Timeout budget only, used when an engine's depth snapshot is unreadable. It
# bounds the shutdown flatten deadline (four exit flights, two per side); it is
# never a trade-size or price input.
SHUTDOWN_FLATTEN_FALLBACK_EXIT_LEVELS = 4


def _flatten_chain_cost_s(
    rtt_s: float, clob_client: Any, levels: int
) -> tuple[float, float] | None:
    """Measured cost of one engine's worst-case flatten chain, plus its grace.

    The chain is read from ``lifecycle._flatten_one_sided``, not assumed. Per
    exit level it makes four venue calls, each of which costs one measured
    flight on the simulated venue and at most one request timeout on a live one:

    * the measured flight paid before the book is read/refreshed (two token
      reads over REST),
    * the exit flight itself,
    * the exit ``place_order``,
    * the terminal cancel/reconcile read (open orders + the fill record).

    Reads: two tokens per book refresh plus two per reconcile. The complete-set
    merge adds one more flight.

    ``levels`` is the number of displayed bid levels the walk can consume,
    measured from the engines' own book snapshots (:func:`_flatten_exit_levels`).
    A chain bound of a fixed attempt count let the paper run of 2026-12-09 11:16
    spend its whole budget before the second attempt of a partially filled exit
    and refuse 13.59 sellable YES; conversely run 2026-12-10 20:37 repeated a
    frozen level five times and was cancelled with 35.19 left. Pricing the
    budget on the book it walks fixes both directions.

    ``None`` means a term is unmeasured (RTT, or a live client with no request
    timeout), so no deadline can be derived; the caller refuses the pathway
    rather than assuming zero.
    """
    if rtt_s is None or float(rtt_s) <= 0.0:
        return None
    rtt = float(rtt_s)
    simulated = getattr(clob_client, "is_simulated", False) is True
    if simulated:
        # The paper venue has no network wait; its place and cancel calls each
        # sleep the measured flight instead.
        rest_timeout = 0.0
    else:
        try:
            timeout_s = float(getattr(clob_client, "timeout", 0.0) or 0.0)
        except (TypeError, ValueError):
            timeout_s = 0.0
        if timeout_s <= 0.0:
            return None
        rest_timeout = timeout_s
    # Unreadable depth falls back to a fixed timeout bound (not a book model).
    exit_levels = (
        max(1, int(levels))
        if int(levels) > 0
        else SHUTDOWN_FLATTEN_FALLBACK_EXIT_LEVELS
    )
    flights_per_level = 4.0
    reads_per_level = 4.0
    flights = 1.0 + flights_per_level * float(exit_levels)
    reads = reads_per_level * float(exit_levels) + 2.0
    chain_s = flights * rtt + reads * rest_timeout
    # A task that was already inside an attempt when its deadline fired may
    # still finish its refresh/read and submit, and a task that submitted just
    # before the deadline may still land and reconcile.
    landing_grace_s = 2.0 * rtt + 2.0 * rest_timeout + (rest_timeout or 2.0 * rtt)
    return chain_s, landing_grace_s


def _shutdown_flatten_bounds(
    target_count: int,
    concurrency: int,
    rtt_s: float | None,
    clob_client: Any,
    levels: int,
) -> tuple[float, float, float] | None:
    """``(per_engine_s, landing_grace_s, phase_s)`` for the flatten phase.

    Each engine's deadline is its own measured chain (:func:`_flatten_chain_cost_s`)
    started when *its* task takes a slot, so a later wave is not charged for the
    time an earlier wave spent. The phase waits ``waves`` chains plus one landing
    grace.
    """
    cost = _flatten_chain_cost_s(rtt_s, clob_client, levels)
    if cost is None:
        return None
    chain_s, landing_grace_s = cost
    waves = math.ceil(int(target_count) / max(1, int(concurrency)))
    phase_s = float(waves) * chain_s + landing_grace_s
    return chain_s, landing_grace_s, phase_s


def _shutdown_phase_begin(name: str) -> None:
    log.info(f"[SHUTDOWN] phase={name} begin")


def _shutdown_phase_end(name: str, started: float) -> None:
    log.info(
        f"[SHUTDOWN] phase={name} end elapsed_s={time.monotonic() - float(started):.3f}"
    )


async def _run_shutdown_calls(
    calls: list[Any], concurrency: int
) -> list[Any]:
    """Run blocking engine calls in bounded parallel; exceptions are values."""
    sem = asyncio.Semaphore(max(1, int(concurrency)))

    async def _one(fn: Any) -> Any:
        async with sem:
            try:
                return await asyncio.to_thread(fn)
            except Exception as exc:  # noqa: BLE001 - the caller records it
                return exc

    return await asyncio.gather(*[_one(fn) for fn in calls])


def _venue_position_shares(engine: Any) -> tuple[float, float] | None:
    """The venue's own YES/NO token balances, or ``None`` when unreadable.

    The engine's share counters are its ledger, and at shutdown they lag the
    venue by exactly the last exit that landed: run 2026-12-10 20:37 sold the
    final 35.19 YES at 20:37:40, the flatten task was cancelled in the same
    second, and the supervisor reported 35.19 residual (exit code 3) for a
    position the venue no longer held. Exit code 0 is only allowed on the
    venue's own answer, so this reads both outcome tokens' CTF balances.

    ``None`` means the balance is unreadable (no chain reader, no maker
    address, or a failed call): that is not evidence of flat inventory.
    """
    ctf = getattr(engine, "ctf_client", None)
    reader = getattr(ctf, "get_position_balance", None)
    if not callable(reader):
        return None
    simulated = getattr(ctf, "is_simulated", False) is True
    addr = str(getattr(getattr(engine, "clob_client", None), "maker_address", "") or "")
    if not addr and not simulated:
        return None
    try:
        return (
            float(reader(str(getattr(engine, "asset_id_yes", "")), addr)),
            float(reader(str(getattr(engine, "asset_id_no", "")), addr)),
        )
    except Exception:  # noqa: BLE001 - an unreadable balance is not evidence of flat
        return None


async def _verify_shutdown_flat(
    ctx: RunContext,
    engines: list[Any],
    flat_by_engine: dict[int, bool],
    redeemed: set[int],
    reports_by_market: dict[str, dict[str, Any]],
    concurrency: int,
) -> list[str]:
    """Every reason the run is not proven safe, from the venue's own records.

    An empty list is the only state that may exit 0: the venue reports no open
    order, and every engine is either redeemed, confirmed flat by its own
    reconciled flatten report, or reported zero position by the venue. A stale
    engine counter is reconciled here instead of being reported as inventory
    that does not exist - and a residual the venue does hold is named with its
    exact size and the price levels the flatten walked, so exit code 3 is
    actionable rather than "orders may still be live".
    """
    problems: list[str] = []
    orders = await _thread_optional(
        "Open-order read at shutdown verification",
        ctx.clob_client.get_open_orders,
        market=None,
    )
    if orders is None:
        problems.append(
            "open orders unconfirmed: the venue's open-order read failed"
        )
    elif not isinstance(orders, list):
        problems.append(
            f"open orders unconfirmed: unexpected payload {type(orders).__name__}"
        )
    elif orders:
        problems.append(
            "the venue still lists open order(s): "
            + _format_open_order_ids(orders)
        )

    if not engines:
        return problems
    balances = await _run_shutdown_calls(
        [lambda eng=eng: _venue_position_shares(eng) for eng in engines], concurrency
    )
    for engine, value in zip(engines, balances):
        cid = str(getattr(engine, "condition_id", "?"))
        if id(engine) in redeemed:
            continue
        confirmed_flat = bool(flat_by_engine.get(id(engine), False))
        if isinstance(value, Exception) or value is None:
            if not confirmed_flat:
                problems.append(
                    f"{cid[:12]} position unconfirmed: the venue balance is "
                    "unreadable and the flatten did not report flat"
                )
            continue
        yes, no = value
        if yes + no <= 1e-9:
            if not confirmed_flat:
                log.info(
                    f"[SHUTDOWN] {cid[:12]} venue reports zero position; the "
                    "engine's share counter had not caught up with its last exit"
                )
            continue
        if confirmed_flat:
            problems.append(
                f"{cid[:12]} venue reports YES {yes:.2f} NO {no:.2f} after the "
                "flatten reported flat"
            )
            continue
        walked = list((reports_by_market.get(cid) or {}).get("levels_walked") or [])
        problems.append(
            f"{cid[:12]} residual YES {yes:.2f} NO {no:.2f} | levels walked: "
            + ("; ".join(walked) if walked else "none")
        )
    return problems


async def shutdown_trading_and_flatten(
    ctx: RunContext,
    shutdown_engines: list[Any],
) -> None:
    """Halt, stop the feed, prove cancellation, and flatten — bounded and logged.

    Every phase writes ``[SHUTDOWN] phase=<name> begin|end elapsed_s=`` so a
    shutdown can be diagnosed from the log alone. Per-engine venue calls run
    with a rate-limit-sized semaphore, and the flatten phase is cancelled at a
    deadline derived from the measured CLOB flight plus the REST read timeout;
    a deadline leaves the residual in place instead of waiting forever.
    """
    rtt_s = _shutdown_measured_rtt_s(shutdown_engines)
    concurrency = _shutdown_concurrency(rtt_s)
    log.info(
        f"[SHUTDOWN] engines={len(shutdown_engines)} concurrency={concurrency} "
        f"measured_clob_rtt_s={'unmeasured' if rtt_s is None else f'{rtt_s:.3f}'}"
    )

    phase_started = time.monotonic()
    _shutdown_phase_begin("halt")
    try:
        halt_targets = []
        for eng in shutdown_engines:
            halt_fn = getattr(eng, "halt_trading", None)
            if callable(halt_fn):
                halt_targets.append((eng, halt_fn))
        if halt_targets:
            results = await _run_shutdown_calls(
                [lambda fn=fn: fn("shutdown", False) for _eng, fn in halt_targets],
                concurrency,
            )
            for (eng, _fn), result in zip(halt_targets, results):
                if isinstance(result, Exception):
                    log.warning(f"Shutdown halt_trading failed: {result}")
    finally:
        _shutdown_phase_end("halt", phase_started)

    phase_started = time.monotonic()
    _shutdown_phase_begin("feed_stop")
    try:
        await ctx.feed.stop()
    except Exception as exc:  # noqa: BLE001 - shutdown must continue
        log.error(f"Feed stop failed: {exc}")
    finally:
        _shutdown_phase_end("feed_stop", phase_started)

    phase_started = time.monotonic()
    _shutdown_phase_begin("cancel")
    confirmed = False
    last_cancel_error: str | None = None
    cancel_attempts = max(1, int(getattr(ctx.deps, "cancel_attempts", 1)))
    cancel_backoff = float(getattr(ctx.deps, "cancel_backoff", 0.0) or 0.0)
    try:
        for attempt in range(1, cancel_attempts + 1):
            results = await _run_shutdown_calls(
                [lambda eng=eng: eng.cancel_all_quotes() for eng in shutdown_engines],
                concurrency,
            )
            all_ok = True
            for eng, result in zip(shutdown_engines, results):
                if isinstance(result, Exception):
                    all_ok = False
                    last_cancel_error = str(result)
                    log.error(
                        f"[SHUTDOWN] Cancel attempt {attempt}/{cancel_attempts} failed "
                        f"for {str(getattr(eng, 'condition_id', '?'))[:12]}: {result}"
                    )
                elif result is not True:
                    all_ok = False
            if all_ok:
                confirmed = True
                break
            if last_cancel_error is None:
                log.warning(
                    f"[SHUTDOWN] Quote cancellation not confirmed by the venue "
                    f"(attempt {attempt}/{cancel_attempts})."
                )
            if attempt < cancel_attempts and cancel_backoff > 0.0:
                await asyncio.sleep(cancel_backoff)
    finally:
        _shutdown_phase_end("cancel", phase_started)

    if confirmed:
        log.log("NOTIFY", "All resting quotes cancelled; the venue reports no open orders.")
        for eng in shutdown_engines:
            with suppress(AttributeError):
                eng._shutdown_cancel_confirmed = True
    else:
        market_param = None if len(shutdown_engines) > 1 else ctx.market["condition_id"]
        survivors = await _thread_optional(
            "Open-order read at shutdown",
            ctx.clob_client.get_open_orders,
            market=market_param,
        )
        log.critical(
            f"[SHUTDOWN] QUOTE CANCELLATION UNCONFIRMED after {cancel_attempts} "
            "attempts"
            + (f" (last error: {last_cancel_error})" if last_cancel_error else "")
            + f". Orders may still be live: {_format_open_order_ids(survivors)}. "
            f"Exiting with code {EXIT_ORDERS_UNCONFIRMED}; verify and cancel manually."
        )
        ctx.exit_code = EXIT_ORDERS_UNCONFIRMED

    phase_started = time.monotonic()
    _shutdown_phase_begin("flatten")
    # Forced wide-spread crosses at shutdown are opt-in
    # (--shutdown-flatten-cross); by default the flatten merges complete
    # sets and carries residuals whose cross exceeds the measured hold
    # cost instead of dumping them (operator directive 2026-12-13).
    _cross_allowed = bool(
        getattr(getattr(ctx, "args", None), "shutdown_flatten_cross", False)
    )
    for eng in shutdown_engines:
        with suppress(AttributeError):
            eng._shutdown_flatten_cross_allowed = _cross_allowed
    reports: list[dict[str, Any]] = []
    # The flatten report is the measured post-flatten state; engine share
    # counters can lag it (a merge/sell settles asynchronously), so a report
    # saying flat=True is authoritative for that engine.
    flat_by_engine: dict[int, bool] = {}
    ctx.flatten_reports = reports
    try:
        flatten_targets: list[tuple[Any, Any]] = []
        for eng in shutdown_engines:
            flatten_fn = getattr(eng, "flatten_inventory", None)
            if not callable(flatten_fn):
                continue
            try:
                held = abs(float(getattr(eng, "shares_yes", 0.0))) + abs(
                    float(getattr(eng, "shares_no", 0.0))
                )
            except Exception:  # noqa: BLE001 - an unreadable count is not evidence of flat
                held = 1.0
            if held > 1e-9:
                flatten_targets.append((eng, flatten_fn))

        # The book each engine will walk is this run's own measurement: the
        # widest one sets the chain, because each engine's deadline is its own.
        exit_levels = max(
            (_flatten_exit_levels(eng) for eng, _fn in flatten_targets),
            default=0,
        )
        bounds = _shutdown_flatten_bounds(
            len(flatten_targets), concurrency, rtt_s, ctx.clob_client, exit_levels
        )
        if bounds is None:
            log.warning(
                "[SHUTDOWN] phase=flatten refused: measured CLOB RTT or the "
                "client request timeout is unavailable; residual inventory: "
                f"{_residual_inventory_text([e for e, _ in flatten_targets])}"
            )
        else:
            chain_s, landing_grace_s, phase_s = bounds
            log.info(
                f"[SHUTDOWN] phase=flatten targets={len(flatten_targets)} "
                f"displayed_exit_levels={exit_levels} "
                f"per_engine_chain_s={chain_s:.3f} phase_s={phase_s:.3f} "
                f"landing_grace_s={landing_grace_s:.3f}"
            )
        if bounds is not None and flatten_targets:
            chain_s, landing_grace_s, phase_s = bounds
            sem = asyncio.Semaphore(max(1, int(concurrency)))

            async def _flatten_one(eng: Any, fn: Any) -> None:
                async with sem:
                    # The deadline is this engine's own measured chain, started
                    # when it gets a slot: a later wave must not inherit a
                    # budget already spent by an earlier one.
                    deadline_ts = time.monotonic() + chain_s
                    try:
                        report = await asyncio.to_thread(
                            lambda: fn(deadline_ts=deadline_ts)
                        )
                    except Exception as exc:  # noqa: BLE001 - shutdown must continue
                        log.error(f"[SHUTDOWN] Inventory flatten failed: {exc}")
                        return
                    if isinstance(report, dict):
                        reports.append(report)
                        # Reports from older engines may omit the boolean; the
                        # measured residual fields are then the evidence.
                        is_flat = report.get("flat")
                        if is_flat is None:
                            is_flat = (
                                abs(float(report.get("residual_yes") or 0.0))
                                + abs(float(report.get("residual_no") or 0.0))
                                <= 1e-9
                            )
                        is_flat = bool(is_flat)
                        flat_by_engine[id(eng)] = is_flat
                        emit = log.info if is_flat else log.warning
                        for reason in report.get("reasons") or []:
                            emit(f"[SHUTDOWN] Residual held: {reason}")
                        emit(
                            "[SHUTDOWN] Inventory flatten: merged "
                            f"{float(report.get('merged_sets') or 0.0):.2f} sets | "
                            f"residual YES {float(report.get('residual_yes') or 0.0):.2f} "
                            f"NO {float(report.get('residual_no') or 0.0):.2f} | "
                            f"cost ${float(report.get('realized_cost_usd') or 0.0):.4f}"
                        )

            tasks = {
                asyncio.create_task(_flatten_one(eng, fn)): eng
                for eng, fn in flatten_targets
            }
            _done, pending = await asyncio.wait(tasks, timeout=phase_s)
            if pending:
                # The deadline stops *new* work; a started chain is allowed to
                # land and reconcile. Do not cancel it here.
                started = [tasks[task] for task in pending]
                log.warning(
                    f"[SHUTDOWN] phase=flatten phase_s={phase_s:.3f} reached; "
                    f"{len(pending)} unfinished engine(s) allowed to land within "
                    f"landing_grace_s={landing_grace_s:.3f}: "
                    f"{_residual_inventory_text(started)}"
                )
                _done, pending = await asyncio.wait(pending, timeout=landing_grace_s)
            if pending:
                # Last resort for a chain that outlived its own measured bound:
                # log the residual instead of waiting forever.
                residual = [tasks[task] for task in pending]
                for task in pending:
                    task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await asyncio.gather(*pending, return_exceptions=True)
                log.warning(
                    f"[SHUTDOWN] phase=flatten landing grace exhausted; "
                    f"cancelled {len(pending)} engine(s); residual inventory: "
                    f"{_residual_inventory_text(residual)}"
                )
    finally:
        _shutdown_phase_end("flatten", phase_started)

    # A flatten cannot sell a resolved market's residual (below the venue
    # minimum, no displayed depth, trading stopped). Resolved tokens redeem for
    # par on-chain, so retiring them here is the difference between "inventory
    # left behind" and a genuinely safe exit.
    phase_started = time.monotonic()
    _shutdown_phase_begin("redeem")
    try:
        if not getattr(ctx, "settlement_available", False):
            log.log("NOTIFY", 
                "[SHUTDOWN] phase=redeem skipped: on-chain settlement is "
                "unavailable for this account; residual stays on chain."
            )
            records = []
        else:
            records = await lifecycle.redeem_resolved_positions_on_shutdown(
                ctx, shutdown_engines
            )
    except Exception as exc:  # noqa: BLE001 - redemption must not mask the exit path
        log.error(f"[SHUTDOWN REDEEM] resolved-position redeem failed: {exc}")
        records = []
    finally:
        _shutdown_phase_end("redeem", phase_started)
    redeemed = {id(record["engine"]) for record in records if record.get("redeemed")}
    # Exit 0 is a claim about the venue, not about this process's counters.
    # Read the venue after the flatten and the redeem: the last exit can land
    # while its chain is being cancelled, and the engine's share counter then
    # still holds the shares the venue no longer has.
    reports_by_market = {
        str(report.get("condition_id") or ""): report for report in reports
    }
    phase_started = time.monotonic()
    _shutdown_phase_begin("verify")
    try:
        problems = await _verify_shutdown_flat(
            ctx,
            shutdown_engines,
            flat_by_engine,
            redeemed,
            reports_by_market,
            concurrency,
        )
    finally:
        _shutdown_phase_end("verify", phase_started)
    if problems:
        log.critical(
            "[SHUTDOWN] The run is NOT confirmed safe ("
            + f"{len(problems)} reason(s)): "
            + " | ".join(problems)
            + f". Exiting with code {EXIT_ORDERS_UNCONFIRMED}."
        )
        ctx.exit_code = EXIT_ORDERS_UNCONFIRMED
    else:
        log.info(
            "[SHUTDOWN] Venue confirms no open orders and zero inventory; "
            "exiting with code 0."
        )


async def run_loop(ctx: RunContext) -> int:
    """Start the feed and supervise the run until it stops, then shut down for good."""
    use_rich = (
        not getattr(ctx.args, "verbose_ui", False)
        and sys.stderr is not None
        and sys.stderr.isatty()
    )
    live_ctx: Any = nullcontext(None)
    if use_rich:
        from rich.console import Console
        from rich.live import Live

        live_ctx = Live(
            console=Console(stderr=True),
            refresh_per_second=2,
            redirect_stderr=True,
            transient=False,
            vertical_overflow="visible",
        )
    try:
        mode = "dry_run" if (ctx.args.dry_run or not ctx.args.live) else "live"
        _sess_phase = _profiling.phase("run_loop_setup/record_market_sessions")
        _sess_phase.__enter__()
        if getattr(ctx, "slots", None):
            for slot in ctx.slots:
                if hasattr(slot.engine, "record_reward_market_session_start"):
                    slot.market_session_id = await asyncio.to_thread(
                        slot.engine.record_reward_market_session_start,
                        condition_id=str(slot.market.get("condition_id", "")),
                        question=str(slot.market.get("question", "")),
                        selection_reason="portfolio_milp",
                        daily_reward=slot.market.get("daily_reward"),
                        expected_payout_usd=slot.market.get("expected_payout_usd"),
                        quote_size=slot.quote_sz,
                        spread_offset_cents=slot.spread_off,
                        native_daily_rate=slot.market.get("native_daily_rate"),
                        sponsored_daily_rate=slot.market.get("sponsored_daily_rate"),
                        sponsored_share=slot.market.get("sponsored_share"),
                        sponsors_count=slot.market.get("sponsors_count"),
                        started_ts=ctx.start_time,
                        mode=mode,
                    )
                    with suppress(AttributeError):
                        slot.engine._active_reward_session_id = slot.market_session_id
            ctx._market_session_id = ctx.slots[0].market_session_id
        elif hasattr(ctx.engine, "record_reward_market_session_start"):
            sel_reason = (
                "startup_auto" if ctx.market.get("auto_selected") else "startup_pinned"
            )
            ctx._market_session_id = await asyncio.to_thread(
                ctx.engine.record_reward_market_session_start,
                condition_id=str(ctx.market.get("condition_id", "")),
                question=str(ctx.market.get("question", "")),
                selection_reason=sel_reason,
                daily_reward=ctx.market.get("daily_reward"),
                expected_payout_usd=ctx.market.get("expected_payout_usd"),
                quote_size=getattr(ctx, "quote_sz", None),
                spread_offset_cents=getattr(ctx, "spread_off", None),
                native_daily_rate=ctx.market.get("native_daily_rate"),
                sponsored_daily_rate=ctx.market.get("sponsored_daily_rate"),
                sponsored_share=ctx.market.get("sponsored_share"),
                sponsors_count=ctx.market.get("sponsors_count"),
                started_ts=ctx.start_time,
                mode=mode,
            )
            with suppress(AttributeError):
                ctx.engine._active_reward_session_id = ctx._market_session_id
        _sess_phase.__exit__(None, None, None)
        # The exit gate is deterministic; the language-model catalyst
        # coordinator is research-only and off unless explicitly opted in.
        llm_opt_in = bool(getattr(ctx.args, "llm_catalyst", False)) and not bool(
            getattr(ctx.args, "no_catalyst", False)
        )
        if getattr(ctx, "catalyst_coordinator", None) is None and llm_opt_in:
            cat_db = resolve_catalyst_db_path(getattr(ctx, "catalyst_db_path", None))
            if cat_db:
                if getattr(ctx.args, "start_bonsai_server", False) or getattr(
                    ctx.args, "paper", False
                ):
                    from polymarketbot.strategy.reward.catalyst_researcher import (
                        LocalBonsaiServer,
                    )

                    bonsai_srv = LocalBonsaiServer()
                    ctx._bonsai_server = bonsai_srv
                    ctx._bonsai_start_task = asyncio.create_task(
                        asyncio.to_thread(bonsai_srv.ensure_running),
                        name="bonsai-server-start",
                    )

                coord = CatalystQueueCoordinator(db_path=str(cat_db))
                ctx.catalyst_coordinator = coord
                slots_now = list(getattr(ctx, "slots", None) or [])
                milp_cache = getattr(ctx, "milp_cache", None)
                waitlist = (
                    milp_cache.get_waitlist_candidates(
                        active_conditions={s.condition_id for s in slots_now},
                        now=time.time(),
                    )
                    if milp_cache is not None
                    else list(getattr(ctx, "_prefetched_scan_candidates", None) or [])
                )
                book = milp_cache.snapshot() if milp_cache is not None else None
                _duration = float(
                    getattr(getattr(ctx, "args", None), "duration", 0.0) or 0.0
                )
                _now_ts = time.time()
                _remaining = (
                    max(
                        1.0,
                        _duration
                        - max(
                            0.0,
                            _now_ts
                            - float(getattr(ctx, "start_time", _now_ts) or _now_ts),
                        ),
                    )
                    if _duration > 0.0
                    else None
                )
                prioritized_targets = build_prioritized_catalyst_targets(
                    slots_now,
                    waitlist,
                    waitlist_limit=DEFAULT_WAITLIST_CATALYST_LIMIT,
                    coordinator=coord,
                    allocations_by_cid=getattr(book, "allocations_by_cid", None),
                    compute_horizon_seconds=_remaining,
                )
                if not prioritized_targets and getattr(ctx, "market", None):
                    prioritized_targets = [
                        (
                            str(ctx.market.get("condition_id") or ""),
                            str(ctx.market.get("question") or ""),
                            10_000.0,
                        )
                    ]
                if prioritized_targets:
                    coord.enqueue(prioritized_targets, replace_pending=True)

        with live_ctx as live:
            ctx._rich_live = live
            # The process-wide default pool is ``min(32, cpu+4)`` = 5 on this
            # 1-CPU box, which is what made a 46 s scan starve the 5 s order
            # sync.  Install the two measured pools described above: the venue
            # pool for order/fill sync + quote evaluation, and the default
            # (background) pool for scan, MILP solve, micro validation, telemetry
            # and ledger writes.
            venue_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=VENUE_POOL_WORKERS, thread_name_prefix="venue-io"
            )
            ctx.venue_pool = venue_pool
            asyncio.get_running_loop().set_default_executor(
                concurrent.futures.ThreadPoolExecutor(
                    max_workers=BACKGROUND_POOL_WORKERS, thread_name_prefix="supervisor-io"
                )
            )
            try:
                with _profiling.phase("run_loop_setup/start_feed_and_enable"):
                    await feed.start_and_enable(ctx)
                refit_started = False
                ctx._multi_market_started = bool(getattr(ctx, "slots", None))
                while ctx.running:
                    now = time.time()

                    for eng in ([s.engine for s in ctx.slots] if getattr(ctx, "slots", None) else [ctx.engine]):
                        reloaded = reload_fit_artifacts(eng)
                        if reloaded:
                            log.info(f"[REFIT] live components reloaded: {', '.join(reloaded)}")
                    if refit_started:
                        await refit.supervise(ctx, now)

                    if ctx.args.duration and (now - ctx.start_time) >= ctx.args.duration:
                        log.info(f"Target duration of {ctx.args.duration:.1f}s reached.")
                        break

                    _ph = _profiling.phase
                    with _ph("tick/check_liveness", log_each=False):
                        feed_stale = await feed.check_liveness(ctx, now)
                    with _ph("tick/await_ws_ready", log_each=False):
                        await feed.await_ws_ready(ctx)
                    if not refit_started and not ctx.awaiting_ws_ready:
                        # Start bounded refit after WS ready & first quote pass so
                        # subprocess import does not slow down initial order placement.
                        refit.start(ctx)
                        refit_started = True
                    with _ph("tick/sync_orders", log_each=False):
                        await sync_orders(ctx, now)
                    with _ph("tick/sync_balances", log_each=False):
                        await sync_balances(ctx, now)
                    with _ph("tick/refresh_rewards", log_each=False):
                        await refresh_rewards(ctx, now)
                    with _ph("tick/milp_cache", log_each=False):
                        await _supervise_milp_cache(ctx, now)
                    with _ph("tick/rewards_rescan", log_each=False):
                        await _supervise_rewards_rescan(ctx, now, feed_stale)
                    if getattr(ctx, "_multi_market_started", False) and not getattr(
                        ctx, "slots", None
                    ):
                        # A planned rotation empties the book transiently: the
                        # drain finalizes in one tick and the redeploy lands
                        # when the next scan completes. Measured 2026-12-13:
                        # a 1-slot book died at its first crowding rotation
                        # because this guard fired on that transient tick
                        # (2-slot books masked it). Tolerate the empty book
                        # for a grace window spanning several scan cycles;
                        # stop only if no redeploy lands inside it.
                        _empty_since = getattr(ctx, "_slots_empty_since", None)
                        if _empty_since is None:
                            ctx._slots_empty_since = now
                            _empty_since = now
                        _grace_s = 120.0
                        if now - float(_empty_since) >= _grace_s:
                            log.error(
                                "[PORTFOLIO] every slot was drained and no redeploy "
                                "landed within the grace window; refusing to fall "
                                "back to the single-market engine (that path carries a "
                                "different bankroll and would trade the wrong book). "
                                "Stopping the run."
                            )
                            break
                        _last_empty_warn = float(
                            getattr(ctx, "_slots_empty_warned_ts", 0.0) or 0.0
                        )
                        if now - _last_empty_warn >= 30.0:
                            ctx._slots_empty_warned_ts = now
                            log.warning(
                                "[PORTFOLIO] every slot drained; redeploy pending, "
                                f"tolerating empty book for up to {_grace_s:.0f}s "
                                f"({now - float(_empty_since):.0f}s elapsed) instead of "
                                "stopping on a planned rotation's transient empty tick"
                            )
                    elif getattr(ctx, "_multi_market_started", False):
                        ctx._slots_empty_since = None
                    with _ph("tick/market_lifecycle", log_each=False):
                        await lifecycle.market_lifecycle(ctx, now)
                    with _ph("tick/render", log_each=False):
                        await render_tick(ctx, now)

                    await asyncio.sleep(LOOP_SLEEP_SECONDS)
            finally:
                ctx._rich_live = None

    except (KeyboardInterrupt, asyncio.CancelledError):
        log.info("Shutdown requested by operator or system interrupt.")
    finally:
        rescan_task = getattr(ctx, "rescan_task", None)
        if rescan_task is not None:
            if not rescan_task.done():
                rescan_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await rescan_task
            ctx.rescan_task = None
        milp_cache_task = getattr(ctx, "milp_cache_task", None)
        if milp_cache_task is not None:
            if not milp_cache_task.done():
                milp_cache_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await milp_cache_task
            ctx.milp_cache_task = None
        await refit.shutdown(ctx)
        bonsai_start_task = getattr(ctx, "_bonsai_start_task", None)
        if bonsai_start_task is not None and not bonsai_start_task.done():
            bonsai_start_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await bonsai_start_task
        ctx._bonsai_start_task = None
        bonsai_srv = getattr(ctx, "_bonsai_server", None)
        if bonsai_srv is not None:
            with suppress(Exception):
                await asyncio.to_thread(bonsai_srv.stop)
            ctx._bonsai_server = None
        cat_coord = getattr(ctx, "catalyst_coordinator", None)
        if cat_coord is not None:
            with suppress(Exception):
                await cat_coord.shutdown()
            ctx.catalyst_coordinator = None
        # Halt quoting and stop the WebSocket feed BEFORE cancelling resting
        # orders so no in-flight book callback can place new orders after cancel.
        # Each phase below is logged begin/end and the venue-call phases run with
        # the rate-limit-sized semaphore; see ``shutdown_trading_and_flatten``.
        shutdown_slots = list(getattr(ctx, "slots", None) or [])
        shutdown_engines = [s.engine for s in shutdown_slots] if shutdown_slots else [ctx.engine]
        try:
            await asyncio.wait_for(
                shutdown_trading_and_flatten(ctx, shutdown_engines), timeout=90.0
            )
        except TimeoutError:
            log.critical(
                "[SHUTDOWN] flatten exceeded its 90 s budget; residual inventory "
                "must be checked manually: "
                + _residual_inventory_text([e for e, _ in shutdown_engines])
            )

        portfolio = getattr(ctx, "portfolio", None)
        if portfolio is not None and shutdown_slots:
            try:
                ctx.final_telemetry = await asyncio.to_thread(portfolio.get_portfolio_telemetry)
            except Exception as exc:  # noqa: BLE001
                log.warning(f"Final portfolio telemetry read failed: {exc}")
        else:
            try:
                ctx.final_telemetry = await asyncio.to_thread(ctx.engine.get_telemetry)
            except Exception as exc:  # noqa: BLE001 - shutdown must continue without telemetry
                log.warning(f"Final telemetry read failed: {exc}")
        flatten_reports_local = list(getattr(ctx, "flatten_reports", None) or [])
        if isinstance(ctx.final_telemetry, dict) and flatten_reports_local:
            # Why each residual stayed open, with the book evidence the flatten
            # recorded. The summary prints these instead of a bare warning.
            ctx.final_telemetry["flatten"] = {
                "flat": all(bool(r.get("flat")) for r in flatten_reports_local),
                "residuals": [
                    {
                        "condition_id": str(r.get("condition_id") or ""),
                        "residual_yes": float(r.get("residual_yes") or 0.0),
                        "residual_no": float(r.get("residual_no") or 0.0),
                        "carried": bool(r.get("carried")),
                        "carried_usd": float(r.get("carried_usd") or 0.0),
                        "carried_resolution": str(r.get("carried_resolution") or ""),
                        "reasons": [str(x) for x in (r.get("reasons") or [])],
                    }
                    for r in flatten_reports_local
                    if not r.get("flat")
                ],
            }

        if shutdown_slots:
            for slot in shutdown_slots:
                if hasattr(slot.engine, "close_reward_market_session"):
                    try:
                        await asyncio.to_thread(
                            slot.engine.close_reward_market_session,
                            slot.market_session_id,
                            end_reason="shutdown",
                            accrued_reward_usd=getattr(slot.engine, "actual_market_reward_usd", None),
                        )
                    except Exception as exc:  # noqa: BLE001
                        log.warning(f"Failed to close reward market session: {exc}")
        elif hasattr(ctx.engine, "close_reward_market_session"):
            try:
                await asyncio.to_thread(
                    ctx.engine.close_reward_market_session,
                    getattr(ctx, "_market_session_id", None),
                    end_reason="shutdown",
                    accrued_reward_usd=getattr(ctx.engine, "actual_market_reward_usd", None),
                )
            except Exception as exc:  # noqa: BLE001 - shutdown must continue
                log.warning(f"Failed to close reward market session: {exc}")

        for eng in shutdown_engines:
            try:
                await asyncio.to_thread(eng.flush_ledger)
            except Exception as exc:  # noqa: BLE001 - shutdown must still stop the feed and engine
                log.error(f"Ledger flush failed: {exc}")
        if ctx.recorder is not None:
            try:
                await asyncio.to_thread(ctx.recorder.stop, "shutdown")
            except Exception as exc:  # noqa: BLE001 - recording must not block shutdown
                log.error(f"Live session recorder stop failed: {exc}")
        for eng in shutdown_engines:
            await _close_engine_quietly(eng)
        try:
            ctx.l2_session.close()
        except Exception as exc:  # noqa: BLE001 - best-effort session close at shutdown
            log.debug(f"L2 session close failed: {exc}")
        venue_pool = getattr(ctx, "venue_pool", None)
        if venue_pool is not None:
            # No venue stage runs after this point; drop the pool's idle threads
            # without waiting on a straggler that already holds a socket.
            venue_pool.shutdown(wait=False, cancel_futures=False)
            ctx.venue_pool = None
        try:
            await asyncio.to_thread(write_final_summary, ctx.final_telemetry)
        except Exception as exc:  # noqa: BLE001 - the summary must not change the exit code
            log.warning(f"Final summary write failed: {exc}")
        if ctx.exit_code != 0:
            log.critical(
                "[SHUTDOWN] Inventory/orders are NOT confirmed safe; exit code "
                f"{ctx.exit_code} signals that orders may still be live."
            )
        log.log("NOTIFY", "Real-Money Trading Engine shut down.")

    return ctx.exit_code
