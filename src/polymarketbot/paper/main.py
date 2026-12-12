#!/usr/bin/env python3
"""Live paper trader entry point: unified 1:1 execution on the live stack.

Runs the exact live runner, supervisor, WebSocket feed, MILP portfolio allocator,
Bonsai catalyst researcher, microstructure gate, quoting, de-skew, and CTF
accounting pipelines against ``PaperClobClient`` and ``PaperCtfClient`` (L3 FIFO
queue replay + measured CLOB RTT + measured Polygon block latency).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from polymarketbot.live.runner import run_live_runner_async
from polymarketbot.live.runner_cli import parse_args as parse_live_args
from polymarketbot.logs import get_logger
from polymarketbot.strategy.sizing import DEFAULT_MAX_BUDGET_PCT, resolve_sizing_cap

log = get_logger(__name__)

DEFAULT_DB = "data/paper_engine.db"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Live paper trader (unified 1:1 with live stack)")
    parser.add_argument("--capital", type=float, default=3000.0,
                        help="Virtual collateral bankroll in USD")
    parser.add_argument(
        "--max-budget-percentage",
        "--budget-pct",
        dest="budget_pct",
        type=float,
        default=None,
        help=(
            "Max fraction of paper bankroll to deploy (0.995 or 99.5 for 99.5%%). "
            "Defaults to 99.5%% only when neither --max-budget nor --max-budget-percentage is supplied."
        ),
    )
    parser.add_argument(
        "--max-budget",
        type=float,
        default=None,
        help="Absolute sizing-cap ceiling in USD (default: none; uses 99.5%% of bankroll if no budget flag is passed).",
    )
    parser.add_argument("--condition-id", type=str, default=None,
                        help="Pin one market by condition id instead of the MILP "
                        "multi-market allocator (single-market path; for forcing "
                        "fills on a known liquid market in tests)")
    parser.add_argument("--token-yes", type=str, default=None,
                        help="CLOB token id for the YES outcome (required when the "
                        "pinned condition is not in the rewards list, e.g. BTC up/down)")
    parser.add_argument("--token-no", type=str, default=None,
                        help="CLOB token id for the NO outcome (same case as --token-yes)")
    parser.add_argument("--spread-offset", type=float, default=None,
                        help="Half-spread offset from mid in cents, stated by the "
                        "operator (required for pinned markets with no measured "
                        "fill tape; skips spread optimization)")
    parser.add_argument("--test-max-cross-spread", type=float, default=None,
                        metavar="USD",
                        help="TEST ONLY (pinned baskets): override the Tier-2 "
                        "max cross spread on basket engines that carry no "
                        "per-pin capital cap, forcing DIRECT_CROSS SELL "
                        "decisions through the pre-flight defer + cooldown "
                        "path (0.0 defers every cross)")
    parser.add_argument("--assume-queue-front", action="store_true",
                        help="TEST ONLY (pinned baskets): paper fills assume "
                        "our orders are at the front of the queue — the first "
                        "print at our price fills us. Not market-realistic; "
                        "ignored without --pin")
    parser.add_argument("--pin", action="append", default=None,
                        metavar="COND[:YES:NO[:CAP]]",
                        help="Pin one market into the test basket (repeatable). "
                        "COND alone resolves tokens from the venue; "
                        "COND:YES:NO states both token ids (required for "
                        "non-reward markets such as BTC up/down windows); "
                        "an optional CAP states this slot's capital in USD "
                        "instead of the equal split (test scenarios: a cap "
                        "just above the pair floor drives the slot unfunded "
                        "after its first fill). Basket slots split the "
                        "sizing cap equally by default and the portfolio "
                        "re-solve is disabled while pinned.")
    parser.add_argument("--duration", type=float, default=None,
                        help="Stop after N seconds (default: run until interrupted)")
    parser.add_argument("--interval", type=float, default=10.0,
                        help="Dashboard snapshot and telemetry log interval in seconds")
    parser.add_argument("--db", default=DEFAULT_DB, help="SQLite journal path")
    parser.add_argument("--fresh", action="store_true",
                        help="Start with fresh virtual collateral equal to --capital")
    parser.add_argument("--no-market-url", action="store_true",
                        help="Suppress Polymarket URLs printed at deployment (default: shown)")
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable phase timers + all-thread stack sampler (default: off)",
    )
    parser.add_argument("--profile-interval-ms", type=float, default=10.0,
                        help="Stack sampling interval in ms when --profile is on")
    parser.add_argument("--profile-flush-s", type=float, default=60.0,
                        help="Seconds between incremental profile flushes")
    parser.add_argument(
        "--llm-catalyst",
        action="store_true",
        default=False,
        help="Opt in to the Bonsai LLM catalyst research coordinator (off by default)",
    )
    parser.add_argument(
        "--no-catalyst",
        action="store_true",
        help="Disable the opt-in Bonsai LLM catalyst research and auto llama-server launch",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.capital <= 0.0:
        log.error("--capital must be positive")
        return 2
    try:
        cap = resolve_sizing_cap(
            args.capital,
            max_budget=args.max_budget,
            budget_pct=args.budget_pct,
            default_pct=DEFAULT_MAX_BUDGET_PCT,
        )
    except ValueError as exc:
        log.error(str(exc))
        return 2
    log.info(
        f"[PAPER SIZING CAP] ${cap.trading_bankroll:.2f} = {cap.budget_pct * 100.0:.1f}% of "
        f"${args.capital:.2f} simulated wallet"
        + (f", capped at --max-budget ${cap.max_budget:.2f}" if cap.max_budget is not None else "")
    )

    live_args = parse_live_args([])
    live_args.paper = True
    live_args.live = False
    live_args.dry_run = False
    live_args.initial_cash = float(args.capital)
    live_args.budget_pct = args.budget_pct
    live_args.max_budget = args.max_budget
    live_args.duration = args.duration
    live_args.poll_interval = float(args.interval)
    live_args.db_path = str(args.db)
    live_args.ledger_path = str(Path(args.db).with_suffix(".ledger.json"))
    live_args.fresh = bool(args.fresh)
    live_args.no_market_url = bool(getattr(args, "no_market_url", False))
    live_args.no_clear = True
    live_args.llm_catalyst = bool(args.llm_catalyst) and not bool(args.no_catalyst)
    live_args.no_catalyst = bool(args.no_catalyst)
    live_args.profile = bool(args.profile)
    live_args.profile_interval_ms = float(args.profile_interval_ms)
    live_args.profile_flush_s = float(args.profile_flush_s)
    live_args.condition_id = args.condition_id
    live_args.token_yes = args.token_yes
    live_args.token_no = args.token_no
    live_args.spread_offset = args.spread_offset
    pin_markets: list[dict[str, str]] = []
    for _raw_pin in args.pin or []:
        _parts = [p.strip() for p in str(_raw_pin).split(":")]
        if len(_parts) == 1 and _parts[0]:
            pin_markets.append({"condition_id": _parts[0]})
        elif len(_parts) in (3, 4) and all(_parts):
            _pin: dict[str, object] = {
                "condition_id": _parts[0],
                "token_yes": _parts[1],
                "token_no": _parts[2],
            }
            if len(_parts) == 4:
                try:
                    _cap = float(_parts[3])
                except ValueError:
                    _cap = 0.0
                if _cap <= 0.0:
                    log.error(f"--pin { _raw_pin!r} capital cap must be a positive USD amount")
                    return 2
                _pin["capital_usd"] = _cap
            pin_markets.append(_pin)  # type: ignore[arg-type]
        else:
            log.error(f"--pin { _raw_pin!r} must be COND, COND:YES:NO or COND:YES:NO:CAP")
            return 2
    if pin_markets and args.condition_id:
        log.warning(
            "--pin basket and --condition-id both supplied; the basket wins "
            "and the single-market pin is ignored"
        )
        live_args.condition_id = None
        live_args.token_yes = None
        live_args.token_no = None
    live_args.pin_markets = pin_markets or None
    live_args.assume_queue_front = bool(args.assume_queue_front)
    live_args.test_max_cross_spread = args.test_max_cross_spread
    live_args.start_bonsai_server = bool(live_args.llm_catalyst)
    return asyncio.run(run_live_runner_async(live_args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
