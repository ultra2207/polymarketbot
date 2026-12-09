#!/usr/bin/env python3
"""Live paper trader entry point: unified 1:1 execution on the live stack.

Runs the exact live runner, supervisor, WebSocket feed, KKT portfolio allocator,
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
            "Max fraction of paper bankroll to deploy (0.85 or 85 for 85%%). "
            "Defaults to 85%% only when neither --max-budget nor --max-budget-percentage is supplied."
        ),
    )
    parser.add_argument(
        "--max-budget",
        type=float,
        default=None,
        help="Absolute sizing-cap ceiling in USD (default: none; uses 85%% of bankroll if no budget flag is passed).",
    )
    parser.add_argument("--duration", type=float, default=None,
                        help="Stop after N seconds (default: run until interrupted)")
    parser.add_argument("--interval", type=float, default=10.0,
                        help="Dashboard snapshot and telemetry log interval in seconds")
    parser.add_argument("--db", default=DEFAULT_DB, help="SQLite journal path")
    parser.add_argument("--fresh", action="store_true",
                        help="Start with fresh virtual collateral equal to --capital")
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
    live_args.no_clear = True
    live_args.llm_catalyst = bool(args.llm_catalyst) and not bool(args.no_catalyst)
    live_args.no_catalyst = bool(args.no_catalyst)
    live_args.profile = bool(args.profile)
    live_args.profile_interval_ms = float(args.profile_interval_ms)
    live_args.profile_flush_s = float(args.profile_flush_s)
    live_args.start_bonsai_server = bool(live_args.llm_catalyst)
    return asyncio.run(run_live_runner_async(live_args))


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
