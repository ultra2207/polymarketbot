#!/usr/bin/env python3
"""Live paper trader entry point: the dual-sided reward pair.

The trader rests one bid on each outcome token of a binary market at the same
share count, prices the pair's venue ``Q_min`` once, and replays the measured
tape into fills on both legs. The engine charges the measured venue round trip
for every state change, writes every trade to ``data/paper_engine.db``, and
logs a dashboard line per interval. This file is deliberately thin: decisions
live in ``polymarketbot.paper``.
"""

from __future__ import annotations

import argparse
import signal
import sys

from polymarketbot.gamma import GammaClient
from polymarketbot.logs import get_logger
from polymarketbot.paper import BookFeed, PaperEngine, RttProbe, session
from polymarketbot.paper.deskew import build_state as build_deskew_state
from polymarketbot.paper.engine import STRATEGIES
from polymarketbot.strategy.sizing import DEFAULT_MAX_BUDGET_PCT, resolve_sizing_cap

log = get_logger(__name__)

DEFAULT_DB = "data/paper_engine.db"
CLOB = "https://clob.polymarket.com"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Live paper trader (reward pair)")
    parser.add_argument("--capital", type=float, default=3000.0,
                        help="Total virtual bankroll split evenly across the pillars")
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
                        help="Tick and snapshot period in seconds")
    parser.add_argument("--db", default=DEFAULT_DB, help="SQLite journal path")
    parser.add_argument("--fresh", action="store_true",
                        help="Start a new ledger from --capital instead of resuming "
                             "the last durable snapshot. The journal is append-only: "
                             "older trades/snapshots stay in --db as history, so "
                             "window readers must filter by ts (or rowid)")
    parser.add_argument(
        "--no-catalyst",
        action="store_true",
        help="Disable background Bonsai LLM catalyst research and auto llama-server launch",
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
    if cap.used_default_pct:
        log.info(
            f"[SIZING CAP] Default --max-budget-percentage 85.0% applied: "
            f"${cap.trading_bankroll:.2f} of ${args.capital:.2f} paper bankroll."
        )
    else:
        log.info(
            f"[SIZING CAP] ${cap.trading_bankroll:.2f} = {cap.budget_pct * 100.0:.1f}% of "
            f"${args.capital:.2f} paper bankroll"
            + (f", capped at --max-budget ${cap.max_budget:.2f}" if cap.max_budget is not None else "")
        )
    per_strategy = args.capital / len(STRATEGIES)
    cash = {name: per_strategy for name in STRATEGIES}

    from polymarketbot.net import install_doh_fallback

    install_doh_fallback()
    http = session()
    rtt = RttProbe(CLOB, http)
    measured = rtt.measure()
    if measured is None:
        log.error("No measured CLOB round trip; refusing to run zero-latency paper actions")
        return 1
    log.info(f"Measured CLOB round trip p50={measured * 1000.0:.1f}ms")

    # Measure merge gas (and the de-skew calibration) before the first tick: a
    # missing measurement disables merging/de-skewing with a stated reason
    # rather than merging on an assumed zero.
    deskew_state = build_deskew_state(measure_gas=True)

    engine = PaperEngine(
        cash,
        http=http,
        gamma=GammaClient(session=http),
        feed=BookFeed(http),
        rtt=rtt,
        db_path=args.db,
        interval=args.interval,
        duration=args.duration,
        resume=not args.fresh,
        deskew=deskew_state,
        max_budget=cap.max_budget,
        budget_pct=cap.budget_pct,
        start_catalyst_researcher=not args.no_catalyst,
        start_bonsai_server=not args.no_catalyst,
    )

    def _stop(signum: int, _frame: object) -> None:
        log.info(f"Signal {signum}: stopping the paper trader")
        engine.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _stop)
        except (ValueError, AttributeError):
            pass

    try:
        engine.run()
    finally:
        equity = engine.ledger.snapshot()
        log.info(f"Final equity: {equity}")
        engine.ledger.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
