"""Refresh the shared reward-universe census on a fixed cadence (run 24/7).

The full reward-endpoint walk is ~10 minutes of paged network, far longer than
a scan interval: a trading process that pays it publishes nothing for that
window. This daemon owns the walk, so every scan reads a fresh census from
disk instead. A truncated walk persists its cursor and the next cycle resumes
from it; the census is never fabricated from a partial walk.
"""

from __future__ import annotations

import argparse
import time

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.scanner.lp_screen import refresh_universe_census

log = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reward-universe census refresher")
    parser.add_argument(
        "--interval",
        type=float,
        default=1800.0,
        help="Seconds between census walks (default 1800; the disk TTL is 3600)",
    )
    parser.add_argument(
        "--fetch-budget",
        type=float,
        default=None,
        help="Per-walk network budget in seconds (default: unlimited, "
        "walks to cursor exhaustion; progress persists every 20 pages)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="run a single walk and exit (the measurement daemon's census job)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    interval = max(60.0, float(args.interval))
    while True:
        started = time.monotonic()
        try:
            pools = refresh_universe_census(args.fetch_budget)
        except Exception as exc:  # noqa: BLE001 - the daemon must survive one failed walk
            log.error(f"[CENSUS DAEMON] walk failed: {type(exc).__name__}: {exc}")
            pools = None
        elapsed = time.monotonic() - started
        log.info(
            f"[CENSUS DAEMON] walk finished pools={pools} elapsed={elapsed:.1f}s; "
            f"next walk in {max(0.0, interval - elapsed):.0f}s"
        )
        if args.once:
            return 0
        time.sleep(max(0.0, interval - elapsed))


if __name__ == "__main__":
    raise SystemExit(main())
