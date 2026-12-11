"""Command line of the queue-model fit."""

from __future__ import annotations

import argparse

from .config import KYLE_WORKERS, QUEUE_FIT, QUEUE_VALUE


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit the FIFO queue model from tape")
    parser.add_argument("--date", default=None, help="date=YYYY-MM-DD partition (default: latest)")
    parser.add_argument("--hours", nargs="*", default=None, help="hour partitions, e.g. 14")
    parser.add_argument("--budget-seconds", type=float, default=600.0)
    parser.add_argument("--max-trials", type=int, default=20000)
    parser.add_argument("--max-markets", type=int, default=2000)
    parser.add_argument("--out", default=str(QUEUE_FIT))
    parser.add_argument("--value-out", default=str(QUEUE_VALUE))
    parser.add_argument(
        "--kyle-dates",
        nargs="*",
        default=None,
        help="date partitions for the print-level Kyle fit (default: every date under the tape)",
    )
    parser.add_argument(
        "--kyle-hours",
        nargs="*",
        default=None,
        help=(
            "hour partitions of the Kyle fit as YYYY-MM-DDTHH (default: every "
            "hour of every selected date)"
        ),
    )
    parser.add_argument("--kyle-workers", type=int, default=KYLE_WORKERS)
    parser.add_argument(
        "--kyle-budget-seconds",
        type=float,
        default=3600.0,
        help="wall-clock budget for the print-level Kyle fit alone",
    )
    parser.add_argument("--rebuild-kyle", action="store_true")
    return parser.parse_args(argv)
