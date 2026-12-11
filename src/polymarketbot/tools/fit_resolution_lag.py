"""Measure how early the venue actually closes markets vs its admin ``endDate``.

The reward scanner and the exit gate need the *resolution boundary* T, not the
venue's padded ``endDate``. For most markets the question states the boundary;
for markets that state none (``gamma only``), the admin date can be months late
- a 2028 presidential-nomination market carries ``endDate`` = election day even
though the nomination is decided at the convention.

This fitter measures the realised lag from the venue's own closed markets:

    lag_days = (endDate - closedTime) in days

positive = the market closed *before* its admin end. Candidates are grouped by
question class (nomination / primary / convention, election, meeting, earnings)
and the artifact stores ``n``, ``p50`` and ``p90`` per class. A class with too
few measured markets is written with ``n`` below the minimum and is never
applied: no number is invented for it.

Run::

    uv run python -m polymarketbot.tools.fit_resolution_lag --sample 3000

Writes ``data/derived/resolution_lag.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from polymarketbot import net
from polymarketbot.gamma import GammaClient
from polymarketbot.logs import get_logger

log = get_logger(__name__)

OUT = Path("data/derived/resolution_lag.json")
MIN_COHORT = 20
MAX_LAG_DAYS = 400.0

CLASSES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("nomination", re.compile(r"\b(nomination|nominee|nominee|nominate|primary|caucus|convention)\b", re.I)),
    ("election", re.compile(r"\b(election|electoral|runoff|votes?|ballot)\b", re.I)),
    ("meeting", re.compile(r"\b(meeting|fomc|decision|announcement|press conference)\b", re.I)),
    ("earnings", re.compile(r"\b(earnings|revenue|quarterly results|eps)\b", re.I)),
)


def _ts(raw: object) -> float | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _classify(question: str) -> str | None:
    for name, pattern in CLASSES:
        if pattern.search(question or ""):
            return name
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=3000, help="closed markets to read")
    parser.add_argument("--page", type=int, default=100)
    args = parser.parse_args(argv)

    net.install_doh_fallback()
    g = GammaClient()
    lags: dict[str, list[float]] = defaultdict(list)
    seen = 0
    offset = 0
    while seen < args.sample:
        try:
            rows = g.get(
                "/markets",
                {"closed": "true", "limit": args.page, "offset": offset},
            )
        except Exception as exc:  # noqa: BLE001 - a partial fit is still usable
            log.warning(f"closed-market page at offset {offset} failed: {exc}")
            break
        rows = rows if isinstance(rows, list) else (rows.get("data") or [])
        if not rows:
            break
        for row in rows:
            seen += 1
            end = _ts(row.get("endDate"))
            closed = _ts(row.get("closedTime"))
            if end is None or closed is None:
                continue
            lag_days = (end - closed) / 86400.0
            if not (0.0 <= lag_days <= MAX_LAG_DAYS):
                continue
            cls = _classify(str(row.get("question") or ""))
            if cls is None:
                continue
            lags[cls].append(lag_days)
            q = str(row.get("question") or "")[:70]
            if cls == "nomination" and len(lags[cls]) <= 5:
                log.info(f"[LAG] nomination sample: {lag_days:7.2f}d  {q!r}")
        offset += args.page
        log.info(f"[LAG] read {seen} closed markets; cohorts="
                 + ", ".join(f"{k}={len(v)}" for k, v in sorted(lags.items())))

    payload: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "window": {"sample": seen, "source": "gamma closed markets, endDate vs closedTime"},
        "min_cohort": MIN_COHORT,
        "max_lag_days": MAX_LAG_DAYS,
        "categories": {},
    }
    for cls, values in sorted(lags.items()):
        values.sort()
        p50 = statistics.median(values) if values else None
        p90 = (
            values[min(len(values) - 1, math.ceil(0.9 * len(values)) - 1)]
            if values
            else None
        )
        payload["categories"][cls] = {
            "n": len(values),
            "p50_days": round(float(p50), 3) if p50 is not None else None,
            "p90_days": round(float(p90), 3) if p90 is not None else None,
            "applied": bool(len(values) >= MIN_COHORT and p50 is not None and p50 > 0.0),
        }
        log.info(
            f"[LAG] {cls:10s} n={len(values):5d} p50={p50}d p90={p90}d "
            f"applied={payload['categories'][cls]['applied']}"
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    log.info(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
