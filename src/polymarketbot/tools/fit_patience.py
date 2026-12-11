"""Fit measured passive-completion patience from the recorded CLOB tape.

Operator rule: rely on both limit legs as long as possible; keep waiting
while the expected saving of waiting one more step exceeds the expected
adverse drift over that step; cross when it does not, or when age exceeds
the fitted completion window. This fit measures the completion-time
distribution that rule needs, instead of a hand-set patience constant.

For every eligible one-sided fill (exactly the eligibility and passive-leg
rules of :mod:`polymarketbot.tools.fit_deskew_pathways` -- its book/trade
loaders and ``_book_at`` are reused by import, and the replay loop mirrors
``_classify_market`` minimally to record *when* the passive legs complete):

* walk subsequent prints within the 24h replay window (entry-time book from
  the events tape; subsequent prints from the trades tape, retained far
  longer), consuming the held size against opposite-leg SELLs at/below the
  resting opposite bid and same-leg BUYs at/above the resting held ask;
* the fill's passive-completion time is the timestamp at which the
  cumulative passive fraction first reaches 1.0;
* a fill still incomplete at 24h is censored at 24h.

The completion CDF is fitted on a log-spaced grid (10 s .. 24h) per cell
``cohort x UTC 6h bucket`` (00-06, 06-12, 12-18, 18-24), where the cohort is
the census row's category when it carries one, else the measured question
category (:func:`infer_market_category`, the same derivation the pathway fit
uses), else ``pooled``. Because no fill is censored before the horizon,
the empirical CDF (completed-by-t share of all fills in the cell) is the
Kaplan-Meier estimate. Cells are shrunk toward their parent curve with
weight ``n / (n + k)`` (k = ``SHRINKAGE_K`` pseudo-fills): cohort cells toward
their ``pooled|<bucket>`` curve, pooled-bucket cells toward the overall
pooled curve. Cells with fewer than ``MIN_CELL_N`` fills carry their parent
curve exactly (basis-labelled, never hidden).

Writes ``data/derived/patience_curve.json`` with per-cell ``{n_fills, cdf,
median_s, p90_s, basis}``, the ``pooled`` cell, and the horizon. A quantile
the censored tail never reaches within the horizon is written as ``null``
(measured: not observed), never extrapolated.

Usage
-----
    uv run python -m polymarketbot.tools.fit_patience
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.scanner.candidates import infer_market_category
from polymarketbot.tools.fit_deskew_pathways import (
    _book_at,
    _load_books,
    _load_census,
    _load_trades,
)

log = get_logger("fit_patience")

PATIENCE_ARTIFACT = Path("data/derived/patience_curve.json")

#: Log-spaced grid: 36 points from 10 s to the 24h replay horizon.
GRID_MIN_S = 10.0
GRID_POINTS = 36

#: Replay window: subsequent prints are walked up to 24h after the fill;
#: still incomplete then is censored at 24h.
REPLAY_HORIZON_S = 86_400.0

#: Pooled CDF checkpoints reported from the measured curve (operator's
#: 7-hour question answered with the fitted CDF, not a window assumption).
CHECKPOINTS: tuple[tuple[str, float], ...] = (
    ("376s", 376.061),
    ("1h", 3_600.0),
    ("7h", 25_200.0),
    ("24h", REPLAY_HORIZON_S),
)

#: Shrinkage pseudo-counts: a cell's CDF gets weight n/(n+k) against its
#: parent curve. k=30 fills of parent prior against the cell's own sample.
SHRINKAGE_K = 30.0

#: Below this many fills a cell carries its parent (pooled) curve exactly.
MIN_CELL_N = 30

_TOL = 1e-9

#: UTC 6-hour buckets: (start_hour_inclusive, label).
TIME_BUCKETS: tuple[tuple[int, str], ...] = (
    (0, "00-06"),
    (6, "06-12"),
    (12, "12-18"),
    (18, "18-24"),
)


def _time_bucket(hour_utc: int) -> str:
    for start, label in reversed(TIME_BUCKETS):
        if hour_utc >= start:
            return label
    return TIME_BUCKETS[0][1]  # pragma: no cover - hour_utc >= 0 always


def _cohort_of(row: dict[str, Any]) -> str:
    carried = str(row.get("category") or "").strip()
    if carried:
        return carried
    return infer_market_category(str(row.get("question") or "")) or "pooled"


def _grid_seconds(horizon_s: float) -> list[float]:
    if horizon_s <= GRID_MIN_S:
        points = np.geomspace(max(1.0, horizon_s / 10.0), horizon_s, num=8)
    else:
        points = np.geomspace(GRID_MIN_S, horizon_s, num=GRID_POINTS)
    grid = sorted({round(float(p), 3) for p in points})
    grid[-1] = round(float(horizon_s), 3)
    return grid


def _replay_completion_time(
    row: dict[str, Any],
    trades: list[tuple[int, str, float, float, str]],
    index: int,
    books: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    horizon_ns: int,
) -> tuple[int, float | None] | None:
    """One fill's (fill_ts_ns, completion_offset_s|None), or None if ineligible.

    Eligibility and passive-leg consumption mirror
    ``fit_deskew_pathways._classify_market`` exactly; only the outcome
    differs: the offset at which cumulative passive fraction reaches 1.0,
    or ``None`` (censored at the horizon) when it does not.
    """
    ts, asset_id, price, size, side = trades[index]
    if side != "SELL":
        return None
    yes = str(row.get("yes_token") or "")
    no = str(row.get("no_token") or "")
    if not yes or not no:
        return None
    if asset_id == yes:
        opposite = no
    elif asset_id == no:
        opposite = yes
    else:
        return None
    held = _book_at(books, asset_id, ts)
    opp = _book_at(books, opposite, ts)
    if held is None or opp is None:
        return None
    bid_held, ask_held = held
    bid_opp, _ask_opp = opp
    if not (0.0 < bid_held < 1.0 and 0.0 < ask_held < 1.0):
        return None
    if price > bid_held + _TOL:
        return None
    try:
        quote_size = float(row.get("quote_size") or row.get("min_size") or 0.0)
    except (TypeError, ValueError):
        quote_size = 0.0
    held_size = min(float(size), quote_size) if quote_size > 0.0 else float(size)
    if held_size <= 0.0:
        return None
    deadline = ts + horizon_ns
    remaining = held_size
    for ts2, asset2, price2, size2, side2 in trades[index + 1 :]:
        if ts2 > deadline or remaining <= _TOL:
            break
        if (
            asset2 == opposite and side2 == "SELL" and price2 <= bid_opp + _TOL
            or asset2 == asset_id and side2 == "BUY" and price2 >= ask_held - _TOL
        ):
            remaining -= min(float(size2), remaining)
        if remaining <= _TOL:
            return ts, (ts2 - ts) / 1_000_000_000.0
    return ts, None


def _empirical_cdf(
    completion_offsets_s: list[float | None], grid: list[float]
) -> tuple[list[float], int]:
    """Completed-by-t share of all fills (censored fills count in ``n``)."""
    completed = sorted(offset for offset in completion_offsets_s if offset is not None)
    n = len(completion_offsets_s)
    if n == 0:
        return [0.0] * len(grid), 0
    cdf = [
        min(1.0, float(np.searchsorted(completed, t, side="right")) / n) for t in grid
    ]
    return cdf, len(completed)


def _quantile_s(grid: list[float], cdf: list[float], q: float) -> float | None:
    for t, value in zip(grid, cdf, strict=True):
        if value >= q:
            return float(t)
    return None


def _shrink(
    empirical: list[float], parent: list[float], n: int, k: float
) -> list[float]:
    weight = n / (n + k) if n > 0 else 0.0
    return [
        min(1.0, max(0.0, weight * e + (1.0 - weight) * p))
        for e, p in zip(empirical, parent, strict=True)
    ]


def _cell(
    *,
    cohort: str,
    bucket: str,
    offsets: list[float | None],
    grid: list[float],
    cdf: list[float],
    basis: str,
) -> dict[str, Any]:
    completed = sum(1 for offset in offsets if offset is not None)
    return {
        "cohort": cohort,
        "bucket": bucket,
        "n_fills": len(offsets),
        "completed_n": completed,
        "censored_n": len(offsets) - completed,
        "cdf": [round(float(v), 10) for v in cdf],
        "median_s": _quantile_s(grid, cdf, 0.5),
        "p90_s": _quantile_s(grid, cdf, 0.9),
        "basis": basis,
    }


def _fit_cells(
    records: list[tuple[str, str, float | None]], grid: list[float]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Pooled, pooled|bucket and cohort|bucket cells with shrinkage."""
    pooled_offsets = [offset for _, _, offset in records]
    pooled_cdf, _ = _empirical_cdf(pooled_offsets, grid)
    pooled = _cell(
        cohort="pooled",
        bucket="all",
        offsets=pooled_offsets,
        grid=grid,
        cdf=pooled_cdf,
        basis=f"pooled empirical:n={len(pooled_offsets)}",
    )

    by_bucket: dict[str, list[float | None]] = defaultdict(list)
    by_cell: dict[str, list[float | None]] = defaultdict(list)
    cell_cohort_bucket: dict[str, tuple[str, str]] = {}
    for cohort, bucket, offset in records:
        by_bucket[bucket].append(offset)
        key = f"{cohort}|{bucket}"
        by_cell[key].append(offset)
        cell_cohort_bucket[key] = (cohort, bucket)

    pooled_buckets: dict[str, dict[str, Any]] = {}
    for bucket, offsets in sorted(by_bucket.items()):
        empirical, _ = _empirical_cdf(offsets, grid)
        n = len(offsets)
        if n < MIN_CELL_N:
            cdf = list(pooled_cdf)
            basis = (
                f"pooled-fallback:n={n}<{MIN_CELL_N} carries pooled curve"
            )
        else:
            cdf = _shrink(empirical, pooled_cdf, n, SHRINKAGE_K)
            basis = (
                f"pooled|{bucket} empirical shrunk to pooled:"
                f" w={n / (n + SHRINKAGE_K):.3f} (n={n}, k={SHRINKAGE_K:g})"
            )
        pooled_buckets[bucket] = _cell(
            cohort="pooled", bucket=bucket, offsets=offsets, grid=grid,
            cdf=cdf, basis=basis,
        )

    cells: dict[str, dict[str, Any]] = {
        f"pooled|{bucket}": cell for bucket, cell in pooled_buckets.items()
    }
    for key, offsets in sorted(by_cell.items()):
        cohort, bucket = cell_cohort_bucket[key]
        parent = pooled_buckets[bucket]
        parent_cdf = [float(v) for v in parent["cdf"]]
        empirical, _ = _empirical_cdf(offsets, grid)
        n = len(offsets)
        if n < MIN_CELL_N:
            cdf = list(parent_cdf)
            basis = (
                f"pooled-fallback:n={n}<{MIN_CELL_N} carries pooled|{bucket} curve"
            )
        else:
            cdf = _shrink(empirical, parent_cdf, n, SHRINKAGE_K)
            basis = (
                f"{cohort}|{bucket} empirical shrunk to pooled|{bucket}:"
                f" w={n / (n + SHRINKAGE_K):.3f} (n={n}, k={SHRINKAGE_K:g})"
            )
        cells[key] = _cell(
            cohort=cohort, bucket=bucket, offsets=offsets, grid=grid,
            cdf=cdf, basis=basis,
        )
    return pooled, pooled_buckets, cells


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, default=Path("data/derived/reward_market_measurements.json"))
    parser.add_argument("--out", type=Path, default=PATIENCE_ARTIFACT)
    args = parser.parse_args(argv)

    started = datetime.now(UTC)
    markets = _load_census(args.census)
    # 24h replay window on tape prints (entry-time book from the events
    # tape; subsequent prints from the longer-retained trades tape). The
    # old 376s fitted-horizon window is now one reported checkpoint.
    horizon_s = REPLAY_HORIZON_S
    horizon_ns = round(horizon_s * 1_000_000_000)
    log.info(f"replay horizon {horizon_s:.1f}s ({horizon_ns} ns)")
    grid = _grid_seconds(horizon_s)
    log.info(f"completion grid: {len(grid)} log-spaced points {grid[0]}s..{grid[-1]}s")

    condition_ids = sorted(markets)
    con = duckdb.connect()
    con.execute("SET threads = 2")
    trades = _load_trades(con, condition_ids)
    traded = sorted(trades)
    asset_ids = sorted(
        {
            token
            for cid in traded
            for token in (markets[cid].get("yes_token"), markets[cid].get("no_token"))
            if token
        }
    )
    books = _load_books(con, asset_ids)
    con.close()

    records: list[tuple[str, str, float | None]] = []
    cohort_counts: dict[str, int] = defaultdict(int)
    for cid in traded:
        row = markets[cid]
        cohort = _cohort_of(row)
        market_trades = trades[cid]
        for index in range(len(market_trades)):
            replayed = _replay_completion_time(
                row, market_trades, index, books, horizon_ns
            )
            if replayed is None:
                continue
            fill_ts_ns, completion_s = replayed
            hour = datetime.fromtimestamp(fill_ts_ns / 1_000_000_000.0, UTC).hour
            records.append((cohort, _time_bucket(hour), completion_s))
            cohort_counts[cohort] += 1
    if not records:
        raise SystemExit("no classified fill in the tape; refusing to write a curve")

    pooled, pooled_buckets, cells = _fit_cells(records, grid)
    completed_total = sum(1 for _, _, offset in records if offset is not None)

    def _cdf_at(t: float) -> float:
        value = 0.0
        for gt, share in zip(grid, pooled["cdf"], strict=True):
            if gt > t:
                break
            value = float(share)
        return value

    pooled_cdf_at = {
        label: round(_cdf_at(t), 10) for label, t in CHECKPOINTS
    }
    log.info(f"patience pooled CDF at checkpoints: {pooled_cdf_at}")

    for bucket in sorted(pooled_buckets):
        cell = pooled_buckets[bucket]
        log.info(
            f"patience pooled|{bucket}: n={cell['n_fills']} "
            f"completed={cell['completed_n']} censored={cell['censored_n']} "
            f"median_s={cell['median_s']} p90_s={cell['p90_s']}"
        )
    thin = sorted(
        key for key, cell in cells.items()
        if cell["n_fills"] < MIN_CELL_N and not key.startswith("pooled|")
    )
    log.info(
        f"patience: {len(records)} classified fills ({completed_total} completed, "
        f"{len(records) - completed_total} censored at {horizon_s:.1f}s), "
        f"cohorts={dict(sorted(cohort_counts.items()))}, "
        f"thin cells (n<{MIN_CELL_N}, pooled fallback): {thin or 'none'}"
    )

    artifact = {
        "schema_version": 1,
        "measured_at": datetime.now(UTC).isoformat(),
        "basis": (
            "empirical passive-completion CDF per cohort x UTC 6h bucket, "
            "Beta-style shrinkage w=n/(n+k) toward parent pooled curve, "
            "cells with n<30 carry the parent curve (see per-cell basis)"
        ),
        "horizon_s": round(horizon_s, 3),
        "grid_seconds": grid,
        "shrinkage_k": SHRINKAGE_K,
        "min_cell_n": MIN_CELL_N,
        "source": {
            "census": str(args.census),
            "markets_with_prints": len(traded),
            "book_assets": len(books),
        },
        "definition": {
            "fill": "eligible one-sided SELL fill, same eligibility as fit_deskew_pathways",
            "completion": "first timestamp cumulative passive fraction (opposite-bid + held-ask legs) reaches 1.0 within the 24h replay window; otherwise censored at 24h",
            "cdf": "share of the cell's fills completed by each grid time (Kaplan-Meier; no fill is censored before 24h)",
            "cohort": "census category when carried, else infer_market_category(question), else pooled",
            "time_bucket": "UTC hour of the fill in 6h buckets 00-06/06-12/12-18/18-24",
            "median_s_p90_s": "first grid time the CDF reaches 0.5/0.9; null when the censored tail never reaches it within the horizon",
        },
        "totals": {
            "classified_fills": len(records),
            "completed_fills": completed_total,
            "censored_fills": len(records) - completed_total,
        },
        "pooled_cdf_at": pooled_cdf_at,
        "pooled": pooled,
        "buckets": pooled_buckets,
        "cells": cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(artifact, sort_keys=True), encoding="utf-8")
    temp.replace(args.out)
    elapsed = (datetime.now(UTC) - started).total_seconds()
    log.info(f"wrote {args.out}: pooled n={pooled['n_fills']} median_s={pooled['median_s']} p90_s={pooled['p90_s']} ({elapsed:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
