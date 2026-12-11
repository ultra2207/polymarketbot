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

Above the cohort level, a market's own fills earn a market cell
``condition_id|bucket`` when it has at least ``MIN_MARKET_N`` (10) fills in
the bucket -- chosen from the store counts (367 markets in the store, 22
with >=10 fills overall and 19 market|bucket cells >=10 at fit time; a
threshold of 30 would leave only 3 markets, pure per-market would chase
n=1 noise). Market cells shrink toward their ``cohort|bucket`` parent
curve with the same k=30 weight, giving the hierarchy market ->
cohort|bucket -> pooled|bucket -> pooled. Markets below the threshold
carry no market cell and resolve through the cohort chain (never hidden:
the artifact reports the counts).

Records are persisted in ``data/derived/patience_fills.parquet`` (one row per
classified fill: condition_id, cohort, utc_hour_bucket, fill_ts_ns,
completion_offset_s, fraction-event offset/value lists, censored flag) so
evidence accumulates beyond the 4-day events retention. Default runs append
only fills with ``fill_ts > stored max`` and compute the curve from ALL
stored records. A fill appended before its full 24h replay window is on tape
has a truncated walk; such provisional records (``fill_ts > tape_max - 24h``)
are re-replayed and refreshed in place on later runs until they mature --
mature records are never touched, so the store is append-only for mature
evidence while the provisional tail converges to its full-window replay
(entry books are still retained: 24h < 4d, absent a >4d collector gap, which
is logged as a GAP and never fabricated; an unrefreshable provisional record
keeps its last replay and is counted in the log). ``--force`` rebuilds the
store from the available tape.


Writes ``data/derived/patience_curve.json`` with per-cell ``{n_fills, cdf,
expected_fraction_completed, median_s, p90_s, basis}``, the ``pooled`` cell,
and the horizon. A quantile
the censored tail never reaches within the horizon is written as ``null``
(measured: not observed), never extrapolated.

Usage
-----
    uv run python -m polymarketbot.tools.fit_patience
    uv run python -m polymarketbot.tools.fit_patience --force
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
import pyarrow as pa
import pyarrow.parquet as pq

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

#: Append-only store of classified fill records (one row per fill).
STORE_PATH = Path("data/derived/patience_fills.parquet")

_STORE_SCHEMA = pa.schema(
    [
        ("condition_id", pa.string()),
        ("cohort", pa.string()),
        ("utc_hour_bucket", pa.string()),
        ("fill_ts_ns", pa.int64()),
        ("completion_offset_s", pa.float64()),
        ("fraction_event_offsets_s", pa.list_(pa.float64())),
        ("fraction_event_values", pa.list_(pa.float64())),
        ("censored", pa.bool_()),
    ]
)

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
    ("30m", 1_800.0),
    ("1h", 3_600.0),
    ("7h", 25_200.0),
    ("24h", REPLAY_HORIZON_S),
)

#: Shrinkage pseudo-counts: a cell's CDF gets weight n/(n+k) against its
#: parent curve. k=30 fills of parent prior against the cell's own sample.
SHRINKAGE_K = 30.0

#: Below this many fills a cell carries its parent (pooled) curve exactly.
MIN_CELL_N = 30

#: Below this many fills in one market|bucket a market carries no own cell
#: and resolves through its cohort|bucket parent (see module docstring).
MIN_MARKET_N = 10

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


def _replay_fill(
    row: dict[str, Any],
    trades: list[tuple[int, str, float, float, str]],
    index: int,
    books: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    horizon_ns: int,
) -> tuple[int, float | None, tuple[tuple[float, float], ...]] | None:
    """One fill's (fill_ts_ns, completion_offset_s|None, fraction events).

    Eligibility and passive-leg consumption mirror
    ``fit_deskew_pathways._classify_market`` exactly. Events are
    ``(offset_s, cumulative_passive_fraction_capped_at_1)`` at each passive
    leg fill, in time order -- the fractional completion path, not only the
    full-completion timestamp.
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
    events: list[tuple[float, float]] = []
    for ts2, asset2, price2, size2, side2 in trades[index + 1 :]:
        if ts2 > deadline or remaining <= _TOL:
            break
        if (
            asset2 == opposite and side2 == "SELL" and price2 <= bid_opp + _TOL
            or asset2 == asset_id and side2 == "BUY" and price2 >= ask_held - _TOL
        ):
            remaining -= min(float(size2), remaining)
            fraction = min(1.0, 1.0 - remaining / held_size)
            events.append(((ts2 - ts) / 1_000_000_000.0, fraction))
        if remaining <= _TOL:
            return ts, (ts2 - ts) / 1_000_000_000.0, tuple(events)
    return ts, None, tuple(events)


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


def _mean_fraction_curve(
    event_lists: list[tuple[tuple[float, float], ...]], grid: list[float]
) -> list[float]:
    """F(t): mean over fills of cumulative passive fraction completed by t."""
    n = len(event_lists)
    if n == 0:
        return [0.0] * len(grid)
    totals = [0.0] * len(grid)
    for events in event_lists:
        pos = 0
        fraction = 0.0
        for gi, t in enumerate(grid):
            while pos < len(events) and events[pos][0] <= t:
                fraction = events[pos][1]
                pos += 1
            totals[gi] += fraction
    return [min(1.0, max(0.0, total / n)) for total in totals]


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
    frac_cdf: list[float],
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
        "expected_fraction_completed": [round(float(v), 10) for v in frac_cdf],
        "median_s": _quantile_s(grid, cdf, 0.5),
        "p90_s": _quantile_s(grid, cdf, 0.9),
        "basis": basis,
    }


def _load_store(path: Path) -> list[dict[str, Any]]:
    """Persisted fill records, in file order. Empty when no store exists."""
    if not path.exists():
        return []
    rows = pq.read_table(path).to_pylist()
    records: list[dict[str, Any]] = []
    for row in rows:
        records.append(
            {
                "condition_id": str(row["condition_id"]),
                "cohort": str(row["cohort"]),
                "utc_hour_bucket": str(row["utc_hour_bucket"]),
                "fill_ts_ns": int(row["fill_ts_ns"]),
                "completion_offset_s": (
                    None
                    if row["completion_offset_s"] is None
                    else float(row["completion_offset_s"])
                ),
                "fraction_event_offsets_s": [
                    float(v) for v in (row["fraction_event_offsets_s"] or [])
                ],
                "fraction_event_values": [
                    float(v) for v in (row["fraction_event_values"] or [])
                ],
                "censored": bool(row["censored"]),
            }
        )
    return records


def _write_store(path: Path, records: list[dict[str, Any]]) -> None:
    """Atomically rewrite the store (logically append-only; see module doc)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records, schema=_STORE_SCHEMA)
    temp = path.with_suffix(".tmp.parquet")
    pq.write_table(table, temp)
    temp.replace(path)


def _curve_record(
    row: dict[str, Any],
) -> tuple[str, str, float | None, tuple[tuple[float, float], ...], str]:
    events = tuple(
        zip(row["fraction_event_offsets_s"], row["fraction_event_values"], strict=True)
    )
    return (
        str(row["cohort"]),
        str(row["utc_hour_bucket"]),
        row["completion_offset_s"],
        events,
        str(row["condition_id"]),
    )


def _fit_cells(
    records: list[
        tuple[str, str, float | None, tuple[tuple[float, float], ...], str]
    ],
    grid: list[float],
) -> tuple[
    dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
]:
    """Pooled, pooled|bucket, cohort|bucket and market|bucket cells.

    Both curves (full-completion CDF and mean-fraction curve F) shrink with
    the identical weights/rules toward their parent curve.
    """
    pooled_offsets = [offset for _, _, offset, _, _ in records]
    pooled_cdf, _ = _empirical_cdf(pooled_offsets, grid)
    pooled_frac = _mean_fraction_curve([ev for _, _, _, ev, _ in records], grid)
    pooled = _cell(
        cohort="pooled",
        bucket="all",
        offsets=pooled_offsets,
        grid=grid,
        cdf=pooled_cdf,
        frac_cdf=pooled_frac,
        basis=f"pooled empirical:n={len(pooled_offsets)}",
    )

    by_bucket: dict[str, list[float | None]] = defaultdict(list)
    by_bucket_events: dict[str, list[tuple[tuple[float, float], ...]]] = defaultdict(list)
    by_cell: dict[str, list[float | None]] = defaultdict(list)
    by_cell_events: dict[str, list[tuple[tuple[float, float], ...]]] = defaultdict(list)
    cell_cohort_bucket: dict[str, tuple[str, str]] = {}
    for cohort, bucket, offset, events, _cid in records:
        by_bucket[bucket].append(offset)
        by_bucket_events[bucket].append(events)
        key = f"{cohort}|{bucket}"
        by_cell[key].append(offset)
        by_cell_events[key].append(events)
        cell_cohort_bucket[key] = (cohort, bucket)

    pooled_buckets: dict[str, dict[str, Any]] = {}
    for bucket, offsets in sorted(by_bucket.items()):
        empirical, _ = _empirical_cdf(offsets, grid)
        emp_frac = _mean_fraction_curve(by_bucket_events[bucket], grid)
        n = len(offsets)
        if n < MIN_CELL_N:
            cdf = list(pooled_cdf)
            frac = list(pooled_frac)
            basis = (
                f"pooled-fallback:n={n}<{MIN_CELL_N} carries pooled curve"
            )
        else:
            cdf = _shrink(empirical, pooled_cdf, n, SHRINKAGE_K)
            frac = _shrink(emp_frac, pooled_frac, n, SHRINKAGE_K)
            basis = (
                f"pooled|{bucket} empirical shrunk to pooled:"
                f" w={n / (n + SHRINKAGE_K):.3f} (n={n}, k={SHRINKAGE_K:g})"
            )
        pooled_buckets[bucket] = _cell(
            cohort="pooled", bucket=bucket, offsets=offsets, grid=grid,
            cdf=cdf, frac_cdf=frac, basis=basis,
        )

    cells: dict[str, dict[str, Any]] = {
        f"pooled|{bucket}": cell for bucket, cell in pooled_buckets.items()
    }
    for key, offsets in sorted(by_cell.items()):
        cohort, bucket = cell_cohort_bucket[key]
        parent = pooled_buckets[bucket]
        parent_cdf = [float(v) for v in parent["cdf"]]
        parent_frac = [float(v) for v in parent["expected_fraction_completed"]]
        empirical, _ = _empirical_cdf(offsets, grid)
        emp_frac = _mean_fraction_curve(by_cell_events[key], grid)
        n = len(offsets)
        if n < MIN_CELL_N:
            cdf = list(parent_cdf)
            frac = list(parent_frac)
            basis = (
                f"pooled-fallback:n={n}<{MIN_CELL_N} carries pooled|{bucket} curve"
            )
        else:
            cdf = _shrink(empirical, parent_cdf, n, SHRINKAGE_K)
            frac = _shrink(emp_frac, parent_frac, n, SHRINKAGE_K)
            basis = (
                f"{cohort}|{bucket} empirical shrunk to pooled|{bucket}:"
                f" w={n / (n + SHRINKAGE_K):.3f} (n={n}, k={SHRINKAGE_K:g})"
            )
        cells[key] = _cell(
            cohort=cohort, bucket=bucket, offsets=offsets, grid=grid,
            cdf=cdf, frac_cdf=frac, basis=basis,
        )

    # Market level: own empirical curves shrunk toward the cohort|bucket
    # parent (already shrunk toward pooled|bucket), same k=30 weight.
    by_market: dict[str, list[float | None]] = defaultdict(list)
    by_market_events: dict[str, list[tuple[tuple[float, float], ...]]] = defaultdict(list)
    market_meta: dict[str, tuple[str, str]] = {}
    market_cohort_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for cohort, bucket, offset, events, cid in records:
        mkey = f"{cid}|{bucket}"
        by_market[mkey].append(offset)
        by_market_events[mkey].append(events)
        market_cohort_counts[cid][cohort] += 1
        if mkey not in market_meta:
            market_meta[mkey] = (cid, bucket)
    market_cells: dict[str, dict[str, Any]] = {}
    for mkey, offsets in sorted(by_market.items()):
        n = len(offsets)
        if n < MIN_MARKET_N:
            continue
        cid, bucket = market_meta[mkey]
        cohort = max(
            market_cohort_counts[cid].items(), key=lambda kv: kv[1]
        )[0]
        parent = cells.get(f"{cohort}|{bucket}")
        if parent is None:
            parent = pooled_buckets[bucket]
            parent_label = f"pooled|{bucket}"
        else:
            parent_label = f"{cohort}|{bucket}"
        parent_cdf = [float(v) for v in parent["cdf"]]
        parent_frac = [float(v) for v in parent["expected_fraction_completed"]]
        empirical, _ = _empirical_cdf(offsets, grid)
        emp_frac = _mean_fraction_curve(by_market_events[mkey], grid)
        cdf = _shrink(empirical, parent_cdf, n, SHRINKAGE_K)
        frac = _shrink(emp_frac, parent_frac, n, SHRINKAGE_K)
        cell = _cell(
            cohort=cohort, bucket=bucket, offsets=offsets, grid=grid,
            cdf=cdf, frac_cdf=frac,
            basis=(
                f"market {cid}|{bucket} empirical shrunk to {parent_label}:"
                f" w={n / (n + SHRINKAGE_K):.3f} (n={n}, k={SHRINKAGE_K:g})"
            ),
        )
        cell["condition_id"] = cid
        market_cells[mkey] = cell
    return pooled, pooled_buckets, cells, market_cells


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rebuild the fill store from the available tape (default: append only fills newer than the stored max)")
    parser.add_argument("--store", type=Path, default=STORE_PATH)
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

    tape_max_ns = max(
        (items[-1][0] for items in trades.values() if items), default=0
    )
    tape_min_ns = min(
        (items[0][0] for items in trades.values() if items), default=0
    )
    events_min_ns = min(
        (int(book[0][0]) for book in books.values() if len(book[0])), default=None
    )

    def _fmt_ts(ns: int) -> str:
        return datetime.fromtimestamp(ns / 1_000_000_000.0, UTC).isoformat()

    stored_records: list[dict[str, Any]] = [] if args.force else _load_store(args.store)
    carried = len(stored_records)
    stored_max_ns = max((int(r["fill_ts_ns"]) for r in stored_records), default=0)
    cutoff_ns = tape_max_ns - horizon_ns
    store_records: list[dict[str, Any]] = list(stored_records)
    gap_prints = new_fills = refreshed = stale_provisional = 0
    if not args.force:
        provisional = [
            row for row in store_records if int(row["fill_ts_ns"]) > cutoff_ns
        ]
        if provisional:
            trade_index = {
                (cid, int(trade[0])): idx
                for cid, items in trades.items()
                for idx, trade in enumerate(items)
            }
            for row in provisional:
                cid = str(row["condition_id"])
                idx = trade_index.get((cid, int(row["fill_ts_ns"])))
                replayed = (
                    None
                    if idx is None or cid not in markets
                    else _replay_fill(
                        markets[cid], trades[cid], idx, books, horizon_ns
                    )
                )
                if replayed is None:
                    stale_provisional += 1
                    continue
                _, completion_s, events = replayed
                hour = datetime.fromtimestamp(
                    int(row["fill_ts_ns"]) / 1_000_000_000.0, UTC
                ).hour
                row.update(
                    cohort=_cohort_of(markets[cid]),
                    utc_hour_bucket=_time_bucket(hour),
                    completion_offset_s=completion_s,
                    fraction_event_offsets_s=[off for off, _ in events],
                    fraction_event_values=[frac for _, frac in events],
                    censored=completion_s is None,
                )
                refreshed += 1
            if stale_provisional:
                log.warning(
                    f"incremental: {stale_provisional} provisional record(s) could "
                    f"not be re-replayed (entry book aged out or fill aged off "
                    f"tape); last replay kept"
                )
    cohort_counts: dict[str, int] = defaultdict(int)
    for cid in traded:
        row = markets[cid]
        cohort = _cohort_of(row)
        market_trades = trades[cid]
        for index in range(len(market_trades)):
            fill_ts_candidate = int(market_trades[index][0])
            if not args.force and fill_ts_candidate <= stored_max_ns:
                continue
            if events_min_ns is not None and fill_ts_candidate < events_min_ns:
                gap_prints += 1
                continue
            replayed = _replay_fill(row, market_trades, index, books, horizon_ns)
            if replayed is None:
                continue
            fill_ts_ns, completion_s, events = replayed
            hour = datetime.fromtimestamp(fill_ts_ns / 1_000_000_000.0, UTC).hour
            store_records.append(
                {
                    "condition_id": str(cid),
                    "cohort": cohort,
                    "utc_hour_bucket": _time_bucket(hour),
                    "fill_ts_ns": int(fill_ts_ns),
                    "completion_offset_s": completion_s,
                    "fraction_event_offsets_s": [off for off, _ in events],
                    "fraction_event_values": [frac for _, frac in events],
                    "censored": completion_s is None,
                }
            )
            new_fills += 1
    if gap_prints:
        log.warning(
            f"GAP: fills at or after stored max {_fmt_ts(stored_max_ns or tape_min_ns)} "
            f"precede earliest retained book {_fmt_ts(events_min_ns or 0)}; "
            f"skipped window ({_fmt_ts(stored_max_ns or tape_min_ns)}, "
            f"{_fmt_ts(events_min_ns or 0)}): {gap_prints} prints have no retained "
            f"entry book and were not stored (never fabricated)"
        )
    if refreshed or stale_provisional:
        log.info(
            f"incremental: refreshed {refreshed} provisional record(s) in "
            f"({_fmt_ts(cutoff_ns)}, {_fmt_ts(tape_max_ns)}]; "
            f"{stale_provisional} stale provisional kept"
        )
    if len(store_records) < carried:
        raise SystemExit("incremental store regressed; refusing to write a curve")
    records = [_curve_record(row) for row in store_records]
    for row in store_records:
        cohort_counts[str(row["cohort"])] += 1
    if not records:
        raise SystemExit("no classified fill in the tape; refusing to write a curve")
    new_max_ns = max(int(r["fill_ts_ns"]) for r in store_records)
    if args.force or new_fills or refreshed or not args.store.exists():
        _write_store(args.store, store_records)
    log.info(
        f"incremental: {new_fills} new fills appended this run vs {carried} "
        f"carried ({refreshed} provisional refreshed); store rows="
        f"{len(store_records)}, stored max fill ts={_fmt_ts(new_max_ns)}"
        + (" (force rebuild)" if args.force else "")
    )

    pooled, pooled_buckets, cells, market_cells = _fit_cells(records, grid)
    completed_total = sum(
        1 for _, _, offset, _, _ in records if offset is not None
    )

    def _curve_at(values: list[float], t: float) -> float:
        value = 0.0
        for gt, share in zip(grid, values, strict=True):
            if gt > t:
                break
            value = float(share)
        return value

    pooled_cdf_at = {
        label: round(_curve_at(pooled["cdf"], t), 10)
        for label, t in CHECKPOINTS
    }
    pooled_fraction_at = {
        label: round(_curve_at(pooled["expected_fraction_completed"], t), 10)
        for label, t in CHECKPOINTS
    }
    log.info(f"patience pooled CDF at checkpoints: {pooled_cdf_at}")
    log.info(f"patience pooled expected-fraction at checkpoints: {pooled_fraction_at}")
    # ΔF>0 at 30m: step containing 1800s on the grid; share of fills with a
    # passive-fraction increase inside that step, and its mean ΔF.
    _next_30m = next(t for t in grid if t >= 1800.0)
    _prev_30m = grid[grid.index(_next_30m) - 1] if grid.index(_next_30m) > 0 else 0.0
    _delta_positive = sum(
        1
        for _, _, _, events, _ in records
        if any(_prev_30m < off <= _next_30m for off, _ in events)
    )
    frac_delta_30m = {
        "share_fills_delta_positive": round(
            _delta_positive / len(records), 10
        ),
        "step_s": [round(_prev_30m, 3), round(_next_30m, 3)],
        "mean_delta_fraction": round(
            _curve_at(pooled["expected_fraction_completed"], _next_30m)
            - _curve_at(pooled["expected_fraction_completed"], _prev_30m),
            10,
        ),
        "pooled_F_30m": round(
            _curve_at(pooled["expected_fraction_completed"], 1800.0), 10
        ),
    }
    log.info(f"patience pooled ΔF at 30m: {frac_delta_30m}")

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
    per_market_counts: dict[str, int] = defaultdict(int)
    for row in store_records:
        per_market_counts[str(row["condition_id"])] += 1
    market_n_buckets = {
        "n=1": sum(1 for v in per_market_counts.values() if v == 1),
        "2-9": sum(1 for v in per_market_counts.values() if 2 <= v < MIN_MARKET_N),
        "10-29": sum(
            1 for v in per_market_counts.values() if MIN_MARKET_N <= v < MIN_CELL_N
        ),
        ">=30": sum(1 for v in per_market_counts.values() if v >= MIN_CELL_N),
    }
    log.info(
        f"patience market cells: {len(market_cells)} cells for "
        f"{len({k.rsplit('|', 1)[0] for k in market_cells})} markets "
        f"(n>={MIN_MARKET_N} per market|bucket), per-market n distribution "
        f"over {len(per_market_counts)} markets: {market_n_buckets}"
    )

    artifact = {
        "schema_version": 1,
        "measured_at": datetime.now(UTC).isoformat(),
        "basis": (
            "empirical passive-completion CDF per cohort x UTC 6h bucket, "
            "Beta-style shrinkage w=n/(n+k) toward parent pooled curve, "
            "cells with n<30 carry the parent curve (see per-cell basis); "
            "market|bucket cells with n>=10 shrunk toward cohort|bucket "
            "with the same k (see market_cells)"
        ),
        "horizon_s": round(horizon_s, 3),
        "grid_seconds": grid,
        "shrinkage_k": SHRINKAGE_K,
        "min_cell_n": MIN_CELL_N,
        "min_market_n": MIN_MARKET_N,
        "source": {
            "census": str(args.census),
            "markets_with_prints": len(traded),
            "book_assets": len(books),
            "store": str(args.store),
            "store_rows": len(store_records),
            "mode": "force" if args.force else "incremental",
            "new_fills_this_run": int(new_fills),
            "carried_fills": int(carried),
            "stored_max_fill_ts_ns": int(new_max_ns),
            "gap_prints_skipped": int(gap_prints),
            "provisional_refreshed_fills": int(refreshed),
            "stale_provisional_kept": int(stale_provisional),
        },
        "definition": {
            "fill": "eligible one-sided SELL fill, same eligibility as fit_deskew_pathways",
            "completion": "first timestamp cumulative passive fraction (opposite-bid + held-ask legs) reaches 1.0 within the 24h replay window; otherwise censored at 24h",
            "cdf": "share of the cell's fills completed by each grid time (Kaplan-Meier; no fill is censored before 24h)",
            "expected_fraction_completed": "F(t): mean over the cell's fills of cumulative passive fraction completed by each grid time (fractional opposite-bid + held-ask completions, capped at 1)",
            "cohort": "census category when carried, else infer_market_category(question), else pooled",
            "time_bucket": "UTC hour of the fill in 6h buckets 00-06/06-12/12-18/18-24",
            "median_s_p90_s": "first grid time the CDF reaches 0.5/0.9; null when the censored tail never reaches it within the horizon",
            "market_cell": "per-market empirical CDF/F shrunk toward cohort|bucket with k=30 when the market has >=10 fills in the bucket; below that the market resolves through cohort|bucket -> pooled|bucket -> pooled",
        },
        "totals": {
            "classified_fills": len(records),
            "completed_fills": completed_total,
            "censored_fills": len(records) - completed_total,
            "new_fills_this_run": int(new_fills),
            "carried_fills": int(carried),
            "market_cells": len(market_cells),
            "markets_with_market_cells": len(
                {k.rsplit("|", 1)[0] for k in market_cells}
            ),
            "per_market_n_buckets": market_n_buckets,
        },
        "pooled_cdf_at": pooled_cdf_at,
        "pooled_fraction_at": pooled_fraction_at,
        "frac_delta_30m": frac_delta_30m,
        "pooled": pooled,
        "buckets": pooled_buckets,
        "cells": cells,
        "market_cells": market_cells,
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
