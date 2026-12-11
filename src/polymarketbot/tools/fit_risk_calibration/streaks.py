"""The adverse-fill replay: fills of a resting bid, and their run lengths.

Each hour is replayed and cached on its own, because the fill replay is one of
the two full reads of an hour's tape and a bounded invocation must resume from
the hours already replayed.
"""

from __future__ import annotations

import math
import os
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from polymarketbot.tools.ctf_quote_fill_horizon import _as_of

from .config import (
    EVENTS_ROOT,
    MIN_STREAK_SAMPLES,
    STREAK_CACHE,
    TRADES_ROOT,
    log,
)
from .panel import _tick_of
from .tape import _sell_prints, _tob_mid_series


def _streak_cache_path(
    date: str,
    hour: str,
    grid_s: float,
    horizon_s: float,
    cache_root: Path = STREAK_CACHE,
) -> Path:
    """Per-hour fill replay cache, keyed by the placement grid it was measured at."""
    folder = (
        Path(cache_root)
        / f"grid={grid_s:g}-horizon={horizon_s:g}"
        / f"date={date}"
    )
    return folder / f"hour={hour}.parquet"


def _fill_hour(
    job: tuple[str, str, float, float, float, float, float | None, Path, Path, Path],
) -> tuple[list[dict[str, Any]], bool]:
    """Fills of one hour partition (the unit a worker can run alone)."""
    (
        date,
        hour,
        grid_s,
        horizon_s,
        min_flow,
        stale_s,
        deadline,
        events_root,
        trades_root,
        streak_cache,
    ) = job
    cache = _streak_cache_path(date, hour, grid_s, horizon_s, streak_cache)
    if cache.exists():
        frame = pd.read_parquet(cache)
        log.info(f"  {date} {hour}: {frame.shape[0]:,} cached fills")
        return frame.to_dict("records"), True
    if deadline is not None and time.time() > deadline:
        log.warning(f"  {date} {hour}: budget exhausted before the fill replay")
        return [], False
    records: list[dict[str, Any]] = []
    prints = _sell_prints(date, hour, trades_root)
    folder = Path(events_root) / f"date={date}" / f"hour={hour}"
    if not folder.is_dir() or not prints:
        log.info(f"  {date} {hour}: no prints, no streak sample")
        return records, True
    series = _tob_mid_series(folder)
    for asset, (ts, bid, ask) in series.items():
        if ts.size < 2:
            continue
        start, stop = ts[0], ts[-1] - horizon_s
        if stop <= start:
            continue
        grid = np.arange(start, stop, grid_s)
        if grid.size == 0:
            continue
        idx = np.searchsorted(ts, grid, side="right") - 1
        ok = idx >= 0
        grid = grid[ok]
        idx = idx[ok]
        bid_now = bid[idx]
        mid_now = 0.5 * (bid_now + ask[idx])
        sell = prints.get(asset)
        if sell is None:
            continue
        sell_ts, sell_price, sell_size = sell
        if sell_ts.size == 0:
            continue
        tick = _tick_of(bid[idx], ask[idx])
        if not np.isfinite(tick):
            continue
        quote = bid_now + tick
        half = 0.5 * tick
        for value in np.unique(quote):
            if value >= 1.0:
                continue
            selected = quote == value
            exact = sell_price <= value + half
            et, es = sell_ts[exact], sell_size[exact]
            if et.size == 0:
                continue
            cumulative = np.concatenate(([0.0], np.cumsum(es)))
            lo = np.searchsorted(et, grid[selected], side="right")
            hi = np.searchsorted(et, grid[selected] + horizon_s, side="right")
            flow = cumulative[hi] - cumulative[lo]
            hit = flow >= min_flow
            if not np.any(hit):
                continue
            target = cumulative[lo[hit]] + min_flow
            completing = np.searchsorted(cumulative, target, side="left") - 1
            completing = np.clip(completing, lo[hit], et.size - 1)
            fill_ts = et[completing]
            entry = _as_of(ts, bid, fill_ts, stale_s)
            exit_mark = _as_of(ts, bid, fill_ts + horizon_s, stale_s)
            good = np.isfinite(entry) & np.isfinite(exit_mark)
            placement = mid_now[selected][hit]
            for j in np.flatnonzero(good):
                records.append(
                    {
                        "asset": asset,
                        "ts_ns": float(fill_ts[j]) * 1e9,
                        "tick": float(tick),
                        "capture": float(placement[j]) - float(value),
                        "markout": float(entry[j] - exit_mark[j]),
                    }
                )
    cache.parent.mkdir(parents=True, exist_ok=True)
    # A unique temporary per worker: concurrent workers may replay the same
    # hour (duplicate job or a retried partition) and a shared tmp name let one
    # replace the other's file, failing with FileNotFoundError on Windows.
    temporary = cache.with_name(f"{cache.stem}.tmp.{os.getpid()}.{uuid.uuid4().hex}.parquet")
    pd.DataFrame(
        records,
        columns=["asset", "ts_ns", "tick", "capture", "markout"],
    ).to_parquet(temporary, index=False)
    try:
        temporary.replace(cache)
    except OSError:
        # Another worker finished this hour first; its cache is the result.
        if not cache.exists():
            temporary.unlink(missing_ok=True)
            raise
        temporary.unlink(missing_ok=True)
    return records, True


def fill_sequences(
    hours: Sequence[tuple[str, str]],
    *,
    grid_s: float,
    horizon_s: float,
    min_flow: float,
    stale_s: float = 60.0,
    workers: int = 1,
    deadline: float | None = None,
    events_root: Path = EVENTS_ROOT,
    trades_root: Path = TRADES_ROOT,
    streak_cache: Path = STREAK_CACHE,
) -> tuple[list[dict[str, Any]], bool]:
    """Per-token fills of a resting buy at ``best_bid + tick``, in time order.

    A fill is a SELL print at or below the quote (within half a tick) whose
    cumulative size inside the horizon reaches the minimum order size: the
    quote is price priority over every bid at or below it.  Placements are on a
    grid of ``grid_s`` with the horizon equal to the grid, so one print cannot
    fill two placements of the same token and the resulting sequence is a
    genuine run of fills.  Captures and markouts are per share:
    ``capture = mid(placement) - quote`` and
    ``markout = bid(fill) - bid(fill + horizon)``, the same sign convention as
    ``ctf_maker_markout.json``.  Each finished hour is cached, so a bounded
    invocation resumes from the hours already replayed.
    """
    hours = list(dict.fromkeys(hours))  # one job per cache key
    jobs = [
        (
            date,
            hour,
            float(grid_s),
            float(horizon_s),
            float(min_flow),
            float(stale_s),
            deadline,
            Path(events_root),
            Path(trades_root),
            Path(streak_cache),
        )
        for date, hour in hours
    ]
    records: list[dict[str, Any]] = []
    complete = True
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            part, done = _fill_hour(job)
            records.extend(part)
            complete = complete and done
        return records, complete
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for part, done in pool.map(_fill_hour, jobs):
            records.extend(part)
            complete = complete and done
    return records, complete


def streak_analysis(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Run-length distribution of losing fills and the conditional next fill.

    ``net = capture - markout`` is the per-share result of a fill.  A fill is
    *losing* when ``net < 0``, i.e. when the measured adverse markout exceeds
    the spread capture.  The reported conditional is
    ``E[net of a fill | the n fills immediately before it were all losing]``;
    the threshold is the shortest run n at which that expectation is negative
    with a two-sided 95 % interval (Student t on n - 1 degrees of freedom)
    excluding zero.  Cells thinner than :data:`MIN_STREAK_SAMPLES` are reported
    but cannot set the threshold: a run of five fills is not a distribution.
    """
    if not records:
        return {"fills": 0}
    from scipy import stats

    frame = pd.DataFrame(records)
    frame["net"] = frame["capture"] - frame["markout"]
    frame = frame.sort_values(["asset", "ts_ns"])
    streak = np.zeros(frame.shape[0], dtype=np.int64)
    previous_asset = None
    run = 0
    for i, (asset, net) in enumerate(zip(frame["asset"], frame["net"])):
        if asset != previous_asset:
            run = 0
            previous_asset = asset
        streak[i] = run
        run = run + 1 if net < 0.0 else 0
    frame["streak"] = streak

    rows = []
    threshold = None
    net = frame["net"].to_numpy()
    markout = frame["markout"].to_numpy()
    for length in range(11):
        mask = frame["streak"].to_numpy() == length
        n = int(mask.sum())
        if n == 0:
            continue
        mean_next = float(np.mean(net[mask]))
        se = float(np.std(net[mask], ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
        half_width = (
            float(stats.t.ppf(0.975, n - 1)) * se
            if n > 1 and math.isfinite(se) and se > 0.0
            else float("nan")
        )
        rows.append(
            {
                "streak": length,
                "n": n,
                "mean_fill_net": mean_next,
                "mean_fill_markout": float(np.mean(markout[mask])),
                "se_fill_net": se,
                "ci95": [mean_next - half_width, mean_next + half_width]
                if math.isfinite(half_width)
                else None,
                # Sufficient statistics: the pooled conditional mean, its
                # variance and the pooled markout add over partitions, so the
                # combiner can rebuild the run-length distribution and its
                # threshold without averaging per-partition means.
                "sum_fill_net": float(np.sum(net[mask])),
                "sum_fill_net_sq": float(np.sum(net[mask] ** 2)),
                "sum_fill_markout": float(np.sum(markout[mask])),
            }
        )
        # The threshold is the shortest run whose conditional mean is both
        # negative and distinguishable from zero: acting on a run whose
        # interval still contains zero would fire on noise.
        distinguishable = bool(
            math.isfinite(half_width) and mean_next + half_width < 0.0
        )
        if (
            threshold is None
            and length >= 1
            and n >= MIN_STREAK_SAMPLES
            and mean_next < 0.0
            and distinguishable
        ):
            threshold = length
    adverse = int((frame["net"] < 0.0).sum())
    return {
        "fills": int(frame.shape[0]),
        "adverse_fills": adverse,
        "adverse_share": float(adverse / max(frame.shape[0], 1)),
        "captures": int(frame["tick"].nunique()),
        "interval": "Student t, 95 %, n - 1 degrees of freedom",
        "min_cell": MIN_STREAK_SAMPLES,
        "run_length": rows,
        "threshold": threshold,
    }
