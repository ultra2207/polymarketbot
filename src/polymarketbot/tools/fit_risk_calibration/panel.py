"""The OFI window panel and the trailing-24 h traded volume.

A window row is what the trigger fit regresses on and what the pull/widen
replay prices, so it is measured once per hour and cached as exactly those
columns.  The panel is also the live calibration monitor's measurement:
:func:`measure_panel` is the callable it runs over the rolling tape.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from polymarketbot.strategy.reward.risk_calibration_sketch import (
    calibrate_drift_threshold,
    feature_sketch,
)
from polymarketbot.tools.tape_reader import read_tape

from .config import (
    DEFAULT_HORIZON_S,
    EVENTS_ROOT,
    OFI_WINDOW_EVENTS,
    PANEL_CACHE,
    TRADES_ROOT,
    _WINDOW_COLUMNS,
    log,
)
from .tape import _discover_hours, _event_parts, _ofi_events, _tob_states


def _tick_of(bid: np.ndarray, ask: np.ndarray) -> float:
    """The price grid a token quotes on, inferred from its own prices."""
    prices = np.concatenate([bid[np.isfinite(bid)], ask[np.isfinite(ask)]])
    if prices.size == 0:
        return float("nan")
    # A price off the cent grid (e.g. 0.231) can only exist on a 0.001 tick.
    cents = np.abs(prices * 100.0 - np.round(prices * 100.0)) > 1e-6
    return 0.001 if bool(np.any(cents)) else 0.01


def _window_rows(
    states: dict[str, np.ndarray],
    *,
    horizon_s: float,
    stale_s: float,
    standardised: list[float] | None = None,
) -> Iterable[dict[str, Any]]:
    """Non-overlapping ``horizon_s`` windows per token with their summed OFI.

    ``mid0``/``mid1`` are the as-of mids at the window edges; a stale edge
    leaves the move unmeasured (NaN) rather than substituting a carry-forward
    that would read as a zero move.  Windows without a single measured OFI
    event are not observations and are dropped.
    """
    ts = states["ts"]
    if ts.size < 2:
        return []
    bid, ask = states["bid"], states["ask"]
    qb, qa = states["qb"], states["qa"]
    ofi = states["ofi"]
    mid = states["mid"]
    micro = states["micro"]
    depth = 2.0 * qb * qa / (qb + qa)
    asset = states["asset"]
    code, _ = pd.factorize(asset)
    bounds = np.searchsorted(code, np.arange(code.max() + 2))

    rows: list[dict[str, Any]] = []
    H = float(horizon_s)
    for token_code in range(code.max() + 1):
        lo, hi = bounds[token_code], bounds[token_code + 1]
        if hi - lo < 2:
            continue
        t = ts[lo:hi]
        span = float(t[-1] - t[0]) / 1e9
        n_win = int(span // H)
        if n_win < 1:
            continue
        token = states["asset"][lo]
        tick = _tick_of(bid[lo:hi], ask[lo:hi])
        if not np.isfinite(tick):
            continue

        rel = (t - t[0]) / 1e9
        wid = np.minimum((rel // H).astype(np.int64), n_win - 1)
        valid = np.isfinite(ofi[lo:hi])
        ofi_sum = np.bincount(wid, weights=np.where(valid, ofi[lo:hi], 0.0), minlength=n_win)
        n_events = np.bincount(wid, weights=valid.astype(np.float64), minlength=n_win)
        known_depth = np.isfinite(depth[lo:hi])
        depth_sum = np.bincount(
            wid, weights=np.where(known_depth, depth[lo:hi], 0.0), minlength=n_win
        )
        depth_n = np.bincount(
            wid, weights=known_depth.astype(np.float64), minlength=n_win
        )
        d_harm = np.where(depth_n > 0.0, depth_sum / np.maximum(depth_n, 1.0), np.nan)

        edges = t[0] + np.int64(round(H * 1e9)) * np.arange(n_win + 1)
        idx = np.searchsorted(t, edges, side="right") - 1
        idx = np.maximum(idx, 0)
        fresh = (edges - t[idx]) <= np.int64(round(stale_s * 1e9))
        mid_edge = np.where(fresh, mid[lo:hi][idx], np.nan)
        bid_edge = np.where(fresh, bid[lo:hi][idx], np.nan)
        ask_edge = np.where(fresh, ask[lo:hi][idx], np.nan)
        if standardised is not None:
            _append_standardised(ofi[lo:hi], standardised)

        keep = n_events >= 1.0
        start_ok = fresh[:-1] & keep
        for k in np.flatnonzero(start_ok):
            i = int(idx[k])
            rows.append(
                {
                    "asset": token,
                    "ts_ns": int(edges[k]),
                    "tick": tick,
                    "windows": n_win,
                    "n_events": float(n_events[k]),
                    "ofi_sum": float(ofi_sum[k]),
                    "d_harm": float(d_harm[k]) if np.isfinite(d_harm[k]) else None,
                    "mid0": float(mid_edge[k]),
                    "mid1": float(mid_edge[k + 1]),
                    "bid0": float(bid_edge[k]),
                    "ask0": float(ask_edge[k]),
                    "bid1": float(bid_edge[k + 1]),
                    "ask1": float(ask_edge[k + 1]),
                    "qb0": float(qb[lo:hi][i]),
                    "qa0": float(qa[lo:hi][i]),
                    "micro0": float(micro[lo:hi][i]),
                }
            )
    return rows


def _append_standardised(ofi: np.ndarray, out: list[float]) -> None:
    """``|sum of 10 events| / pstdev`` at every event, as the engine computes it."""
    if ofi.size < OFI_WINDOW_EVENTS:
        return
    values = np.where(np.isfinite(ofi), ofi, np.nan)
    # A finite run is required: the engine's window is the last 10 *events*.
    if not np.all(np.isfinite(values)):
        values = values.copy()
        values[~np.isfinite(values)] = 0.0
    window = np.lib.stride_tricks.sliding_window_view(values, OFI_WINDOW_EVENTS)
    total = window.sum(axis=1)
    std = window.std(axis=1, ddof=0)
    usable = std > 0.0
    out.extend(np.abs(total[usable]) / std[usable])


def _panel_cache_path(
    date: str, hour: str, horizon_s: float, cache_root: Path | None = None
) -> tuple[Path, Path]:
    """Per-hour window cache, keyed by the window horizon it was measured at."""
    root = PANEL_CACHE if cache_root is None else Path(cache_root)
    folder = root / f"horizon={horizon_s:g}" / f"date={date}"
    return folder / f"hour={hour}.parquet", folder / f"hour={hour}.std.parquet"


def _panel_hour(
    job: tuple[str, str, float, float, int | None, float | None, Path, Path | None],
) -> tuple[str, str, list[dict[str, Any]], list[float], bool]:
    """Windows and standardised events of one hour partition (or the first part).

    A finished hour is cached at :data:`PANEL_CACHE` so a bounded invocation
    that runs out of time before the fit resumes from the measurement instead
    of re-reading the tape.  A truncated read (``max_files``) is never cached:
    half an hour is not that hour.  ``cache_root=None`` disables the cache for
    a caller measuring a rolling root that must not mix with the published
    panel.
    """
    date, hour, horizon_s, stale_s, max_files, deadline, events_root, cache_root = job
    cache, std_cache = _panel_cache_path(date, hour, horizon_s, cache_root)
    if (
        max_files is None
        and cache_root is not None
        and cache.exists()
        and std_cache.exists()
    ):
        frame = pd.read_parquet(cache)
        events = pd.read_parquet(std_cache)["value"].to_numpy().tolist()
        log.info(f"{date} {hour}: {frame.shape[0]:,} cached windows")
        return date, hour, frame.to_dict("records"), events, True

    parts = _event_parts(date, hour, events_root)
    if max_files is not None:
        parts = parts[:max_files]
    log.info(f"{date} {hour}: {len(parts)} event part(s)")
    rows: list[dict[str, Any]] = []
    standardised: list[float] = []
    for path in parts:
        if deadline is not None and time.time() > deadline:
            log.warning(
                f"{date} {hour}: budget exhausted after {len(rows):,} windows; "
                "the hour is not cached and the fit is partial"
            )
            return date, hour, [], [], False
        started = time.time()
        states = _ofi_events(_tob_states(path))
        part_rows = _window_rows(
            states,
            horizon_s=horizon_s,
            stale_s=stale_s,
            standardised=standardised,
        )
        rows.extend(part_rows)
        log.info(
            f"  {path.name}: {states['ts'].size:,} states -> "
            f"{len(part_rows):,} windows in {time.time() - started:.1f}s"
        )
    if max_files is None and cache_root is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        for path, frame in (
            (cache, pd.DataFrame(rows, columns=_WINDOW_COLUMNS)),
            (std_cache, pd.DataFrame({"value": standardised})),
        ):
            temporary = path.with_suffix(path.suffix + ".tmp")
            frame.to_parquet(temporary, index=False)
            temporary.replace(path)
    return date, hour, rows, standardised, True


def _collect_panel(
    hours: Sequence[tuple[str, str]],
    *,
    horizon_s: float,
    stale_s: float,
    max_files: int | None,
    standardised: list[float],
    workers: int = 1,
    deadline: float | None = None,
    events_root: Path = EVENTS_ROOT,
    panel_cache: Path | None = PANEL_CACHE,
) -> tuple[list[dict[str, Any]], bool]:
    jobs = [
        (
            date,
            hour,
            float(horizon_s),
            float(stale_s),
            max_files,
            deadline,
            Path(events_root),
            None if panel_cache is None else Path(panel_cache),
        )
        for date, hour in hours
    ]
    rows: list[dict[str, Any]] = []
    complete = True
    if workers <= 1 or len(jobs) <= 1:
        for job in jobs:
            _date, _hour, part_rows, events, done = _panel_hour(job)
            rows.extend(part_rows)
            standardised.extend(events)
            complete = complete and done
        return rows, complete
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for _date, _hour, part_rows, events, done in pool.map(_panel_hour, jobs):
            rows.extend(part_rows)
            standardised.extend(events)
            complete = complete and done
    return rows, complete


def measure_panel(
    events_root: str | Path = EVENTS_ROOT,
    trades_root: str | Path = TRADES_ROOT,
    hours: Sequence[tuple[str, str]] | None = None,
    *,
    horizon_s: float = DEFAULT_HORIZON_S,
    workers: int = 1,
    max_files: int | None = None,
    panel_cache: str | Path | None = None,
) -> tuple[pd.DataFrame, list[float]]:
    """Measure the OFI window panel from a tape root.

    This is the callable the calibration monitor runs over the rolling tape:
    ``events_root`` and ``trades_root`` are the writer's roots, ``hours``
    defaults to every partition present under ``events_root``, and the panel is
    returned together with the standardised 10-event OFI values ``z_score`` is
    read from.  Per-hour caches are used only for the published default root;
    a rolling root is measured fresh so it cannot inherit the published panel.
    """
    events = Path(events_root)
    selected = list(hours) if hours is not None else _discover_hours(events)
    if not selected:
        raise RuntimeError(f"no event partitions under {events}")
    cache = panel_cache
    if cache is None and events.resolve() == EVENTS_ROOT.resolve():
        cache = PANEL_CACHE
    standardised: list[float] = []
    rows, complete = _collect_panel(
        selected,
        horizon_s=horizon_s,
        stale_s=horizon_s,
        max_files=max_files,
        standardised=standardised,
        workers=workers,
        events_root=events,
        panel_cache=None if cache is None else Path(cache),
    )
    if not complete:
        raise RuntimeError(
            "the panel measurement did not finish every requested partition; "
            "rerun without a budget or pass fewer hours"
        )
    hourly = _hourly_volume(Path(trades_root))
    return _panel_frame(rows, hourly, selected), standardised


def _panel_sketch(panel: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """The compact sketch and its measured drift envelope for one panel."""
    return feature_sketch(panel), calibrate_drift_threshold(panel)


# ---------------------------------------------------------------------------
# 24 h traded volume
# ---------------------------------------------------------------------------
def _hourly_volume(trades_root: Path = TRADES_ROOT) -> dict[tuple[str, str, str], float]:
    """Recorded share volume per ``(asset, date, hour)`` from the print tape."""
    out: dict[tuple[str, str, str], float] = {}
    for date_dir in sorted(Path(trades_root).glob("date=*")):
        date = date_dir.name.split("=", 1)[1]
        for hour_dir in sorted(date_dir.glob("hour=*")):
            hour = hour_dir.name.split("=", 1)[1]
            files = sorted(hour_dir.glob("*.parquet"))
            if not files:
                continue
            table = read_tape(files, columns=["asset_id", "size"])
            frame = pd.DataFrame(
                {
                    "asset": table["asset_id"].to_pylist(),
                    "size": table["size"].to_numpy(),
                }
            )
            frame = frame[np.isfinite(frame["size"]) & (frame["size"] > 0.0)]
            if frame.empty:
                continue
            grouped = frame.groupby("asset")["size"].sum()
            for asset, value in grouped.items():
                out[(str(asset), date, hour)] = float(value)
    return out


def _trailing_volume(
    hourly: dict[tuple[str, str, str], float], date: str, hour: str
) -> tuple[dict[str, float], int]:
    """Trailing 24 h share volume per token, and how many hourly buckets exist."""
    current = pd.Timestamp(f"{date}T{hour}:00:00", tz="UTC")
    buckets: list[tuple[str, str]] = []
    for back in range(1, 25):
        stamp = current - pd.Timedelta(hours=back)
        buckets.append((stamp.strftime("%Y-%m-%d"), stamp.strftime("%H")))
    covered = [b for b in buckets if any(k[1:] == b for k in hourly)]
    totals: dict[str, float] = {}
    for (asset, b_date, b_hour), value in hourly.items():
        if (b_date, b_hour) in covered:
            totals[asset] = totals.get(asset, 0.0) + value
    return totals, len(covered)


def _panel_frame(rows: list[dict[str, Any]], hourly: dict, hours: Sequence[tuple[str, str]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("the event tape produced no OFI windows")
    frame["date"] = [
        pd.Timestamp(int(ts), unit="ns", tz="UTC").strftime("%Y-%m-%d")
        for ts in frame["ts_ns"]
    ]
    frame["hour"] = [
        pd.Timestamp(int(ts), unit="ns", tz="UTC").strftime("%H")
        for ts in frame["ts_ns"]
    ]
    volume = np.full(frame.shape[0], np.nan)
    covered: dict[tuple[str, str], int] = {}
    for date, hour in hours:
        totals, buckets = _trailing_volume(hourly, date, hour)
        covered[(date, hour)] = buckets
        mask = (frame["date"] == date) & (frame["hour"] == hour)
        volume[mask] = frame.loc[mask, "asset"].map(totals).to_numpy(dtype=np.float64)
    frame["volume_24h"] = volume
    frame["volume_coverage_hours"] = [
        covered.get((date, hour), 0) for date, hour in zip(frame["date"], frame["hour"])
    ]
    return frame
