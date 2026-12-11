"""Kyle lambda event rows: print-level price impact across tape partitions.

The earlier estimator bucketed signed volume into 60 s windows per asset and
regressed the window mid change on it. That has two defects: a window's sum
and its mid change are taken over the same interval regardless of when inside
it the prints landed, and the pooled slope picks up the cross-sectional
difference between markets (a busy 50c market and a quiet 3c market have
different volatility, not a different lambda). The fit below is event-level
(one row per public print, the object impact is defined on), reports four
specifications with intervals, and adds market fixed effects so that lambda is
identified from *within-market* variation only.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from polymarketbot.logs import get_logger
from polymarketbot.tools.tape_reader import read_tape

from .config import KYLE_CACHE, KYLE_EDGE_STALE_S, KYLE_HORIZONS, TAPE

log = get_logger("fit_queue_model")


#: The columns of one part's cached state rows.  A part is the resumption unit
#: of the Kyle fit: a bounded invocation that runs out of time stops between
#: parts and the next one continues from the cached rows instead of re-reading
#: the part.
_KYLE_STATE_COLUMNS = ("code", "ts_ns", "mid", "ofi", "depth")


def _kyle_part_cache_path(date: str, hour: str, part: Path) -> Path:
    return KYLE_CACHE / "parts" / f"date={date}" / f"hour={hour}" / f"{part.stem}.parquet"


def _write_table_atomic(path: Path, table: Any) -> None:
    """Replace ``path`` in one rename: a resumed read never sees half a part."""
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    pq.write_table(table, temporary)
    temporary.replace(path)


def _kyle_part_states(path: Path, index: dict[str, int]) -> dict[str, np.ndarray]:
    """One part's top-of-book states of the tokens that printed in the hour.

    ``_tob_states``/``_ofi_events`` are the fitter of record for the exact
    arithmetic of :meth:`MicrostructureEngine.update`; importing them here
    keeps one definition of OFI on the tape. The tape carries a top-of-book
    state for far more tokens than it prints, so the states are filtered to the
    hour's printed tokens before they are carried: an impact regression needs
    the mid of a token that traded, not the book of one that did not.

    Tokens are carried as ``index`` codes rather than object strings: an hour's
    five million states as objects is what made the read fail on a loaded host,
    and the rows are stored as float32 exactly as the fit consumes them.
    """
    from polymarketbot.tools.fit_risk_calibration import _ofi_events, _tob_states

    states = _ofi_events(_tob_states(path))
    empty = {
        "code": np.empty(0, dtype=np.int32),
        "ts_ns": np.empty(0, dtype=np.int64),
        "mid": np.empty(0, dtype=np.float32),
        "ofi": np.empty(0, dtype=np.float32),
        "depth": np.empty(0, dtype=np.float32),
    }
    if states["ts"].size == 0:
        return empty
    asset = np.asarray(states["asset"], dtype=object)
    code = np.fromiter(
        (index.get(str(token), -1) for token in asset),
        dtype=np.int32,
        count=asset.size,
    )
    keep = code >= 0
    if not keep.any():
        return empty
    qb = states["qb"][keep]
    qa = states["qa"][keep]
    total = qb + qa
    depth = np.where(
        np.isfinite(total) & (qb > 0.0) & (qa > 0.0),
        2.0 * qb * qa / np.where(total > 0.0, total, 1.0),
        np.nan,
    )
    return {
        "code": code[keep],
        "ts_ns": states["ts"][keep].astype(np.int64),
        "mid": np.asarray(states["mid"][keep], dtype=np.float32),
        "ofi": np.asarray(states["ofi"][keep], dtype=np.float32),
        "depth": np.asarray(depth, dtype=np.float32),
    }


def _kyle_hour_events(
    date: str,
    hour: str,
    prints: dict[str, np.ndarray] | None = None,
    *,
    deadline: float | None = None,
    rebuild: bool = False,
) -> dict[str, np.ndarray] | None:
    """Event-study rows of one hour: signed print size against its mid moves.

    One row per public print whose mid before the print and whose mid at
    ``+10 s``/``+60 s`` are measured on the same hour of book states. The
    covariate is the depth-normalised net order flow over the same window,
    summed from the level-1 OFI of every touch change in it.

    Returns ``None`` when ``deadline`` passed before every part was read: the
    finished parts are cached, so the caller can resume rather than publish a
    fit over half an hour.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    empty = {
        "asset": np.empty(0, dtype=object),
        **{name: np.empty(0, dtype=np.float32) for name in _KYLE_COLUMNS},
    }
    folder = TAPE / "clob_events" / f"date={date}" / f"hour={hour}"
    if not folder.is_dir():
        return empty
    if prints is None:
        trade_folder = TAPE / "clob_trades" / f"date={date}" / f"hour={hour}"
        trade_files = sorted(trade_folder.glob("*.parquet")) if trade_folder.is_dir() else []
        prints = _load_print_rows(trade_files)
    if prints["ts"].size == 0:
        return empty
    tokens = sorted({str(token) for token in prints["asset"]})
    index = {token: position for position, token in enumerate(tokens)}
    print_code = np.fromiter(
        (index.get(str(asset), -1) for asset in prints["asset"]),
        dtype=np.int32,
        count=prints["asset"].size,
    )

    pieces: list[dict[str, np.ndarray]] = []
    for path in sorted(folder.glob("*.parquet")):
        cache = _kyle_part_cache_path(date, hour, path)
        if cache.exists() and not rebuild:
            table = pq.read_table(cache, columns=list(_KYLE_STATE_COLUMNS))
            pieces.append(
                {name: table[name].to_numpy() for name in _KYLE_STATE_COLUMNS}
            )
            continue
        if deadline is not None and time.time() > deadline:
            log.info(
                f"kyle hour {date} {hour}: budget exhausted after "
                f"{len(pieces)} part(s); the hour resumes from the cache"
            )
            return None
        piece = _kyle_part_states(path, index)
        _write_table_atomic(
            cache,
            pa.table({name: pa.array(piece[name]) for name in _KYLE_STATE_COLUMNS}),
        )
        pieces.append(piece)

    pieces = [piece for piece in pieces if piece["ts_ns"].size]
    if not pieces:
        return empty
    code = np.concatenate([piece["code"] for piece in pieces])
    ts = np.concatenate([piece["ts_ns"] for piece in pieces]).astype(np.float64) * 1e-9
    mid = np.concatenate([piece["mid"] for piece in pieces]).astype(np.float64)
    ofi = np.concatenate([piece["ofi"] for piece in pieces]).astype(np.float64)
    depth = np.concatenate([piece["depth"] for piece in pieces]).astype(np.float64)
    order = np.lexsort((ts, code))
    code, ts, mid, ofi, depth = code[order], ts[order], mid[order], ofi[order], depth[order]
    bounds = np.searchsorted(code, np.arange(len(tokens) + 1))
    rows: dict[str, list[np.ndarray]] = {name: [] for name in _KYLE_COLUMNS}
    rows["asset"] = []
    for code_value in np.unique(print_code[print_code >= 0]):
        lo, hi = int(bounds[code_value]), int(bounds[code_value + 1])
        if hi - lo < 2:
            continue
        t = ts[lo:hi]
        token_mid = mid[lo:hi]
        token_depth = depth[lo:hi]
        token_ofi = ofi[lo:hi]
        valid = np.isfinite(token_ofi)
        flow = np.concatenate(([0.0], np.cumsum(np.where(valid, token_ofi, 0.0))))
        events = np.concatenate(([0], np.cumsum(valid)))
        selection = print_code == code_value
        pts = prints["ts"][selection]
        order = np.argsort(pts, kind="stable")
        pts = pts[order]
        psigned = prints["signed"][selection][order]
        idx0 = np.searchsorted(t, pts, side="right") - 1
        safe0 = np.maximum(idx0, 0)
        fresh0 = (idx0 >= 0) & ((pts - t[safe0]) <= KYLE_EDGE_STALE_S)
        mid0 = np.where(fresh0, token_mid[safe0], np.nan)
        out: dict[str, np.ndarray] = {"signed_size": psigned, "mid0": mid0}
        for horizon in KYLE_HORIZONS:
            edge = pts + horizon
            idx = np.searchsorted(t, edge, side="right") - 1
            safe = np.maximum(idx, 0)
            fresh = (idx >= 0) & ((edge - t[safe]) <= KYLE_EDGE_STALE_S)
            out[f"dmid_{horizon:g}"] = np.where(fresh, token_mid[safe] - mid0, np.nan)
            counted = events[safe + 1] - events[safe0 + 1]
            summed = flow[safe + 1] - flow[safe0 + 1]
            out[f"flow_{horizon:g}"] = np.where(
                (counted >= 1)
                & np.isfinite(token_depth[safe0])
                & (token_depth[safe0] > 0.0),
                summed / token_depth[safe0],
                np.nan,
            )
        out["depth"] = np.where(fresh0, token_depth[safe0], np.nan)
        for name in _KYLE_COLUMNS:
            rows[name].append(out[name])
        rows["asset"].append(np.full(pts.size, str(tokens[code_value]), dtype=object))

    if not rows["signed_size"]:
        return empty
    combined: dict[str, np.ndarray] = {}
    for name in _KYLE_COLUMNS:
        combined[name] = np.concatenate(rows[name]).astype(np.float32)
    combined["asset"] = np.concatenate(rows["asset"])
    # The hour is measured: the part rows were only the resumption state of an
    # unfinished read, so they are dropped instead of accumulating per part.
    for path in sorted(folder.glob("*.parquet")):
        _kyle_part_cache_path(date, hour, path).unlink(missing_ok=True)
    return combined


_KYLE_COLUMNS = (
    "signed_size",
    "mid0",
    "depth",
    "dmid_10",
    "dmid_60",
    "flow_10",
    "flow_60",
)


def _load_print_rows(files: list[Path]) -> dict[str, np.ndarray]:
    """Every public print of these parts: asset, ``ts`` in seconds, signed size."""
    if not files:
        return {
            "asset": np.empty(0, dtype=object),
            "ts": np.empty(0),
            "signed": np.empty(0),
        }
    table = read_tape(
        files, columns=["recv_ts_ns", "asset_id", "price", "size", "side"]
    )
    size = table["size"].to_numpy().astype(np.float64)
    keep = np.isfinite(size) & (size > 0.0)
    side = np.char.upper(np.asarray(table["side"].to_pylist(), dtype=np.str_))
    return {
        "asset": np.asarray(table["asset_id"].to_pylist(), dtype=object)[keep],
        "ts": table["recv_ts_ns"].to_numpy().astype(np.float64)[keep] * 1e-9,
        "signed": np.where(side[keep] == "BUY", size[keep], -size[keep]),
    }


def _kyle_cache_path(date: str, hour: str) -> Path:
    return KYLE_CACHE / f"date={date}" / f"hour={hour}.parquet"


def _kyle_hour_job(
    job: tuple[str, str, float | None, bool],
) -> tuple[str, str, int | None]:
    """Worker: measure one hour partition and checkpoint its event rows.

    Returns ``None`` rows when the deadline ended the read between parts: the
    part rows stay cached, so the hour is resumed, not published half-read.
    """
    import pyarrow as pa

    date, hour, deadline, rebuild = job
    events = _kyle_hour_events(date, hour, deadline=deadline, rebuild=rebuild)
    if events is None:
        return date, hour, None
    table = pa.table({name: pa.array(events[name]) for name in _KYLE_COLUMNS + ("asset",)})
    _write_table_atomic(_kyle_cache_path(date, hour), table)
    return date, hour, int(table.num_rows)


def collect_kyle_events(
    dates: list[str],
    *,
    hours: list[tuple[str, str]] | None = None,
    workers: int,
    rebuild: bool,
    budget_s: float,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Event rows of every hour partition under ``dates``, from cache or tape.

    ``hours`` (date, hour pairs) restricts the read to those partitions, which
    is what a single-partition refit needs; without it every hour of every
    given date is read.
    """
    import pyarrow.parquet as pq

    jobs: list[tuple[str, str]] = []
    state: dict[str, Any] = {
        "dates": dates,
        "hours": 0,
        "computed_hours": 0,
        "events": 0,
        "partial": False,
    }
    partitions = (
        sorted(hours)
        if hours is not None
        else [
            (date, hour_folder.name.split("=", 1)[1])
            for date in dates
            for hour_folder in sorted((TAPE / "clob_events" / f"date={date}").glob("hour=*"))
            if (TAPE / "clob_events" / f"date={date}").is_dir()
        ]
    )
    for date, hour in partitions:
        folder = TAPE / "clob_events" / f"date={date}" / f"hour={hour}"
        if not folder.is_dir():
            continue
        state["hours"] += 1
        if rebuild or not _kyle_cache_path(date, hour).exists():
            jobs.append((date, hour))
    started = time.time()
    if jobs:
        workers = max(1, min(int(workers), len(jobs)))
        if workers == 1:
            for job in jobs:
                remaining = budget_s - (time.time() - started)
                if remaining <= 0.0:
                    state["partial"] = True
                    break
                try:
                    _d, _h, rows = _kyle_hour_job(
                        (job[0], job[1], time.time() + remaining, rebuild)
                    )
                    if rows is None:
                        state["partial"] = True
                        break
                    state["computed_hours"] += 1
                    log.info(f"kyle hour {_d} {_h}: {rows:,} events")
                except Exception as exc:  # noqa: BLE001 - one bad hour must not hide the others
                    # A failed hour is a missing measurement, not a quiet skip:
                    # the fit is partial and the combiner must not publish it.
                    state["partial"] = True
                    state.setdefault("failed_hours", []).append(f"{job[0]}T{job[1]}: {exc}")
                    log.warning(f"kyle hour {job}: {exc}")
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed

            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        _kyle_hour_job,
                        (job[0], job[1], started + budget_s, rebuild),
                    ): job
                    for job in jobs
                }
                for future in as_completed(futures):
                    date, hour = futures[future]
                    if time.time() - started > budget_s:
                        state["partial"] = True
                        for pending in futures:
                            pending.cancel()
                        break
                    try:
                        _d, _h, rows = future.result()
                        if rows is None:
                            state["partial"] = True
                            continue
                        state["computed_hours"] += 1
                        log.info(f"kyle hour {date} {hour}: {rows:,} events")
                    except Exception as exc:  # noqa: BLE001 - one bad hour must not hide the others
                        state["partial"] = True
                        state.setdefault("failed_hours", []).append(
                            f"{date}T{hour}: {exc}"
                        )
                        log.warning(f"kyle hour {date} {hour}: {exc}")

    pieces: dict[str, list[np.ndarray]] = {name: [] for name in _KYLE_COLUMNS + ("asset",)}
    for date, hour in partitions:
        path = _kyle_cache_path(date, hour)
        if not path.exists():
            state["partial"] = True
            continue
        table = pq.read_table(path, columns=list(_KYLE_COLUMNS + ("asset",)))
        for name, arrays in pieces.items():
            arrays.append(table[name].to_numpy(zero_copy_only=False))
    events: dict[str, np.ndarray] = {}
    for name, arrays in pieces.items():
        events[name] = (
            np.concatenate(arrays)
            if arrays
            else np.empty(0, dtype=object if name == "asset" else np.float64)
        )
    state["events"] = int(events["signed_size"].size)
    state["elapsed_s"] = round(time.time() - started, 1)
    return events, state
