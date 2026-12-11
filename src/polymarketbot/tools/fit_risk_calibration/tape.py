"""The recorded event and print tape, reduced to per-token numpy series.

Every read here keeps only the columns a measurement needs: the top-of-book
reconstruction reads the ``price_change`` deltas (which carry the resulting
touch), never the book ladder.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from polymarketbot.tools.tape_reader import read_tape

from .config import _PRICE_CODE_STRIDE, EVENTS_ROOT, TRADES_ROOT


# ---------------------------------------------------------------------------
# Top-of-book reconstruction
# ---------------------------------------------------------------------------
def _flatten_changes(table: pa.Table) -> tuple[np.ndarray, ...]:
    """``(ts, asset, price, size, is_buy, best_bid, best_ask)`` per level delta."""
    changes = table.filter(pc.equal(table["event_type"], "price_change"))
    if changes.num_rows == 0:
        empty = np.empty(0)
        return (empty.astype(np.int64),) + (empty.astype(object),) * 1 + (
            empty,
            empty,
        ) + (empty.astype(bool),) + (empty, empty)
    flat = pa.concat_arrays(changes.column("price_changes").chunks).flatten()
    counts = pc.list_value_length(changes.column("price_changes")).to_numpy()
    ts = np.repeat(changes["recv_ts_ns"].to_numpy(), counts.astype(np.int64))
    asset = flat.field("asset_id").to_numpy(zero_copy_only=False)
    price = flat.field("price").to_numpy(zero_copy_only=False).astype(np.float64)
    size = flat.field("size").to_numpy(zero_copy_only=False).astype(np.float64)
    side = flat.field("side").to_numpy(zero_copy_only=False)
    best_bid = (
        flat.field("best_bid").to_numpy(zero_copy_only=False).astype(np.float64)
    )
    best_ask = (
        flat.field("best_ask").to_numpy(zero_copy_only=False).astype(np.float64)
    )
    return ts, asset, price, size, side == "BUY", best_bid, best_ask


def _last_change_per_level(
    ts_rank: np.ndarray,
    level: np.ndarray,
    size: np.ndarray,
    state_level: np.ndarray,
    state_rank: np.ndarray,
    stride: int,
) -> np.ndarray:
    """Size of the most recent change at each state's own price level.

    ``level`` is the (token, price) level of every *change*; ``state_level`` the
    (token, best price) level of every state.  Both sides are keyed as
    ``level * stride + time rank`` so a single ``searchsorted`` resolves the
    as-of lookup without a Python loop over a million deltas.
    """
    change_key = level * stride + ts_rank
    order = np.argsort(change_key, kind="stable")
    change_key = change_key[order]
    change_size = size[order]
    state_key = state_level * stride + state_rank
    pos = np.searchsorted(change_key, state_key, side="right") - 1
    known = pos >= 0
    safe = np.maximum(pos, 0)
    found = np.where(known, change_size[safe], np.nan)
    same_level = known & (change_key[safe] // stride == state_level)
    found = np.where(same_level & np.isfinite(found) & (found > 0.0), found, np.nan)
    return found


def _tob_states(path: Path) -> dict[str, np.ndarray]:
    """Per-token top-of-book states from one event part.

    A state is emitted whenever the best prices change or a level delta lands
    on the current best, i.e. whenever ``OFI`` can move.  Best sizes come from
    the last observed delta at that price, so a level that was quoted below the
    touch is known when it later becomes the touch.
    """
    table = pq.read_table(
        path, columns=["recv_ts_ns", "event_type", "price_changes"]
    )
    ts, asset, price, size, is_buy, best_bid, best_ask = _flatten_changes(table)
    # The arrow table is several hundred MB of level deltas per part; the numpy
    # columns above are all this read needs, and holding both was what ran the
    # process out of memory on a loaded host.
    del table
    if ts.size == 0:
        empty = np.empty(0)
        return {
            "ts": empty.astype(np.int64),
            "asset": empty.astype(object),
            "bid": empty,
            "qb": empty,
            "ask": empty,
            "qa": empty,
        }

    code, tokens = pd.factorize(asset)
    order = np.lexsort((ts, code))
    ts, code = ts[order], code[order].astype(np.int64)
    price, size = price[order], size[order]
    is_buy = is_buy[order]
    best_bid, best_ask = best_bid[order], best_ask[order]

    prev_bid = np.empty_like(best_bid)
    prev_ask = np.empty_like(best_ask)
    prev_bid[0] = np.nan
    prev_ask[0] = np.nan
    prev_bid[1:] = best_bid[:-1]
    prev_ask[1:] = best_ask[:-1]
    starts = np.flatnonzero(np.diff(code) != 0) + 1
    prev_bid[starts] = np.nan
    prev_ask[starts] = np.nan

    changed = (
        ~np.isfinite(prev_bid)
        | ~np.isfinite(prev_ask)
        | (best_bid != prev_bid)
        | (best_ask != prev_ask)
    )
    at_touch = (is_buy & (price == best_bid)) | (~is_buy & (price == best_ask))
    state = changed | at_touch
    state &= (
        np.isfinite(best_bid)
        & np.isfinite(best_ask)
        & (best_bid > 0.0)
        & (best_ask >= best_bid)
        & (best_ask < 1.0)
    )
    if not np.any(state):
        empty = np.empty(0)
        return {
            "ts": empty.astype(np.int64),
            "asset": empty.astype(object),
            "bid": empty,
            "qb": empty,
            "ask": empty,
            "qa": empty,
        }

    # A level key only has to be injective, not sorted.  Prices are quoted on a
    # 0.001 tick at the finest, so the integer milli-price is the level code and
    # the code stride is every milli-price a binary token can hold.  The
    # previous `np.unique(concatenate(price, best_bid, best_ask))` built a
    # 6.8M-element union per part (a 52 MiB copy) and was the allocation that
    # failed on a loaded host; it also let a price index exceed the asset stride
    # and collide two tokens' levels.
    price_code = np.rint(price * 1000.0).astype(np.int64)
    level = code * _PRICE_CODE_STRIDE + price_code

    _, ts_index = np.unique(ts, return_inverse=True)
    rank_stride = int(ts_index.max()) + 2
    state_level = (
        code[state] * _PRICE_CODE_STRIDE
        + np.rint(best_bid[state] * 1000.0).astype(np.int64)
    )
    state_rank = ts_index[state]

    qb = _last_change_per_level(
        ts_index[is_buy],
        level[is_buy],
        size[is_buy],
        state_level,
        state_rank,
        rank_stride,
    )
    qa = _last_change_per_level(
        ts_index[~is_buy],
        level[~is_buy],
        size[~is_buy],
        code[state] * _PRICE_CODE_STRIDE
        + np.rint(best_ask[state] * 1000.0).astype(np.int64),
        state_rank,
        rank_stride,
    )
    return {
        "ts": ts[state],
        "asset": tokens[code[state]],
        "bid": best_bid[state],
        "qb": qb,
        "ask": best_ask[state],
        "qa": qa,
    }


def _ofi_events(states: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Cont-Kukanov-Stoikov level-1 OFI at every top-of-book state.

    Same arithmetic as ``MicrostructureEngine.update``; a state whose previous
    best size is unknown yields a NaN (not a zero) so it cannot enter a fit.
    """
    ts = states["ts"]
    asset = states["asset"]
    bid, qb, ask, qa = states["bid"], states["qb"], states["ask"], states["qa"]
    if ts.size < 2:
        states["ofi"] = np.full(ts.size, np.nan)
        states["mid"] = (bid + ask) / 2.0
        states["micro"] = states["mid"]
        return states

    code, _ = pd.factorize(asset)
    order = np.lexsort((ts, code))
    arrays = {k: states[k][order] for k in ("ts", "asset", "bid", "qb", "ask", "qa")}
    ts = arrays["ts"]
    asset = arrays["asset"]
    bid, qb, ask, qa = arrays["bid"], arrays["qb"], arrays["ask"], arrays["qa"]
    code = code[order]

    prev_bid = np.roll(bid, 1)
    prev_ask = np.roll(ask, 1)
    prev_qb = np.roll(qb, 1)
    prev_qa = np.roll(qa, 1)
    starts = np.flatnonzero(np.diff(code) != 0) + 1
    first = np.concatenate([[0], starts])
    for arr in (prev_bid, prev_ask, prev_qb, prev_qa):
        arr[first] = np.nan

    delta_b = np.where(
        bid > prev_bid,
        qb,
        np.where(bid == prev_bid, qb - prev_qb, -prev_qb),
    )
    delta_a = np.where(
        ask < prev_ask,
        qa,
        np.where(ask == prev_ask, qa - prev_qa, -prev_qa),
    )
    known = (
        np.isfinite(qb)
        & np.isfinite(prev_qb)
        & np.isfinite(qa)
        & np.isfinite(prev_qa)
    )
    ofi = np.where(known, delta_b - delta_a, np.nan)
    total = qb + qa
    micro = np.where(total > 0.0, (qb * ask + qa * bid) / total, (bid + ask) / 2.0)

    states.update(
        {
            "ts": ts,
            "asset": asset,
            "bid": bid,
            "qb": qb,
            "ask": ask,
            "qa": qa,
            "ofi": ofi,
            "mid": (bid + ask) / 2.0,
            "micro": micro,
        }
    )
    return states


# ---------------------------------------------------------------------------
# Partitions
# ---------------------------------------------------------------------------
def _event_parts(date: str, hour: str, events_root: Path = EVENTS_ROOT) -> list[Path]:
    folder = Path(events_root) / f"date={date}" / f"hour={hour}"
    if not folder.is_dir():
        raise FileNotFoundError(f"no event partition at {folder}")
    return sorted(folder.glob("*.parquet"))


def _discover_hours(events_root: Path = EVENTS_ROOT) -> list[tuple[str, str]]:
    """Every ``date=/hour=`` partition with at least one part under a root."""
    out: list[tuple[str, str]] = []
    for date_dir in sorted(Path(events_root).glob("date=*")):
        date = date_dir.name.split("=", 1)[1]
        for hour_dir in sorted(date_dir.glob("hour=*")):
            hour = hour_dir.name.split("=", 1)[1]
            if any(hour_dir.glob("*.parquet")):
                out.append((date, hour))
    return out


# ---------------------------------------------------------------------------
# Prints
# ---------------------------------------------------------------------------
def _sell_prints(
    date: str, hour: str, trades_root: Path = TRADES_ROOT
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per-token ``(ts, price, size)`` of every SELL print in one hour."""
    folder = Path(trades_root) / f"date={date}" / f"hour={hour}"
    files = sorted(folder.glob("*.parquet")) if folder.is_dir() else []
    if not files:
        return {}
    table = read_tape(files, columns=["recv_ts_ns", "asset_id", "side", "price", "size"])
    table = table.filter(pc.equal(pc.utf8_upper(table["side"]), "SELL"))
    out: dict[str, list[tuple[float, float, float]]] = {}
    for asset, ts, price, size in zip(
        table["asset_id"].to_pylist(),
        table["recv_ts_ns"].to_numpy(),
        table["price"].to_numpy(),
        table["size"].to_numpy(),
    ):
        if not asset or not np.isfinite(size) or size <= 0.0 or not np.isfinite(price):
            continue
        out.setdefault(asset, []).append((float(ts) * 1e-9, float(price), float(size)))
    series: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for asset, prints in out.items():
        prints.sort()
        series[asset] = (
            np.asarray([p[0] for p in prints], dtype=np.float64),
            np.asarray([p[1] for p in prints], dtype=np.float64),
            np.asarray([p[2] for p in prints], dtype=np.float64),
        )
    return series


def _print_series(
    hours: Sequence[tuple[str, str]], trades_root: Path = TRADES_ROOT
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The SELL prints of ``hours``, pooled per token in partition order."""
    pooled: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for date, hour in hours:
        for asset, series in _sell_prints(date, hour, trades_root).items():
            pooled.setdefault(asset, series)
    return pooled


# ---------------------------------------------------------------------------
# Top-of-book mid series
# ---------------------------------------------------------------------------
def _part_mid_series(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per-token ``(ts, best_bid, best_ask)`` from one event part.

    ``price_change`` rows carry the resulting touch, which is all the fill
    replay needs for the mid and the markout; the full ``book`` ladder is not
    read because a ladder per subscription is far larger than the deltas and
    carries no touch information the deltas do not.
    """
    table = pq.read_table(path, columns=["recv_ts_ns", "event_type", "price_changes"])
    changes = table.filter(pc.equal(table["event_type"], "price_change"))
    if changes.num_rows == 0:
        return {}
    flat = pa.concat_arrays(changes.column("price_changes").chunks).flatten()
    counts = pc.list_value_length(changes.column("price_changes")).to_numpy()
    ts = np.repeat(changes["recv_ts_ns"].to_numpy(), counts.astype(np.int64))
    asset = flat.field("asset_id").to_numpy(zero_copy_only=False)
    bid = flat.field("best_bid").to_numpy(zero_copy_only=False).astype(np.float64)
    ask = flat.field("best_ask").to_numpy(zero_copy_only=False).astype(np.float64)
    keep = np.isfinite(bid) & np.isfinite(ask) & (bid > 0.0) & (ask > bid)
    asset, ts, bid, ask = asset[keep], ts[keep], bid[keep], ask[keep]
    code, tokens = pd.factorize(asset)
    seq = np.lexsort((ts, code))
    code, ts, bid, ask = code[seq], ts[seq], bid[seq], ask[seq]
    bounds = np.searchsorted(code, np.arange(tokens.size + 1))
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for i, token in enumerate(tokens):
        lo, hi = bounds[i], bounds[i + 1]
        if hi - lo < 2:
            continue
        unique_ts = np.unique(ts[lo:hi])
        last = np.searchsorted(ts[lo:hi], unique_ts, side="right") - 1
        out[str(token)] = (
            unique_ts.astype(np.float64) * 1e-9,
            bid[lo:hi][last],
            ask[lo:hi][last],
        )
    return out


def _tob_mid_series(part: Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per-token ``(ts, best_bid, best_ask)`` for one hour of event parts.

    The parts are reduced one at a time and merged per token, because
    factorising an hour's 13 million token ids at once is slower than twelve
    5-minute factorisations.
    """
    merged: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for path in sorted(part.glob("*.parquet")):
        for token, series in _part_mid_series(path).items():
            merged.setdefault(token, []).append(series)
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for token, pieces in merged.items():
        ts = np.concatenate([piece[0] for piece in pieces])
        bid = np.concatenate([piece[1] for piece in pieces])
        ask = np.concatenate([piece[2] for piece in pieces])
        order = np.argsort(ts, kind="stable")
        out[token] = (ts[order], bid[order], ask[order])
    return out
