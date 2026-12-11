"""Small numeric helpers: quantiles, ISO time, EWMA, book ladders."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def _last_at_or_before(rows: list[Any], ts: float) -> Any | None:
    """The last row whose timestamp is at or before ``ts`` (``None`` if none)."""
    lo, hi = 0, len(rows)
    while lo < hi:
        middle = (lo + hi) // 2
        if rows[middle][0] <= ts:
            lo = middle + 1
        else:
            hi = middle
    return rows[lo - 1] if lo else None


def _quantiles(values: list[float], qs: tuple[float, ...]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    out: dict[str, float] = {}
    for q in qs:
        idx = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
        out[f"p{round(q * 100)}"] = ordered[idx]
    out["mean"] = sum(ordered) / len(ordered)
    out["min"] = ordered[0]
    out["max"] = ordered[-1]
    out["count"] = len(ordered)
    return out


def _iso(ns: int | None) -> str | None:
    if ns is None:
        return None
    return datetime.fromtimestamp(ns / 1e9, UTC).isoformat()


def _ewma(series: list[float]) -> float | None:
    """Recursive EWMA with ``alpha = 2/(n+1)`` (the fitter's own convention)."""
    value: float | None = None
    for i, sample in enumerate(series, start=1):
        alpha = 2.0 / (i + 1.0)
        value = sample if value is None else (1.0 - alpha) * value + alpha * sample
    return value


def _levels(raw: Any, *, side: str) -> list[tuple[float, float]]:
    """A CLOB ladder as ``[(price, size)]``, sorted best-first.

    The venue's ``book`` event publishes bids ascending and asks descending, so
    the raw order is the *worst* price first. Every consumer here wants the
    touch, so the side decides the sort.
    """
    if not isinstance(raw, list):
        return []
    out: list[tuple[float, float]] = []
    for level in raw:
        try:
            price = float(level["price"])
            size = float(level["size"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0.0 < price < 1.0 and size > 0.0:
            out.append((price, size))
    out.sort(key=lambda item: item[0], reverse=(side == "BID"))
    return out


def _with_own_order(
    levels: list[tuple[float, float]], price: float, size: float
) -> list[tuple[float, float]]:
    """The ladder including our virtual order, as the venue would publish it.

    ``QueuePositionTracker.on_book`` assumes the snapshot includes our size
    (``ahead = min(prev, observed - size)``). The tape obviously does not, so
    the replay adds it at the quote price; without it the first later snapshot
    would read the size ahead of us as the whole level and clear it.
    """
    if size <= 0.0:
        return levels
    merged: list[tuple[float, float]] = []
    placed = False
    for level_price, level_size in levels:
        if abs(level_price - price) <= 1e-12:
            merged.append((level_price, level_size + size))
            placed = True
        else:
            merged.append((level_price, level_size))
    if not placed:
        merged.append((price, size))
    return merged


def _as_book(bids: list[tuple[float, float]], asks: list[tuple[float, float]]) -> dict:
    return {
        "bids": [{"price": str(p), "size": str(s)} for p, s in bids],
        "asks": [{"price": str(p), "size": str(s)} for p, s in asks],
    }
