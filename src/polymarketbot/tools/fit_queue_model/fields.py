"""Per-asset flow fields measured from tape: volatility, cancels, touch rate."""

from __future__ import annotations

import itertools
import math
from typing import Any

from .config import BUCKET_SECONDS, YEAR_SECONDS
from .numeric import _ewma

def measure_volatility(series: dict[str, list[tuple[float, float]]]) -> dict[str, Any]:
    """Pooled realised variance of mid log returns per second, annualised 24/7."""
    weighted = 0.0
    elapsed = 0.0
    returns = 0
    assets = 0
    for points in series.values():
        if len(points) < 2:
            continue
        assets += 1
        for (t0, m0), (t1, m1) in itertools.pairwise(points):
            dt = t1 - t0
            if dt <= 0.0 or m0 <= 0.0 or m1 <= 0.0:
                continue
            r = math.log(m1 / m0)
            weighted += r * r
            elapsed += dt
            returns += 1
    if elapsed <= 0.0 or returns < 2:
        return {"value": None, "returns": returns, "assets": assets, "seconds": elapsed}
    var_per_second = weighted / elapsed
    return {
        "value": math.sqrt(var_per_second * YEAR_SECONDS),
        "variance_per_second": var_per_second,
        "returns": returns,
        "assets": assets,
        "seconds": elapsed,
    }


def measure_cancellations(
    books: dict[str, Any], prints: dict[str, Any]
) -> dict[str, Any]:
    """Cancelled shares between book snapshots, net of prints, per depth per s."""
    total_cancelled = 0.0
    total_depth_seconds = 0.0
    intervals = 0
    for asset, snaps in books["book_rows"].items():
        asset_prints = prints["by_asset"].get(asset)
        for (t0, bids0, asks0), (t1, bids1, asks1) in itertools.pairwise(snaps):
            dt = t1 - t0
            if dt <= 0.0:
                continue
            prev = {("B", p): s for p, s in bids0}
            prev.update({("A", p): s for p, s in asks0})
            cur = {("B", p): s for p, s in bids1}
            cur.update({("A", p): s for p, s in asks1})
            depth = sum(prev.values()) / len(prev) if prev else 0.0
            if depth <= 0.0:
                continue
            removed = 0.0
            for key, size in prev.items():
                after = cur.get(key, 0.0)
                if after < size:
                    removed += size - after
            if removed > 0.0 and asset_prints:
                printed = sum(
                    size
                    for ts, price, size, _side in asset_prints
                    if t0 < ts <= t1
                    and any(
                        abs(price - key[1]) <= 1e-9
                        for key in prev
                    )
                )
                removed = max(0.0, removed - printed)
            total_cancelled += removed
            total_depth_seconds += depth * dt
            intervals += 1
    intensity = (
        total_cancelled / total_depth_seconds if total_depth_seconds > 0.0 else None
    )
    return {
        "value": intensity,
        "cancelled_shares": total_cancelled,
        "depth_seconds": total_depth_seconds,
        "intervals": intervals,
        "assets": len(books["book_rows"]),
    }


def measure_touch_rate(
    books: dict[str, Any], prints: dict[str, Any]
) -> dict[str, Any]:
    """Shares printed at the touch per second per active asset, EWMA over buckets."""
    touch_volume: dict[int, float] = {}
    touch_prints = 0
    used_prints = 0
    for asset, rows_ in prints["by_asset"].items():
        quotes = books["quote_rows"].get(asset)
        if not quotes:
            continue
        for ts, price, size, _side in rows_:
            quote = None
            lo, hi = 0, len(quotes)
            while lo < hi:
                middle = (lo + hi) // 2
                if quotes[middle][0] <= ts:
                    lo = middle + 1
                else:
                    hi = middle
            if lo:
                quote = quotes[lo - 1]
            if quote is None:
                continue
            used_prints += 1
            _, bid, ask = quote
            at_touch = (
                abs(price - bid) <= 1e-9
                or abs(price - ask) <= 1e-9
            )
            if not at_touch:
                continue
            touch_prints += 1
            bucket = int(ts // BUCKET_SECONDS)
            touch_volume[bucket] = touch_volume.get(bucket, 0.0) + size
    active: dict[int, set[str]] = {}
    for asset, rows_ in books["quote_rows"].items():
        for ts, _bid, _ask in rows_:
            active.setdefault(int(ts // BUCKET_SECONDS), set()).add(asset)
    buckets = sorted(set(touch_volume) | set(active))
    series: list[float] = []
    touch_shares = 0.0
    active_asset_seconds = 0.0
    for bucket in buckets:
        assets_active = len(active.get(bucket, ()))
        if assets_active <= 0:
            continue
        touch_shares += touch_volume.get(bucket, 0.0)
        active_asset_seconds += assets_active * BUCKET_SECONDS
        series.append(touch_volume.get(bucket, 0.0) / (assets_active * BUCKET_SECONDS))
    value = _ewma(series)
    return {
        "value": value,
        "buckets": len(series),
        "touch_prints": touch_prints,
        "prints_with_a_quote": used_prints,
        "prints": sum(len(v) for v in prints["by_asset"].values()),
        # The two totals behind the EWMA: a pooled rate is
        # sum(touch_shares) / sum(active_asset_seconds), never a mean of the
        # per-partition EWMAs.
        "touch_shares": touch_shares,
        "active_asset_seconds": active_asset_seconds,
    }
