"""Queue value: FIFO replay on a grid of quote prices and sizes."""

from __future__ import annotations

import math
from typing import Any

from polymarketbot.risk.queue_position import QueuePositionTracker
from polymarketbot.strategy.reward.accrual import measured_accrual

from .numeric import _as_book, _quantiles, _with_own_order
from .tape import _mid_at


def replay_queue_value(
    universe: dict[str, dict[str, Any]],
    books: dict[str, Any],
    prints: dict[str, Any],
    series: dict[str, list[tuple[float, float]]],
    trial_horizon_s: float,
    max_trials: int,
) -> dict[str, Any]:
    """Replay the FIFO tracker on a grid of quote prices and sizes."""
    token_to_condition = {
        token: condition_id
        for condition_id, params in universe.items()
        for token in params["tokens"]
    }
    trials: list[dict[str, Any]] = []
    candidates = [
        (asset, snap_index)
        for asset, snaps in books["book_rows"].items()
        if asset in token_to_condition
        for snap_index in range(len(snaps))
    ]
    # Each sampled snapshot produces 3 prices x 3 sizes = 9 trials; the cap is
    # on trials, so the snapshot stride is chosen accordingly.
    target_snapshots = max(1, int(max_trials) // 9)
    stride = max(1, math.ceil(len(candidates) / target_snapshots))

    for asset, snap_index in candidates[::stride]:
        params = universe[token_to_condition[asset]]
        snaps = books["book_rows"][asset]
        ts, bids, asks = snaps[snap_index]
        if not bids or not asks:
            continue
        best_bid_price = bids[0][0]
        best_ask_price = asks[0][0]
        entry_mid = (best_bid_price + best_ask_price) * 0.5
        bid_quote = best_bid_price + params["tick"]
        if bid_quote >= best_ask_price:
            bid_quote = best_bid_price
        price_grid = [
            bid_quote,
            max(params["tick"], bid_quote - params["tick"]),
            max(params["tick"], bid_quote - 2 * params["tick"]),
        ]
        size_grid = [
            params["min_size"],
            params["min_size"] * 2.0,
            params["min_size"] * 5.0,
        ]
        end = ts + trial_horizon_s
        timeline: list[tuple[float, int, Any]] = [
            (snap[0], 0, snap) for snap in snaps if ts < snap[0] <= end
        ]
        timeline += [
            (p[0], 1, p) for p in prints["by_asset"].get(asset, []) if ts < p[0] <= end
        ]
        timeline.sort(key=lambda item: (item[0], item[1]))
        other_leg = [
            token for token in params["tokens"] if token != asset
        ]
        other_snaps = books["book_rows"].get(other_leg[0]) if other_leg else None
        other_book = None
        if other_snaps:
            prior = [snap for snap in other_snaps if snap[0] <= ts]
            if prior:
                other_book = _as_book(prior[-1][1], prior[-1][2])
        for offset_index, price in enumerate(price_grid):
            if not (0.0 < price < 1.0):
                continue
            for size_index, size in enumerate(size_grid):
                tracker = QueuePositionTracker()
                tracker.on_entry(
                    "probe", asset, "BUY", price, size, ts, bids, asks
                )
                filled_at: float | None = None
                for event_ts, kind, payload in timeline:
                    progress = tracker.progress("probe")
                    if kind == 0:
                        tracker.on_book(
                            asset,
                            _with_own_order(payload[1], price, size),
                            payload[2],
                            event_ts,
                        )
                    else:
                        _ts, print_price, print_size, side = payload
                        tracker.on_trade(
                            asset, print_price, print_size, side, event_ts
                        )
                    after = tracker.progress("probe")
                    if (
                        filled_at is None
                        and after is not None
                        and after.filled
                        and (progress is None or not progress.filled)
                    ):
                        filled_at = event_ts
                progress = tracker.progress("probe")
                if progress is None:
                    continue
                if progress.filled and progress.traded_at_level <= progress.initial_ahead:
                    consumed = size
                else:
                    consumed = min(
                        size, max(0.0, progress.traded_at_level - progress.initial_ahead)
                    )
                filled_fraction = consumed / size if size > 0.0 else 0.0
                rest_seconds = (
                    (filled_at - ts) if filled_at is not None else trial_horizon_s
                )
                accrual_usd = 0.0
                accrual_measured = False
                if other_book is not None:
                    share = measured_accrual(
                        pool_usd_per_day=params["rate"],
                        price=price,
                        shares=size,
                        min_size=params["min_size"],
                        max_spread_cents=params["max_spread"],
                        leg_book=_as_book(bids, asks),
                        other_book=other_book,
                        competing=None,
                        books_include_our_order=False,
                    )
                    if share is not None:
                        accrual_usd = share.usd_per_day * max(0.0, rest_seconds) / 86_400.0
                        accrual_measured = True
                markout = 0.0
                markout_measured = False
                if filled_at is not None:
                    midpoint = series.get(asset)
                    m_fill = _mid_at(midpoint, filled_at)
                    m_later = _mid_at(midpoint, filled_at + trial_horizon_s)
                    if m_fill is not None and m_later is not None:
                        # Positive markout is the adverse drift a buy pays.
                        markout = m_fill - m_later
                        markout_measured = True
                entry_edge = entry_mid - price
                per_share = accrual_usd / size + filled_fraction * (entry_edge - markout)
                trials.append(
                    {
                        "asset": asset,
                        "condition_id": token_to_condition[asset],
                        "ts": ts,
                        "price_offset_ticks": offset_index,
                        "size_multiple": size_index + 1,
                        "p_fill": 1.0 if consumed > 0.0 else 0.0,
                        "filled_fraction": filled_fraction,
                        "entry_edge_usd": entry_edge,
                        "accrual_usd_per_share": accrual_usd / size,
                        "rest_seconds": rest_seconds,
                        "markout_usd_per_share": markout,
                        "markout_measured": markout_measured,
                        "accrual_measured": accrual_measured,
                        "value_per_share_usd": per_share,
                        "value_per_share_per_sec": per_share / trial_horizon_s
                        if trial_horizon_s > 0.0
                        else 0.0,
                    }
                )

    complete = [t for t in trials if t["accrual_measured"]]
    values = [t["value_per_share_per_sec"] for t in complete]
    p_fill = sum(t["p_fill"] for t in trials) / len(trials) if trials else 0.0
    by_offset: dict[str, Any] = {}
    for offset in sorted({t["price_offset_ticks"] for t in trials}):
        subset = [t for t in complete if t["price_offset_ticks"] == offset]
        by_offset[str(offset)] = {
            "trials": len(subset),
            "p_fill": (
                sum(t["p_fill"] for t in subset) / len(subset) if subset else 0.0
            ),
            "value_per_share_per_sec": _quantiles(
                [t["value_per_share_per_sec"] for t in subset], (0.5,)
            ),
        }
    by_size: dict[str, Any] = {}
    for multiple in sorted({t["size_multiple"] for t in trials}):
        subset = [t for t in complete if t["size_multiple"] == multiple]
        by_size[str(multiple)] = {
            "trials": len(subset),
            "p_fill": sum(t["p_fill"] for t in subset) / len(subset),
            "value_per_share_per_sec": _quantiles(
                [t["value_per_share_per_sec"] for t in subset], (0.5,)
            ),
        }
    accrual_values = [
        t["accrual_usd_per_share"] / t["rest_seconds"]
        for t in complete
        if t["rest_seconds"] > 0.0
    ]
    return {
        "trials": len(trials),
        "trials_with_accrual": len(complete),
        "trials_filled": sum(1 for t in trials if t["p_fill"] > 0.0),
        "p_fill": p_fill,
        "distribution": _quantiles(values, (0.1, 0.5, 0.9)),
        "reward_accrual_usd_per_share_sec": _quantiles(
            accrual_values, (0.1, 0.5, 0.9)
        ),
        # The raw per-trial accrual rates are what a pooled median needs; the
        # quantile summary above cannot be medianed across partitions.
        "reward_accrual_values": accrual_values,
        "by_price_offset_ticks": by_offset,
        "by_size_multiple": by_size,
        "finding": (
            "queue value is approximately zero per unit time on the complete "
            "value trials"
            if values and abs(sum(values) / len(values)) < 1e-9
            else "queue value is non-zero per unit time; see distribution"
        ),
        "sample": trials[:500],
    }
