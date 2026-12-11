"""Capital hurdle: the best alternative reward yield net of measured costs."""

from __future__ import annotations

import math
from typing import Any

from polymarketbot.strategy.reward.accrual import measured_accrual

from .artifacts import _load_json
from .config import FILL_HORIZON, MARKOUT
from .numeric import _as_book, _quantiles


def _nearest_cell(cells: list[dict], tick: float, horizon: float, min_flow: float | None = None) -> dict | None:
    candidates = [
        cell
        for cell in cells
        if cell.get("horizon_s") is not None
        and (min_flow is None or cell.get("min_flow_shares") is not None)
    ]
    if not candidates:
        return None

    def distance(cell: dict) -> tuple[float, float, float]:
        d_tick = abs(math.log(max(1e-9, float(cell.get("tick") or 1e-9)) / max(1e-9, tick)))
        d_h = abs(float(cell["horizon_s"]) - horizon)
        d_flow = (
            0.0
            if min_flow is None
            else abs(math.log(max(1e-9, float(cell.get("min_flow_shares") or 1e-9)) / max(1e-9, min_flow)))
        )
        return (d_h, d_tick, d_flow)

    return min(candidates, key=distance)


def measure_capital_hurdle(
    universe: dict[str, dict[str, Any]],
    books: dict[str, Any],
    max_markets: int,
    trial_horizon_s: float,
) -> dict[str, Any]:
    """Best alternative reward yield per dollar, net of measured fill costs.

    Every pool is measured at one common capital so the pools are comparable:
    the largest venue-minimum notional in the sample. That is the amount needed
    to qualify in the most demanding pool, so every sampled pool is deployable
    at that capital. Measuring each pool at *its own* minimum instead made a
    $6.40 minimum lot earning $2.27/day report a 12,700 %/yr opportunity cost,
    which no larger allocation can reproduce: the pool pays at most its daily
    rate whatever the capital, so the per-dollar yield must be computed at one
    deployable scale.
    """
    markout_payload = _load_json(MARKOUT) or {}
    fill_payload = _load_json(FILL_HORIZON) or {}
    markout_cells = markout_payload.get("cells") or []
    fill_cells = fill_payload.get("cells") or []

    priced: list[dict[str, Any]] = []
    stride = max(1, len(universe) // max(1, max_markets))
    for index, (condition_id, params) in enumerate(universe.items()):
        if index % stride:
            continue
        legs = [books["book_rows"].get(token) for token in params["tokens"]]
        if not all(legs):
            continue
        # Align the two legs: take the latest snapshot of one leg and the last
        # snapshot of the other at or before it. Snapshot lists are sorted.
        anchor_ts = legs[0][-1][0]
        prior_other = [snap for snap in legs[1] if snap[0] <= anchor_ts]
        if not prior_other:
            anchor_ts = legs[1][-1][0]
            prior_self = [snap for snap in legs[0] if snap[0] <= anchor_ts]
            if not prior_self:
                continue
            last = [prior_self[-1], legs[1][-1]]
        else:
            last = [legs[0][-1], prior_other[-1]]
        bids = [row[1] for row in last]
        asks = [row[2] for row in last]
        mids = []
        for bid_levels, ask_levels in zip(bids, asks, strict=True):
            if bid_levels and ask_levels and bid_levels[0][0] < ask_levels[0][0]:
                mids.append((bid_levels[0][0] + ask_levels[0][0]) * 0.5)
            else:
                mids.append(None)
        if any(m is None for m in mids):
            continue
        leg = 0 if mids[0] <= mids[1] else 1
        quote = (bids[leg][0][0] if bids[leg] else 0.0) + params["tick"]
        ask = asks[leg][0][0] if asks[leg] else 0.0
        if not (0.0 < quote < ask):
            quote = bids[leg][0][0] if bids[leg] else 0.0
        if not (0.0 < quote < 1.0):
            continue
        priced.append(
            {
                "condition_id": condition_id,
                "quote": quote,
                "params": params,
                "leg_book": _as_book(bids[leg], asks[leg]),
                "other_book": _as_book(bids[1 - leg], asks[1 - leg]),
                "minimum_notional": params["min_size"] * quote,
            }
        )
    if not priced:
        return {
            "value": None,
            "markets": 0,
            "common_capital_usd": 0.0,
            "distribution": {},
            "net_basis": None,
            "best_market": None,
            "market_yields": [],
        }
    common_capital = max(row["minimum_notional"] for row in priced)
    markets: list[dict[str, Any]] = []
    for row in priced:
        params = row["params"]
        quote = row["quote"]
        # Every pool is quoted at the same capital; shares are therefore the
        # participant's score-driving quantity and are >= the venue minimum.
        shares = common_capital / quote
        share = measured_accrual(
            pool_usd_per_day=params["rate"],
            price=quote,
            shares=shares,
            min_size=params["min_size"],
            max_spread_cents=params["max_spread"],
            leg_book=row["leg_book"],
            other_book=row["other_book"],
            competing=None,
            books_include_our_order=False,
        )
        if share is None:
            continue
        gross = share.usd_per_day
        gross_annual = gross / common_capital * 365.25
        net_annual = gross_annual
        cost_per_day = 0.0
        basis = "gross (no measured markout/fill cell for this market)"
        markout_cell = _nearest_cell(markout_cells, params["tick"], trial_horizon_s)
        fill_cell = _nearest_cell(
            fill_cells, params["tick"], trial_horizon_s, min_flow=params["min_size"]
        )
        if markout_cell is not None and fill_cell is not None:
            p_fill = float(fill_cell.get("p_fill") or 0.0)
            horizon = float(fill_cell["horizon_s"])
            fills_per_day = p_fill * 86_400.0 / horizon if horizon > 0.0 else 0.0
            cost_per_day = (
                float(markout_cell.get("mean_markout_usd_per_share") or 0.0)
                * shares
                * fills_per_day
            )
            net_annual = (gross - cost_per_day) / common_capital * 365.25
            basis = (
                f"gross - markout({markout_cell['horizon_s']:.0f}s, "
                f"tick {markout_cell['tick']}) x p_fill({p_fill:.4g} @ {horizon:.0f}s)"
            )
        markets.append(
            {
                "condition_id": row["condition_id"],
                "quote": quote,
                "capital": common_capital,
                "gross_usd_per_day": gross,
                "cost_usd_per_day": cost_per_day,
                "share": share.share,
                "net_annualized": net_annual,
                "basis": basis,
                "competing_score": share.competing_score,
            }
        )
    best = max(markets, key=lambda m: m["net_annualized"], default=None)
    values = [m["net_annualized"] for m in markets]
    distribution = _quantiles(values, (0.1, 0.5, 0.9))
    # The opportunity cost is the 90th percentile of measured pool yields, the
    # explicit target stated once in the artifact. The maximum is a single
    # empty pool and is an extreme-value statistic over 1,300 noisy estimates;
    # the median is negative. The p90 is the measured yield a dollar can
    # actually expect to find among the best pools and is reported with the
    # full distribution so the choice is auditable.
    value = distribution.get("p90")
    if value is not None and value < 0.0:
        # A negative opportunity cost is not a valid hurdle. Refuse rather
        # than clamp it to zero: the pool sample priced no positive
        # alternative, which is missing evidence, not a zero.
        value = None
    return {
        "value": value,
        "target_quantile": 0.9,
        "best_market": best,
        "markets": len(markets),
        "common_capital_usd": common_capital,
        "distribution": distribution,
        "net_basis": best["basis"] if best else None,
        "market_yields": markets,
        "sample_markets": markets[:20],
        "top_markets": sorted(
            markets, key=lambda m: m["net_annualized"], reverse=True
        )[:10],
    }
