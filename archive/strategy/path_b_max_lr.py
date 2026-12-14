"""ARCHIVED 2026-12-13: Path B pure max-LR greedy allocator.

Retired by operator direction: when the risk-aware KKT primary funded
nothing, this fallback allocated purely for maximum liquidity-reward
payout with ZERO risk consideration (no fill side, no stay, no entry
cost, no payout floor) — measured 2026-12-13 funding a market at a
predicted $0.54/day pure-LR that the primary had correctly refused on
the $1/day floor. The live allocator (`allocator.py`) no longer imports
or calls this; an empty primary now funds nothing this pass and the
portfolio retains its prior book. Kept for reference only — nothing here
is importable by a running process (see archive/README.md).
"""

from __future__ import annotations

import math
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.allocator_candidates import integer_slice_capital
from polymarketbot.strategy.reward.marginal import allocation_for_capital
from polymarketbot.strategy.reward.models import (
    MarketAllocation,
    PortfolioAllocationResult,
)

log = get_logger("rewards_allocator")


def solve_max_lr_path_b(
    parsed_candidates: list[dict[str, Any]],
    bankroll_usd: float,
    usable_capital: float,
    cash_reserve: float,
    *,
    max_active_markets: int | None = None,
) -> PortfolioAllocationResult:
    """Path B: greedy pure-LR waterfill over new candidates only.

    Objective per market is exactly ``P * alpha * x / (D + alpha * x)``
    (calibrated pool, modelled share) — fill flow, stay fraction,
    entry costs and the $1/day payout floor contribute nothing.
    Already-active slots are untouched (their capital already sits
    outside this solve's usable budget accounting in growth passes).
    Activation order is LR density at the lot (handles D=0, where the
    whole pool lands at activation); distribution among activated
    markets is exact marginal waterfill by lambda bisection.
    """

    def _lr(m: dict[str, Any], x: float) -> float:
        denom = float(m["D"]) + float(m["alpha"]) * x
        return float(m["P"]) * float(m["alpha"]) * x / denom if denom > 0.0 and x > 0.0 else 0.0

    fresh = [
        m
        for m in parsed_candidates
        if not m.get("already_active") and float(m.get("c_min") or 0.0) > 0.0
    ]
    ranked = sorted(
        fresh,
        key=lambda m: _lr(m, float(m["c_min"])) / float(m["c_min"]),
        reverse=True,
    )
    activated: list[dict[str, Any]] = []
    committed = 0.0
    for m in ranked:
        if max_active_markets is not None and max_active_markets > 0 and len(activated) >= int(max_active_markets):
            break
        cmin = float(m["c_min"])
        if committed + cmin > usable_capital + 1e-9:
            continue
        activated.append(m)
        committed += cmin
    allocations: list[MarketAllocation] = []
    total_allocated = 0.0
    total_payout = 0.0
    if activated:
        def _x_at(lam: float, m: dict[str, Any]) -> float:
            if lam <= 0.0:
                return float(m["c_max"])
            x = (
                math.sqrt(max(float(m["P"]) * float(m["alpha"]) * float(m["D"]) / lam, 0.0))
                - float(m["D"])
            ) / float(m["alpha"])
            return min(max(x, float(m["c_min"])), float(m["c_max"]))

        _hi = 0.0
        for m in activated:
            _d0 = float(m["D"]) + float(m["alpha"]) * float(m["c_min"])
            if _d0 > 0.0:
                _hi = max(
                    _hi,
                    float(m["P"]) * float(m["alpha"]) * float(m["D"]) / (_d0 * _d0),
                )
        _lo_lam = 0.0
        for _ in range(80):
            _mid = 0.5 * (_lo_lam + _hi)
            _tot = sum(_x_at(_mid, m) for m in activated)
            if _tot > usable_capital:
                _lo_lam = _mid
            else:
                _hi = _mid
        _lam = 0.5 * (_lo_lam + _hi)
        for m in activated:
            x = _x_at(_lam, m)
            m2 = dict(m)
            m2["fill_flow"] = 0.0
            m2["fill_side"] = (1.0, 0.0)
            value, shares = integer_slice_capital(m2, float(x))
            if shares <= 0.0 or value <= 0.0:
                continue
            priced = allocation_for_capital(m2, float(value))
            if priced is None:
                continue
            allocation, payout = priced
            allocation.quote_size = float(shares)
            allocations.append(allocation)
            total_allocated += float(value)
            total_payout += float(payout)
    allocations.sort(key=lambda a: a.expected_total_yield_usd_per_day, reverse=True)
    log.log(
        "NOTIFY",
        f"allocator: PATH B max-LR fallback (risk ignored): "
        f"funded {len(allocations)} market(s), ${total_allocated:.2f} allocated, "
        f"predicted pure-LR ${total_payout:.2f}/day",
    )
    daily_roi = (total_payout / total_allocated) * 100.0 if total_allocated > 0 else 0.0
    return PortfolioAllocationResult(
        bankroll_usd=round(float(bankroll_usd), 2),
        usable_capital=round(float(usable_capital), 2),
        cash_reserve=round(float(cash_reserve), 2),
        total_allocated=round(total_allocated, 2),
        total_daily_payout=round(total_payout, 2),
        total_monthly_payout=round(total_payout * 30.0, 2),
        portfolio_daily_roi_pct=round(daily_roi, 4),
        portfolio_monthly_roi_pct=round(daily_roi * 30.0, 2),
        active_markets_count=len(allocations),
        allocations=allocations,
        solver_name="MAX_LR_PATH_B",
    )
