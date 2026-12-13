"""Capital allocator for Polymarket liquidity rewards.

Solves the optimal capital allocation across Polymarket reward pools::

    max sum_{i=1}^N P_i * (alpha_i * c_i) / (D_i + alpha_i * c_i)

subject to::

    1. Budget:             sum_i c_i <= usable capital
    2. Activation lot:     c_i >= c_min_i (the quotable 0.01-share lot)
    3. Max active markets: sum_i [c_i > 0] <= K_max (only when a caller sets one)

The solve is the joint (market x tightness x activation) MILP in
:mod:`polymarketbot.strategy.reward.milp` (OR-Tools SCIP): binaries choose
activation and quote-distance tier, log-spaced secant segments price the
concave curves, the $1/day reward floor is a per-tier constraint, and the
tier Lagrangian dual bound certifies the result every solve.
"""

from __future__ import annotations

import math
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.allocator_candidates import (
    SHARE_GRID,
    integer_slice_capital,
    parse_candidates,
)
from polymarketbot.strategy.reward.governor import (
    ContinuousOptimizationGovernor,
    GovernorAction,
)
from polymarketbot.strategy.reward.marginal import (
    _fill_side_of,
    allocation_for_capital,
    calculate_alpha,
    evaluate_market_payout,
    evaluate_market_total_yield,
    fill_side,
    marginal_payout,
    marginal_total_yield,
)
from polymarketbot.strategy.reward.milp import solve_milp_joint
from polymarketbot.strategy.reward.models import (
    MarketAllocation,
    PortfolioAllocationResult,
)
from polymarketbot.strategy.reward.reserve import (
    ReserveCalibration,
    calculate_endogenous_reserve,
)

log = get_logger("rewards_allocator")

# Process-wide Path B force (operator --max-lr-path-b), set by the runner at
# startup. Consulted inside optimize_allocation_milp so EVERY call site
# (portfolio solve, startup planner, governor, decision) honors the flag;
# per-call ctx threading missed the startup planner (2026-12-13: a flag run
# still emitted a full MILP cert during resolve_and_build_portfolio).
_FORCE_MAX_LR_PATH_B: bool = False


def set_force_max_lr_path_b(enabled: bool) -> None:
    global _FORCE_MAX_LR_PATH_B
    _FORCE_MAX_LR_PATH_B = bool(enabled)


# Operator policy: the minimum liquid cushion is 5% of the bankroll. Above it
# the optimizer decides how much to deploy; a liquidity-rewards objective
# deploys the other 95% unless a market's marginal yield is below the hurdle.
MIN_RESERVE_PCT = 0.05

__all__ = [
    "ContinuousOptimizationGovernor",
    "GovernorAction",
    "LiquidityRewardsAllocator",
    "MarketAllocation",
    "PortfolioAllocationResult",
    "calculate_endogenous_reserve",
]


class LiquidityRewardsAllocator:
    """Mathematical optimizer allocating capital across Polymarket reward pools."""

    def __init__(
        self,
        reserve_pct: float | None = None,
        num_linear_segments: int = 20,
    ) -> None:
        # ``reserve_pct`` is only consulted when a caller explicitly disables
        # the endogenous reserve; it has no default because a reserve fraction
        # is a capital decision, not a constant. The attribute is only set when
        # a caller supplied one, so a reader that wants a fallback still sees
        # its own default rather than an invented number from here.
        if reserve_pct is not None:
            self.reserve_pct = float(reserve_pct)
        # ``num_linear_segments`` sizes the secant PWL per tier curve.
        self.num_segments = int(num_linear_segments)

    def calculate_alpha(self, max_spread_cents: float, spread_offset_cents: float) -> float:
        """Delegate to the module-level marginal maths."""
        return calculate_alpha(max_spread_cents, spread_offset_cents)

    def evaluate_market_payout(
        self,
        capital: float,
        daily_pool: float | None,
        competing_score: float | None,
        alpha: float,
    ) -> float | None:
        """Delegate to the module-level marginal maths."""
        return evaluate_market_payout(capital, daily_pool, competing_score, alpha)

    def marginal_payout(self, capital: float, daily_pool: float,
                        competing_score: float, alpha: float) -> float:
        """Delegate to the module-level marginal maths."""
        return marginal_payout(capital, daily_pool, competing_score, alpha)

    def evaluate_market_total_yield(
        self,
        capital: float,
        daily_pool: float | None,
        competing_score: float | None,
        alpha: float,
        stay_fraction: float,
        fill_yield_usd_per_usd_per_day: float,
    ) -> float | None:
        """Delegate to the module-level marginal maths."""
        return evaluate_market_total_yield(
            capital,
            daily_pool,
            competing_score,
            alpha,
            stay_fraction,
            fill_yield_usd_per_usd_per_day,
        )

    def marginal_total_yield(
        self,
        capital: float,
        daily_pool: float,
        competing_score: float,
        alpha: float,
        stay_fraction: float,
        fill_yield_usd_per_usd_per_day: float,
    ) -> float:
        """Delegate to the module-level marginal maths."""
        return marginal_total_yield(
            capital,
            daily_pool,
            competing_score,
            alpha,
            stay_fraction,
            fill_yield_usd_per_usd_per_day,
        )

    @staticmethod
    def _fill_side(cand: dict[str, Any]) -> tuple[float, float] | None:
        """Delegate to the module-level marginal maths."""
        return fill_side(cand)

    def optimize_allocation_milp(
        self,
        candidates: list[dict[str, Any]],
        bankroll_usd: float | None = None,
        max_active_markets: int | None = None,
        use_endogenous_reserve: bool = True,
        exact_reserve_override: float | None = None,
        time_limit_ms: int = 60_000,
        force_max_lr_path_b: bool = False,
    ) -> PortfolioAllocationResult:
        """Solve the joint allocation/tightness/activation MILP (OR-Tools SCIP).

        ``bankroll_usd`` is required. There is no default: a bankroll is a
        measured account value, and every allocation this returns is a fraction
        of it, so a forgotten argument must refuse rather than size positions
        against an assumed $150.
        """
        if bankroll_usd is None:
            raise ValueError(
                "bankroll_usd is required: the allocator has no bankroll default "
                "and will not size positions against an assumed one"
            )
        bankroll_usd = float(bankroll_usd)
        if not math.isfinite(bankroll_usd):
            raise ValueError(f"bankroll_usd must be finite, got {bankroll_usd!r}")
        if exact_reserve_override is not None:
            cash_reserve = round(exact_reserve_override, 2)
            usable_capital = max(0.0, round(bankroll_usd - cash_reserve, 2))
        elif use_endogenous_reserve:
            # Operator policy: hold at least 5% liquid. Above that floor the
            # optimizer decides; a liquidity-rewards objective leaves almost
            # none of the remaining 95% idle. The old one-activation-lot
            # reserve held 37-57% of a $40-$100 bankroll, which the measured
            # $0.1-2/share/day queue value does not justify.
            init_reserve = round(MIN_RESERVE_PCT * bankroll_usd, 2)
            usable_capital = max(0.0, bankroll_usd - init_reserve)
            cash_reserve = init_reserve
        else:
            reserve_pct = getattr(self, "reserve_pct", None)
            if reserve_pct is None:
                raise ValueError(
                    "use_endogenous_reserve=False requires an explicit reserve_pct: "
                    "a reserve fraction is a capital decision, not a default."
                )
            usable_capital = bankroll_usd * (1.0 - reserve_pct)
            cash_reserve = bankroll_usd * reserve_pct

        if usable_capital <= 0.0 or not candidates:
            return PortfolioAllocationResult(
                bankroll_usd=bankroll_usd,
                usable_capital=usable_capital,
                cash_reserve=cash_reserve,
                total_allocated=0.0,
                total_daily_payout=0.0,
                total_monthly_payout=0.0,
                portfolio_daily_roi_pct=0.0,
                portfolio_monthly_roi_pct=0.0,
                active_markets_count=0,
                allocations=[],
                solver_name="MILP_SCIP",
            )

        parsed_candidates, unmeasured = parse_candidates(candidates, usable_capital)

        if not parsed_candidates:
            log.log("NOTIFY", 
                f"allocator: no viable candidate inside ${usable_capital:.2f} usable capital "
                f"({len(candidates)} candidates, {unmeasured} refused with an unmeasured pool or competing score)"
            )
            return PortfolioAllocationResult(
                bankroll_usd=bankroll_usd,
                usable_capital=usable_capital,
                cash_reserve=cash_reserve,
                total_allocated=0.0,
                total_daily_payout=0.0,
                total_monthly_payout=0.0,
                portfolio_daily_roi_pct=0.0,
                portfolio_monthly_roi_pct=0.0,
                active_markets_count=0,
                allocations=[],
                solver_name="NO_VIABLE_MARKETS",
            )
        if force_max_lr_path_b or _FORCE_MAX_LR_PATH_B:
            # Operator Path B (--max-lr-path-b): skip the risk-aware MILP
            # entirely and allocate purely for maximum LR payout.
            return self._solve_max_lr_path_b(
                parsed_candidates,
                bankroll_usd,
                usable_capital,
                cash_reserve,
                max_active_markets=max_active_markets,
            )
        # The joint MILP is the solve: activation, capital, and tightness
        # tier are decided together against the exact concave tier curves
        # (secant-PWL), with the $1 reward floor as a per-tier constraint.
        # No dominance prune: SCIP handles the full parsed set, and the
        # tier dual bound certifies the result every solve.
        result = self._solve_milp_primary(
            parsed_candidates,
            bankroll_usd,
            usable_capital,
            cash_reserve,
            max_active_markets=max_active_markets,
            time_limit_ms=time_limit_ms,
        )
        if result.allocations:
            return result
        # Path B (operator direction 2026-12-13): when the risk-aware MILP
        # funds nothing, allocate purely for maximum liquidity-reward
        # payout with ZERO risk consideration (no fill side, no stay, no
        # entry cost, no payout floor). Loud by design: this path runs
        # only on an empty primary result and says so at NOTIFY level.
        fallback = self._solve_max_lr_path_b(
            parsed_candidates,
            bankroll_usd,
            usable_capital,
            cash_reserve,
            max_active_markets=max_active_markets,
        )
        return fallback if fallback.allocations else result

    def _solve_max_lr_path_b(
        self,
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


    def _solve_milp_primary(
        self,
        parsed_candidates: list[dict[str, Any]],
        bankroll_usd: float,
        usable_capital: float,
        cash_reserve: float,
        *,
        max_active_markets: int | None = None,
        time_limit_ms: int = 60_000,
    ) -> PortfolioAllocationResult:
        """Delegate to the joint OR-Tools MILP solve and build the statement."""
        sol = solve_milp_joint(
            parsed_candidates,
            usable_capital,
            max_active_markets,
            num_segments=self.num_segments,
            time_limit_ms=time_limit_ms,
        )
        if sol is None:
            log.error("allocator: MILP solve returned no solution; funding nothing this solve")
            return PortfolioAllocationResult(
                bankroll_usd=bankroll_usd,
                usable_capital=usable_capital,
                cash_reserve=cash_reserve,
                total_allocated=0.0,
                total_daily_payout=0.0,
                total_monthly_payout=0.0,
                portfolio_daily_roi_pct=0.0,
                portfolio_monthly_roi_pct=0.0,
                active_markets_count=0,
                allocations=[],
                solver_name="MILP_FAILED",
            )
        allocations: list[MarketAllocation] = []
        total_allocated = 0.0
        total_payout = 0.0
        for market, cap_x, tier in sol.pairs:
            m2 = dict(market)
            if tier is not None:
                lot_t = float(tier["lot_capital_usd"])
                m2["alpha"] = float(tier["alpha"])
                m2["fill_flow"] = float(tier["fill_flow_usd_per_day"])
                m2["fill_side"] = (
                    float(tier["stay_fraction"]),
                    float(tier["fill_flow_usd_per_day"]) / lot_t if lot_t > 0.0 else 0.0,
                )
                m2["capital_per_share"] = float(tier["pair_cost"])
                cand = market.get("cand")
                if isinstance(cand, dict):
                    cand["tightness_k_ticks"] = int(tier["k_ticks"])
                    cand["tightness_spread_offset_cents"] = float(tier["spread_offset_cents"])
                    cand["spread_offset_cents"] = float(tier["spread_offset_cents"])
            value, shares = integer_slice_capital(m2, float(cap_x))
            if shares <= 0.0 or value <= 0.0:
                continue
            cap = round(float(value), 2)
            if cap <= 0.0:
                continue
            priced = allocation_for_capital(m2, cap)
            if priced is None:
                continue
            allocation, payout = priced
            allocation.quote_size = float(shares)
            allocations.append(allocation)
            _stay, _fy = _fill_side_of(m2)
            _cand = market.get("cand") if isinstance(market.get("cand"), dict) else {}
            log.info(
                f"[SOLVER INPUT] {str(_cand.get('condition_id') or market.get('condition_id') or '')[:12]} "
                f"pool_cal=${float(m2.get('P') or 0.0):.2f}/d D={float(m2.get('D') or 0.0):.4f} "
                f"alpha={float(m2.get('alpha') or 0.0):.4f} stay={_stay:.3f} "
                f"fill_flow=${float(m2.get('fill_flow') or 0.0):.2f}/d cap=${cap:.2f} "
                f"tier_k={tier.get('k_ticks') if tier else '-'} venue={bool(_cand.get('_venue_epoch_priced'))}"
            )
            total_allocated += cap
            total_payout += payout
        idle = float(usable_capital) - total_allocated
        if idle > SHARE_GRID:
            # NOTIFY only when nothing deployed despite parsed candidates
            # (the error case); a stranded remainder after a real
            # deployment is routine file detail.
            log.log(
                "INFO" if allocations else "NOTIFY",
                f"allocator: MILP left ${idle:.2f} of the ${usable_capital:.2f} budget "
                "undeployed: no activation lot or share notch fits the remainder"
            )
        allocations.sort(key=lambda a: a.expected_total_yield_usd_per_day, reverse=True)
        daily_roi = (total_payout / total_allocated) * 100.0 if total_allocated > 0 else 0.0
        return PortfolioAllocationResult(
            bankroll_usd=round(bankroll_usd, 2),
            usable_capital=round(usable_capital, 2),
            cash_reserve=round(cash_reserve, 2),
            total_allocated=round(total_allocated, 2),
            total_daily_payout=round(total_payout, 2),
            total_monthly_payout=round(total_payout * 30.0, 2),
            portfolio_daily_roi_pct=round(daily_roi, 2),
            portfolio_monthly_roi_pct=round(daily_roi * 30.0, 2),
            active_markets_count=len(allocations),
            allocations=allocations,
            solver_name="MILP_SCIP",
            shadow_yield_floor_usd_per_usd_per_day=sol.lam if sol.lam > 0.0 else None,
        )

    def calculate_endogenous_reserve(
        self,
        allocations: list[dict[str, Any]],
        bankroll_usd: float,
        *,
        calibration: ReserveCalibration | None = None,
    ) -> float:
        """Delegate to module-level calculate_endogenous_reserve."""
        return calculate_endogenous_reserve(
            allocations=allocations,
            bankroll_usd=bankroll_usd,
            calibration=calibration,
        )