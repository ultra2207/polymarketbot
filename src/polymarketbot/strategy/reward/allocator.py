"""Capital allocator for Polymarket liquidity rewards.

Solves the optimal capital allocation across Polymarket reward pools::

    max sum_{i=1}^N P_i * (alpha_i * c_i) / (D_i + alpha_i * c_i)

subject to::

    1. Budget:             sum_i c_i <= usable capital
    2. Activation lot:     c_i >= c_min_i (the quotable 0.01-share lot)
    3. Max active markets: sum_i [c_i > 0] <= K_max (only when a caller sets one)

The solve is the exact KKT water-fill in
:mod:`polymarketbot.strategy.reward.waterfill`: the marginal condition is
inverted in closed form and solved by bisection, so the budget is placed where
its marginal yield is highest, in quotable lots. The linearised MILP is kept
only as an opt-in cross-check (``cross_check_milp``) and never produces the
answer the live path uses.
"""

from __future__ import annotations

import math
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.allocator_candidates import (
    parse_candidates,
    prune_dominated,
)
from polymarketbot.strategy.reward.governor import (
    ContinuousOptimizationGovernor,
    GovernorAction,
)
from polymarketbot.strategy.reward.marginal import (
    _fill_side_of,
    calculate_alpha,
    evaluate_market_payout,
    evaluate_market_total_yield,
    fill_side,
    marginal_payout,
    marginal_total_yield,
)
from polymarketbot.strategy.reward.milp import solve_milp
from polymarketbot.strategy.reward.models import (
    MarketAllocation,
    PortfolioAllocationResult,
)
from polymarketbot.strategy.reward.reserve import (
    ReserveCalibration,
    calculate_endogenous_reserve,
)
from polymarketbot.strategy.reward.waterfill import solve_water_filling

log = get_logger("rewards_allocator")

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
        num_linear_segments: int = 10,
        *,
        cross_check_milp: bool = False,
    ) -> None:
        # ``reserve_pct`` is only consulted when a caller explicitly disables
        # the endogenous reserve; it has no default because a reserve fraction
        # is a capital decision, not a constant. The attribute is only set when
        # a caller supplied one, so a reader that wants a fallback still sees
        # its own default rather than an invented number from here.
        if reserve_pct is not None:
            self.reserve_pct = float(reserve_pct)
        # ``num_linear_segments`` only sizes the optional cross-check; the live
        # solve is exact and has no segments.
        self.num_segments = int(num_linear_segments)
        self.cross_check_milp = bool(cross_check_milp)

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
    ) -> PortfolioAllocationResult:
        """Solve the capital allocation with the exact KKT water-fill.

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
                solver_name="KKT_WATER_FILLING",
            )

        parsed_candidates, unmeasured = parse_candidates(candidates, usable_capital)

        if not parsed_candidates:
            log.info(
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
        parsed_candidates, _shadow_floor = prune_dominated(
            parsed_candidates, usable_capital
        )

        # The exact KKT water-fill is the solve. It inverts the marginal
        # condition in closed form, so a dollar lands where its marginal yield
        # is highest instead of in a linearisation block, and every slice is a
        # quotable 0.01-share lot inside the budget.
        result = self._solve_water_filling(
            parsed_candidates,
            bankroll_usd,
            usable_capital,
            cash_reserve,
            max_active_markets=max_active_markets,
        )
        if self.cross_check_milp:
            self._cross_check_milp(
                parsed_candidates,
                usable_capital,
                max_active_markets,
                result,
            )
        return result

    def _cross_check_milp(
        self,
        parsed_candidates: list[dict[str, Any]],
        usable_capital: float,
        max_active_markets: int | None,
        result: PortfolioAllocationResult,
    ) -> None:
        """Compare the exact solve with the optional linearised MILP.

        The linearisation is a cross-check, never the answer: a coarse secant
        grid prices every dollar in a block at the block's average marginal.
        The comparison is logged with both books' total expected yield so a
        divergence is visible instead of silent.
        """
        try:
            funded = solve_milp(
                parsed_candidates,
                usable_capital,
                self.num_segments,
                max_active_markets,
            )
        except Exception as exc:  # noqa: BLE001 - a cross-check cannot fail the solve
            log.warning(f"allocator: MILP cross-check unavailable ({exc})")
            return
        if funded is None:
            return

        def book_yield(pairs: list[tuple[dict[str, Any], float]]) -> float:
            total = 0.0
            for market, cap in pairs:
                yield_usd = evaluate_market_total_yield(
                    cap,
                    market["P"],
                    market["D"],
                    market["alpha"],
                    *_fill_side_of(market),
                    reward_floor_capital=float(market.get("c_reward") or 0.0),
                )
                total += float(yield_usd or 0.0)
            return total

        kkt_yield = sum(
            allocation.expected_total_yield_usd_per_day
            for allocation in result.allocations
        )
        milp_total = sum(cap for _m, cap in funded)
        log.info(
            "allocator: MILP cross-check: KKT "
            f"${result.total_allocated:.2f}/{result.active_markets_count} markets "
            f"-> ${kkt_yield:.4f}/day vs MILP "
            f"${milp_total:.2f}/{len(funded)} markets -> ${book_yield(funded):.4f}/day"
        )

    def _solve_water_filling(
        self,
        parsed_candidates: list[dict[str, Any]],
        bankroll_usd: float,
        usable_capital: float,
        cash_reserve: float,
        *,
        max_active_markets: int | None = None,
    ) -> PortfolioAllocationResult:
        """Delegate to the exact KKT water-filling solver."""
        return solve_water_filling(
            parsed_candidates,
            bankroll_usd,
            usable_capital,
            cash_reserve,
            max_active_markets=max_active_markets,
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