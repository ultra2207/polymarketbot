"""Production-Grade MINLP / MILP Capital Allocator for Polymarket Liquidity Rewards.

Formulates and solves the optimal capital allocation across Polymarket reward pools:
    max sum_{i=1}^N P_i * (alpha_i * c_i) / (D_i + alpha_i * c_i)

Subject to:
    1. Budget Constraint:        sum_i c_i <= Bankroll * (1 - reserve_pct)
    2. Minimum Order Size:       c_i >= min_size_i * x_i
    3. Max Active Markets:       sum_i x_i <= K_max
    4. Binary Market Activation: c_i <= M_usable * x_i,  x_i in {0, 1}
    5. Aggregate Daily Floor:    sum_i R_i(c_i) >= $1.00/day wallet-wide (when enabled)

Features:
- Google OR-Tools SCIP/CBC solver with piece-wise linear concave secants (SOS2-free).
- Closed-form KKT Water-Filling fallback solver (< 1 ms latency).
- Wallet-aggregate $1.00 daily payout floor (never per-market by default).
"""

from __future__ import annotations

import math
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.allocator_candidates import (
    parse_candidates,
    prune_dominated,
    quotable_shares,
    reconcile_integer_capital,
)
from polymarketbot.strategy.reward.governor import (
    ContinuousOptimizationGovernor,
    GovernorAction,
)
from polymarketbot.strategy.reward.marginal import (
    PROTOCOL_MIN_DAILY_PAYOUT_USD,
    _fill_side_of,
    allocation_for_capital,
    calculate_alpha,
    calculate_min_floor_capital,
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
    "PROTOCOL_MIN_DAILY_PAYOUT_USD",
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
    ) -> None:
        # ``reserve_pct`` is only consulted when a caller explicitly disables
        # the endogenous reserve; it has no default because a reserve fraction
        # is a capital decision, not a constant. The attribute is only set when
        # a caller supplied one, so a reader that wants a fallback still sees
        # its own default rather than an invented number from here.
        if reserve_pct is not None:
            self.reserve_pct = float(reserve_pct)
        self.num_segments = int(num_linear_segments)

    def calculate_alpha(self, max_spread_cents: float, spread_offset_cents: float) -> float:
        """Delegate to the module-level marginal maths."""
        return calculate_alpha(max_spread_cents, spread_offset_cents)

    def calculate_min_floor_capital(
        self,
        daily_pool: float,
        competing_score: float,
        alpha: float,
        floor_target: float = PROTOCOL_MIN_DAILY_PAYOUT_USD,
    ) -> float:
        """Delegate to the module-level marginal maths."""
        return calculate_min_floor_capital(
            daily_pool, competing_score, alpha, floor_target=floor_target
        )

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
        floor_target: float = 0.0,
        use_endogenous_reserve: bool = True,
        exact_reserve_override: float | None = None,
        _is_pass2: bool = False,
        enforce_aggregate_floor: bool = True,
    ) -> PortfolioAllocationResult:
        """Solve capital allocation using Google OR-Tools SCIP MILP solver with concave piecewise linear secants.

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
                solver_name="OR_TOOLS_SCIP",
            )

        parsed_candidates, unmeasured = parse_candidates(
            candidates, usable_capital, floor_target
        )

        if not parsed_candidates:
            if floor_target > 0.0:
                log.info(
                    f"allocator: no candidate clears the ${floor_target:.2f}/day payout floor "
                    f"inside ${usable_capital:.2f} usable capital ({len(candidates)} candidates, "
                    f"{unmeasured} refused with an unmeasured pool or competing score)"
                )
            else:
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
        parsed_candidates, shadow_floor = prune_dominated(
            parsed_candidates, usable_capital
        )

        funded = solve_milp(
            parsed_candidates,
            usable_capital,
            self.num_segments,
            max_active_markets,
        )
        if funded is None:
            fallback = self._solve_water_filling(
                parsed_candidates,
                bankroll_usd,
                usable_capital,
                cash_reserve,
                floor_target=float(floor_target),
            )
            if (
                enforce_aggregate_floor
                and fallback.allocations
                and fallback.total_daily_payout < PROTOCOL_MIN_DAILY_PAYOUT_USD
            ):
                return PortfolioAllocationResult(
                    bankroll_usd=fallback.bankroll_usd,
                    usable_capital=fallback.usable_capital,
                    cash_reserve=fallback.cash_reserve,
                    total_allocated=0.0,
                    total_daily_payout=0.0,
                    total_monthly_payout=0.0,
                    portfolio_daily_roi_pct=0.0,
                    portfolio_monthly_roi_pct=0.0,
                    active_markets_count=0,
                    allocations=[],
                    solver_name="BELOW_DAILY_PAYOUT_FLOOR",
                    shadow_yield_floor_usd_per_usd_per_day=fallback.shadow_yield_floor_usd_per_usd_per_day,
                )
            return fallback

        # Extract solution
        allocations: list[MarketAllocation] = []
        total_allocated = 0.0
        total_payout = 0.0
        below_lot: list[tuple[str, int, int, float, float]] = []
        emit: list[tuple[dict[str, Any], float]] = []

        for m, cap in funded:
            if m["c_min"] > 0.0 and cap + 1e-9 < m["c_min"]:
                # The MILP/KKT enforces ``c >= c_min``; a solver that returns
                # less has violated the lot constraint, and the slice cannot
                # fund the venue's minimum pair. Refuse it rather than emit a
                # quote the venue will suppress.
                below_lot.append(
                    (
                        str(m["cand"].get("condition_id") or ""),
                        0,
                        int(m.get("lot_shares") or 0),
                        float(m["c_min"]),
                        max(0.0, usable_capital - total_allocated),
                    )
                )
                continue
            existing = float(m.get("existing_capital_usd") or 0.0)
            pair_sum = float(m.get("pair_sum") or 0.0)
            if not math.isfinite(pair_sum) or pair_sum <= 0.0:
                pair_sum = float(m.get("capital_per_share") or 1.0)
            lot_shares = int(m.get("lot_shares") or 0)
            shares = quotable_shares(m, cap)
            if lot_shares > 0 and shares < lot_shares:
                # The optimal slice cannot be quoted. Raise it to the measured
                # integer lot when the marginal yield at that capital still
                # clears the hurdle and the budget covers it; otherwise exclude
                # the market with its economic reason and return the capital to
                # the pool.
                need_total = lot_shares * pair_sum
                need_increment = max(0.0, need_total - existing)
                extra = max(0.0, need_increment - float(cap))
                stay, fill = _fill_side_of(m)
                clears_hurdle = (
                    marginal_total_yield(
                        need_increment, m["P"], m["D"], m["alpha"], stay, fill
                    )
                    > 0.0
                )
                if (
                    clears_hurdle
                    and total_allocated + float(cap) + extra <= usable_capital + 1e-9
                ):
                    cap = need_increment
                    shares = quotable_shares(m, cap)
                if shares < lot_shares:
                    below_lot.append(
                        (
                            str(m["cand"].get("condition_id") or ""),
                            shares,
                            lot_shares,
                            need_increment,
                            max(0.0, usable_capital - total_allocated),
                        )
                    )
                    continue
            emit.append((m, float(cap)))

        # The solve allocates dollars; the venue locks whole shares. Sum the
        # integer notional the slices will really rest and drop the
        # lowest-value tail if the per-slice lot rounding pushed the total over
        # the sizing cap.
        emit = reconcile_integer_capital(emit, usable_capital, label="MILP")

        for m, cap in emit:
            priced = allocation_for_capital(
                m, cap, min_daily_payout=float(floor_target)
            )
            if priced is None:
                continue
            allocation, payout = priced
            # Shares are whole units at the venue; the count is the total the
            # slot will rest (existing capital included for an active slot),
            # never a sub-lot fraction the quote path would refuse.
            allocation.quote_size = float(quotable_shares(m, cap))
            allocations.append(allocation)
            total_allocated += cap
            total_payout += payout

        if below_lot:
            ids = ",".join(cid or "?" for cid, *_ in below_lot[:12])
            if len(below_lot) > 12:
                ids += f",+{len(below_lot) - 12}"
            log.info(
                f"allocator: excluded {len(below_lot)} funded slice(s) that cannot "
                "yield a quotable integer leg (slices below the venue reward "
                "minimum or the per-leg exchange notional, incl. one tick of "
                f"rounding); capital returned to the pool; ids={ids}"
            )

        if (
            enforce_aggregate_floor
            and allocations
            and total_payout < PROTOCOL_MIN_DAILY_PAYOUT_USD
        ):
            return PortfolioAllocationResult(
                bankroll_usd=round(bankroll_usd, 2),
                usable_capital=round(usable_capital, 2),
                cash_reserve=round(cash_reserve, 2),
                total_allocated=0.0,
                total_daily_payout=0.0,
                total_monthly_payout=0.0,
                portfolio_daily_roi_pct=0.0,
                portfolio_monthly_roi_pct=0.0,
                active_markets_count=0,
                allocations=[],
                solver_name="BELOW_DAILY_PAYOUT_FLOOR",
                shadow_yield_floor_usd_per_usd_per_day=shadow_floor,
            )

        # Sort allocations by expected total yield descending: the accrual alone
        # ranks the emptiest book first, which is the selection this exists to
        # fix.
        allocations.sort(key=lambda a: a.expected_total_yield_usd_per_day, reverse=True)

        daily_roi = (total_payout / total_allocated) * 100.0 if total_allocated > 0 else 0.0
        monthly_roi = daily_roi * 30.0

        return PortfolioAllocationResult(
            bankroll_usd=round(bankroll_usd, 2),
            usable_capital=round(usable_capital, 2),
            cash_reserve=round(cash_reserve, 2),
            total_allocated=round(total_allocated, 2),
            total_daily_payout=round(total_payout, 2),
            total_monthly_payout=round(total_payout * 30.0, 2),
            portfolio_daily_roi_pct=round(daily_roi, 2),
            portfolio_monthly_roi_pct=round(monthly_roi, 2),
            active_markets_count=len(allocations),
            allocations=allocations,
            solver_name="OR_TOOLS_SCIP",
            shadow_yield_floor_usd_per_usd_per_day=shadow_floor,
        )

    def _solve_water_filling(
        self,
        parsed_candidates: list[dict[str, Any]],
        bankroll_usd: float,
        usable_capital: float,
        cash_reserve: float,
        *,
        floor_target: float = 0.0,
    ) -> PortfolioAllocationResult:
        """Delegate to the exact KKT water-filling solver."""
        return solve_water_filling(
            parsed_candidates,
            bankroll_usd,
            usable_capital,
            cash_reserve,
            floor_target=float(floor_target),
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