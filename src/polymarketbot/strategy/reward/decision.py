"""Reward pillar: quote the cheaper leg inside the venue's reward band.

The venue pays a daily pool to resting size scored by
``size * ((v - |price - mid|) / v) ** 2`` inside a maximum-spread band ``v``.
This module turns a measured universe into allocator candidates, hands them to
the package optimizer, and converts the optimizer's capital into tick-valid
resting bids on the cheaper outcome token.  Nothing here invents a price: the
quote is one venue tick inside the touch, capped at the highest price that
still rests below the ask, and a market whose quote falls outside the band is
not a candidate.

Every pricing function is a pure function of its arguments; the caller owns all
I/O. The one piece of state is :class:`CompetingScoreWindow`, which the caller
creates and feeds explicitly (it is the epoch-average estimator, and it is
passed in, never global).

The pillar is split by seam, and this module is the public surface for all of
it: ``competition`` measures the denominator, ``quote_candidates`` builds and
scores allocator candidates, ``accrual`` prices the published ``R(c)`` path,
``fill_measurement``/``fill_tape`` price and audit the fill side, and
``quote_plan`` turns allocated capital into ticks and commits it within cash.
The tick decision itself (:func:`allocate`, :func:`plan_quotes`) lives here.

Units: prices, mids and ticks are fractions of 1.00 USDC per share; spreads
are cents; sizes are shares; ``daily_pool`` and capital are USDC per day and
USDC.
"""

from __future__ import annotations

from typing import Any

from polymarketbot.strategy.reward.accrual import (
    AccrualShare,
    PairLeg,
    measured_accrual,
    measured_pair_accrual,
)
from polymarketbot.strategy.reward.allocator import (
    PROTOCOL_MIN_DAILY_PAYOUT_USD,
    LiquidityRewardsAllocator,
    PortfolioAllocationResult,
)
from polymarketbot.strategy.reward.competition import (
    MIN_CONFIDENT_SAMPLES,
    PROTOCOL_SAMPLE_INTERVAL_S,
    CompetingDetail,
    CompetingEstimate,
    CompetingScoreWindow,
    market_competing_detail,
    market_competing_score,
)
from polymarketbot.strategy.reward.fill_measurement import (
    MarketFillYield,
    expected_fill_yield,
    markout_cost_usd,
)
from polymarketbot.strategy.reward.fill_tape import (
    FillDecision,
    FillTape,
    fill_audit,
    fill_tape,
    measured_fill_shares,
    reset_fill_tape,
)
from polymarketbot.strategy.reward.quote_candidates import reward_candidates
from polymarketbot.strategy.reward.quote_plan import (
    RewardQuote,
    commit_quotes,
    quotes_from_allocation,
)
from polymarketbot.strategy.reward.scoring import (
    PROTOCOL_EPOCH_SAMPLES,
    SINGLE_SIDED_PENALTY,
    single_sided_score_fraction,
)

__all__ = [
    "MIN_CONFIDENT_SAMPLES",
    "PROTOCOL_EPOCH_SAMPLES",
    "PROTOCOL_MIN_DAILY_PAYOUT_USD",
    "PROTOCOL_SAMPLE_INTERVAL_S",
    "SINGLE_SIDED_PENALTY",
    "AccrualShare",
    "CompetingDetail",
    "CompetingEstimate",
    "CompetingScoreWindow",
    "FillDecision",
    "FillTape",
    "MarketFillYield",
    "PairLeg",
    "PortfolioAllocationResult",
    "RewardQuote",
    "allocate",
    "commit_quotes",
    "expected_fill_yield",
    "fill_audit",
    "fill_tape",
    "market_competing_detail",
    "market_competing_score",
    "markout_cost_usd",
    "measured_accrual",
    "measured_fill_shares",
    "measured_pair_accrual",
    "plan_quotes",
    "quotes_from_allocation",
    "reset_fill_tape",
    "reward_candidates",
    "single_sided_score_fraction",
]


def allocate(
    candidates: list[dict[str, Any]],
    bankroll_usd: float,
    *,
    floor_target: float = 0.0,
) -> PortfolioAllocationResult:
    """Run the package optimizer over ``candidates`` with ``bankroll_usd``.

    Polymarket's $1.00 minimum payout applies to the combined UTC-day payout
    across markets rather than each market individually, so ``floor_target``
    defaults to ``0.0`` per market while an entire portfolio earning below
    ``PROTOCOL_MIN_DAILY_PAYOUT_USD`` is still refused.
    """
    result = LiquidityRewardsAllocator().optimize_allocation_milp(
        candidates,
        bankroll_usd=bankroll_usd,
        floor_target=float(floor_target),
    )
    if result.allocations and result.total_daily_payout < PROTOCOL_MIN_DAILY_PAYOUT_USD:
        return PortfolioAllocationResult(
            bankroll_usd=result.bankroll_usd,
            usable_capital=result.usable_capital,
            cash_reserve=result.cash_reserve,
            total_allocated=0.0,
            total_daily_payout=0.0,
            total_monthly_payout=0.0,
            portfolio_daily_roi_pct=0.0,
            portfolio_monthly_roi_pct=0.0,
            active_markets_count=0,
            allocations=[],
            solver_name="BELOW_DAILY_PAYOUT_FLOOR",
            shadow_yield_floor_usd_per_usd_per_day=result.shadow_yield_floor_usd_per_usd_per_day,
        )
    return result


def plan_quotes(
    candidates: list[dict[str, Any]],
    cash_usd: float,
    resting: dict[str, tuple[float, float]] | None = None,
    state: dict[str, Any] | None = None,
) -> list[RewardQuote]:
    """The pillar's tick decision: optimise, then commit within cash.

    ``allocate`` answers "where would this cash go if the book were empty";
    :func:`commit_quotes` answers "and what may rest given the cash already
    committed". Splitting the two keeps the optimizer a pure function of its
    inputs and makes the cash invariant enforce-able on the real allocator
    output rather than on a hand-scaled budget. See :func:`commit_quotes` for
    the measurement behind the reserve ledger.

    ``state``, when given, receives the optimum's KKT price of capital
    (``"shadow_yield"``, USD per USD per day). The engine publishes it as the
    opportunity-cost hurdle every other pillar must beat to use the same
    dollar; ``None`` means no allocation was solved, which the other pillars
    treat as missing data rather than as a zero hurdle.
    """
    cash = max(0.0, float(cash_usd))
    if cash <= 0.0 or not candidates:
        if state is not None:
            state["shadow_yield"] = None
        return []
    allocation = allocate(candidates, cash)
    if state is not None:
        state["shadow_yield"] = getattr(
            allocation, "shadow_yield_floor_usd_per_usd_per_day", None
        )
    return commit_quotes(
        quotes_from_allocation(allocation, candidates, {}),
        cash,
        resting or {},
    )
