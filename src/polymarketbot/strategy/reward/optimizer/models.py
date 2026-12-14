"""Typed inputs/outputs for the two-stage Pareto-MCKP LR optimizer.

Stage 1 (`pareto_grid`) turns each `MarketInput` into a compact list of
Pareto-optimal `CandidateConfig` points; Stage 2 (`mckp_solver`) selects
at most one point per market under the `GlobalConstraints`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class GlobalConstraints:
    """Global budget/count/payout limits for the allocation pass."""

    total_capital: float
    max_active_markets: int | None = None
    # Spec floor on total wallet daily payout. Note the live allocator's
    # venue rule is stricter (per-market payout >= $1/day, see
    # ``VENUE_MIN_DAILY_PAYOUT_USD`` in marginal.py); this standalone
    # pipeline implements the spec's wallet-total guard as written.
    min_wallet_daily_payout: float = 1.0

    def __post_init__(self) -> None:
        if self.total_capital < 0.0:
            raise ValueError("total_capital must be >= 0")
        if self.max_active_markets is not None and self.max_active_markets < 1:
            raise ValueError("max_active_markets must be >= 1 when set")
        if self.min_wallet_daily_payout < 0.0:
            raise ValueError("min_wallet_daily_payout must be >= 0")


@dataclass(frozen=True)
class MarketInput:
    """One market's static inputs for the per-market grid evaluation."""

    market_id: str
    mid_price: float
    tick_size: float
    max_spread: float
    min_shares: float
    daily_reward_pool: float
    competitor_score: float
    require_two_sided: bool = False
    toxicity_params: dict[str, Any] = field(default_factory=dict)
    # Per-market capital ceiling; None means the global budget.
    max_capital: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.mid_price < 1.0:
            raise ValueError("mid_price must be in (0, 1)")
        if self.tick_size <= 0.0:
            raise ValueError("tick_size must be > 0")
        if self.max_spread <= 0.0:
            raise ValueError("max_spread must be > 0")
        if self.min_shares < 0.0:
            raise ValueError("min_shares must be >= 0")
        if self.daily_reward_pool < 0.0:
            raise ValueError("daily_reward_pool must be >= 0")
        if self.competitor_score < 0.0:
            raise ValueError("competitor_score must be >= 0")
        if self.max_capital is not None and self.max_capital <= 0.0:
            raise ValueError("max_capital must be > 0 when set")


@dataclass(frozen=True)
class CandidateConfig:
    """One Pareto-optimal (offset, capital) point for a market."""

    market_id: str
    offset: float  # spread offset s from the mid, price units
    offset_ticks: int
    shares: float  # qualifying share size q per side
    capital: float  # USDC allocated across both sides
    expected_reward: float  # gross LR payout, USDC/day
    expected_deskew_loss: float  # USDC/day
    ev: float  # net expected value, USDC/day (reward - deskew loss)
    side_mode: str  # "two_sided" | "single"


@dataclass(frozen=True)
class SelectedAllocation:
    """The configuration chosen for one market by Stage 2."""

    market_id: str
    offset: float
    offset_ticks: int
    shares: float
    capital: float
    expected_reward: float
    expected_deskew_loss: float
    ev: float
    side_mode: str


@dataclass(frozen=True)
class AllocationResult:
    """Stage 2 output: selected configurations and their exact totals."""

    selected: list[SelectedAllocation]
    total_capital: float
    total_expected_reward: float
    total_expected_deskew_loss: float
    total_ev: float
    dual_bound: float | None = None  # fast-solver certificate, when computed

    @property
    def wallet_daily_payout(self) -> float:
        return self.total_expected_reward


def empty_result() -> AllocationResult:
    return AllocationResult(
        selected=[],
        total_capital=0.0,
        total_expected_reward=0.0,
        total_expected_deskew_loss=0.0,
        total_ev=0.0,
    )
