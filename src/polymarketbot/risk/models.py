"""Data models and configuration for the Polymarket Risk Management System.

Tailored for small capital ($300 initial bankroll) and multi-market scaling.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RiskStatus(str, Enum):
    """Lifecycle risk state for individual markets or entire portfolio."""

    HEALTHY = "HEALTHY"
    WARNING = "WARNING"
    COOLDOWN = "COOLDOWN"
    HALTED = "HALTED"
    KILLED = "KILLED"


class CircuitBreakerReason(str, Enum):
    """Reasons triggering risk halts and emergency cancellations."""

    DAILY_LOSS_LIMIT = "DAILY_LOSS_LIMIT"
    MAX_DRAWDOWN_LIMIT = "MAX_DRAWDOWN_LIMIT"
    PRICE_JUMP_VOLATILITY = "PRICE_JUMP_VOLATILITY"
    ASYMMETRIC_TOXICITY = "ASYMMETRIC_TOXICITY"
    DISCONNECT_TIMEOUT = "DISCONNECT_TIMEOUT"
    POSITION_LIMIT_EXCEEDED = "POSITION_LIMIT_EXCEEDED"
    PORTFOLIO_EXPOSURE_EXCEEDED = "PORTFOLIO_EXPOSURE_EXCEEDED"
    CAPITAL_CAP_EXCEEDED = "CAPITAL_CAP_EXCEEDED"
    MANUAL_KILL = "MANUAL_KILL"


@dataclass
class CircuitBreakerEvent:
    """Audit record when a circuit breaker or kill switch trips."""

    timestamp: float
    reason: CircuitBreakerReason
    details: str
    condition_id: str | None = None
    asset_id: str | None = None
    action_taken: str = "CANCEL_QUOTES"

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "reason": self.reason.value if isinstance(self.reason, Enum) else str(self.reason),
            "details": self.details,
            "condition_id": self.condition_id,
            "asset_id": self.asset_id,
            "action_taken": self.action_taken,
        }


#: Price-domain clamp for the fitted inventory thresholds. Below ten cents a
#: binary leg's bounded variance explodes (``p(1-p)``) and the dollar-per-share
#: denominator of the threshold stops being meaningful; the same structural
#: clamp is used by ``DynamicThresholdCalculator``. This is a domain bound, not
#: a tuned constant.
MIN_THRESHOLD_PRICE = 0.10


@dataclass(frozen=True)
class HedgeCalibration:
    """Tape-fitted thresholds for the synthetic-hedge regime.

    Read from ``data/derived/deskew_calibration.json``, the same fit that
    drives the de-skew optimizer. Inventory urgency and the synthetic-cross
    tolerance were hand-set constants (60 shares, 1.5c, 0.5c); each is a
    measurement of the tape, so the risk gate consumes the fit instead.
    """

    #: ``1 - alpha`` quantile of the measured adverse markout, in cents.
    drift_toxicity_cents: float
    #: Measured median spread of the fitted tape, in cents.
    median_spread_cents: float
    #: Fitted threshold fractions the de-skew optimizer scales by bankroll.
    q_soft_bankroll_fraction: float
    q_hard_risk_fraction: float

    def q_soft_shares(self, *, bankroll_usd: float, mid_price: float) -> float:
        """Fitted Tier-1 passive-fade threshold, in shares."""
        price = max(MIN_THRESHOLD_PRICE, float(mid_price))
        return float(self.q_soft_bankroll_fraction) * max(0.0, float(bankroll_usd)) / price

    def q_hard_shares(self, *, bankroll_usd: float, mid_price: float) -> float:
        """Fitted Tier-2 active-cross (urgency) threshold, in shares."""
        price = max(MIN_THRESHOLD_PRICE, float(mid_price))
        return float(self.q_hard_risk_fraction) * max(0.0, float(bankroll_usd)) / price


@dataclass
class RiskConfig:
    """Risk configuration calibrated for small bankroll ($300) and multi-market scaling."""

    # 1. Hard Capital & Position Limits
    total_bankroll_usd: float = 300.0  # Max allocated bankroll ($300)
    max_position_cost_per_market: float | None = None  # None = dynamically derived from concentration pct
    max_position_shares_per_token: float | None = None  # None = dynamically derived
    max_portfolio_inventory_usd: float | None = None  # None = dynamically derived
    max_quote_size_shares: float | None = None  # None = measured plan size, or the derived share cap
    # Correlated-event cap: the sum of all positions in one Gamma event (e.g.
    # every outcome of a negRisk election) cannot exceed this. 50% of bankroll
    # is stricter than the 75% per-market cap, so a multi-outcome event cannot
    # consume the whole concentrated allocation.
    max_event_inventory_usd: float | None = None
    max_event_position_cost_usd: float | None = None
    event_concentration_pct: float = 0.50
    allow_short: bool = True  # Paper engines model covering shorts; the live engine sets False (long-only)

    # Micro-capital concentration model (for total_bankroll_usd <= $500).
    # Above the boundary its dollar budget is a floor, not a cliff: a bankroll
    # one cent above $500 must not lose the position budget the $500 bankroll
    # had, and a per-market budget below the venue's minimum lot cannot quote.
    concentrated_micro_capital: bool = True
    micro_capital_concentration_pct: float = 0.75  # 70%–85% capital concentration ($225 on $300)
    micro_capital_cash_reserve_pct: float = 0.25   # 15%–30% liquid cash reserve for synthetic hedging ($75 on $300)
    micro_capital_bankroll_limit_usd: float = 500.0

    def __post_init__(self) -> None:
        micro_capital = self.concentrated_micro_capital
        micro_limit = self.micro_capital_bankroll_limit_usd
        micro_floor = round(micro_limit * self.micro_capital_concentration_pct, 2)

        if self.max_position_cost_per_market is None:
            if self.total_bankroll_usd <= micro_limit and micro_capital:
                self.max_position_cost_per_market = round(
                    self.total_bankroll_usd * self.micro_capital_concentration_pct, 2
                )
            else:
                large_capital = round(self.total_bankroll_usd * 0.20, 2)
                self.max_position_cost_per_market = (
                    max(micro_floor, large_capital) if micro_capital else large_capital
                )

        if self.max_position_shares_per_token is None:
            # A share cap is an inventory ceiling, never a dollar amount. The
            # cost cap remains the price-aware limit; this one uses the same
            # 0.50 reference price the micro model already used, for every
            # bankroll. A fixed 150 shares blocked every venue lot above 150.
            self.max_position_shares_per_token = round(
                float(self.max_position_cost_per_market) / 0.50, 1
            )

        if self.max_quote_size_shares is None:
            # Until the sizer measures a plan, the derived share ceiling is the
            # fallback. Using the dollar cost cap here was a unit error
            # (a $100 cap became 100 shares).
            self.max_quote_size_shares = self.max_position_shares_per_token

        if self.max_portfolio_inventory_usd is None:
            if self.total_bankroll_usd <= micro_limit and micro_capital:
                self.max_portfolio_inventory_usd = round(
                    self.total_bankroll_usd * self.micro_capital_concentration_pct, 2
                )
            else:
                large_capital = round(self.total_bankroll_usd * 0.60, 2)
                self.max_portfolio_inventory_usd = (
                    max(micro_floor, large_capital) if micro_capital else large_capital
                )

        if self.max_event_inventory_usd is None:
            self.max_event_inventory_usd = round(
                self.total_bankroll_usd * self.event_concentration_pct, 2
            )

        if self.max_event_position_cost_usd is None:
            self.max_event_position_cost_usd = round(
                self.total_bankroll_usd * self.event_concentration_pct, 2
            )

        if self.daily_loss_limit_usd is None:
            self.daily_loss_limit_usd = round(self.total_bankroll_usd * self.daily_loss_limit_pct, 2)

        if self.max_drawdown_usd is None:
            self.max_drawdown_usd = round(self.total_bankroll_usd * self.max_drawdown_pct, 2)

    # 2. Max Drawdown Circuit Breakers
    daily_loss_limit_usd: float | None = None  # Dynamically derived from daily_loss_limit_pct
    daily_loss_limit_pct: float = 0.05  # 5% daily loss limit
    #: The daily-loss limit is an account-level breaker (bankroll is the wallet).
    #: A slot risk manager under a ``PortfolioCoordinator`` must not halt its
    #: market on that slot's slice-sized intraday mark; the coordinator disables
    #: this flag for every attached slot and evaluates it on the account manager.
    #: Standalone engines keep the breaker on (today's behaviour).
    daily_loss_breaker_enabled: bool = True
    max_drawdown_usd: float | None = None  # Dynamically derived from max_drawdown_pct
    max_drawdown_pct: float = 0.10  # 10% max drawdown limit
    #: Account-wide drawdown is the guard, so a slot manager under a
    #: ``PortfolioCoordinator`` has this disabled exactly like the daily-loss
    #: breaker: a slot only carries its per-market caps, kill switch and
    #: price-jump cooldown. Standalone engines keep it on.
    max_drawdown_breaker_enabled: bool = True

    # 3. Price Jump & Volatility Circuit Breaker
    # The threshold and the cooldown are derived per market from that market's
    # own realised mid-price volatility inside ``price_jump_window_seconds``:
    # the realised variance of consecutive distinct mid prints is scaled to the
    # window and compared against a k-sigma control limit. Two numbers are
    # protocol constants (the venue's minimum tick and the observation window);
    # everything else is measured. ``price_jump_threshold_cents`` and
    # ``cooldown_duration_seconds`` are explicit operator/test overrides: None
    # means "measure it", never "use a default".
    price_jump_threshold_cents: float | None = None  # None = measured per market
    price_jump_window_seconds: float = 60.0  # Rolling monitor window (protocol horizon)
    price_jump_min_samples: int = 20  # distinct-mid returns before the breaker arms
    price_jump_sigma_multiplier: float = 3.0  # control limit on the window move
    price_jump_tick_size: float = 0.001  # Polymarket CLOB minimum tick (protocol constant)
    cooldown_duration_seconds: float | None = None  # None = derived from the same measurement
    max_price_jump_cooldown_seconds: float = 3600.0  # Hard cap so a pathological jump cannot cooldown forever

    # 4. Asymmetric Toxicity / Inventory Skew Limiter
    # ``consecutive_fills_threshold`` is not a field here on purpose: it is a
    # strategy calibration with no measured default, so UnifiedRiskEngine
    # requires it from the caller's configuration (see risk/unified.py).
    toxicity_action: str = "widen"  # "widen" or "suppress"
    toxicity_spread_penalty_cents: float = 1.5  # Extra spread penalty if widening
    toxicity_size_reduction_pct: float = 0.5  # Reduce quote size by 50% when widened
    toxicity_cooldown_seconds: float = 120.0  # Reset after 2 minutes of no toxic fills

    # 5. Complete-Set Merge Manager
    min_merge_threshold_shares: float = 30.0  # Small capital merge threshold (25-50 shares, default 30)
    min_merge_notional_usd: float = 0.0  # Min captured spread (USD) a merge must unlock; 0 = no gate, live engine sets it

    # 6. Emergency Kill-Switch & Disconnect Monitor
    heartbeat_timeout_seconds: float = 15.0  # Trip on WS/REST heartbeat loss > 15s
    auto_unquote_on_disconnect: bool = True

    # 7. Institutional Hybrid Rebalancing & Active Synthetic Hedging (Regime B)
    # The three thresholds below were hand-set (60 shares, 0.5c, 1.5c). Each
    # has a measured alternative in the de-skew fit
    # (``data/derived/deskew_calibration.json``): q_hard, the median spread and
    # the drift toxicity quantile. ``None`` means "use the fit"; an explicit
    # number is an operator/test override, never a default.
    enable_synthetic_hedging: bool = True
    q_urgency_threshold_shares: float | None = None  # None = fitted q_hard
    max_synthetic_cross_spread_cents: float | None = None  # None = fitted median spread
    toxic_markout_threshold_cents: float | None = None  # None = fitted drift toxicity
    markout_window_seconds: float = 30.0  # Post-fill markout window (measurement horizon)


@dataclass
class MarketRiskState:
    """State tracking for a single market / token."""

    condition_id: str
    asset_id: str
    price_history: deque[tuple[float, float]] = field(default_factory=deque)  # (timestamp, mid_price)
    consecutive_buys: int = 0
    consecutive_sells: int = 0
    last_fill_side: str | None = None
    last_fill_timestamp: float = 0.0
    cooldown_until: float = 0.0
    is_toxic_widened: bool = False
    is_toxic_suppressed: bool = False
    toxic_side: str | None = None
    last_jump_detected_time: float = 0.0
    status: RiskStatus = RiskStatus.HEALTHY


@dataclass
class PortfolioRiskState:
    """Global portfolio risk metrics and circuit breaker status."""

    bankroll_usd: float = 300.0
    peak_equity_usd: float = 300.0
    day_start_equity_usd: float = 300.0
    current_cash_usd: float = 300.0
    current_positions_value_usd: float = 0.0
    current_equity_usd: float = 300.0
    daily_realized_pnl: float = 0.0
    daily_unrealized_pnl: float = 0.0
    daily_loss_usd: float = 0.0
    cumulative_drawdown_usd: float = 0.0
    cumulative_drawdown_pct: float = 0.0
    total_merges_count: int = 0
    status: RiskStatus = RiskStatus.HEALTHY
    kill_switch_active: bool = False
    is_halted: bool = False
    last_heartbeat_timestamp: float = field(default_factory=time.time)
    circuit_breaker_events: list[CircuitBreakerEvent] = field(default_factory=list)

    @property
    def total_pnl(self) -> float:
        return self.daily_realized_pnl + self.daily_unrealized_pnl

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "bankroll_usd": round(self.bankroll_usd, 2),
            "current_equity_usd": round(self.current_equity_usd, 2),
            "peak_equity_usd": round(self.peak_equity_usd, 2),
            "daily_loss_usd": round(self.daily_loss_usd, 2),
            "cumulative_drawdown_usd": round(self.cumulative_drawdown_usd, 2),
            "cumulative_drawdown_pct": round(self.cumulative_drawdown_pct, 4),
            "total_merges_count": self.total_merges_count,
            "kill_switch_active": self.kill_switch_active,
            "is_halted": self.is_halted,
            "events_count": len(self.circuit_breaker_events),
        }
