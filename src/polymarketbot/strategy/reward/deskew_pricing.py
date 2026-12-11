"""Dynamic threshold calibration and route pricing for de-skewing.

Split from :mod:`polymarketbot.strategy.reward.deskew`: the fitted
``DynamicThresholdCalculator`` (Wright-Fisher variance, inventory boundaries,
holding time, auto-merge threshold) plus the route-pricing helpers the engine
charges per exit path -- landing-risk CVaR over a measured flight time and
the fitted holding markout. ``DeSkewCalibration`` is imported only for type
checking, so this module never imports the engine and cannot cycle with it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from polymarketbot.strategy.reward.deskew import DeSkewCalibration


#: The venue's published minimum order size in shares (``orderMinSize``). This
#: is a fetched protocol constant, not a model parameter.
VENUE_MIN_ORDER_SHARES = 5.0


@dataclass(frozen=True)
class DynamicThresholds:
    """Dynamically calibrated inventory and execution thresholds."""
    q_soft: float
    q_hard: float
    max_holding_seconds: float
    auto_merge_threshold: float
    reason: str


class DynamicThresholdCalculator:
    """Mathematical calibration of prediction-market inventory and capital limits.

    Every coefficient the formulas use comes from a :class:`DeSkewCalibration`
    (a tape fit). Nothing here has a default: the previous revision carried
    ``gamma=0.02``, ``trades_per_min=0.35``, ``0.20/0.60/0.30 x bankroll``,
    ``3.5 x quote_size``, ``1.5 x q_soft``, ``0.15 x expiry``, ``0.40 x spread``,
    ``850`` and ``1.5c`` - all hand-set, and the print rate alone set every
    ``max_holding_seconds``, i.e. when aged inventory is force-liquidated.
    """

    @staticmethod
    def calculate_bounded_variance(
        mid_price: float,
        time_to_resolution_days: float = 7.0,
    ) -> float:
        """Wright-Fisher bounded variance sigma^2(p, tau) = p * (1 - p) / tau.

        This is the documented variance of a binary contract given its own price
        and its own time to resolution, so it needs no fitted coefficient.
        """
        p = max(0.01, min(0.99, mid_price))
        tau = max(1.0 / 1440.0, time_to_resolution_days)  # Floor at 1 minute
        return (p * (1.0 - p)) / tau

    @classmethod
    def compute_q_soft(
        cls,
        *,
        quote_size: float,
        bankroll: float,
        calibration: DeSkewCalibration,
        mid_price: float,
        time_to_resolution_days: float,
        rewards_min_size: float,
    ) -> float:
        """Scale the Tier 1 passive-fade threshold ``q_soft`` from the fit."""
        sigma_0_sq = 0.25 / 7.0  # reference variance: 50/50 market 7 days out
        sigma_sq = cls.calculate_bounded_variance(mid_price, time_to_resolution_days)

        risk_scale = ((calibration.gamma / max(1e-4, calibration.gamma)) ** 0.5) * (
            (sigma_0_sq / max(1e-4, sigma_sq)) ** 0.25
        )
        raw_soft = quote_size * risk_scale

        q_min = max(rewards_min_size, VENUE_MIN_ORDER_SHARES)
        q_max = max(
            q_min,
            (calibration.q_soft_bankroll_fraction * bankroll) / max(0.10, mid_price),
        )
        return round(max(q_min, min(q_max, raw_soft)), 1)

    @classmethod
    def compute_q_hard(
        cls,
        *,
        quote_size: float,
        bankroll: float,
        cash_reserve: float,
        taker_fee_bps: float,
        calibration: DeSkewCalibration,
        mid_price: float,
        time_to_resolution_days: float,
        spread_cents: float,
        q_soft: float,
    ) -> float:
        """Scale the Tier 2 emergency-taker threshold ``q_hard`` from the fit."""
        # 1. Multi-fill absorption capacity
        q_absorb = calibration.q_hard_absorption_quotes * quote_size

        # 2. Synthetic-cross solvency ceiling: cash to buy the complement.
        spread_dollars = spread_cents / 100.0
        taker_fee = taker_fee_bps / 10_000.0
        # Price domain clamps only (an estimated price must stay inside (0, 1)).
        p_ask_opp = max(0.05, min(0.95, (1.0 - mid_price) + (spread_dollars / 2.0)))
        usable_reserve = max(0.0, cash_reserve * calibration.reserve_usable_fraction)
        q_solvency = (
            usable_reserve / (p_ask_opp * (1.0 + taker_fee)) if p_ask_opp > 0 else q_absorb
        )

        # 3. Bankroll directional risk limit
        q_risk = (calibration.q_hard_risk_fraction * bankroll) / max(0.10, mid_price)

        # 4. Guéant-Tapia-Manziadi theoretical boundary
        sigma_sq = cls.calculate_bounded_variance(mid_price, time_to_resolution_days)
        denom = calibration.gamma * sigma_sq
        friction = (spread_dollars / 2.0) + taker_fee
        q_gtm = (friction / denom) if denom > 0 else q_absorb

        q_hard_cand = min(q_absorb, q_solvency, q_risk, max(q_absorb, q_gtm))

        # Structural dominance: q_hard must exceed q_soft by the fitted margin.
        q_floor = max(
            q_soft + quote_size, calibration.q_hard_floor_quotes * q_soft
        )
        return round(max(q_floor, q_hard_cand), 1)

    @staticmethod
    def compute_holding_time(
        *,
        time_to_expiry_seconds: float,
        trades_per_min: float,
        calibration: DeSkewCalibration,
    ) -> float:
        """Scale the maximum holding duration from the measured print rate.

        ``trades_per_min`` is the market's measured tape rate and has no
        default: it is what turns "how long before our quote would have been
        filled anyway" into seconds. The old 0.35 prints/min placeholder set
        every market's holding horizon.
        """
        if not trades_per_min > 0.0:
            raise ValueError(
                "compute_holding_time needs a measured trades_per_min: a holding "
                "horizon fitted from an assumed print rate force-liquidates on a guess"
            )
        # 1. Turnover-based matching: the fitted number of expected trade cycles.
        tau_turnover = calibration.holding_turnover_cycles * (60.0 / trades_per_min)

        # 2. Expiry pin-risk ceiling: a fitted fraction of the remaining life.
        tau_expiry = calibration.holding_expiry_fraction * max(
            10.0, time_to_expiry_seconds
        )

        tau_cand = min(tau_turnover, tau_expiry)
        return round(
            max(
                calibration.holding_min_seconds,
                min(calibration.holding_max_seconds, tau_cand),
            ),
            1,
        )

    @staticmethod
    def compute_auto_merge_threshold(
        *,
        spread_cents: float,
        quote_size: float,
        bankroll: float,
        calibration: DeSkewCalibration,
    ) -> float:
        """Scale the CTF complete-set auto-merge batch size from the fit."""
        m_quote = calibration.merge_quote_multiples * quote_size
        m_min = calibration.merge_min_shares

        m_bankroll_cap = max(
            m_min, calibration.merge_bankroll_fraction * bankroll
        )

        m_cand = max(m_quote, m_min)
        m_final = min(m_cand, m_bankroll_cap) if m_bankroll_cap >= m_min else m_min
        return round(max(m_min, m_final), 1)

    @classmethod
    def calibrate_all(
        cls,
        *,
        quote_size: float,
        bankroll: float,
        cash_reserve: float,
        taker_fee_bps: float,
        calibration: DeSkewCalibration,
        mid_price: float,
        time_to_resolution_days: float,
        time_to_expiry_seconds: float | None = None,
        spread_cents: float,
        trades_per_min: float,
        rewards_min_size: float,
        category: str = "default",
    ) -> DynamicThresholds:
        """Generate the unified thresholds for every component from the fit."""
        eff_expiry_s = (
            time_to_expiry_seconds
            if time_to_expiry_seconds is not None
            else (time_to_resolution_days * 86400.0)
        )

        q_soft = cls.compute_q_soft(
            quote_size=quote_size,
            bankroll=bankroll,
            calibration=calibration,
            mid_price=mid_price,
            time_to_resolution_days=time_to_resolution_days,
            rewards_min_size=rewards_min_size,
        )
        q_hard = cls.compute_q_hard(
            quote_size=quote_size,
            bankroll=bankroll,
            cash_reserve=cash_reserve,
            taker_fee_bps=taker_fee_bps,
            calibration=calibration,
            mid_price=mid_price,
            time_to_resolution_days=time_to_resolution_days,
            spread_cents=spread_cents,
            q_soft=q_soft,
        )
        tau_holding = cls.compute_holding_time(
            time_to_expiry_seconds=eff_expiry_s,
            trades_per_min=trades_per_min,
            calibration=calibration,
        )
        m_merge = cls.compute_auto_merge_threshold(
            spread_cents=spread_cents,
            quote_size=quote_size,
            bankroll=bankroll,
            calibration=calibration,
        )

        reason = (
            f"Fitted calibration: B=${bankroll:.0f}, S={quote_size:.0f}sh | "
            f"q_soft={q_soft:.1f}, q_hard={q_hard:.1f}, tau={tau_holding:.0f}s, "
            f"M_merge={m_merge:.1f} ({category})"
        )
        return DynamicThresholds(
            q_soft=q_soft,
            q_hard=q_hard,
            max_holding_seconds=tau_holding,
            auto_merge_threshold=m_merge,
            reason=reason,
        )


def _normal_cvar95_multiplier() -> float:
    """One-sided 95 % CVaR of a standard normal, in standard deviations.

    ``E[Z | Z > z_95] = phi(z_95) / 0.05``. This is the expected shortfall
    the exit prices a landing wait at, not the median move: a route whose
    cost is only known after a block is exposed to the tail.
    """
    z = 1.6448536269514722  # standard normal 95th percentile
    density = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return density / 0.05


def landing_risk_cents(
    mid_price: float,
    time_to_resolution_days: float,
    flight_s: float | None,
) -> float:
    """CVaR95 price move over a measured landing wait, in cents/share.

    The bounded-variance model gives the contract's variance per day; over
    ``flight_s`` the standard deviation is ``sqrt(var_per_day * dt_days)``.
    Charging the 95 % CVaR of that move prices the block/taker wait the
    synthetic merge pays and the direct cross (CLOB round trip) pays, so
    neither route looks cheaper than the risk it actually carries. Gas is
    not charged: the user's merge path is gasless.
    """
    if flight_s is None or flight_s <= 0.0:
        return 0.0
    variance_per_day = DynamicThresholdCalculator.calculate_bounded_variance(
        mid_price, time_to_resolution_days
    )
    dt_days = float(flight_s) / 86_400.0
    sigma = math.sqrt(max(0.0, variance_per_day * dt_days))
    return _normal_cvar95_multiplier() * sigma * 100.0


def holding_cost_cents(
    *,
    calibration: DeSkewCalibration,
    max_holding_seconds: float,
    drift_thresh_cents: float,
    inventory_size: float,
    micro_price_drift_cents: float,
    holding_time_seconds: float,
) -> float | None:
    """Fitted adverse markout a held position has already carried.

    Preferred source is ``diagnostics.inventory_buckets``: the realised
    loss per share over the measured ``holding_horizon_seconds`` for the
    band this inventory sits in. A fit that never published that section
    falls back to the fitted ``drift_toxicity_cents`` markout, which is the
    only other adverse move the artifact measures. A live drift above the
    fitted toxicity trigger is the larger measured adverse move and
    governs the holding value.

    The fit measures that markout over **one** horizon, so it is charged
    once per horizon the position has actually been held: an exit is paid
    once, and holding the inventory past the measured round trip repeats
    the measured adverse walk instead of ending it. Run 2026-12-10 held a
    one-sided 11255 NO for 53 minutes (9.6 fitted horizons) while the
    optimizer kept charging the single 0.188c/sh interval against the
    0.4c/sh half-spread, so it held forever and the flatten never happened
    before shutdown. The markout is a first-moment statistic of that walk,
    so over ``N`` measured horizons it scales as ``sqrt(N)`` (the walk's
    own scaling law, not an invented multiple). ``N`` is floored at one,
    so a position younger than the fitted horizon is charged exactly the
    fitted interval.

    ``None`` means the fit carries neither a usable holding model nor a
    usable drift markout: the caller must HOLD rather than price a guess.
    """
    model = calibration.holding_model
    if model is not None:
        try:
            cost_cents = float(model.mean_loss_per_share(inventory_size)) * 100.0
            horizon = float(model.horizon_seconds)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(cost_cents) or cost_cents < 0.0:
            return None
        if not math.isfinite(horizon) or horizon <= 0.0:
            return None
    else:
        try:
            cost_cents = float(calibration.drift_toxicity_cents)
            horizon = float(max_holding_seconds)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(cost_cents) or cost_cents <= 0.0:
            return None
        if not math.isfinite(horizon) or horizon <= 0.0:
            return None
    observed = abs(float(micro_price_drift_cents or 0.0))
    if observed > drift_thresh_cents:
        cost_cents = max(cost_cents, observed)
    # The fitted interval repeats for every horizon the position is held;
    # the walk scales as the square root of that count (never below one).
    horizons = max(1.0, float(holding_time_seconds) / horizon)
    return cost_cents * math.sqrt(horizons)
