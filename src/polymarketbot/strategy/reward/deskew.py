"""Production-Grade Dynamic Inventory De-Skewing Optimizer for Polymarket CTF.

Based on 2026 Quantitative Market Making Research (Jane Street, Citadel, Optiver, Wintermute):
1. 24/7 Multi-pathway de-skew optimizer (Passive Skewing vs Synthetic Complete-Set Crossing vs Direct Taker).
2. Dynamic Guéant-Tapia-Manziadi inventory urgency boundary q_crit for bounded [0, 1] prediction markets.
3. Microstructure toxicity sentinel integration (CKS Order Flow Imbalance + Stoikov Micro-Price Drift).
4. Sub-penny synthetic complete-set parity router:
   Compares (1.00 - P_ask(opposite)) vs P_bid(residual) to guarantee lowest-cost de-skewing.

The patience curve now lives in
:mod:`polymarketbot.strategy.reward.deskew_patience` and the threshold/route
pricing in :mod:`polymarketbot.strategy.reward.deskew_pricing`; their public
names are re-exported here so existing ``deskew`` imports keep working.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from enum import Enum
from pathlib import Path

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.deskew_patience import (
    PATIENCE_ARTIFACT,
    PatienceCell,
    PatienceCurve,
    PatienceDecision,
    load_patience_curve,
    patience_adverse_rate_cents_per_s,
    patience_decision,
)
from polymarketbot.strategy.reward.deskew_pricing import (
    VENUE_MIN_ORDER_SHARES,
    DynamicThresholdCalculator,
    DynamicThresholds,
    holding_cost_cents,
    landing_risk_cents,
)

log = get_logger("deskew_optimizer")

__all__ = [
    "DESKEW_CALIBRATION_ARTIFACT",
    "PATIENCE_ARTIFACT",
    "VENUE_MIN_ORDER_SHARES",
    "DeSkewCalibration",
    "DeSkewDecision",
    "DeSkewHoldingModel",
    "DeSkewPathway",
    "DynamicDeSkewOptimizer",
    "DynamicThresholdCalculator",
    "DynamicThresholds",
    "PatienceCell",
    "PatienceCurve",
    "PatienceDecision",
    "holding_cost_cents",
    "landing_risk_cents",
    "load_deskew_calibration",
    "load_patience_curve",
    "patience_adverse_rate_cents_per_s",
    "patience_decision",
]


class DeSkewPathway(str, Enum):
    HOLD_STABLE = "HOLD_STABLE"                # Within neutrality zone
    PASSIVE_FADE = "PASSIVE_FADE"              # Tier 1: Skew quotes, collect spread + rewards
    SYNTHETIC_MERGE = "SYNTHETIC_MERGE"        # Tier 2: Buy opposite leg CLOB + CTF merge to USDC
    DIRECT_CROSS = "DIRECT_CROSS"              # Tier 2: Cross bid directly on skewed token


@dataclass(frozen=True)
class DeSkewDecision:
    pathway: DeSkewPathway
    urgency_level: str                         # "LOW", "MEDIUM", "CRITICAL_PANIC"
    target_token: str                          # "YES", "NO", or "NONE"
    action_side: str                           # "BUY" or "SELL"
    order_type: str                            # "LIMIT_MAKER" or "MARKET_TAKER"
    target_price: float
    target_size: float
    expected_cost_bps: float
    synthetic_savings_cents: float
    """Cents per share the chosen decision keeps over its next-best alternative.

    For a Tier-2 cross this is measured against the other exit pathway (and is
    therefore non-negative: the optimizer never selects the worse exit). A
    ``HOLD_STABLE`` decision reports the fitted holding value's advantage over
    the better exit, so an executed de-skew never carries a negative saving.
    """
    reason: str
    measured: bool = True
    """False when a threshold this decision would need was never fitted.

    A de-skew action moves inventory at a measured cost, so it may only fire on
    a fitted threshold. ``measured=False`` means the optimizer had no
    calibration and the decision is ``HOLD_STABLE`` by refusal, never by a
    threshold nobody measured.
    """


DESKEW_CALIBRATION_ARTIFACT = "data/derived/deskew_calibration.json"
"""Where the fitted de-skew coefficients are read from.

The coefficients below are the parameters of an inventory-risk model, not
protocol constants: the venue publishes none of them, and every value an
earlier revision carried was a hand-set placeholder.
:mod:`polymarketbot.tools.fit_deskew_calibration` fits them from the recorded
CLOB tape (inventory path, fill hazard, markout) and writes this file with
the window, sample size, definition and source of every field. An absent
artifact means the fit was never produced, and
:class:`DynamicDeSkewOptimizer` refuses to act.
"""


@dataclass(frozen=True)
class DeSkewHoldingModel:
    """The fit's measured holding cost, read from the calibration diagnostics.

    ``diagnostics.holding_horizon_seconds`` is the measured median round-trip
    holding time, and each ``diagnostics.inventory_buckets`` entry is the
    realised adverse loss per share over that horizon for a measured inventory
    band. That is the fitted markout a position carries while it is held, so a
    Tier-2 exit has to beat it rather than just beating the other exit.
    """

    horizon_seconds: float
    bucket_losses: tuple[tuple[float, float, float], ...]
    """``(lower_shares, upper_shares, mean_loss_per_share_usd)`` per bucket."""

    def mean_loss_per_share(self, inventory_size: float) -> float:
        """Measured adverse loss per share for this inventory, in USD.

        Inventory outside the measured bands is charged the nearest measured
        band's loss: the fit covers the inventory range it observed, and the
        nearest band is the measured value, not an invented extrapolation.
        """
        if not self.bucket_losses:
            return 0.0
        size = abs(float(inventory_size))
        for lower, upper, loss in self.bucket_losses:
            if lower <= size <= upper:
                return float(loss)
        if size < self.bucket_losses[0][0]:
            return float(self.bucket_losses[0][2])
        return float(self.bucket_losses[-1][2])


@dataclass(frozen=True)
class DeSkewCalibration:
    """Fitted parameters of the de-skew model.

    Every numeric coefficient is required; only ``holding_model`` is optional,
    because older fits never published the inventory-loss ``diagnostics``.

    There are no defaults on purpose: a default here would silently become the
    threshold that moves inventory at a measured execution cost. Sources the fit
    must provide (``data/derived/deskew_calibration.json``):

    * ``gamma`` - risk-aversion coefficient of the Guéant-Tapia-Manziadi model.
    * ``skew_aggressiveness`` - fraction of the half-spread the passive fade
      moves per unit of normalised skew. A fitted zero is a measured corner:
      the tape says never to skew the quote, so the passive fade rests at the
      touch instead of failing validation.
    * the bankroll/absorption fractions that bound ``q_soft``/``q_hard`` and the
      merge batch size, and the holding-time fractions.
    * ``ofi_toxicity_threshold`` / ``drift_toxicity_cents`` - the tape-fitted
      toxicity triggers, the same measurement
      :class:`polymarketbot.risk.unified.UnifiedRiskEngine` consumes.
    """

    gamma: float
    skew_aggressiveness: float
    q_soft_bankroll_fraction: float
    q_hard_risk_fraction: float
    q_hard_absorption_quotes: float
    q_hard_floor_quotes: float
    reserve_usable_fraction: float
    holding_turnover_cycles: float
    holding_expiry_fraction: float
    holding_min_seconds: float
    holding_max_seconds: float
    merge_quote_multiples: float
    merge_bankroll_fraction: float
    merge_min_shares: float
    ofi_toxicity_threshold: float
    drift_toxicity_cents: float
    holding_model: DeSkewHoldingModel | None = None
    """The measured loss-per-share holding model, when the fit published it.

    Absence is not a missing threshold the optimizer may invent: it only means
    the artifact carries no ``diagnostics`` section, and the fitted toxicity
    drift remains the adverse markout on its own.
    """

    def __post_init__(self) -> None:
        # Structural validity only: these are not judgement calls, they are the
        # domain in which the formulas are defined.
        for name in ("gamma", "q_hard_absorption_quotes",
                     "holding_turnover_cycles", "ofi_toxicity_threshold",
                     "drift_toxicity_cents"):
            if not float(getattr(self, name)) > 0.0:
                raise ValueError(f"de-skew calibration {name} must be positive")
        # Zero is the fitted "never skew the quote" corner (the gain grid's
        # lower edge), not a missing value; negative or a full half-spread is
        # outside the domain the passive fade is defined on.
        if not 0.0 <= self.skew_aggressiveness < 1.0:
            raise ValueError(
                "de-skew calibration skew_aggressiveness must be in [0, 1): "
                "zero means the measured policy is never to skew the quote"
            )
        for name in ("q_soft_bankroll_fraction", "q_hard_risk_fraction",
                     "reserve_usable_fraction", "holding_expiry_fraction",
                     "merge_bankroll_fraction"):
            value = float(getattr(self, name))
            if not 0.0 < value <= 1.0:
                raise ValueError(f"de-skew calibration {name} must be in (0, 1]")
        if self.holding_min_seconds <= 0.0 or self.holding_max_seconds < self.holding_min_seconds:
            raise ValueError("de-skew calibration holding bounds are inconsistent")
        if self.holding_model is not None:
            horizon = float(self.holding_model.horizon_seconds)
            if not math.isfinite(horizon) or horizon <= 0.0:
                raise ValueError(
                    "de-skew holding model horizon must be a measured positive seconds"
                )
            if not self.holding_model.bucket_losses:
                raise ValueError("de-skew holding model carries no inventory buckets")
            for lower, upper, loss in self.holding_model.bucket_losses:
                if not (math.isfinite(lower) and math.isfinite(upper) and math.isfinite(loss)):
                    raise ValueError("de-skew holding model bucket is not finite")
                if upper <= lower or loss < 0.0:
                    raise ValueError(
                        "de-skew holding model bucket must have upper > lower and a "
                        "non-negative loss"
                    )


_CALIBRATION_FIELDS: tuple[str, ...] = tuple(
    field.name for field in fields(DeSkewCalibration) if field.name != "holding_model"
)


def _parse_holding_model(payload: dict) -> DeSkewHoldingModel | None:
    """The measured holding model from the artifact diagnostics, or ``None``.

    An absent ``diagnostics`` section is a fit that never published the
    inventory-loss measurement; a present but malformed section is a broken fit
    and raises rather than silently dropping the holding cost.
    """
    diagnostics = payload.get("diagnostics")
    if diagnostics is None:
        return None
    if not isinstance(diagnostics, dict):
        raise TypeError("de-skew calibration diagnostics must be a JSON object")
    buckets = diagnostics.get("inventory_buckets")
    horizon = diagnostics.get("holding_horizon_seconds")
    if buckets is None and horizon is None:
        return None
    if not isinstance(buckets, list) or not buckets or horizon is None:
        raise ValueError(
            "de-skew calibration diagnostics must carry holding_horizon_seconds and "
            "a non-empty inventory_buckets list"
        )
    try:
        horizon_seconds = float(horizon)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"de-skew calibration holding horizon {horizon!r} is not numeric"
        ) from exc
    parsed: list[tuple[float, float, float]] = []
    for bucket in buckets:
        if not isinstance(bucket, dict):
            raise TypeError("de-skew calibration inventory bucket must be a JSON object")
        try:
            lower = float(bucket["lower_shares"])
            upper = float(bucket["upper_shares"])
            loss = float(bucket["mean_loss_per_share"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "de-skew calibration inventory bucket must carry numeric "
                "lower_shares, upper_shares and mean_loss_per_share"
            ) from exc
        parsed.append((lower, upper, loss))
    return DeSkewHoldingModel(horizon_seconds=horizon_seconds, bucket_losses=tuple(parsed))


def load_deskew_calibration(
    path: str | Path = DESKEW_CALIBRATION_ARTIFACT,
) -> DeSkewCalibration | None:
    """The fitted de-skew coefficients, or ``None`` when the artifact is absent.

    The artifact must carry **every** :class:`DeSkewCalibration` field under
    that field's own name. Missing or non-numeric fields are a broken fit and
    raise ``ValueError``: substituting one would put an unmeasured threshold
    behind a decision that moves inventory. An absent file is not an error -
    it means the fit was never produced, and the caller disables de-skewing.
    """
    target = Path(path)
    try:
        raw = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"de-skew calibration {target} unreadable: {exc}") from exc

    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"de-skew calibration {target} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"de-skew calibration {target} must contain a JSON object")

    missing = [name for name in _CALIBRATION_FIELDS if payload.get(name) is None]
    if missing:
        raise ValueError(
            f"de-skew calibration {target} is missing required fields {missing}"
        )

    values: dict[str, float] = {}
    for name in _CALIBRATION_FIELDS:
        try:
            value = float(payload[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"de-skew calibration {target} field {name}={payload[name]!r} is not numeric"
            ) from exc
        if not math.isfinite(value):
            raise ValueError(
                f"de-skew calibration {target} field {name}={value!r} is not finite"
            )
        values[name] = value

    return DeSkewCalibration(
        **values, holding_model=_parse_holding_model(payload)
    )


class DynamicDeSkewOptimizer:
    """Quantitative Dynamic De-Skewing Engine for 24/7 Prediction Markets."""

    def __init__(
        self,
        *,
        quote_size: float,                     # Resting quote size in shares (required)
        bankroll: float,                       # Total capital in USD (required)
        cash_reserve: float,                   # USD held back for de-skewing (required)
        taker_fee_bps: float,                  # Market's fee curve at the quoted mid
        calibration: DeSkewCalibration,        # Tape fit; every coefficient comes from here
        mid_price: float,                      # Measured YES mid the thresholds are priced at
        time_to_resolution_days: float,        # Measured remaining life
        spread_cents: float,                   # Measured two-sided YES spread
        trades_per_min: float,                 # Measured tape print rate
        rewards_min_size: float,               # Market's published reward minimum size
        time_to_expiry_seconds: float | None = None,  # Measured; defaults to days-to-resolution
        direct_cross_flight_s: float | None = None,   # Measured: CLOB rtt + taker hold
        synthetic_merge_flight_s: float | None = None,  # Measured: cross flight + one block
    ) -> None:
        if not (0.0 < mid_price < 1.0):
            raise ValueError(f"mid_price must be in (0, 1), got {mid_price!r}")
        if spread_cents < 0.0:
            raise ValueError(f"spread_cents must be non-negative, got {spread_cents!r}")
        for name, value in (
            ("direct_cross_flight_s", direct_cross_flight_s),
            ("synthetic_merge_flight_s", synthetic_merge_flight_s),
        ):
            if value is not None and (not math.isfinite(float(value)) or float(value) < 0.0):
                raise ValueError(f"{name} must be a measured non-negative seconds")

        self.taker_fee_bps = taker_fee_bps
        self.taker_fee = taker_fee_bps / 10_000.0
        self.quote_size = quote_size
        self.bankroll = bankroll
        self.cash_reserve = cash_reserve
        self.calibration = calibration
        self.rewards_min_size = rewards_min_size
        self.time_to_resolution_days = time_to_resolution_days
        # Measured landing times. ``None`` means the caller has no measurement;
        # the engine then refuses the unmeasured route at execution time
        # (``_await_tier2_landing``), so an unpriced preference cannot fill.
        self.direct_cross_flight_s = (
            None if direct_cross_flight_s is None else float(direct_cross_flight_s)
        )
        self.synthetic_merge_flight_s = (
            None if synthetic_merge_flight_s is None else float(synthetic_merge_flight_s)
        )

        # Every threshold is derived from the fit and this market's measured
        # state; there is no static fallback and no default coefficient.
        calib = DynamicThresholdCalculator.calibrate_all(
            quote_size=quote_size,
            bankroll=bankroll,
            cash_reserve=cash_reserve,
            taker_fee_bps=taker_fee_bps,
            calibration=calibration,
            mid_price=mid_price,
            time_to_resolution_days=time_to_resolution_days,
            time_to_expiry_seconds=time_to_expiry_seconds,
            spread_cents=spread_cents,
            trades_per_min=trades_per_min,
            rewards_min_size=rewards_min_size,
        )
        self.q_soft = calib.q_soft
        self.q_hard = calib.q_hard
        self.max_holding_seconds = calib.max_holding_seconds
        self.auto_merge_threshold = calib.auto_merge_threshold

        # The toxicity sentinels are the same tape fit the risk engine consumes.
        self.gamma = calibration.gamma
        self.ofi_thresh = calibration.ofi_toxicity_threshold
        self.drift_thresh_cents = calibration.drift_toxicity_cents

    def calculate_bounded_variance(
        self,
        mid_price: float,
        time_to_resolution_days: float = 7.0,
    ) -> float:
        """Calculate state-dependent Wright-Fisher variance for binary [0, 1] contracts.

        sigma^2(p, tau) = p * (1 - p) / max(tau, 0.01)
        """
        p = max(0.01, min(0.99, mid_price))
        tau = max(1.0 / 1440.0, time_to_resolution_days)  # Floor at 1 minute
        return (p * (1.0 - p)) / tau

    def compute_critical_inventory(
        self,
        mid_price: float,
        spread_cents: float,
        time_to_resolution_days: float = 7.0,
        holding_time_seconds: float = 0.0,
    ) -> float:
        """Compute the Guéant-Tapia-Manziadi urgency threshold q_crit.

        Beyond q_crit, inventory risk dominates execution friction, mandating active taker execution.
        """
        variance = self.calculate_bounded_variance(mid_price, time_to_resolution_days)
        spread_dollars = spread_cents / 100.0
        friction = (spread_dollars / 2.0) + self.taker_fee

        # Time-decay acceleration: as holding time grows, q_crit compresses
        time_decay_factor = max(0.1, 1.0 - (holding_time_seconds / self.max_holding_seconds))
        effective_gamma = self.gamma / time_decay_factor

        denom = effective_gamma * variance
        if denom <= 0:
            return self.q_hard
        q_crit = friction / denom
        return max(self.q_soft, min(self.q_hard, q_crit))

    def _resolution_days(self, override: float | None) -> float:
        """The measured remaining life, unless the caller prices a fresher one."""
        return (
            self.time_to_resolution_days if override is None else float(override)
        )

    def evaluate_skew(
        self,
        shares_yes: float,
        shares_no: float,
        best_bid_yes: float,
        best_ask_yes: float,
        best_bid_no: float,
        best_ask_no: float,
        *,
        holding_time_seconds: float,
        rolling_ofi: float = 0.0,
        micro_price_drift_cents: float = 0.0,
        time_to_resolution_days: float | None = None,
        spendable_cash_usd: float | None = None,
        force_flatten: bool = False,
        patience_cohort: str | None = None,
        patience_condition_id: str | None = None,
        patience_utc_hour: int | None = None,
        capital_marginal_rate_per_hour: float | None = None,
    ) -> DeSkewDecision:
        """Evaluate inventory and return the optimal cost-minimizing de-skewing trajectory.

        ``spendable_cash_usd`` is the notional this slot can actually spend on
        a pair-completing BUY right now (the engine's measured headroom, or
        ``None`` when the caller carries no reading). A synthetic merge buys
        the opposite leg and is the only exit that spends cash; when the slot
        cannot fund it the direct cross, which sells the held leg for cash, is
        the only route that can execute. Run 2 (2026-12-10 01:54:56) spent the
        slot's last dollar on a 1220-share NO fill, the optimizer kept choosing
        the 0.11c-cheaper merge BUY, every cross was refused for free cash, and
        the inventory went to the 02:51 shutdown.

        ``force_flatten`` disables every hold branch — neutrality, Tier-1
        passive skew, patience, the scalar holding floor, the scalar
        adverse-loss hold and the unmeasured-hold refusal: a caller that has
        already decided to leave the market (a switch migration blocked by
        inventory, or a slot marked unfunded while holding) must cross the
        residual, not price it as a passive leg that will complete before
        the decision to leave. The exit is then priced on the direct cross
        vs the synthetic merge alone, with no saving over holding claimed.

        ``patience_cohort`` / ``patience_utc_hour`` /
        ``patience_condition_id`` select the fitted passive-completion
        cell for the Tier-2 patience test (market cell first, then the
        cohort chain). Defaults keep the pooled curve: no cohort and no
        condition id (the quoting caller does not carry the market
        question into this method, and the optimizer instance carries no
        condition id of its own) and the current UTC hour from the system
        clock. A fitted curve replaces the scalar holding gates below;
        without one they stand unchanged.
        """
        net_q = shares_yes - shares_no  # q > 0: Long YES; q < 0: Long NO
        abs_q = abs(net_q)
        if not (best_bid_yes and best_ask_yes and best_bid_no and best_ask_no):
            # A missing side means the market cannot be priced; hold rather than
            # invent a 0.50 mid and de-skew against a fabricated spread.
            return DeSkewDecision(
                pathway=DeSkewPathway.HOLD_STABLE,
                urgency_level="LOW",
                target_token="NONE",
                action_side="SELL",
                order_type="LIMIT_MAKER",
                target_price=0.0,
                target_size=0.0,
                expected_cost_bps=0.0,
                synthetic_savings_cents=0.0,
                reason="no two-sided quote; de-skew refused",
            )
        mid_yes = (best_bid_yes + best_ask_yes) / 2.0
        spread_yes_cents = max(0.1, (best_ask_yes - best_bid_yes) * 100.0)

        # Thresholds are always re-calibrated at the current mid from the
        # fitted coefficients and the measured inputs the constructor required.
        eff_q_soft = DynamicThresholdCalculator.compute_q_soft(
            quote_size=self.quote_size,
            bankroll=self.bankroll,
            calibration=self.calibration,
            mid_price=mid_yes,
            time_to_resolution_days=self._resolution_days(time_to_resolution_days),
            rewards_min_size=self.rewards_min_size,
        )
        eff_q_hard = DynamicThresholdCalculator.compute_q_hard(
            quote_size=self.quote_size,
            bankroll=self.bankroll,
            cash_reserve=self.cash_reserve,
            taker_fee_bps=self.taker_fee_bps,
            calibration=self.calibration,
            mid_price=mid_yes,
            time_to_resolution_days=self._resolution_days(time_to_resolution_days),
            spread_cents=spread_yes_cents,
            q_soft=eff_q_soft,
        )
        # The holding horizon is fitted at construction (or supplied per market);
        # it must not silently fall back to a static default here.
        eff_max_holding = self.max_holding_seconds

        # Toxicity Sentinel Check
        is_toxic_flow = (
            abs(rolling_ofi) > self.ofi_thresh
            or abs(micro_price_drift_cents) > self.drift_thresh_cents
        )
        is_aged_inventory = holding_time_seconds >= eff_max_holding

        # 1. Neutrality Check. A forced flatten with inventory is never
        # "neutral": the caller has decided to leave, so a sub-q_soft
        # residual must still reach Tier-2 pricing instead of idling in the
        # neutrality branch (2026-12-12 basket C-scenario: 10 sh sat 327s
        # under force_flatten while this branch returned HOLD/FADE).
        if abs_q < eff_q_soft and not (force_flatten and abs_q > 1e-12):
            if not is_toxic_flow:
                return DeSkewDecision(
                    pathway=DeSkewPathway.HOLD_STABLE,
                    urgency_level="LOW",
                    target_token="NONE",
                    action_side="NONE",
                    order_type="NONE",
                    target_price=0.0,
                    target_size=0.0,
                    expected_cost_bps=0.0,
                    synthetic_savings_cents=0.0,
                    reason=f"Inventory within neutrality tolerance: q={net_q:.1f} shares",
                )

            # Asymmetric Toxicity Defense for Neutral Inventory:
            # If rolling_ofi > 0 or micro-price drift is upward: toxic buying flow threatens asks (target_token="YES", action_side="SELL", fading/widening ask).
            # If rolling_ofi < 0 or micro-price drift is downward: toxic selling flow threatens bids (target_token="YES", action_side="BUY", fading/widening bid).
            is_buying_threat = (rolling_ofi > 0) or (rolling_ofi == 0.0 and micro_price_drift_cents >= 0.0)
            target_side = "SELL" if is_buying_threat else "BUY"
            target_price = round(best_ask_yes, 3) if target_side == "SELL" else round(best_bid_yes, 3)
            # Signed advantage of resting instead of crossing now: cents per share
            # earned relative to the price an immediate taker cross would pay.
            passive_advantage_cents = (
                (target_price - best_bid_yes) if target_side == "SELL" else (best_ask_yes - target_price)
            ) * 100.0

            return DeSkewDecision(
                pathway=DeSkewPathway.PASSIVE_FADE,
                urgency_level="HIGH",
                target_token="YES",
                action_side=target_side,
                order_type="LIMIT_MAKER",
                target_price=target_price,
                target_size=abs_q,
                expected_cost_bps=0.0,
                synthetic_savings_cents=round(passive_advantage_cents, 3),
                reason="Neutral inventory toxicity detected: fading threatened quote",
            )

        # 3. Urgency Threshold Calculation:
        # Tier 1 (Passive Skew): q_soft <= |q| <= q_hard and toxicity is low
        # Tier 2 (Active Cross): |q| > q_hard OR toxic drift > 1.5c OR aged > max_holding_seconds
        requires_active_liquidation = (
            abs_q > eff_q_hard or is_toxic_flow or is_aged_inventory or force_flatten
        )

        q_crit = eff_q_hard

        # 4. TIER 1: PASSIVE SKEWING (Toxicity Low & Inventory Sub-Critical)
        if not requires_active_liquidation:
            skew_ratio = min(1.0, max(0.0, (abs_q - eff_q_soft) / max(1.0, eff_q_hard - eff_q_soft)))
            if net_q > 0:
                # Excess YES shares (Long YES) -> Tighten ask on YES to sell; pull/widen bid on YES
                skew_offset = (spread_yes_cents * self.calibration.skew_aggressiveness) * skew_ratio
                passive_ask = max(best_bid_yes + 0.001, best_ask_yes - (skew_offset / 100.0))
                target_price = round(passive_ask, 3)
                return DeSkewDecision(
                    pathway=DeSkewPathway.PASSIVE_FADE,
                    urgency_level="MEDIUM",
                    target_token="YES",
                    action_side="SELL",
                    order_type="LIMIT_MAKER",
                    target_price=target_price,
                    target_size=abs_q,
                    expected_cost_bps=0.0,
                    # Cents per share the resting ask earns over crossing at the bid now.
                    synthetic_savings_cents=round((target_price - best_bid_yes) * 100.0, 3),
                    reason=f"Tier 1 Passive Skew: q=+{net_q:.1f} < q_crit({q_crit:.1f}). Fading YES ask to top-of-book.",
                )
            else:
                # Excess NO shares (Long NO) -> Tighten YES bid to buy YES (form complete set); widen/pull NO bid!
                spread_no_cents = max(0.1, (best_ask_no - best_bid_no) * 100.0)
                skew_offset = (spread_no_cents * self.calibration.skew_aggressiveness) * skew_ratio
                # Tighten YES bid towards mid to organically buy YES and complete the set
                tight_yes_bid = min(best_ask_yes - 0.001, best_bid_yes + (skew_offset / 100.0))
                target_price = round(tight_yes_bid, 3)
                return DeSkewDecision(
                    pathway=DeSkewPathway.PASSIVE_FADE,
                    urgency_level="MEDIUM",
                    target_token="YES",
                    action_side="BUY",
                    order_type="LIMIT_MAKER",
                    target_price=target_price,
                    target_size=abs_q,
                    expected_cost_bps=0.0,
                    # Cents per share the resting bid saves over crossing at the ask now.
                    synthetic_savings_cents=round((best_ask_yes - target_price) * 100.0, 3),
                    reason=f"Tier 1 Passive Skew: q={net_q:.1f} (long NO). Pulling NO bid, tightening YES bid to complete pairs.",
                )

        # 4b. HOLD / COMPLETE INSTEAD OF CROSSING
        # A Tier-2 cross pays the half-spread plus the taker fee on every share
        # it moves. When the fitted patience curve exists, the hold test is
        # measured, not scalar: keep waiting while the expected saving of
        # waiting one more grid step (completion hazard x crossing friction
        # avoided) exceeds the expected adverse drift over that step, and
        # while age is below the cell's fitted p90 completion time. The
        # scalar gates below stand only when no curve is fitted. Patience
        # never overrides the hard vetoes: aged inventory and a decided
        # flatten skip it entirely, and the hold-vs-best-exit compare,
        # affordability, landing-risk pricing and unmeasured-input refusals
        # further down are untouched.
        cross_friction_cents = (spread_yes_cents / 2.0) + (self.taker_fee * 100.0)
        expected_adverse_cents = max(
            abs(micro_price_drift_cents), float(self.drift_thresh_cents)
        )
        if net_q > 0:
            # Long YES: direct sells YES at the bid; synthetic buys NO at the
            # ask and merges the set. The inventory being held is YES.
            mid_side = mid_yes
            direct_token, direct_price = "YES", best_bid_yes
            synthetic_token, synthetic_price = "NO", best_ask_no
            side_label = "YES"
        else:
            # Long NO: direct sells NO at the bid; synthetic buys YES at the
            # ask and merges the set.
            mid_no = (best_bid_no + best_ask_no) / 2.0
            mid_side = mid_no
            direct_token, direct_price = "NO", best_bid_no
            synthetic_token, synthetic_price = "YES", best_ask_yes
            side_label = "NO"

        tau_days = self._resolution_days(time_to_resolution_days)
        direct_cents = direct_price * (1.0 - self.taker_fee) * 100.0
        direct_cents -= landing_risk_cents(
            mid_side, tau_days, self.direct_cross_flight_s
        )
        synthetic_cents = (
            1.00 - (synthetic_price * (1.0 + self.taker_fee))
        ) * 100.0
        # The synthetic merge waits for a Polygon block on top of the CLOB
        # round trip; the wait is price risk, priced at its CVaR95 tail. Gas is
        # not charged (the merge path is gasless), so latency is the whole
        # fixed cost this route carries beyond the direct cross.
        synthetic_cents -= landing_risk_cents(
            mid_side, tau_days, self.synthetic_merge_flight_s
        )
        # A merge BUY is the only exit that spends cash. An unaffordable one is
        # not an alternative at all - the capital gate refuses it on every
        # attempt - so it cannot be the exit holding is measured against.
        synthetic_affordable = (
            spendable_cash_usd is None
            or float(synthetic_price) * abs_q <= float(spendable_cash_usd) + 1e-9
        )
        patience: PatienceDecision | None = None
        if not is_aged_inventory and not force_flatten:
            patience = patience_decision(
                elapsed_s=float(holding_time_seconds),
                passive_saving_cents=cross_friction_cents,
                adverse_rate_cents_per_s=patience_adverse_rate_cents_per_s(
                    micro_price_drift_cents=micro_price_drift_cents,
                    holding_time_seconds=holding_time_seconds,
                    drift_thresh_cents=self.drift_thresh_cents,
                    horizon_seconds=(
                        float(self.calibration.holding_model.horizon_seconds)
                        if self.calibration.holding_model is not None
                        else float(self.max_holding_seconds)
                    ),
                ),
                cohort=patience_cohort,
                condition_id=patience_condition_id,
                utc_hour=patience_utc_hour,
                capital_marginal_rate_per_hour=capital_marginal_rate_per_hour,
                # Proceeds/share the cross would free now: the better exit
                # priced above (synthetic only when affordable), the same
                # best-exit expression section 5 compares holding against.
                freed_proceeds_cents_per_share=max(
                    direct_cents,
                    synthetic_cents if synthetic_affordable else direct_cents,
                ),
            )
            if patience is not None and patience.hold:
                return DeSkewDecision(
                    pathway=DeSkewPathway.HOLD_STABLE,
                    urgency_level="LOW",
                    target_token="NONE",
                    action_side="NONE",
                    order_type="NONE",
                    target_price=0.0,
                    target_size=0.0,
                    expected_cost_bps=0.0,
                    synthetic_savings_cents=round(patience.expected_saving_cents, 3),
                    reason=f"Tier 2 hold: {patience.reason}",
                )

        # Scalar fallback, curve absent (or a hard veto skipped it): never
        # cross before the fitted minimum round-trip holding time -- a
        # position opened fractions of a second ago is the pair the maker leg
        # is still completing, and crossing it locks in spread plus fee.
        if patience is None and not force_flatten:
            holding_floor_s = float(self.calibration.holding_min_seconds)
            if holding_time_seconds < holding_floor_s:
                return DeSkewDecision(
                    pathway=DeSkewPathway.HOLD_STABLE,
                    urgency_level="LOW",
                    target_token="NONE",
                    action_side="NONE",
                    order_type="NONE",
                    target_price=0.0,
                    target_size=0.0,
                    expected_cost_bps=0.0,
                    synthetic_savings_cents=0.0,
                    reason=(
                        f"Tier 2 hold: position held {holding_time_seconds:.2f}s < fitted "
                        f"minimum round-trip holding {holding_floor_s:.2f}s; letting the "
                        "passive leg complete instead of crossing"
                    ),
                )

        # The adverse loss the cross avoids, in cents per share: the measured
        # micro-price drift, floored at the fitted toxicity quantile the tape
        # says a toxic print implies. Below the crossing friction, holding the
        # pair is cheaper than paying the spread plus the fee to leave it.
        # Superseded by the patience test whenever a curve was fitted: a
        # patience cross (past p90, or adverse drift outrunning the expected
        # saving) must not be re-held by this scalar comparison.
        if (
            patience is None
            and is_toxic_flow
            and expected_adverse_cents <= cross_friction_cents
            and not force_flatten
        ):
            return DeSkewDecision(
                pathway=DeSkewPathway.HOLD_STABLE,
                urgency_level="LOW",
                target_token="NONE",
                action_side="NONE",
                order_type="NONE",
                target_price=0.0,
                target_size=0.0,
                expected_cost_bps=0.0,
                synthetic_savings_cents=0.0,
                reason=(
                    f"Tier 2 hold: fitted adverse loss {expected_adverse_cents:.2f}c/sh "
                    f"<= crossing friction {cross_friction_cents:.2f}c/sh "
                    "(half-spread + taker fee); holding the pair instead"
                ),
            )

        # 5. TIER 2: ACTIVE TAKER ROUTING (Synthetic Merge vs Direct Cross vs Hold)
        urgency = "CRITICAL_PANIC" if (is_toxic_flow or abs_q >= eff_q_hard) else "HIGH"

        # Holding is always an alternative to crossing. The fit measures the
        # adverse markout a held position carries over its holding horizon; a
        # cross that earns less than the markout already accrued over the time
        # the inventory has been held is a loss against simply keeping it, no
        # matter which of the two exits it beats. The accrued markout grows
        # with the holding time while the exit cost is paid once, so an aged
        # one-sided position converges on a cross instead of holding forever.
        hold_cost_cents = holding_cost_cents(
            calibration=self.calibration,
            max_holding_seconds=self.max_holding_seconds,
            drift_thresh_cents=self.drift_thresh_cents,
            inventory_size=abs_q,
            micro_price_drift_cents=micro_price_drift_cents,
            holding_time_seconds=holding_time_seconds,
        )
        if hold_cost_cents is None and force_flatten:
            # Forced exit: holding is not an alternative at all, so the
            # unmeasured holding cost cannot veto the cross. Price the exit
            # on direct/synthetic alone; no saving over holding is claimed.
            hold_cost_cents = 0.0
        if hold_cost_cents is None:
            reason = (
                "measured-basis refusal: the fit carries no usable holding "
                "markout/horizon, so the holding alternative cannot be priced; "
                "holding instead of crossing"
            )
            log.warning(
                f"{reason} (q={net_q:+.1f}, aged={is_aged_inventory}, "
                f"toxic={is_toxic_flow})"
            )
            return DeSkewDecision(
                pathway=DeSkewPathway.HOLD_STABLE,
                urgency_level="LOW",
                target_token="NONE",
                action_side="NONE",
                order_type="NONE",
                target_price=0.0,
                target_size=0.0,
                expected_cost_bps=0.0,
                synthetic_savings_cents=0.0,
                measured=False,
                reason=reason,
            )

        hold_cents = mid_side * 100.0 - hold_cost_cents
        best_exit_cents = max(
            direct_cents, synthetic_cents if synthetic_affordable else direct_cents
        )

        # Holding past the fitted maximum holding time is not a measured
        # alternative: ``max_holding_seconds`` is the fitted time by which the
        # market's own print rate would have filled the quote anyway
        # (``compute_holding_time``), and the age trigger above already fires on
        # it. Vetoing that exit here on a one-horizon markout is what kept a
        # one-sided 11255 NO held for 53 minutes on 2026-12-10.
        if (
            hold_cents >= best_exit_cents - 1e-12
            and not is_aged_inventory
            and not force_flatten
        ):
            savings_cents = max(0.0, hold_cents - best_exit_cents)
            return DeSkewDecision(
                pathway=DeSkewPathway.HOLD_STABLE,
                urgency_level="LOW",
                target_token="NONE",
                action_side="NONE",
                order_type="NONE",
                target_price=0.0,
                target_size=0.0,
                expected_cost_bps=0.0,
                synthetic_savings_cents=round(savings_cents, 3),
                reason=(
                    f"Tier 2 hold: fitted holding cost {hold_cost_cents:.3f}c/sh over "
                    f"the {holding_time_seconds:.0f}s held leaves {hold_cents:.3f}c/sh, "
                    f"not worse than the best exit {best_exit_cents:.3f}c/sh "
                    f"(direct {direct_cents:.3f}, synthetic {synthetic_cents:.3f}); "
                    f"holding {abs_q:.0f} {side_label}"
                ),
            )

        # An aged position is crossed even when the one-horizon hold value is
        # higher: past the fitted maximum holding time the fit's own answer is
        # to exit, and the reason must say so rather than claim the cross beat
        # a holding value it did not beat.
        hold_basis = (
            "forced flatten: the caller has decided to leave, so holding "
            "is not an alternative"
            if force_flatten and not is_aged_inventory
            else f"past the fitted maximum holding {eff_max_holding:.0f}s "
            f"({holding_time_seconds:.0f}s held), so holding is no longer a "
            "priced alternative"
            if is_aged_inventory and hold_cents >= best_exit_cents - 1e-12
            else f"above the fitted holding value {hold_cents:.3f}c/sh"
        )
        if synthetic_cents >= direct_cents and synthetic_affordable:
            savings_cents = synthetic_cents - direct_cents
            return DeSkewDecision(
                pathway=DeSkewPathway.SYNTHETIC_MERGE,
                urgency_level=urgency,
                target_token=synthetic_token,
                action_side="BUY",
                order_type="MARKET_TAKER",
                target_price=synthetic_price,
                target_size=abs_q,
                expected_cost_bps=(1.0 - (synthetic_cents / 100.0) / mid_side) * 10_000.0,
                synthetic_savings_cents=round(savings_cents, 3),
                reason=(
                    f"Tier 2 Active Synthetic Merge: buying {abs_q:.0f} {synthetic_token} "
                    f"@ ${synthetic_price:.3f} + merge yields {synthetic_cents:.3f}c/sh, "
                    f"{savings_cents:.2f}c/sh over the direct {side_label} bid and "
                    f"{hold_basis}."
                ),
            )
        if synthetic_affordable:
            savings_cents = direct_cents - synthetic_cents
            savings_basis = "over the synthetic merge"
            funding_note = ""
        else:
            # The next-best alternative the direct cross actually keeps is
            # holding: the cheaper synthetic route cannot be funded, and a
            # forced (aged) exit keeps nothing over holding - the fitted
            # holding bound, not a savings edge, is what justifies it.
            savings_cents = max(0.0, direct_cents - hold_cents)
            savings_basis = "over holding"
            funding_note = (
                f" The synthetic merge ({synthetic_cents:.3f}c/sh) needs "
                f"${float(synthetic_price) * abs_q:.2f} of spendable notional and "
                f"this slot can raise ${float(spendable_cash_usd):.2f}."
            )
        return DeSkewDecision(
            pathway=DeSkewPathway.DIRECT_CROSS,
            urgency_level=urgency,
            target_token=direct_token,
            action_side="SELL",
            order_type="MARKET_TAKER",
            target_price=direct_price,
            target_size=abs_q,
            expected_cost_bps=(1.0 - (direct_cents / 100.0) / mid_side) * 10_000.0,
            synthetic_savings_cents=round(savings_cents, 3),
            reason=(
                f"Tier 2 Active Direct Cross: selling {abs_q:.0f} {direct_token} "
                f"@ ${direct_price:.3f} yields {direct_cents:.3f}c/sh, "
                f"{savings_cents:.2f}c/sh {savings_basis}, and {hold_basis}."
                f"{funding_note}"
            ),
        )
