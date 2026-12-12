"""Production-grade Risk Management System for Polymarket Liquidity Rewards.

Enforces:
1. Hard Capital & Position Limits ($300 bankroll, $60/market, 150 shares/token).
2. Max Drawdown & Daily Loss Circuit Breakers ($15/5% daily loss, $30/10% drawdown).
3. Price Jump & High-Frequency Volatility Breaker: a per-market jump beyond the
   market's own measured 60 s realised volatility (k-sigma control limit) enters
   a cooldown derived from the same measurement.
4. Unified microstructure gate: delegates each quote to ``UnifiedRiskEngine``
   (flow, L3 queue position, adverse-fill streak) when one is attached.
5. Complete-Set Merge Manager (scaled to 25-50 shares).
6. Emergency Unquote / Kill-Switch & Heartbeat Monitor.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.risk.contracts import RiskAction
from polymarketbot.risk.models import (
    CircuitBreakerEvent,
    CircuitBreakerReason,
    HedgeCalibration,
    MarketRiskState,
    PortfolioRiskState,
    RiskConfig,
    RiskStatus,
)

logger = get_logger("risk_management")

#: The tape fit that owns the synthetic-hedge thresholds (drift toxicity,
#: median spread, and the q_soft/q_hard bankroll fractions). Same artifact the
#: de-skew optimizer consumes, so the risk gate and the execution path price the
#: same measurement.
DESKEW_CALIBRATION_PATH = (
    Path(__file__).resolve().parents[3] / "data" / "derived" / "deskew_calibration.json"
)

#: One cached read per (path, mtime). Every slot constructs a RiskManager; the
#: fit must be parsed once, and a refit (new mtime) must be visible.
_HEDGE_CALIBRATION_CACHE: dict[tuple[str, int], HedgeCalibration | None] = {}
_HEDGE_CALIBRATION_LOGGED: set[tuple[str, str, int]] = set()


def _log_hedge_calibration_once(state: str, target: Path, message: str) -> None:
    try:
        stamp = target.stat().st_mtime_ns
    except OSError:
        stamp = -1
    key = (state, str(target), stamp)
    if key in _HEDGE_CALIBRATION_LOGGED:
        return
    _HEDGE_CALIBRATION_LOGGED.add(key)
    logger.warning(message)


def load_hedge_calibration(path: str | Path | None = None) -> HedgeCalibration | None:
    """Fitted synthetic-hedge thresholds, or ``None`` when they were never fitted.

    ``None`` is a refusal, not a default: inventory urgency and the cross
    tolerance move real inventory at a measured cost, so they may only be
    priced from the fit. Missing or non-numeric fields are a broken artifact
    and are treated the same way (logged once).
    """
    target = Path(path or DESKEW_CALIBRATION_PATH)
    try:
        stamp = target.stat().st_mtime_ns
    except OSError:
        stamp = -1
    cache_key = (str(target), stamp)
    if cache_key in _HEDGE_CALIBRATION_CACHE:
        return _HEDGE_CALIBRATION_CACHE[cache_key]

    result: HedgeCalibration | None = None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _log_hedge_calibration_once(
            "missing", target,
            f"No de-skew calibration at {target}; synthetic hedging is disabled",
        )
        payload = None
    except (OSError, ValueError) as exc:
        _log_hedge_calibration_once(
            "unreadable", target,
            f"De-skew calibration {target} unreadable ({exc}); synthetic hedging is disabled",
        )
        payload = None

    if isinstance(payload, dict):
        diagnostics = payload.get("diagnostics")
        diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
        fields = {
            "drift_toxicity_cents": payload.get("drift_toxicity_cents"),
            "median_spread_cents": diagnostics.get("median_spread_dollars"),
            "q_soft_bankroll_fraction": payload.get("q_soft_bankroll_fraction"),
            "q_hard_risk_fraction": payload.get("q_hard_risk_fraction"),
        }
        try:
            values = {name: float(value) for name, value in fields.items()}
        except (TypeError, ValueError):
            values = {}
        if not values or not all(math.isfinite(v) for v in values.values()):
            _log_hedge_calibration_once(
                "incomplete", target,
                f"De-skew calibration {target} is missing a finite hedge threshold "
                f"({fields}); synthetic hedging is disabled",
            )
        else:
            result = HedgeCalibration(
                drift_toxicity_cents=values["drift_toxicity_cents"],
                # The artifact publishes the measured spread in dollars.
                median_spread_cents=values["median_spread_cents"] * 100.0,
                q_soft_bankroll_fraction=values["q_soft_bankroll_fraction"],
                q_hard_risk_fraction=values["q_hard_risk_fraction"],
            )

    _HEDGE_CALIBRATION_CACHE[cache_key] = result
    return result


@dataclass(frozen=True)
class JumpEvaluation:
    """A measured jump event: the observation and the measured basis it beat."""

    observed_cents: float
    threshold_cents: float
    cooldown_seconds: float
    basis: str  # "measured" | "explicit"
    sample_returns: int
    sigma_cents_per_sqrt_s: float
    floor_cents: float


class PriceVolatilityMonitor:
    """Detects jumps against each market's own measured 60 s volatility.

    The basis is realised variance of consecutive distinct mid prints. Each
    return ``r`` over ``dt`` seconds contributes ``r^2 / dt`` (cents^2 per
    second); the mean over the rolling window is the per-second variance, so
    ``sigma_60s = sigma * sqrt(window)``. A jump is a window range beyond
    ``k * sigma_60s`` (``price_jump_sigma_multiplier``), floored at one venue
    tick (the smallest resolvable move, a protocol constant). Before
    ``price_jump_min_samples`` returns exist there is no measured basis and the
    breaker stays disarmed rather than inventing a threshold.
    """

    def __init__(self, config: RiskConfig) -> None:
        self.config = config
        self.history: dict[str, deque[tuple[float, float]]] = {}  # asset_id -> deque of (ts, mid)
        # asset_id -> per-return realised variance terms (r_cents^2 / dt),
        # aligned with ``history``: term i is the return from point i to i+1.
        self._variance_terms: dict[str, deque[float]] = {}
        self._variance_sum: dict[str, float] = {}
        self.cooldowns: dict[str, float] = {}  # asset_id -> cooldown_expiry_ts
        self.cooldown_started: dict[str, float] = {}  # asset_id -> cooldown_started_ts
        self.last_mid: dict[str, float] = {}  # asset_id -> last recorded mid (dedupe)
        # asset_id -> window index that already emitted an event. One event per
        # (asset, rolling window), so a book churning around the threshold
        # cannot log the same jump repeatedly.
        self.event_windows: dict[str, int] = {}
        self._warmup_logged: set[str] = set()

    @property
    def window_seconds(self) -> float:
        return float(self.config.price_jump_window_seconds)

    def _window_index(self, now: float) -> int:
        window = self.window_seconds
        if window <= 0.0:
            return 0
        return int(now // window)

    def _floor_cents(self) -> float:
        """One venue tick: the smallest move the protocol can print."""
        return max(0.0, float(self.config.price_jump_tick_size) * 100.0)

    def measured_threshold_cents(self, asset_id: str) -> tuple[float, str, int, float]:
        """Return ``(threshold_cents, basis, sample_returns, sigma)`` for an asset."""
        terms = self._variance_terms.get(asset_id)
        n = len(terms) if terms is not None else 0
        sigma = (
            math.sqrt(max(0.0, self._variance_sum.get(asset_id, 0.0)) / n) if n else 0.0
        )
        override = self.config.price_jump_threshold_cents
        if override is not None:
            return float(override), "explicit", n, sigma
        if n < int(self.config.price_jump_min_samples):
            return 0.0, "warming_up", n, sigma
        threshold = (
            float(self.config.price_jump_sigma_multiplier) * sigma * math.sqrt(self.window_seconds)
        )
        return max(self._floor_cents(), threshold), "measured", n, sigma

    def resolve_cooldown(self, observed_cents: float, threshold_cents: float) -> float:
        """Cooldown from the measured severity, or the explicit override.

        Derived cooldown = observation window x (observed / threshold), clamped
        to ``[window, max_price_jump_cooldown_seconds]``: a move at the control
        limit buys one window of quiet, a 3x move buys three.
        """
        max_cooldown = max(0.0, float(self.config.max_price_jump_cooldown_seconds))
        override = self.config.cooldown_duration_seconds
        if override is not None:
            return max(0.0, min(float(override), max_cooldown))
        window = self.window_seconds
        severity = max(1.0, float(observed_cents) / max(float(threshold_cents), 1e-9))
        return min(max_cooldown, max(window, window * severity))

    def default_cooldown_seconds(self) -> float:
        """Cooldown used when no observation is available (external trip)."""
        override = self.config.cooldown_duration_seconds
        if override is not None:
            return max(0.0, min(float(override), float(self.config.max_price_jump_cooldown_seconds)))
        return min(self.window_seconds, float(self.config.max_price_jump_cooldown_seconds))

    def record_mid_price(
        self,
        asset_id: str,
        condition_id: str,
        mid: float,
        timestamp: float | None = None,
    ) -> JumpEvaluation | None:
        """Record a distinct mid print and return a jump event if one is measured.

        Only distinct mids are appended (|delta| >= 1e-6), so duplicate prints
        cannot fire the breaker. At most one event is emitted per (asset,
        rolling window), and none while a cooldown is running.
        """
        now = timestamp if timestamp is not None else time.time()
        price = float(mid)
        if not math.isfinite(price):
            return None

        last = self.last_mid.get(asset_id)
        if last is not None and abs(price - last) < 1e-6:
            return None
        self.last_mid[asset_id] = price

        # Judge this print against the basis measured *before* it: letting the
        # new return into its own volatility sample would let an outlier raise
        # the very threshold it has to beat.
        threshold_cents, basis, sample_returns, sigma = self.measured_threshold_cents(asset_id)

        queue = self.history.setdefault(asset_id, deque())
        terms = self._variance_terms.setdefault(asset_id, deque())
        if queue:
            prev_ts, prev_p = queue[-1]
            dt = now - prev_ts
            # One term per point after the first keeps ``terms`` aligned with
            # ``history``; a zero/negative dt contributes no variance.
            term = 0.0
            if dt > 0.0:
                r_cents = (price - prev_p) * 100.0
                term = r_cents * r_cents / dt
            terms.append(term)
            self._variance_sum[asset_id] = self._variance_sum.get(asset_id, 0.0) + term
        queue.append((now, price))

        # Evict timestamps older than the rolling window, dropping the variance
        # term of every return that leaves it.
        cutoff = now - self.window_seconds
        while queue and queue[0][0] < cutoff:
            queue.popleft()
            if terms:
                self._variance_sum[asset_id] = (
                    self._variance_sum.get(asset_id, 0.0) - terms.popleft()
                )
        if self._variance_sum.get(asset_id, 0.0) < 0.0:
            self._variance_sum[asset_id] = 0.0

        if len(queue) < 2:
            return None

        observed_cents = (max(p for _, p in queue) - min(p for _, p in queue)) * 100.0
        if basis == "warming_up":
            if asset_id not in self._warmup_logged:
                self._warmup_logged.add(asset_id)
                logger.debug(
                    f"[PRICE JUMP BREAKER] {asset_id} disarmed: {sample_returns}/"
                    f"{self.config.price_jump_min_samples} measured returns"
                )
            return None
        if observed_cents <= threshold_cents + 1e-9:
            return None

        window_index = self._window_index(now)
        if self.event_windows.get(asset_id) == window_index:
            # Already reported this (asset, window); do not stack events.
            return None
        if now < self.cooldowns.get(asset_id, 0.0):
            # Already cooling down; do not extend the window on every tick.
            return None

        cooldown = self.resolve_cooldown(observed_cents, threshold_cents)
        self.event_windows[asset_id] = window_index
        self.cooldown_started[asset_id] = now
        self.cooldowns[asset_id] = now + cooldown
        return JumpEvaluation(
            observed_cents=observed_cents,
            threshold_cents=threshold_cents,
            cooldown_seconds=cooldown,
            basis=basis,
            sample_returns=sample_returns,
            sigma_cents_per_sqrt_s=sigma,
            floor_cents=self._floor_cents(),
        )

    def record_price(
        self,
        asset_id: str,
        condition_id: str,
        mid_price: float,
        timestamp: float | None = None,
    ) -> JumpEvaluation | None:
        """Backwards-compatible alias for :meth:`record_mid_price`."""
        return self.record_mid_price(asset_id, condition_id, mid_price, timestamp)

    def is_in_cooldown(self, asset_id: str, timestamp: float | None = None) -> bool:
        """Check if market is actively in volatility cooldown."""
        now = timestamp if timestamp is not None else time.time()
        return now < self.cooldowns.get(asset_id, 0.0)

    def get_remaining_cooldown(self, asset_id: str, timestamp: float | None = None) -> float:
        """Get seconds remaining in cooldown."""
        now = timestamp if timestamp is not None else time.time()
        return max(0.0, self.cooldowns.get(asset_id, 0.0) - now)

    def clear_cooldown(self, asset_id: str) -> None:
        """Manually clear cooldown for an asset."""
        if asset_id in self.cooldowns:
            del self.cooldowns[asset_id]
        if asset_id in self.cooldown_started:
            del self.cooldown_started[asset_id]


class MergeManager:
    """Complete-set CTF merging calibrated for small capital ($300)."""

    def __init__(self, config: RiskConfig) -> None:
        self.config = config
        self.total_merges_count: int = 0

    def can_merge(
        self,
        shares: float,
        captured_spread_usd: float | None,
    ) -> tuple[bool, str]:
        """Check whether a complete-set merge meets the small-capital thresholds.

        ``captured_spread_usd`` is measured at the merge site and is required:
        the old signature defaulted it to ``shares x 1.0c``, so a caller that
        measured nothing still got a permitted merge priced on an invented
        number.
        """
        if shares < self.config.min_merge_threshold_shares:
            return (
                False,
                f"Merge size {shares:.1f} sh below small capital threshold {self.config.min_merge_threshold_shares:.1f} sh",
            )

        if captured_spread_usd is None:
            return (
                False,
                "Captured spread is unmeasured; refusing to gate the merge on an assumed 1c per share",
            )
        spread_usd = float(captured_spread_usd)

        if spread_usd <= 0.0:
            return False, "Captured spread is non-positive; the merge would realise no value"

        if spread_usd < self.config.min_merge_notional_usd:
            return (
                False,
                (f"Captured spread ${spread_usd:.3f} is below minimum merge notional "
                f"${self.config.min_merge_notional_usd:.2f}"),
            )

        return True, "Merge permitted under small capital thresholds"

    def record_merge(self, shares: float) -> None:
        """Record one executed merge."""
        self.total_merges_count += 1
        logger.info(
            f"[MERGE RECORDED] Merged {shares:.1f} complete sets | "
            f"Total merges: {self.total_merges_count}"
        )


class RiskManager:
    """Master risk management controller for Polymarket small capital quoting."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self.portfolio_state = PortfolioRiskState(
            bankroll_usd=self.config.total_bankroll_usd,
            peak_equity_usd=self.config.total_bankroll_usd,
            day_start_equity_usd=self.config.total_bankroll_usd,
            current_equity_usd=self.config.total_bankroll_usd,
            current_cash_usd=self.config.total_bankroll_usd,
        )
        self.market_states: dict[str, MarketRiskState] = {}
        self._day_key: date | None = None

        # Floor on the daily-loss budget, in USD. Zero means "no measured
        # floor". The supervisor fills this from the venue's per-order USDC
        # minimum x 2 (the smallest viable matched pair); a risk manager built
        # standalone keeps the configured limit alone.
        self.daily_loss_floor_usd: float = 0.0

        # Specialized sub-managers
        self.volatility_monitor = PriceVolatilityMonitor(self.config)
        self.merge_manager = MergeManager(self.config)

        # The single microstructure authority, wired by the engine that owns it.
        # Standalone constructions (tests, tooling) leave it unset and the
        # microstructure step is skipped rather than guessed.
        self._micro: Any | None = None

        # Unquote callbacks
        self._unquote_callbacks: list[Callable[[str | None, str], None]] = []

        # Tape fit that owns the synthetic-hedge thresholds. Loaded once per
        # process (cached by artifact mtime); ``None`` means the hedge regime
        # refuses to act rather than price a constant.
        self.hedge_calibration: HedgeCalibration | None = load_hedge_calibration()

    def set_hedge_calibration(self, calibration: HedgeCalibration | None) -> None:
        """Replace the synthetic-hedge thresholds (e.g. after a live refit)."""
        self.hedge_calibration = calibration

    def set_micro_risk(self, engine: Any) -> None:
        """Attach the unified microstructure risk engine used by ``validate_quote``.

        A degraded stand-in (``degraded = True``) is refused: the manager is the
        last wiring point before a quote is priced, and a gate-off authority
        would let every quote through. The engine measures its coefficients and
        fails closed at construction instead.
        """
        if bool(getattr(engine, "degraded", False)):
            raise ValueError(
                "refusing to wire a degraded microstructure gate into RiskManager; "
                "the gate's coefficients must be measured"
            )
        self._micro = engine

    def register_unquote_callback(self, cb: Callable[[str | None, str], None]) -> None:
        """Register a callback to cancel active quotes when breakers trip or kill switch fires.

        Signature: cb(asset_id: Optional[str], reason: str)
        If asset_id is None, cancel all quotes across all markets.
        """
        self._unquote_callbacks.append(cb)

    def _trigger_unquote(self, asset_id: str | None, reason: str) -> None:
        """Execute all registered unquote callbacks."""
        for cb in self._unquote_callbacks:
            try:
                cb(asset_id, reason)
            except Exception as e:  # noqa: BLE001 - registered unquote callbacks are arbitrary user code
                logger.error(f"Error executing unquote callback: {e}")

    def _market_state(self, asset_id: str, condition_id: str | None = None) -> MarketRiskState:
        """Return (creating if needed) the per-asset risk state."""
        state = self.market_states.get(asset_id)
        if state is None:
            state = MarketRiskState(condition_id=condition_id or "", asset_id=asset_id)
            self.market_states[asset_id] = state
        elif condition_id and not state.condition_id:
            state.condition_id = condition_id
        return state

    def auto_clear_cooldowns(self, timestamp: float | None = None) -> None:
        """Drop expired volatility cooldowns and normalise the portfolio status.

        A volatility cooldown never halts the engine; the status is ``COOLDOWN``
        at trip time and ``WARNING`` while any cooldown is still running. Once
        every cooldown has expired the status returns to ``HEALTHY`` unless a
        permanent breaker (halt/kill switch) is active.
        """
        now = timestamp if timestamp is not None else time.time()
        expired = [
            asset_id
            for asset_id, expiry in self.volatility_monitor.cooldowns.items()
            if expiry <= now
        ]
        for asset_id in expired:
            self.volatility_monitor.cooldowns.pop(asset_id, None)
            state = self.market_states.get(asset_id)
            if state is not None and state.status == RiskStatus.COOLDOWN:
                state.status = RiskStatus.HEALTHY

        st = self.portfolio_state
        if st.kill_switch_active or st.is_halted:
            return
        if self.volatility_monitor.cooldowns:
            if st.status in (RiskStatus.COOLDOWN, RiskStatus.WARNING):
                st.status = RiskStatus.WARNING
        elif st.status in (RiskStatus.COOLDOWN, RiskStatus.WARNING):
            st.status = RiskStatus.HEALTHY

    def is_in_cooldown(self, asset_id: str, timestamp: float | None = None) -> bool:
        """Check volatility cooldown, clearing expired entries first."""
        self.auto_clear_cooldowns(timestamp)
        return self.volatility_monitor.is_in_cooldown(asset_id, timestamp)

    def _start_jump_cooldown(
        self,
        asset_id: str | None,
        condition_id: str | None,
        cooldown_seconds: float,
        details: str,
        now: float,
    ) -> None:
        """Register a per-market jump cooldown, its event and its unquote.

        Shared by the measured path (:meth:`update_market_price`) and the
        external trip API so both record exactly one circuit-breaker event and
        never downgrade a halt or kill switch.
        """
        cooldown = max(0.0, float(cooldown_seconds))
        if asset_id is not None:
            if now >= self.volatility_monitor.cooldowns.get(asset_id, 0.0):
                self.volatility_monitor.cooldown_started[asset_id] = now
                self.volatility_monitor.cooldowns[asset_id] = now + cooldown
            self._market_state(asset_id, condition_id).status = RiskStatus.COOLDOWN
        st = self.portfolio_state
        if not st.kill_switch_active and not st.is_halted:
            st.status = RiskStatus.COOLDOWN if asset_id is not None else RiskStatus.WARNING

        event = CircuitBreakerEvent(
            timestamp=now,
            reason=CircuitBreakerReason.PRICE_JUMP_VOLATILITY,
            details=details,
            condition_id=condition_id,
            asset_id=asset_id,
            action_taken="COOLDOWN_AND_CANCEL_QUOTES" if asset_id is None else f"CANCEL_QUOTES_{asset_id}",
        )
        self.portfolio_state.circuit_breaker_events.append(event)
        self._trigger_unquote(asset_id, details)

    def register_jump_cooldown(
        self,
        asset_id: str,
        condition_id: str | None,
        cooldown_seconds: float,
        details: str,
        timestamp: float | None = None,
    ) -> None:
        """Register a jump cooldown measured by a caller that logs its own event.

        The engine's own breaker measures its jump against the book it just
        read, so it owns the log line; this keeps the risk state (cooldown,
        market status, event history) in one place and never logs a second
        restatement.
        """
        now = timestamp if timestamp is not None else time.time()
        self._start_jump_cooldown(asset_id, condition_id, cooldown_seconds, details, now)

    def trip_circuit_breaker(
        self,
        reason: CircuitBreakerReason,
        details: str,
        condition_id: str | None = None,
        asset_id: str | None = None,
        timestamp: float | None = None,
    ) -> None:
        """Trip a circuit breaker.

        ``PRICE_JUMP_VOLATILITY`` enters a bounded per-asset cooldown and
        cancels that asset's quotes without halting the engine. The measured
        path (:meth:`update_market_price`) passes its derived cooldown through
        ``_start_jump_cooldown`` directly; this entry point is for callers that
        have no observation and uses the monitor's default cooldown. All other
        reasons are permanent halts until :meth:`resume` is called.
        """
        now = timestamp if timestamp is not None else time.time()

        if reason == CircuitBreakerReason.PRICE_JUMP_VOLATILITY:
            cooldown = self.volatility_monitor.default_cooldown_seconds()
            self._start_jump_cooldown(asset_id, condition_id, cooldown, details, now)
            logger.warning(
                f"[VOLATILITY COOLDOWN] {reason.value}: {details} "
                f"(cooldown {cooldown:.0f}s, not halted)"
            )
            return

        if self.portfolio_state.is_halted and any(
            ev.reason == reason for ev in self.portfolio_state.circuit_breaker_events
        ):
            # Already halted for this reason: re-tripping on every evaluation
            # tick logged CRITICAL 144 times in one 10-minute window
            # (2026-12-13) without changing state. The first trip already
            # logged and unquoted; resume() clears is_halted so a genuine
            # re-trip after resume still logs.
            return

        self.portfolio_state.is_halted = True
        self.portfolio_state.status = RiskStatus.HALTED

        event = CircuitBreakerEvent(
            timestamp=now,
            reason=reason,
            details=details,
            condition_id=condition_id,
            asset_id=asset_id,
            action_taken="CANCEL_ALL_QUOTES" if asset_id is None else f"CANCEL_QUOTES_{asset_id}",
        )
        self.portfolio_state.circuit_breaker_events.append(event)
        logger.critical(f"[CIRCUIT BREAKER TRIPPED] {reason.value}: {details}")

        # Emergency unquote
        self._trigger_unquote(asset_id, details)

    def emergency_unquote(self, reason: str = "MANUAL_KILL") -> None:
        """Trigger emergency unquote and activate kill switch."""
        self.portfolio_state.kill_switch_active = True
        self.portfolio_state.is_halted = True
        self.portfolio_state.status = RiskStatus.KILLED

        event = CircuitBreakerEvent(
            timestamp=time.time(),
            reason=CircuitBreakerReason.MANUAL_KILL,
            details=f"Emergency kill switch triggered: {reason}",
            action_taken="CANCEL_ALL_QUOTES_KILL_SWITCH",
        )
        self.portfolio_state.circuit_breaker_events.append(event)
        logger.critical(f"[EMERGENCY KILL SWITCH ACTIVATED] Reason: {reason}")
        self._trigger_unquote(None, reason)

    def record_heartbeat(self, timestamp: float | None = None) -> None:
        """Record REST or WebSocket heartbeat."""
        now = timestamp if timestamp is not None else time.time()
        self.portfolio_state.last_heartbeat_timestamp = now

    def check_heartbeat(self, timestamp: float | None = None) -> bool:
        """Check for connection heartbeat loss exceeding timeout.

        Returns:
            True if healthy, False if disconnected.
        """
        now = timestamp if timestamp is not None else time.time()
        elapsed = now - self.portfolio_state.last_heartbeat_timestamp
        if elapsed > self.config.heartbeat_timeout_seconds:
            msg = f"Heartbeat lost: {elapsed:.1f}s since last heartbeat (timeout: {self.config.heartbeat_timeout_seconds}s)"
            self.trip_circuit_breaker(CircuitBreakerReason.DISCONNECT_TIMEOUT, msg)
            return False
        return True

    def update_market_price(
        self,
        asset_id: str,
        condition_id: str,
        mid_price: float,
        timestamp: float | None = None,
    ) -> tuple[bool, str | None]:
        """Record mid-price tick and verify price jump circuit breaker.

        Returns:
            (is_healthy, error_or_cooldown_message)
        """
        now = timestamp if timestamp is not None else time.time()
        self.record_heartbeat(now)
        self.auto_clear_cooldowns(now)

        event = self.volatility_monitor.record_mid_price(
            asset_id, condition_id, mid_price, now
        )
        if event is None:
            return True, None

        msg = (
            f"Asset {asset_id} mid-price moved {event.observed_cents:.2f}c within "
            f"{self.volatility_monitor.window_seconds:g}s > "
            f"{event.threshold_cents:.2f}c ({event.basis} basis: "
            f"{event.sample_returns} returns, sigma "
            f"{event.sigma_cents_per_sqrt_s:.3f}c/sqrt(s), k="
            f"{self.config.price_jump_sigma_multiplier:g}, floor {event.floor_cents:.2f}c)"
        )
        # One event, one line: the details above are the single record of this
        # jump, so the cooldown path must not log it again.
        logger.warning(
            f"[PRICE JUMP BREAKER] {msg}. Entering {event.cooldown_seconds:.0f}s cooldown."
        )
        self._start_jump_cooldown(
            asset_id, condition_id, event.cooldown_seconds, msg, now
        )
        return False, msg

    def validate_quote(
        self,
        asset_id: str,
        condition_id: str,
        side: str,
        price: float,
        size: float,
        current_pos_shares: float,
        current_pos_cost: float,
        current_portfolio_inventory_usd: float,
        current_cash_usd: float,
        mid_price: float | None,
        tick_size: float = 0.01,
        timestamp: float | None = None,
        event_id: str | None = None,
        current_event_inventory_usd: float | None = None,
        current_event_cost: float | None = None,
        inventory_provider: Any | None = None,
    ) -> tuple[bool, str, float, float]:
        """Comprehensive pre-trade risk check on a proposed virtual or live quote.

        Validates:
        - Engine state (halted/killed/breaker)
        - Market volatility cooldown
        - Microstructure: per-quote flow, queue position and adverse-fill streak
        - Hard bankroll and cash limits
        - Per-token share cap (``max_position_shares_per_token``)
        - Per-market cost cap (``max_position_cost_per_market``)
        - Portfolio total inventory cap (``max_portfolio_inventory_usd``)
        - Correlated-event inventory/cost cap (all markets sharing ``event_id``)

        The account state (``current_pos_shares``, ``current_pos_cost``,
        ``current_portfolio_inventory_usd``, ``current_cash_usd``) and
        ``mid_price`` have no defaults. They used to default to an empty
        position, zero inventory and a $300 cash balance, so a caller that
        forgot one gated the quote against an account that does not exist -
        and every forgotten position/cash field widened the limit rather than
        narrowing it. ``tick_size`` is accepted for callers that have it and is
        unused here: this gate does not round prices, the placement path does.

        ``inventory_provider`` is the engine that owns the wallet. When given,
        its ``portfolio_inventory_value()`` / ``event_inventory_value(event_id)``
        / ``event_position_cost(event_id)`` are the exposure numbers for the
        aggregate caps: with several slots on one wallet, the per-engine values
        below are slices, and a per-engine event number would let every
        correlated outcome spend the whole event cap on its own. The provider
        and ``portfolio_inventory_cap_usd()`` are optional so standalone
        callers keep gating on their own account.

        Only BUY quotes can increase exposure, so the aggregate reads are
        resolved for BUY only (SELL is bounded by owned shares).

        Returns:
            (is_allowed, reason, approved_size, approved_price)
        """
        now = timestamp if timestamp is not None else time.time()
        self.auto_clear_cooldowns(now)

        # 1. Engine & breaker state
        if self.portfolio_state.kill_switch_active:
            return False, "Emergency kill switch is active", 0.0, price
        if self.portfolio_state.is_halted:
            return False, f"Risk engine is halted: {self.portfolio_state.status.value}", 0.0, price

        # 2. Market volatility cooldown
        if self.volatility_monitor.is_in_cooldown(asset_id, now):
            rem = self.volatility_monitor.get_remaining_cooldown(asset_id, now)
            return False, f"Market in volatility cooldown ({rem:.1f}s remaining)", 0.0, price

        # 3. Microstructure: per-quote flow, queue position and adverse fills.
        # No engine means no micro evidence, not a guessed threshold.
        approved_price = price
        if self._micro is not None:
            if mid_price is None:
                # The economics of holding a quote are priced from the distance
                # between our price and the mid. Defaulting the mid to our own
                # price states a zero capture and turns every measured hold cost
                # into a pull; refuse instead.
                return (
                    False,
                    (
                        "mid is unmeasured; refusing to price the quote's hold "
                        "cost against its own limit price"
                    ),
                    0.0,
                    price,
                )
            decision = self._micro.evaluate(asset_id, side, price, float(mid_price), now)
            if decision.action in (
                RiskAction.PULL,
                RiskAction.SUPPRESS,
                RiskAction.BLOCK,
            ):
                return False, decision.reason, 0.0, price
        candidate_size = size

        # 4. Cap single order quote size
        candidate_size = min(candidate_size, self.config.max_quote_size_shares)

        # 5. Position Limits
        side_norm = side.upper()
        if side_norm == "BUY":
            # Wallet-level aggregates. The values the caller passes describe
            # this engine's slice; the provider sums every slot on the wallet.
            # A provider that cannot answer refuses the quote instead of
            # silently falling back to the per-engine slice.
            portfolio_inventory = current_portfolio_inventory_usd
            portfolio_cap = float(self.config.max_portfolio_inventory_usd)
            event_inventory = current_event_inventory_usd
            event_cost = current_event_cost
            if inventory_provider is not None:
                try:
                    portfolio_inventory = float(
                        inventory_provider.portfolio_inventory_value()
                    )
                    cap_fn = getattr(
                        inventory_provider, "portfolio_inventory_cap_usd", None
                    )
                    if callable(cap_fn):
                        provider_cap = cap_fn()
                        if provider_cap is not None:
                            portfolio_cap = float(provider_cap)
                    if event_id:
                        event_inventory = float(
                            inventory_provider.event_inventory_value(event_id)
                        )
                        cost_fn = getattr(
                            inventory_provider, "event_position_cost", None
                        )
                        if callable(cost_fn):
                            event_cost = float(cost_fn(event_id))
                except (AttributeError, TypeError, ValueError) as exc:
                    return (
                        False,
                        f"inventory provider cannot aggregate wallet exposure: {exc}",
                        0.0,
                        price,
                    )

            # Per-token max shares
            shares_headroom = max(0.0, self.config.max_position_shares_per_token - current_pos_shares)
            candidate_size = min(candidate_size, shares_headroom)

            # Per-market max cost (configured, price-aware)
            cost_headroom = max(0.0, self.config.max_position_cost_per_market - current_pos_cost)
            max_shares_by_cost = cost_headroom / max(1e-4, approved_price)
            candidate_size = min(candidate_size, max_shares_by_cost)

            # Portfolio inventory exposure: this engine's slice against its own
            # cap, and the wallet total against the summed slot caps. The
            # tighter of the two wins, so a provider can only tighten.
            own_inv_headroom = max(
                0.0,
                self.config.max_portfolio_inventory_usd
                - current_portfolio_inventory_usd,
            )
            wallet_inv_headroom = max(
                0.0, float(portfolio_cap) - portfolio_inventory
            )
            inv_headroom = min(own_inv_headroom, wallet_inv_headroom)
            max_shares_by_inv = inv_headroom / max(1e-4, approved_price)
            candidate_size = min(candidate_size, max_shares_by_inv)

            # Correlated-event caps: summed across every market in the event.
            # event_id is optional, so single-market callers keep the old caps.
            if (
                event_id
                and self.config.max_event_inventory_usd is not None
                and event_inventory is not None
            ):
                event_inv_headroom = max(
                    0.0,
                    self.config.max_event_inventory_usd - event_inventory,
                )
                candidate_size = min(
                    candidate_size, event_inv_headroom / max(1e-4, approved_price)
                )
            if (
                event_id
                and self.config.max_event_position_cost_usd is not None
                and event_cost is not None
            ):
                event_cost_headroom = max(
                    0.0,
                    self.config.max_event_position_cost_usd - event_cost,
                )
                candidate_size = min(
                    candidate_size, event_cost_headroom / max(1e-4, approved_price)
                )

            # Cash headroom ($300 bankroll)
            cash_headroom = max(0.0, current_cash_usd)
            max_shares_by_cash = cash_headroom / max(1e-4, approved_price)
            candidate_size = min(candidate_size, max_shares_by_cash)

        elif side_norm == "SELL":
            if self.config.allow_short:
                # Shorting allowed: bound the short by the per-token share cap.
                shares_headroom = max(0.0, self.config.max_position_shares_per_token - abs(current_pos_shares))
                candidate_size = min(candidate_size, shares_headroom)
            else:
                # Long-only: never sell more than is actually owned.
                candidate_size = min(candidate_size, max(0.0, current_pos_shares))

        if candidate_size <= 1e-4:
            if side_norm == "SELL" and not self.config.allow_short and max(0.0, current_pos_shares) <= 1e-4:
                return False, "SELL rejected: no owned shares and shorting is disabled", 0.0, approved_price
            return False, "Quote size reduced to 0 by position, cost, capital, or event limits", 0.0, approved_price

        return True, "Quote approved", round(candidate_size, 4), round(approved_price, 4)

    def record_fill(
        self,
        asset_id: str,
        condition_id: str,
        side: str,
        price: float,
        size: float,
        timestamp: float | None = None,
    ) -> None:
        """Record fill and refresh the heartbeat.

        Microstructure streak and queue bookkeeping live in the unified risk
        engine, which the quote path feeds directly via ``on_fill``.
        """
        now = timestamp if timestamp is not None else time.time()
        self.record_heartbeat(now)

    def reset_daily_if_needed(self, timestamp: float | None = None) -> bool:
        """Roll the daily accounting window at the first call after a UTC date change.

        Sets ``day_start_equity_usd`` to the latest marked equity, clears the
        daily PnL/loss counters. Permanent breakers
        (daily-loss halt, drawdown halt, kill switch) are NOT cleared here;
        an operator still has to call :meth:`resume`.

        Returns:
            True when a rollover happened.
        """
        now = timestamp if timestamp is not None else time.time()
        day = datetime.fromtimestamp(now, tz=UTC).date()
        if self._day_key is None:
            self._day_key = day
            return False
        if day == self._day_key:
            return False

        st = self.portfolio_state
        st.day_start_equity_usd = st.current_equity_usd
        st.daily_loss_usd = 0.0
        st.daily_realized_pnl = 0.0
        st.daily_unrealized_pnl = 0.0
        self._day_key = day
        logger.info(
            f"[DAILY ROLLOVER] UTC day {day.isoformat()}: day_start_equity reset to "
            f"${st.day_start_equity_usd:.2f}, daily PnL counters cleared."
        )
        return True

    def update_portfolio_pnl(
        self,
        current_equity: float,
        realized_pnl: float,
        unrealized_pnl: float,
        current_cash: float | None = None,
        positions_market_value: float | None = None,
        timestamp: float | None = None,
    ) -> RiskStatus:
        """Update PnL, equity, peak values, and evaluate Drawdown & Daily Loss Breakers.

        Rules:
        - Daily loss limit: $15 or 5% of bankroll.
        - Max drawdown limit: $30 or 10% of peak equity.
        """
        now = timestamp if timestamp is not None else time.time()
        self.record_heartbeat(now)
        self.auto_clear_cooldowns(now)

        st = self.portfolio_state
        st.current_equity_usd = current_equity
        self.reset_daily_if_needed(now)
        st.daily_realized_pnl = realized_pnl
        st.daily_unrealized_pnl = unrealized_pnl
        if current_cash is not None:
            st.current_cash_usd = current_cash
        if positions_market_value is not None:
            st.current_positions_value_usd = positions_market_value

        # Update peak equity
        st.peak_equity_usd = max(st.peak_equity_usd, current_equity)

        # 1. Daily Loss Check
        # Total daily loss = day_start_equity - current_equity
        daily_loss = max(0.0, st.day_start_equity_usd - current_equity)
        st.daily_loss_usd = daily_loss
        # The percentage is measured against the capital this breaker protects:
        # the slot's slice on a slot manager, the whole bankroll on the
        # portfolio manager. Dividing by ``day_start_equity_usd`` mixed a slice
        # denominator into the portfolio test, so a $1.80 book loss (0.06% of a
        # $3000 bankroll) tripped a $0.97 limit carried over from a $19.35 slice.
        bankroll = max(0.0, float(st.bankroll_usd or 0.0))
        daily_loss_pct = daily_loss / bankroll if bankroll > 0.0 else 0.0
        daily_limit_usd = max(
            float(self.config.daily_loss_limit_usd or 0.0),
            float(self.config.daily_loss_limit_pct) * bankroll,
            float(self.daily_loss_floor_usd or 0.0),
        )

        # The daily-loss limit is an account-level breaker: bankroll is the
        # wallet, so a slot manager under a PortfolioCoordinator has it disabled
        # and keeps only drawdown/per-market guards. ``daily_loss_usd`` is still
        # recorded on every manager for telemetry.
        if (
            bool(getattr(self.config, "daily_loss_breaker_enabled", True))
            and daily_loss > 1e-9
            and daily_loss >= daily_limit_usd
        ):
            msg = (
                f"Daily loss ${daily_loss:.2f} ({daily_loss_pct * 100.0:.2f}% of "
                f"bankroll ${bankroll:.2f}) reached limit ${daily_limit_usd:.2f} "
                f"(${self.config.daily_loss_limit_usd or 0.0:.2f} / "
                f"{self.config.daily_loss_limit_pct * 100.0:.1f}% / "
                f"floor ${self.daily_loss_floor_usd or 0.0:.2f})"
            )
            self.trip_circuit_breaker(CircuitBreakerReason.DAILY_LOSS_LIMIT, msg)
            return st.status

        # 2. Cumulative Drawdown Check
        drawdown = max(0.0, st.peak_equity_usd - current_equity)
        drawdown_pct = drawdown / st.peak_equity_usd if st.peak_equity_usd > 0 else 0.0
        st.cumulative_drawdown_usd = drawdown
        st.cumulative_drawdown_pct = drawdown_pct

        # Account-wide drawdown is the guard; a slot manager under a
        # PortfolioCoordinator has this disabled so an account mark cannot be
        # consumed against its slice. Metrics are still recorded for telemetry.
        if (
            bool(getattr(self.config, "max_drawdown_breaker_enabled", True))
            and (
                drawdown >= self.config.max_drawdown_usd
                or drawdown_pct >= self.config.max_drawdown_pct
            )
        ):
            msg = (
                f"Cumulative drawdown ${drawdown:.2f} ({drawdown_pct * 100.0:.1f}%) reached limit "
                f"${self.config.max_drawdown_usd:.2f} ({self.config.max_drawdown_pct * 100.0:.1f}%)"
            )
            self.trip_circuit_breaker(CircuitBreakerReason.MAX_DRAWDOWN_LIMIT, msg)
            return st.status

        return st.status

    def can_merge(
        self,
        shares: float,
        captured_spread_usd: float | None,
    ) -> tuple[bool, str]:
        """Delegate complete-set merge eligibility to MergeManager."""
        return self.merge_manager.can_merge(shares, captured_spread_usd)

    def record_merge(self, shares: float) -> None:
        """Delegate merge execution to MergeManager and update portfolio state."""
        self.merge_manager.record_merge(shares)
        self.portfolio_state.total_merges_count = self.merge_manager.total_merges_count

    def evaluate_synthetic_hedge(
        self,
        current_inventory_q: float,
        fill_price: float,
        complementary_best_ask: float,
        recent_markout_loss_cents: float = 0.0,
    ) -> tuple[bool, str, float]:
        """Evaluate whether to trigger an active synthetic taker hedge on complementary asset (Regime B).

        Every threshold comes from the de-skew fit (``hedge_calibration``):
        inventory urgency is the fitted ``q_hard`` scaled by this manager's
        bankroll and the fill price, toxicity is the fitted adverse-markout
        quantile, and the cross tolerance is the measured median spread. An
        explicit config value overrides a threshold; when neither exists the
        hedge is refused rather than priced from a constant.

        Returns:
            (should_cross, reason, target_hedge_size)
        """
        if not self.config.enable_synthetic_hedging:
            return False, "synthetic_hedging_disabled", 0.0

        calibration = self.hedge_calibration
        bankroll = float(self.config.total_bankroll_usd)

        q_urgency = self.config.q_urgency_threshold_shares
        if q_urgency is None:
            if calibration is None:
                return False, "hedge_calibration_unmeasured", 0.0
            q_urgency = calibration.q_hard_shares(
                bankroll_usd=bankroll, mid_price=fill_price
            )

        toxic_cents = self.config.toxic_markout_threshold_cents
        if toxic_cents is None:
            if calibration is None:
                return False, "hedge_calibration_unmeasured", 0.0
            toxic_cents = calibration.drift_toxicity_cents

        cross_spread_cents = self.config.max_synthetic_cross_spread_cents
        if cross_spread_cents is None:
            if calibration is None:
                return False, "hedge_calibration_unmeasured", 0.0
            cross_spread_cents = calibration.median_spread_cents

        abs_q = abs(current_inventory_q)
        is_urgent_inventory = abs_q >= float(q_urgency)
        is_toxic_markout = recent_markout_loss_cents >= float(toxic_cents)

        if not (is_urgent_inventory or is_toxic_markout):
            return False, "inventory_within_passive_bounds", 0.0

        # Check combined basis: fill_price + complementary_ask <= 1.00 + tolerance
        combined_basis = fill_price + complementary_best_ask
        max_acceptable_basis = 1.00 + (float(cross_spread_cents) / 100.0)

        if combined_basis <= max_acceptable_basis:
            reason = f"urgent_hedge: basis {combined_basis:.4f} <= max {max_acceptable_basis:.4f}"
            if is_toxic_markout:
                reason += f" (toxic markout: {recent_markout_loss_cents:.2f}c)"
            hedge_size = min(abs_q, self.config.max_quote_size_shares)
            return True, reason, hedge_size

        return False, f"basis {combined_basis:.4f} exceeds max {max_acceptable_basis:.4f}", 0.0

    def get_hedging_cash_reserve(self) -> float:
        """Return the reserved liquid cash amount for synthetic hedging under micro-capital model."""
        if self.config.total_bankroll_usd <= 500.0 and self.config.concentrated_micro_capital:
            return round(self.config.total_bankroll_usd * self.config.micro_capital_cash_reserve_pct, 2)
        return 0.0

    def get_effective_capital_allocation(self) -> float:
        """Return maximum allocated capital on the top quoting market under micro-capital model."""
        return self.config.max_position_cost_per_market

    def resume(self, reset_peak: bool = False, reset_day_start: bool = False) -> None:
        """Safely resume after operator inspection."""
        self.portfolio_state.kill_switch_active = False
        self.portfolio_state.is_halted = False
        self.portfolio_state.status = RiskStatus.HEALTHY
        if reset_peak:
            self.portfolio_state.peak_equity_usd = self.portfolio_state.current_equity_usd
        if reset_day_start:
            self.portfolio_state.day_start_equity_usd = self.portfolio_state.current_equity_usd
        self.volatility_monitor.cooldowns.clear()
        for state in self.market_states.values():
            if state.status == RiskStatus.COOLDOWN:
                state.status = RiskStatus.HEALTHY
        logger.log("NOTIFY", "[RISK RESUME] Risk manager resumed quoting status: HEALTHY.")

    def get_risk_summary(self) -> dict[str, Any]:
        """Return full risk dashboard metrics."""
        summary = self.portfolio_state.to_dict()
        summary["config"] = {
            "total_bankroll_usd": self.config.total_bankroll_usd,
            "max_position_cost_per_market": self.config.max_position_cost_per_market,
            "max_position_shares_per_token": self.config.max_position_shares_per_token,
            "max_portfolio_inventory_usd": self.config.max_portfolio_inventory_usd,
            "daily_loss_limit_usd": self.config.daily_loss_limit_usd,
            "max_drawdown_usd": self.config.max_drawdown_usd,
            "price_jump_threshold_cents": self.config.price_jump_threshold_cents,
            "price_jump_window_seconds": self.config.price_jump_window_seconds,
            "price_jump_sigma_multiplier": self.config.price_jump_sigma_multiplier,
            "price_jump_min_samples": self.config.price_jump_min_samples,
            "cooldown_duration_seconds": self.config.cooldown_duration_seconds,
            "min_merge_threshold_shares": self.config.min_merge_threshold_shares,
        }
        return summary
