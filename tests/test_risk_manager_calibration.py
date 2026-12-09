"""Risk-manager volatility breaker: measured basis, dedupe, one line per event.

No network and no venue: the breaker is driven with fixed timestamps and a
deterministic tape so every assertion is reproducible.
"""

from __future__ import annotations

import pytest

from polymarketbot.risk.manager import PriceVolatilityMonitor, RiskManager
from polymarketbot.risk.models import RiskConfig

T0 = 1_700_000_000.0


def _feed(
    monitor: PriceVolatilityMonitor,
    prices: list[float],
    *,
    asset: str = "tok",
    start: float = T0,
    step: float = 1.0,
) -> None:
    for i, price in enumerate(prices):
        monitor.record_mid_price(asset, "cid", price, start + i * step)


def _alternating(center: float, amplitude: float, count: int) -> list[float]:
    return [center + (amplitude if i % 2 == 0 else -amplitude) for i in range(count)]


def test_default_config_has_no_pinned_threshold_or_cooldown():
    cfg = RiskConfig()
    assert cfg.price_jump_threshold_cents is None
    assert cfg.cooldown_duration_seconds is None
    # Protocol constants, not policy numbers.
    assert cfg.price_jump_tick_size == pytest.approx(0.001)
    assert cfg.price_jump_window_seconds == pytest.approx(60.0)


def test_explicit_override_still_wins():
    rm = RiskManager(RiskConfig(price_jump_threshold_cents=99.0))
    assert rm.config.price_jump_threshold_cents == pytest.approx(99.0)
    assert rm.volatility_monitor.measured_threshold_cents("tok")[0] == pytest.approx(99.0)


def test_breaker_is_disarmed_until_minimum_sample_exists():
    cfg = RiskConfig(price_jump_min_samples=20)
    monitor = PriceVolatilityMonitor(cfg)
    _feed(monitor, [0.50, 0.53])  # one return, one 3c move
    assert monitor.measured_threshold_cents("tok")[1] == "warming_up"
    assert monitor.history["tok"]


def test_measured_threshold_scales_with_realised_volatility():
    calm = PriceVolatilityMonitor(RiskConfig(price_jump_min_samples=20))
    volatile = PriceVolatilityMonitor(RiskConfig(price_jump_min_samples=20))
    _feed(calm, _alternating(0.50, 0.001, 40))
    _feed(volatile, _alternating(0.50, 0.005, 40))

    calm_threshold, calm_basis, calm_n, calm_sigma = calm.measured_threshold_cents("tok")
    vol_threshold, vol_basis, vol_n, vol_sigma = volatile.measured_threshold_cents("tok")

    assert calm_basis == vol_basis == "measured"
    assert calm_n == vol_n == 39
    assert vol_sigma > calm_sigma
    assert vol_threshold > calm_threshold
    # 3-sigma control limit over the 60 s window, from the same return variance.
    assert calm_threshold == pytest.approx(3.0 * calm_sigma * (60.0 ** 0.5))
    assert vol_threshold == pytest.approx(3.0 * vol_sigma * (60.0 ** 0.5))


def test_threshold_floor_is_one_protocol_tick_when_measured_vol_is_tiny():
    cfg = RiskConfig(price_jump_min_samples=20, price_jump_tick_size=0.001)
    monitor = PriceVolatilityMonitor(cfg)
    # 0.001c alternating prints -> realised 60 s move far below one tick.
    _feed(monitor, _alternating(0.50, 0.00001, 40))
    threshold, basis, _, _ = monitor.measured_threshold_cents("tok")
    assert basis == "measured"
    assert threshold == pytest.approx(0.1)

    event = monitor.record_mid_price("tok", "cid", 0.5015, T0 + 40.0)
    assert event is not None
    assert event.observed_cents == pytest.approx(0.151, abs=1e-6)
    assert event.floor_cents == pytest.approx(0.1)


def test_jump_after_measured_tape_fires_with_derived_cooldown():
    cfg = RiskConfig(price_jump_min_samples=20)
    monitor = PriceVolatilityMonitor(cfg)
    _feed(monitor, _alternating(0.50, 0.0005, 40))
    threshold, _, _, _ = monitor.measured_threshold_cents("tok")
    assert T0 + 40.0 < T0 + cfg.price_jump_window_seconds  # one window of tape

    event = monitor.record_mid_price("tok", "cid", 0.53, T0 + 40.0)
    assert event is not None
    assert event.basis == "measured"
    assert event.observed_cents == pytest.approx(3.05)
    assert event.observed_cents > threshold
    # Cooldown = window x severity, clamped to [window, max].
    severity = event.observed_cents / event.threshold_cents
    assert event.cooldown_seconds == pytest.approx(60.0 * severity)
    assert event.cooldown_seconds > 60.0
    assert monitor.is_in_cooldown("tok", T0 + 41.0) is True
    assert monitor.get_remaining_cooldown("tok", T0 + 41.0) == pytest.approx(
        event.cooldown_seconds - 1.0
    )


def test_derived_cooldown_is_clamped_to_configured_maximum():
    cfg = RiskConfig(price_jump_min_samples=20, max_price_jump_cooldown_seconds=90.0)
    monitor = PriceVolatilityMonitor(cfg)
    _feed(monitor, _alternating(0.50, 0.0005, 40))
    event = monitor.record_mid_price("tok", "cid", 0.60, T0 + 40.0)
    assert event is not None
    assert event.cooldown_seconds == pytest.approx(90.0)


def test_explicit_cooldown_override_is_still_clamped():
    cfg = RiskConfig(
        price_jump_threshold_cents=1.0,
        cooldown_duration_seconds=99_999.0,
        max_price_jump_cooldown_seconds=3600.0,
    )
    monitor = PriceVolatilityMonitor(cfg)
    monitor.record_mid_price("tok", "cid", 0.50, T0)
    event = monitor.record_mid_price("tok", "cid", 0.53, T0 + 1.0)
    assert event is not None
    assert event.cooldown_seconds == pytest.approx(3600.0)


def test_one_event_per_asset_window():
    cfg = RiskConfig(price_jump_threshold_cents=1.0)
    monitor = PriceVolatilityMonitor(cfg)

    assert monitor.record_mid_price("tok", "cid", 0.50, T0) is None
    event = monitor.record_mid_price("tok", "cid", 0.53, T0 + 1.0)
    assert event is not None and event.observed_cents == pytest.approx(3.0)

    # A second jump inside the same (asset, window) is not a second event.
    assert monitor.record_mid_price("tok", "cid", 0.54, T0 + 2.0) is None
    # A different asset in the same window still gets its own event.
    monitor.record_mid_price("other", "cid", 0.50, T0 + 3.0)
    assert monitor.record_mid_price("other", "cid", 0.53, T0 + 4.0) is not None
    assert monitor.event_windows["tok"] == monitor.event_windows["other"]


def test_manager_emits_exactly_one_warning_per_jump_event():
    from polymarketbot.risk import manager as risk_manager

    records: list[str] = []
    sink = risk_manager.logger.add(lambda message: records.append(message), level="WARNING")
    try:
        rm = RiskManager(RiskConfig(price_jump_threshold_cents=1.0))
        rm.update_market_price("token-42", "cid", 0.50, timestamp=T0)
        ok, message = rm.update_market_price("token-42", "cid", 0.54, timestamp=T0 + 1.0)
    finally:
        risk_manager.logger.remove(sink)

    assert ok is False
    assert message is not None
    assert "token-42" in message
    assert "60s" in message
    assert "moved 4.00c" in message
    assert "explicit basis" in message
    jump_lines = [m for m in records if "PRICE JUMP BREAKER" in m]
    cooldown_lines = [m for m in records if "VOLATILITY COOLDOWN" in m]
    assert len(jump_lines) == 1
    assert cooldown_lines == [], "the jump line must be the single record of the event"


def test_measured_event_message_states_basis_threshold_observed_and_cooldown():
    from polymarketbot.risk import manager as risk_manager

    records: list[str] = []
    sink = risk_manager.logger.add(lambda message: records.append(message), level="WARNING")
    try:
        rm = RiskManager(RiskConfig(price_jump_min_samples=20))
        for i, price in enumerate(_alternating(0.50, 0.0005, 40)):
            rm.update_market_price("tok", "cid", price, timestamp=T0 + i)
        rm.update_market_price("tok", "cid", 0.53, timestamp=T0 + 40.0)
    finally:
        risk_manager.logger.remove(sink)

    line = next(m for m in records if "PRICE JUMP BREAKER" in m)
    assert "measured basis" in line
    assert "returns" in line
    assert "floor" in line
    assert "cooldown" in line
    assert line.count("moved") == 1
