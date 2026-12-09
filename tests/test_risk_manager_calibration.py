"""Risk-manager volatility breaker: configured threshold, dedupe, asset telemetry.

No network and no venue: the breaker is driven with fixed timestamps so every
assertion is deterministic.
"""

from __future__ import annotations

import pytest

from polymarketbot.risk.manager import PriceVolatilityMonitor, RiskManager
from polymarketbot.risk.models import RiskConfig

T0 = 1_700_000_000.0


def test_de_skew_drift_calibration_does_not_override_the_jump_threshold():
    """``drift_toxicity_cents`` is a drift tail, not a 60 s mid-price jump.

    The configured value must survive even while the de-skew artifact exists:
    wiring its 1.17c drift tail into the 60 s breaker fired ~60 times in the
    G3k paper run.
    """
    rm = RiskManager(RiskConfig(price_jump_threshold_cents=2.0))
    assert rm.config.price_jump_threshold_cents == pytest.approx(2.0)

    explicit = RiskManager(RiskConfig(price_jump_threshold_cents=99.0))
    assert explicit.config.price_jump_threshold_cents == pytest.approx(99.0)


def test_default_config_threshold_is_two_cents():
    assert RiskConfig().price_jump_threshold_cents == pytest.approx(2.0)


def test_unfitted_jump_threshold_is_recorded_once(monkeypatch):
    from polymarketbot.risk import manager as risk_manager

    records: list[str] = []
    sink = risk_manager.logger.add(lambda message: records.append(message), level="INFO")
    monkeypatch.setattr(risk_manager, "_JUMP_THRESHOLD_DEFERRAL_LOGGED", False)
    try:
        RiskManager(RiskConfig(price_jump_threshold_cents=2.0))
        RiskManager(RiskConfig(price_jump_threshold_cents=2.0))
    finally:
        risk_manager.logger.remove(sink)

    deferrals = [m for m in records if "RISK DEFERRAL" in m]
    assert len(deferrals) == 1
    assert "price-jump threshold not fitted" in deferrals[0]
    assert "2.0c" in deferrals[0]


def test_monitor_emits_one_event_per_asset_window():
    cfg = RiskConfig(price_jump_threshold_cents=1.0, cooldown_duration_seconds=300.0)
    monitor = PriceVolatilityMonitor(cfg)

    assert monitor.record_mid_price("tok", "cid", 0.50, T0) == (False, 0.0)
    fired, delta = monitor.record_mid_price("tok", "cid", 0.53, T0 + 1.0)
    assert fired is True
    assert delta == pytest.approx(3.0)

    # A second jump inside the same (asset, window) is not a second event.
    assert monitor.record_mid_price("tok", "cid", 0.54, T0 + 2.0)[0] is False
    # A different asset in the same window still gets its own event.
    monitor.record_mid_price("other", "cid", 0.50, T0 + 3.0)
    assert monitor.record_mid_price("other", "cid", 0.53, T0 + 4.0)[0] is True
    assert monitor.event_windows["tok"] == monitor.event_windows["other"]

    # After the cooldown expires the next window can fire again.
    monitor.record_mid_price("tok", "cid", 0.50, T0 + 302.0)
    assert monitor.record_mid_price("tok", "cid", 0.55, T0 + 303.0)[0] is True


def test_jump_message_names_the_asset_and_the_window():
    rm = RiskManager(RiskConfig(price_jump_threshold_cents=1.0))
    rm.update_market_price("token-42", "cid", 0.50, timestamp=T0)
    ok, message = rm.update_market_price("token-42", "cid", 0.54, timestamp=T0 + 1.0)

    assert ok is False
    assert message is not None
    assert "token-42" in message
    assert "60.0s" in message
