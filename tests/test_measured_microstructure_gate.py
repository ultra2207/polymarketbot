"""The quote gate's coefficients are measured, and its absence refuses startup.

The paper run on 2026-12-10 started with ``DEGRADED: microstructure gate
disabled``: the loader rejected the artifact and the engine quoted with only the
hard breakers. These tests lock the replacement path: a measured fit builds the
gate, an unmeasured tape refuses to start, and a measured OFI spike pulls the
resting quote.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from polymarketbot.live.base import (
    DisabledMicrostructureGate,
    RiskCalibration,
    RiskCalibrationUnavailable,
    install_risk_calibration,
    load_measured_risk_calibration,
    measure_risk_calibration,
)
from polymarketbot.risk.manager import RiskManager
from polymarketbot.risk.models import RiskConfig
from polymarketbot.risk.unified import UnifiedRiskEngine
from polymarketbot.tools import fit_risk_calibration


def _payload() -> dict:
    """A measured payload in the fitter's shape (fixture, not a threshold)."""
    return {
        "c_depth": 2.0,
        "z_score": 3.0,
        "v_ref": 1_000.0,
        "beta_vol": 0.1,
        "pull_multiplier": 1.0,
        "widen_offset_multiplier": 0.0,
        "consecutive_fills_threshold": None,
        "basis": {
            "window": {
                "start": "2026-12-10T00:00:00+00:00",
                "end": "2026-12-10T01:00:00+00:00",
            },
            "hours": ["2026-12-10T00"],
            "windows": 1_200,
            "tokens": 12,
            "standardised_events": 4_800,
            "trigger_budget": 0.05,
            "quantile": 0.95,
            "volume_windows": 400,
            "identified": True,
            "fills": 0,
            "adverse_fills": 0,
            "action_events": 0,
            "action_fills": 0,
            "action_basis": "replay has no measured fill",
            "accrual_rate_source": "absent",
            "estimator": {
                "c_depth": "logistic trigger fit (fit_ofi)",
                "z_score": "empirical standardised-OFI quantile",
            },
            "source": {"events": "tape", "trades": "tape"},
        },
    }


def _tape(tmp_path):
    events = tmp_path / "clob_events"
    trades = tmp_path / "clob_trades"
    partition = events / "date=2026-12-10" / "hour=00"
    partition.mkdir(parents=True)
    (partition / "minute=00.parquet").write_bytes(b"")
    return events, trades


def test_a_measured_fit_enables_the_gate(tmp_path, monkeypatch):
    events, trades = _tape(tmp_path)
    monkeypatch.setattr(
        fit_risk_calibration, "measure_calibration", lambda *a, **k: _payload()
    )

    calibration = measure_risk_calibration(events, trades)

    assert isinstance(calibration, RiskCalibration)
    assert calibration.c_depth == pytest.approx(2.0)
    assert calibration.z_score == pytest.approx(3.0)
    assert calibration.consecutive_fills_threshold is None
    assert calibration.stale is False

    risk_manager = RiskManager(RiskConfig())
    engine = SimpleNamespace(
        risk_manager=risk_manager,
        tick_size=0.01,
        min_reprice_interval_s=10.0,
    )
    install_risk_calibration(engine, calibration)

    assert isinstance(engine.micro_risk, UnifiedRiskEngine)
    assert engine.micro_gate_active is True
    assert risk_manager._micro is engine.micro_risk


def test_an_unmeasurable_tape_refuses_startup(tmp_path):
    events = tmp_path / "clob_events"
    events.mkdir()

    with pytest.raises(RiskCalibrationUnavailable):
        load_measured_risk_calibration(events, tmp_path / "clob_trades")


def test_a_degraded_gate_cannot_be_wired_into_the_risk_manager():
    with pytest.raises(ValueError, match="degraded"):
        RiskManager(RiskConfig()).set_micro_risk(DisabledMicrostructureGate())


def test_the_gate_pulls_the_quote_on_a_measured_ofi_spike():
    risk_manager = RiskManager(RiskConfig())
    engine = SimpleNamespace(
        risk_manager=risk_manager,
        tick_size=0.01,
        min_reprice_interval_s=10.0,
    )
    calibration = RiskCalibration(
        c_depth=2.0,
        z_score=3.0,
        v_ref=1_000.0,
        beta_vol=0.1,
        pull_multiplier=1.0,
        widen_offset_multiplier=0.0,
        consecutive_fills_threshold=None,
    )
    install_risk_calibration(engine, calibration)
    micro = engine.micro_risk

    # Calm two-sided book with distinct mids, so the realised volatility the
    # dynamic threshold needs is measured before the spike.
    for step in range(12):
        bid = 0.490 + 0.001 * (step % 2)
        micro.on_book(
            "tok", [(bid, 20.0)], [(0.510, 20.0)], ts=1_000.0 + step
        )

    # The spike: the bid thins and the ask deepens at unchanged prices, so the
    # level-1 OFI is strongly negative - the bid side is the one at risk.
    micro.on_book("tok", [(0.490, 1.0)], [(0.510, 5_000.0)], ts=1_013.0)

    allowed, reason, size, _price = risk_manager.validate_quote(
        "tok",
        "cid",
        "BUY",
        0.49,
        10.0,
        current_pos_shares=0.0,
        current_pos_cost=0.0,
        current_portfolio_inventory_usd=0.0,
        current_cash_usd=300.0,
        mid_price=0.50,
        tick_size=0.01,
        timestamp=1_014.0,
    )

    assert allowed is False
    assert size == 0.0
    assert "pull resting bids" in reason
