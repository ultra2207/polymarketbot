"""A stale risk calibration loads provisionally and is enforced end to end."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from polymarketbot.live.base import (
    PullAllMicrostructureGate,
    RiskCalibration,
    install_risk_calibration,
    load_risk_calibration,
    reload_fit_artifacts,
)
from polymarketbot.live.calibration_monitor import MonitorState
from polymarketbot.live.supervisor import loop as loop_module
from polymarketbot.live.supervisor.loop import apply_calibration_monitor
from polymarketbot.risk.contracts import RiskAction
from polymarketbot.risk.manager import RiskManager
from polymarketbot.risk.models import RiskConfig
from polymarketbot.risk.unified import UnifiedRiskEngine

SPAN = timedelta(hours=10.0)


def _ofi_block() -> dict[str, float]:
    return {
        "c_depth": 0.4,
        "z_score": 2.37,
        "v_ref": 1_200.0,
        "beta_vol": 0.12,
        "pull_multiplier": 2.0,
        "widen_offset_multiplier": 1.0,
        "consecutive_fills_threshold": 3,
    }


def _stale_artifact(tmp_path: Path) -> Path:
    path = tmp_path / "risk_calibration.json"
    end = datetime(2026, 12, 1, 5, 45, tzinfo=UTC)
    path.write_text(
        json.dumps(
            {
                "generated_at": end.isoformat(),
                "window": {
                    "start": (end - SPAN).isoformat(),
                    "end": end.isoformat(),
                },
                "ofi": _ofi_block(),
            }
        ),
        encoding="utf-8",
    )
    return path


def _calibration(stale: bool = False) -> RiskCalibration:
    values = _ofi_block()
    return RiskCalibration(
        c_depth=values["c_depth"],
        z_score=values["z_score"],
        v_ref=values["v_ref"],
        beta_vol=values["beta_vol"],
        pull_multiplier=values["pull_multiplier"],
        widen_offset_multiplier=values["widen_offset_multiplier"],
        consecutive_fills_threshold=int(values["consecutive_fills_threshold"]),
        stale=stale,
    )


def test_a_stale_artifact_loads_provisionally(tmp_path):
    calibration = load_risk_calibration(_stale_artifact(tmp_path), allow_stale=True)

    assert calibration is not None
    assert calibration.stale is True
    assert calibration.c_depth == pytest.approx(0.4)


def test_a_stale_artifact_is_still_refused_by_default(tmp_path):
    assert load_risk_calibration(_stale_artifact(tmp_path)) is None


def test_pull_all_gate_returns_pull_for_every_quote():
    gate = PullAllMicrostructureGate("guard down")

    decision = gate.evaluate("token", "buy", 0.42, 0.5, 123.0)

    assert decision.action is RiskAction.PULL
    assert decision.measured is False
    assert decision.reason == "guard down"


def test_risk_manager_refuses_a_quote_under_the_pull_all_gate():
    risk_manager = RiskManager(RiskConfig())
    risk_manager.set_micro_risk(PullAllMicrostructureGate("calibration pulled"))

    allowed, reason, size, price = risk_manager.validate_quote(
        asset_id="token",
        condition_id="cond",
        side="BUY",
        price=0.42,
        size=10.0,
        current_pos_shares=0.0,
        current_pos_cost=0.0,
        current_portfolio_inventory_usd=0.0,
        current_cash_usd=1_000.0,
        mid_price=0.50,
    )

    assert allowed is False
    assert size == 0.0
    assert "calibration pulled" in reason


def test_install_keeps_a_provisional_gate_active():
    risk_manager = RiskManager(RiskConfig())
    engine = SimpleNamespace(
        risk_manager=risk_manager,
        tick_size=0.001,
        min_reprice_interval_s=2.0,
    )

    install_risk_calibration(engine, _calibration(stale=True))

    assert isinstance(engine.micro_risk, UnifiedRiskEngine)
    assert engine.micro_gate_active is True
    assert engine.micro_gate_provisional is True
    assert risk_manager._micro is engine.micro_risk


def test_a_refit_published_before_the_first_tick_is_hot_swapped(tmp_path):
    """The monitor may publish between engine construction and tick one."""
    path = tmp_path / "risk_calibration.json"
    now = datetime.now(UTC)
    path.write_text(
        json.dumps(
            {
                "generated_at": now.isoformat(),
                "window": {
                    "start": (now - SPAN).isoformat(),
                    "end": (now - timedelta(hours=1)).isoformat(),
                },
                "ofi": _ofi_block(),
            }
        ),
        encoding="utf-8",
    )
    risk_manager = RiskManager(RiskConfig())
    engine = SimpleNamespace(
        risk_manager=risk_manager,
        tick_size=0.001,
        min_reprice_interval_s=2.0,
        _risk_calibration_stamp=1,
    )

    assert reload_fit_artifacts(engine, {"risk_calibration": path}) == []
    reloaded = reload_fit_artifacts(engine, {"risk_calibration": path})

    assert "risk_calibration" in reloaded
    assert engine.micro_gate_active is True
    assert engine.micro_gate_provisional is False
    assert risk_manager._micro is engine.micro_risk


class _FakeRiskManager:
    def __init__(self) -> None:
        self.config = RiskConfig()
        self.micro = None

    def set_micro_risk(self, engine) -> None:
        self.micro = engine


class _FakeEngine:
    def __init__(self) -> None:
        self.risk_manager = _FakeRiskManager()
        self.micro_risk = object()
        self.micro_gate_active = True
        self.micro_gate_provisional = True
        self.tick_size = 0.001
        self.min_reprice_interval_s = 2.0
        self.cancelled = 0

    def cancel_all_quotes(self) -> None:
        self.cancelled += 1


class _FakeMonitor:
    def __init__(self, state: MonitorState) -> None:
        self.state = state

    def snapshot(self) -> MonitorState:
        return self.state


def _context(monitor: _FakeMonitor, engine: _FakeEngine) -> SimpleNamespace:
    return SimpleNamespace(
        calibration_monitor=monitor,
        engine=engine,
        slots=[],
        _micro_pulled=False,
    )


def test_apply_sets_the_pull_gate_and_cancels_resting_quotes():
    engine = _FakeEngine()
    monitor = _FakeMonitor(
        MonitorState(pull=True, last_error="refit failed", live_n=10)
    )
    ctx = _context(monitor, engine)

    apply_calibration_monitor(ctx)

    assert isinstance(engine.micro_risk, PullAllMicrostructureGate)
    assert engine.micro_gate_active is False
    assert engine.risk_manager.micro is engine.micro_risk
    assert engine.cancelled == 1
    assert ctx._micro_pulled is True

    # The same state on the next tick must not cancel the book again.
    apply_calibration_monitor(ctx)
    assert engine.cancelled == 1


def test_a_provisional_state_does_not_pull_any_quote(monkeypatch):
    """A provisional/partial window must restore the loaded gate and quote."""
    engine = _FakeEngine()
    engine.micro_risk = PullAllMicrostructureGate("an earlier pull")
    engine.micro_gate_active = False
    engine.micro_gate_provisional = False
    monitor = _FakeMonitor(
        MonitorState(
            pull=False,
            validated=False,
            live_n=500,
            last_error=(
                "live panel covers 10 min of the configured 60 min window; "
                "ETA 50 min of tape before it is evaluated"
            ),
        )
    )
    ctx = _context(monitor, engine)
    ctx._micro_pulled = True
    monkeypatch.setattr(
        loop_module, "load_risk_calibration", lambda **kwargs: _calibration()
    )

    apply_calibration_monitor(ctx)

    assert isinstance(engine.micro_risk, UnifiedRiskEngine)
    assert engine.micro_gate_active is True
    assert engine.cancelled == 0
    assert ctx._micro_pulled is False


def test_apply_restores_the_gate_after_validation(monkeypatch):
    engine = _FakeEngine()
    monitor = _FakeMonitor(MonitorState(pull=True, last_error="refit failed"))
    ctx = _context(monitor, engine)
    apply_calibration_monitor(ctx)
    assert engine.cancelled == 1

    monkeypatch.setattr(
        loop_module, "load_risk_calibration", lambda **kwargs: _calibration(stale=True)
    )
    monitor.state = MonitorState(pull=False, validated=True, live_n=2_000)

    apply_calibration_monitor(ctx)

    assert isinstance(engine.micro_risk, UnifiedRiskEngine)
    assert engine.micro_gate_active is True
    assert engine.micro_gate_provisional is False
    assert ctx._micro_pulled is False
    assert engine.cancelled == 1


def test_a_reloaded_calibration_clears_the_pull_flag():
    engine = _FakeEngine()
    engine.micro_risk = PullAllMicrostructureGate("pulled")
    engine.micro_gate_active = False
    monitor = _FakeMonitor(MonitorState(pull=True, last_error="refit failed"))
    ctx = _context(monitor, engine)
    ctx._micro_pulled = True

    apply_calibration_monitor(ctx, reloaded_risk=True)

    assert ctx._micro_pulled is False
    assert engine.cancelled == 0
