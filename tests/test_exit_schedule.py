"""Tests for the scheduled-catalyst toxicity term structure loader.

The fixture artifact carries only the fields the loader consumes, with rates
chosen so the assertions are exact rather than tolerance-bound.
"""

from __future__ import annotations

import json
import math

import pytest

from polymarketbot.strategy.reward.exit_model import schedule


def _artifact(points: list[tuple[float, float]]) -> dict:
    return {
        "schema_version": 1,
        "measured_ts": "2026-12-09T00:00:00+00:00",
        "n_markets": 42,
        "months_covered": ["2026-11", "2026-12"],
        "toxicity_curve": [
            {"tau_high_hours": tau, "loss_rate_per_usd_hour": rate} for tau, rate in points
        ],
    }


def _write(tmp_path, payload: dict):
    path = tmp_path / "exit_calibration.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture()
def curve() -> schedule.ExitCalibration:
    return schedule.ExitCalibration(
        points=(
            schedule.ToxicityPoint(168.0, 0.001),
            schedule.ToxicityPoint(48.0, 0.002),
            schedule.ToxicityPoint(24.0, 0.004),
            schedule.ToxicityPoint(12.0, 0.008),
            schedule.ToxicityPoint(4.0, 0.016),
            schedule.ToxicityPoint(1.0, 0.032),
        ),
        measured_ts="2026-12-09T00:00:00+00:00",
        n_markets=42,
        months_covered=("2026-11", "2026-12"),
    )


@pytest.fixture()
def with_curve(monkeypatch, curve):
    monkeypatch.setattr(schedule, "load_exit_calibration", lambda path=None: curve)
    return curve


def test_loader_reads_curve_and_provenance(tmp_path):
    path = _write(tmp_path, _artifact([(24.0, 0.004), (1.0, 0.5)]))
    calibration = schedule.load_exit_calibration(path)
    assert calibration is not None
    assert calibration.n_markets == 42
    assert calibration.measured_ts == "2026-12-09T00:00:00+00:00"
    assert calibration.months_covered == ("2026-11", "2026-12")
    assert [point.tau_high_hours for point in calibration.points] == [1.0, 24.0]
    assert calibration.rate_at(24.0) == pytest.approx(0.004)
    assert calibration.rate_at(1.0) == pytest.approx(0.5)


def test_loader_returns_none_when_artifact_absent(tmp_path):
    assert schedule.load_exit_calibration(tmp_path / "missing.json") is None


def test_loader_rejects_malformed_curve(tmp_path):
    payload = _artifact([(24.0, 0.004)])
    payload["toxicity_curve"] = []
    path = _write(tmp_path, payload)
    with pytest.raises(ValueError):
        schedule.load_exit_calibration(path)


def test_loader_rejects_non_finite_rate(tmp_path):
    payload = _artifact([(24.0, 0.004)])
    payload["toxicity_curve"][0]["loss_rate_per_usd_hour"] = "nan"
    path = _write(tmp_path, payload)
    with pytest.raises(ValueError):
        schedule.load_exit_calibration(path)


def test_rate_interpolates_log_linearly_between_measured_edges(curve):
    geometric_mid = math.sqrt(24.0 * 12.0)
    expected = (0.004 + 0.008) / 2.0
    assert curve.rate_at(geometric_mid) == pytest.approx(expected)
    # Outside the measured range the nearest edge is held, never extrapolated.
    assert curve.rate_at(500.0) == pytest.approx(0.001)
    assert curve.rate_at(0.2) == pytest.approx(0.032)


def test_loss_peaks_at_half_and_scales_as_bernoulli_variance(with_curve):
    kwargs = dict(mid=0.5, tau_hours=20.0, class_cutoff_hours=24.0, position_notional_usd=1000.0)
    at_half = schedule.expected_hourly_adverse_usd(**kwargs)
    at_ninety = schedule.expected_hourly_adverse_usd(**{**kwargs, "mid": 0.9})
    at_ten = schedule.expected_hourly_adverse_usd(**{**kwargs, "mid": 0.1})
    assert at_half == pytest.approx(1000.0 * 0.004 * 1.0)
    assert at_ninety == pytest.approx(at_half * 0.36)
    assert at_ten == pytest.approx(at_half * 0.36)
    assert at_ninety == pytest.approx(at_ten)


def test_loss_scales_linearly_with_notional(with_curve):
    base = schedule.expected_hourly_adverse_usd(
        mid=0.5, tau_hours=20.0, class_cutoff_hours=24.0, position_notional_usd=250.0
    )
    doubled = schedule.expected_hourly_adverse_usd(
        mid=0.5, tau_hours=20.0, class_cutoff_hours=24.0, position_notional_usd=500.0
    )
    assert doubled == pytest.approx(2.0 * base)


def test_missing_cutoff_returns_none_not_a_default(with_curve):
    assert (
        schedule.expected_hourly_adverse_usd(
            mid=0.5, tau_hours=20.0, class_cutoff_hours=None, position_notional_usd=1000.0
        )
        is None
    )


def test_missing_artifact_returns_none(monkeypatch):
    monkeypatch.setattr(schedule, "load_exit_calibration", lambda path=None: None)
    assert (
        schedule.expected_hourly_adverse_usd(
            mid=0.5, tau_hours=20.0, class_cutoff_hours=24.0, position_notional_usd=1000.0
        )
        is None
    )


def test_invalid_inputs_return_none(with_curve):
    common = dict(tau_hours=20.0, class_cutoff_hours=24.0, position_notional_usd=1000.0)
    assert schedule.expected_hourly_adverse_usd(mid=0.0, **common) is None
    assert schedule.expected_hourly_adverse_usd(mid=1.0, **common) is None
    assert schedule.expected_hourly_adverse_usd(mid=0.5, **{**common, "tau_hours": 0.0}) is None
    assert (
        schedule.expected_hourly_adverse_usd(
            mid=0.5, **{**common, "class_cutoff_hours": -1.0}
        )
        is None
    )
    assert (
        schedule.expected_hourly_adverse_usd(
            mid=0.5, **{**common, "position_notional_usd": -10.0}
        )
        is None
    )


def test_flat_position_costs_zero(with_curve):
    assert (
        schedule.expected_hourly_adverse_usd(
            mid=0.5, tau_hours=20.0, class_cutoff_hours=24.0, position_notional_usd=0.0
        )
        == 0.0
    )
