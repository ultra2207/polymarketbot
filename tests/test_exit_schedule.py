"""Tests for the scheduled-catalyst toxicity term structure loader.

The fixture artifact carries only the fields the loader consumes, with rates
chosen so the assertions are exact rather than tolerance-bound.
"""

from __future__ import annotations

import json
import math

import pytest

from polymarketbot.strategy.reward.exit_model import schedule


def _artifact(
    points: list[tuple[float, float]],
    categories: dict | None = None,
) -> dict:
    payload = {
        "schema_version": 1,
        "measured_ts": "2026-12-09T00:00:00+00:00",
        "n_markets": 42,
        "months_covered": ["2026-11", "2026-12"],
        "toxicity_curve": [
            {"tau_high_hours": tau, "loss_rate_per_usd_hour": rate} for tau, rate in points
        ],
    }
    if categories is not None:
        payload["categories"] = categories
    return payload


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
        category_curves={
            # 10x the pooled rate at both edges: a selected category must move
            # the loss, not merely re-weight the pooled curve.
            "earnings": (
                schedule.ToxicityPoint(24.0, 0.040),
                schedule.ToxicityPoint(12.0, 0.080),
            ),
            # One measured bucket: clamping is the only defined behaviour.
            "sports": (schedule.ToxicityPoint(4.0, 0.5),),
            # The artifact knows the category but measured no rate in it.
            "other": (),
        },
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


def test_loader_reads_p95_and_selects_quantile(tmp_path):
    payload = _artifact([(24.0, 0.004), (1.0, 0.5)])
    payload["toxicity_curve"][0].update(
        {
            "loss_rate_p95_per_usd_hour": 0.01,
            "loss_rate_p95_markout_per_usd_hour": 0.012,
            "loss_rate_p95_market_per_usd_hour": 0.008,
        }
    )
    payload["categories"] = {
        "earnings": {
            "buckets": [
                {
                    "tau_high_hours": 24.0,
                    "tau_low_hours": 12.0,
                    "loss_rate_per_usd_hour": 0.02,
                    "loss_rate_p95_per_usd_hour": 0.05,
                    "n_rates": 5,
                    "thin": False,
                },
                {
                    "tau_high_hours": 12.0,
                    "tau_low_hours": 4.0,
                    "loss_rate_per_usd_hour": 0.04,
                    "n_rates": 5,
                    "thin": False,
                },
            ]
        }
    }
    calibration = schedule.load_exit_calibration(_write(tmp_path, payload))
    assert calibration is not None
    point_24h = next(
        point for point in calibration.points if point.tau_high_hours == 24.0
    )
    assert point_24h.loss_rate_p95_per_usd_hour == pytest.approx(0.01)
    # Median stays the default; p95 is opt-in.
    assert calibration.rate_at(24.0) == pytest.approx(0.004)
    assert calibration.rate_at(24.0, quantile="p95") == pytest.approx(0.01)
    # A bucket measured without a p95 falls back to its median.
    assert calibration.rate_at(1.0, quantile="p95") == pytest.approx(0.5)
    assert calibration.category_curves["earnings"][-1].loss_rate_p95_per_usd_hour == (
        pytest.approx(0.05)
    )
    assert calibration.rate_at(24.0, category="earnings") == pytest.approx(0.02)
    assert calibration.rate_at(24.0, category="earnings", quantile="p95") == (
        pytest.approx(0.05)
    )


def test_p95_quantile_falls_back_to_median_without_measurement(curve):
    assert curve.rate_at(24.0, quantile="p95") == pytest.approx(
        curve.rate_at(24.0, quantile="median")
    )


def test_expected_loss_prices_p95_when_present(monkeypatch):
    calibration = schedule.ExitCalibration(
        points=(
            schedule.ToxicityPoint(
                24.0, 0.004, loss_rate_p95_per_usd_hour=0.010
            ),
        ),
        measured_ts=None,
        n_markets=1,
        months_covered=(),
    )
    monkeypatch.setattr(schedule, "load_exit_calibration", lambda path=None: calibration)
    kwargs = dict(
        mid=0.5,
        tau_hours=24.0,
        class_cutoff_hours=24.0,
        position_notional_usd=1_000.0,
    )
    assert schedule.expected_hourly_adverse_usd(**kwargs) == pytest.approx(10.0)
    assert schedule.expected_hourly_adverse_usd(**kwargs, quantile="median") == (
        pytest.approx(4.0)
    )


def test_loss_prices_the_live_tau_not_the_cutoff_edge(with_curve):
    kwargs = dict(mid=0.5, class_cutoff_hours=24.0, position_notional_usd=1_000.0)
    at_cutoff = schedule.expected_hourly_adverse_usd(tau_hours=24.0, **kwargs)
    at_live_tau = schedule.expected_hourly_adverse_usd(tau_hours=12.0, **kwargs)
    # The curve doubles from 24h to 12h; the cutoff is only the gate.
    assert at_cutoff == pytest.approx(1_000.0 * 0.004)
    assert at_live_tau == pytest.approx(1_000.0 * 0.008)
    # A yield between the two prices: the cutoff-edge price keeps, the live
    # tau at the same measured curve exits.
    assert at_cutoff < 6.0 < at_live_tau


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
    kwargs = dict(mid=0.5, tau_hours=24.0, class_cutoff_hours=24.0, position_notional_usd=1000.0)
    at_half = schedule.expected_hourly_adverse_usd(**kwargs)
    at_ninety = schedule.expected_hourly_adverse_usd(**{**kwargs, "mid": 0.9})
    at_ten = schedule.expected_hourly_adverse_usd(**{**kwargs, "mid": 0.1})
    assert at_half == pytest.approx(1000.0 * 0.004 * 1.0)
    assert at_ninety == pytest.approx(at_half * 0.36)
    assert at_ten == pytest.approx(at_half * 0.36)
    assert at_ninety == pytest.approx(at_ten)


def test_loss_scales_linearly_with_notional(with_curve):
    base = schedule.expected_hourly_adverse_usd(
        mid=0.5, tau_hours=24.0, class_cutoff_hours=24.0, position_notional_usd=250.0
    )
    doubled = schedule.expected_hourly_adverse_usd(
        mid=0.5, tau_hours=24.0, class_cutoff_hours=24.0, position_notional_usd=500.0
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


def test_loader_reads_per_category_curves_and_drops_thin_buckets(tmp_path):
    payload = _artifact(
        [(24.0, 0.004)],
        categories={
            "earnings": {
                "buckets": [
                    {"tau_high_hours": 24.0, "tau_low_hours": 12.0,
                     "loss_rate_per_usd_hour": 0.9, "n_rates": 5, "thin": False,
                     "realized_var_per_hour": 0.01},
                    # Thin bucket: a one-market print must not enter the curve.
                    {"tau_high_hours": 12.0, "tau_low_hours": 4.0,
                     "loss_rate_per_usd_hour": 9.0, "n_rates": 1, "thin": True},
                    # No measured rate at all.
                    {"tau_high_hours": 4.0, "tau_low_hours": 1.0,
                     "loss_rate_per_usd_hour": None, "n_rates": 0, "thin": True},
                ]
            },
            "other": {
                "buckets": [
                    {"tau_high_hours": 4.0, "tau_low_hours": 1.0,
                     "loss_rate_per_usd_hour": 5.0, "n_rates": 1, "thin": True},
                ]
            },
        },
    )
    calibration = schedule.load_exit_calibration(_write(tmp_path, payload))
    assert calibration is not None
    assert [
        (point.tau_high_hours, point.loss_rate_per_usd_hour)
        for point in calibration.category_curves["earnings"]
    ] == [(24.0, 0.9)]
    # The thin point is gone: the query clamps to the measured edge, it does
    # not pick up the one-market 9.0 print.
    assert calibration.rate_at(12.0, category="earnings") == pytest.approx(0.9)
    # An all-thin category is keyed but falls back to the pooled curve.
    assert calibration.category_curves["other"] == ()
    assert calibration.rate_at(4.0, category="other") == pytest.approx(0.004)
    # Unknown category keeps the backward-compatible pooled fallback.
    assert calibration.rate_at(24.0, category="weather") == pytest.approx(0.004)


def test_category_curve_differs_from_pooled_and_is_used(with_curve):
    # At the measured 24h edge the pooled and category curves are 10x apart.
    cutoff = 24.0
    tau, notional = cutoff, 1_000.0
    pooled = with_curve.rate_at(cutoff)
    categorised = with_curve.rate_at(cutoff, category="earnings")
    assert pooled == pytest.approx(0.004)
    assert categorised == pytest.approx(0.040)
    assert categorised != pytest.approx(pooled)

    kwargs = dict(
        mid=0.5,
        tau_hours=tau,
        class_cutoff_hours=cutoff,
        position_notional_usd=notional,
    )
    pooled_loss = schedule.expected_hourly_adverse_usd(**kwargs)
    category_loss = schedule.expected_hourly_adverse_usd(**kwargs, category="earnings")
    assert pooled_loss == pytest.approx(notional * 0.004)
    assert category_loss == pytest.approx(notional * 0.040)
    assert category_loss > pooled_loss


def test_missing_category_falls_back_to_pooled(with_curve):
    kwargs = dict(
        mid=0.5, tau_hours=24.0, class_cutoff_hours=24.0, position_notional_usd=1000.0
    )
    pooled = schedule.expected_hourly_adverse_usd(**kwargs)
    assert schedule.expected_hourly_adverse_usd(**kwargs, category=None) == pooled
    assert schedule.expected_hourly_adverse_usd(**kwargs, category="weather") == pooled
    assert pooled == pytest.approx(1000.0 * 0.004)


def test_category_interpolation_and_edge_clamp(with_curve):
    geometric_mid = math.sqrt(24.0 * 12.0)
    assert with_curve.rate_at(geometric_mid, category="earnings") == pytest.approx(0.060)
    # Clamp at the category's own edges, never at the pooled curve's.
    assert with_curve.rate_at(500.0, category="earnings") == pytest.approx(0.040)
    assert with_curve.rate_at(0.2, category="earnings") == pytest.approx(0.080)
    # A single measured bucket clamps to itself across the whole axis.
    assert with_curve.rate_at(168.0, category="sports") == pytest.approx(0.5)
    assert with_curve.rate_at(0.1, category="sports") == pytest.approx(0.5)


def test_all_thin_category_falls_back_to_pooled(monkeypatch, with_curve):
    monkeypatch.setattr(schedule, "_THIN_FALLBACK_LOGGED", set())
    assert with_curve.rate_at(24.0, category="other") == pytest.approx(0.004)
    assert (
        schedule.expected_hourly_adverse_usd(
            mid=0.5,
            tau_hours=24.0,
            class_cutoff_hours=24.0,
            position_notional_usd=1000.0,
            category="other",
        )
        == pytest.approx(1000.0 * 0.004)
    )


def test_economic_bound_holds_over_the_remaining_window(monkeypatch):
    # A category curve at the mathematical cap: rate = 1/tau.  The component
    # is then exactly the notional over the remaining window, never above it.
    calibration = schedule.ExitCalibration(
        points=(schedule.ToxicityPoint(4.0, 0.25),),
        measured_ts=None,
        n_markets=1,
        months_covered=(),
        category_curves={"sports": (schedule.ToxicityPoint(4.0, 0.25),)},
    )
    monkeypatch.setattr(schedule, "load_exit_calibration", lambda path=None: calibration)
    for mid in (0.5, 0.1, 0.9):
        loss = schedule.expected_hourly_adverse_usd(
            mid=mid,
            tau_hours=4.0,
            class_cutoff_hours=4.0,
            position_notional_usd=1_000.0,
            category="sports",
        )
        assert loss is not None
        assert loss * 4.0 <= 1_000.0 + 1e-9
    # A farther query clamps to the 4h category edge; the ``1/tau`` identity
    # still bounds the loss over the actual 168h remaining window.
    deep = schedule.expected_hourly_adverse_usd(
        mid=0.5,
        tau_hours=168.0,
        class_cutoff_hours=168.0,
        position_notional_usd=1_000.0,
        category="sports",
    )
    assert deep is not None
    assert deep * 168.0 == pytest.approx(1_000.0)
