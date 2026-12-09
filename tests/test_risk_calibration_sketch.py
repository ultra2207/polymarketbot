"""The drift regime test is measured on the reference panel, never assumed.

The sketch is a compact quantile summary of the five model inputs every window
row carries.  The drift statistic standardises each quantile difference by the
reference feature's measured 10-90 spread, and the threshold is the measured
high quantile of the bootstrap null at each live sample size.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from polymarketbot.strategy.reward.risk_calibration_sketch import (
    FEATURES,
    QUANTILE_GRID,
    calibrate_drift_threshold,
    drift_statistic,
    drift_threshold,
    feature_sketch,
)


def _panel(
    n: int,
    *,
    seed: int = 0,
    flow_scale: float = 1.0,
    depth_scale: float = 1.0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "ofi_sum": rng.normal(0.0, 250.0, n) * flow_scale,
            "n_events": rng.integers(1, 30, n).astype(np.float64),
            "d_harm": np.exp(rng.normal(5.0, 1.0, n)) * depth_scale,
            "micro0": rng.beta(2.0, 2.0, n),
            "mid0": np.clip(rng.normal(0.5, 0.2, n), 0.01, 0.99),
        }
    )


def test_feature_sketch_records_measured_quantiles_and_scale():
    panel = _panel(4000, seed=7)
    sketch = feature_sketch(panel)

    assert sketch["n"] == 4000
    assert sketch["features"] == list(FEATURES)
    assert sketch["quantiles"] == list(QUANTILE_GRID)
    expected = np.quantile(np.abs(panel["ofi_sum"].to_numpy()), QUANTILE_GRID)
    assert sketch["values"]["abs_ofi_sum"] == pytest.approx(expected.tolist())
    # The scale is the measured 10-90 spread: q90 (index 5) - q10 (index 1).
    assert sketch["scales"]["abs_ofi_sum"] == pytest.approx(
        expected[5] - expected[1]
    )
    for feature in FEATURES:
        assert len(sketch["values"][feature]) == len(QUANTILE_GRID)
        assert math.isfinite(sketch["scales"][feature])


def test_feature_sketch_quantiles_only_measured_values():
    panel = _panel(800, seed=4)
    panel.loc[:199, "d_harm"] = np.nan
    sketch = feature_sketch(panel)

    measured = panel["d_harm"].dropna().to_numpy()
    assert sketch["values"]["d_harm"] == pytest.approx(
        np.quantile(measured, QUANTILE_GRID).tolist()
    )
    assert sketch["n"] == 800


def test_drift_statistic_is_zero_against_itself_and_positive_after_a_shift():
    reference = feature_sketch(_panel(3000, seed=1))
    assert drift_statistic(reference, reference) == pytest.approx(0.0)

    shifted = feature_sketch(
        _panel(3000, seed=1, flow_scale=2.0, depth_scale=0.5)
    )
    assert drift_statistic(shifted, reference) > 0.1


def test_same_distribution_is_below_the_measured_drift_threshold():
    reference_panel = _panel(8000, seed=1)
    reference = feature_sketch(reference_panel)
    curve = calibrate_drift_threshold(
        reference_panel, replicates=300, seed=3, alarm_budget=0.01
    )

    # A split half is a same-regime sample of the live size; it must sit inside
    # the null envelope the bootstrap measured at that size.
    live = feature_sketch(reference_panel.iloc[:4000])
    statistic = drift_statistic(live, reference)
    threshold = drift_threshold(curve, 4000)
    assert statistic < threshold


def test_shifted_flow_and_volatility_exceed_the_measured_drift_threshold():
    reference_panel = _panel(8000, seed=1)
    reference = feature_sketch(reference_panel)
    curve = calibrate_drift_threshold(
        reference_panel, replicates=300, seed=3, alarm_budget=0.05
    )
    threshold = drift_threshold(curve, 4000)

    shifted = feature_sketch(
        _panel(4000, seed=2, flow_scale=3.0, depth_scale=0.4)
    )
    assert drift_statistic(shifted, reference) > 3.0 * threshold


def test_threshold_curve_decreases_with_the_live_sample_size():
    panel = _panel(6000, seed=1)
    calibration = calibrate_drift_threshold(panel, replicates=200, seed=5)
    sizes = calibration["threshold_curve"]["sizes"]
    thresholds = calibration["threshold_curve"]["thresholds"]

    assert sizes == sorted(sizes)
    assert sizes[-1] == 6000 == calibration["n"]
    assert all(
        earlier >= later for earlier, later in zip(thresholds, thresholds[1:])
    )
    assert thresholds[0] > thresholds[-1]
    assert calibration["threshold"] == pytest.approx(thresholds[-1])
    assert calibration["method"]["replicates"] == 200


def test_drift_threshold_interpolates_in_log_n_and_clamps_at_the_ends():
    curve = {"sizes": [100, 10_000], "thresholds": [0.4, 0.04]}
    weight = (math.log(1000.0) - math.log(100.0)) / (
        math.log(10_000.0) - math.log(100.0)
    )
    expected = 0.4 + weight * (0.04 - 0.4)

    assert drift_threshold(curve, 1000) == pytest.approx(expected)
    assert drift_threshold(curve, 50) == pytest.approx(0.4)
    assert drift_threshold(curve, 50_000) == pytest.approx(0.04)
    # The monitor may hand the artifact's whole drift block over.
    assert drift_threshold({"threshold_curve": curve}, 1000) == pytest.approx(
        expected
    )
