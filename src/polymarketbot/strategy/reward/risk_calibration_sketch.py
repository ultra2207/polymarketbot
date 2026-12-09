"""Measured distribution sketch and drift regime test for the risk calibration.

The live microstructure gate is only valid while the live tape looks like the
tape the coefficients were fitted on.  Wall-clock age is a poor proxy: the
feed can keep streaming and the regime still change, and a quiet hour is not
stale just because it is old.  This module turns freshness into a *measured*
test over the same window panel the fitter reads:

* :func:`feature_sketch` records quantiles of the five model inputs every
  window row carries (``abs(ofi_sum)``, ``n_events``, ``d_harm``, ``micro0``
  and ``mid0``), plus the robust scale of each.
* :func:`drift_statistic` compares a live sketch against the reference one as
  a standardised quantile distance: every quantile difference is divided by
  the reference feature's measured 10-90 spread, so the number is in units of
  "how many reference spreads did the live distribution move", and the
  features are pooled by root-mean-square.
* :func:`calibrate_drift_threshold` measures the null distribution of that
  statistic by bootstrapping the reference panel at each live sample size.
  The threshold is the ``1 - alarm budget`` quantile of that null, so it is
  measured on the reference tape rather than assumed.  The result is a curve
  by sample size ``n`` because a smaller live window is noisier: the same
  statistic is less alarming at 2k windows than at 40k.
* :func:`drift_threshold` reads that curve at the live ``n`` (log-``n``
  interpolation between measured points).

The module is shared by the fitter (which calibrates and stores the curve) and
the live monitor (which sketches its rolling window and asks whether the
distance to the reference is inside the measured envelope).  It reads a panel
frame, never the tape, and imports nothing from the tools package.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

#: The model inputs a window row carries into the fit or the replay.  ``mid0``
#: and ``micro0`` are the quote-level state; ``d_harm`` its depth;
#: ``abs(ofi_sum)`` and ``n_events`` the flow that triggers on it.
FEATURES: tuple[str, ...] = ("abs_ofi_sum", "n_events", "d_harm", "micro0", "mid0")

#: Quantile levels of every feature sketch.  Wide enough to see a location and
#: a spread shift in either tail, small enough that the artifact stays compact.
QUANTILE_GRID: tuple[float, ...] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

#: Operator false-alarm budget for the drift test: a reference-regime live
#: window is flagged 5 % of the time.  This is a stated preference, like the
#: trigger budget, not a fitted cutoff; the *threshold* is measured from the
#: null distribution at this budget.
DRIFT_ALARM_BUDGET = 0.05

#: Bootstrap replicates used to measure the null distribution.
DRIFT_BOOTSTRAP_REPLICATES = 200

#: Smallest panel the null is measured at.  Seven quantiles need more than a
#: handful of rows; below this a sketch is not stable enough to compare.
DRIFT_MIN_SAMPLE = 64

#: Replicates drawn per matrix so a large reference panel never materialises a
#: single ``replicates x n`` float array worth gigabytes.
_BOOTSTRAP_CHUNK = 50


def _feature_array(panel: pd.DataFrame, feature: str) -> np.ndarray:
    """Finite-or-NaN values of one model input, in panel row order."""
    if feature == "abs_ofi_sum":
        values = np.abs(np.asarray(panel["ofi_sum"], dtype=np.float64))
    else:
        values = np.asarray(panel[feature], dtype=np.float64)
    return values


def _quantiles(values: np.ndarray, grid: Sequence[float]) -> list[float | None]:
    """Quantiles of the finite observations, ``None`` for an absent feature."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [None] * len(grid)
    return [float(value) for value in np.quantile(finite, np.asarray(grid))]


def _scale(values: Sequence[float | None], grid: Sequence[float]) -> float:
    """Robust spread of a feature: the measured 10-90 quantile range.

    When that range is zero (a feature that does not move in the reference),
    the magnitude of the median is the only available scale, so a constant
    feature still cannot produce an infinite distance.
    """
    levels = {float(level): index for index, level in enumerate(grid)}
    low = values[levels[0.10]] if 0.10 in levels else None
    high = values[levels[0.90]] if 0.90 in levels else None
    median = values[levels[0.50]] if 0.50 in levels else None
    if low is not None and high is not None:
        spread = float(high) - float(low)
        if math.isfinite(spread) and spread > 0.0:
            return spread
    if median is not None and math.isfinite(float(median)) and float(median) != 0.0:
        return abs(float(median))
    return 1.0


def feature_sketch(panel: pd.DataFrame) -> dict[str, Any]:
    """Quantiles of the model inputs over one window panel.

    ``values`` is keyed by feature and aligned with ``quantiles``; ``scales``
    carries the reference 10-90 spread the drift statistic standardises by.
    ``n`` is the number of window rows, including rows with an unmeasured
    feature on one of the inputs (each feature quantiles only its own finite
    observations).
    """
    grid = list(QUANTILE_GRID)
    values: dict[str, list[float | None]] = {}
    scales: dict[str, float] = {}
    for feature in FEATURES:
        quantiles = _quantiles(_feature_array(panel, feature), grid)
        values[feature] = quantiles
        scales[feature] = _scale(quantiles, grid)
    return {
        "features": list(FEATURES),
        "quantiles": grid,
        "n": int(panel.shape[0]),
        "values": values,
        "scales": scales,
    }


def drift_statistic(
    live_sketch: Mapping[str, Any], reference_sketch: Mapping[str, Any]
) -> float:
    """Standardised quantile distance between a live and a reference sketch.

    For every shared feature the quantile differences are divided by the
    reference feature's measured 10-90 spread, squared and averaged over the
    shared quantile levels; the per-feature distances are then pooled by
    root-mean-square.  Same-distribution samples sit near zero; a location or
    spread shift moves it above the calibrated null envelope.
    """
    grid = [float(level) for level in reference_sketch["quantiles"]]
    if [float(level) for level in live_sketch["quantiles"]] != grid:
        raise ValueError("live and reference sketches use different quantile grids")
    reference_values = reference_sketch["values"]
    live_values = live_sketch["values"]
    reference_scales = reference_sketch.get("scales") or {}
    total = 0.0
    used = 0
    for feature in reference_sketch.get("features", FEATURES):
        reference_row = reference_values.get(feature)
        live_row = live_values.get(feature)
        if not reference_row or not live_row:
            continue
        scale = float(reference_scales.get(feature, 0.0) or 0.0)
        if not math.isfinite(scale) or scale <= 0.0:
            scale = _scale(reference_row, grid)
        differences = []
        for live_value, reference_value in zip(live_row, reference_row):
            if live_value is None or reference_value is None:
                continue
            live_f = float(live_value)
            reference_f = float(reference_value)
            if not (math.isfinite(live_f) and math.isfinite(reference_f)):
                continue
            differences.append(((live_f - reference_f) / scale) ** 2)
        if not differences:
            continue
        total += float(np.mean(differences))
        used += 1
    if used == 0:
        raise ValueError("no feature is present in both the live and reference sketch")
    return math.sqrt(total / used)


def _sample_size_grid(n: int) -> list[int]:
    """Powers of two from the statistical floor up to ``n``, plus ``n``."""
    if n < 1:
        return []
    sizes: list[int] = []
    size = DRIFT_MIN_SAMPLE
    while size < n:
        sizes.append(size)
        size *= 2
    sizes.append(int(n))
    return sorted({min(value, int(n)) for value in sizes if value >= 1})


def _curve_points(curve: Any) -> tuple[list[float], list[float]]:
    """``(sizes, thresholds)`` from a stored curve, sorted by sample size."""
    if isinstance(curve, Mapping) and "threshold_curve" in curve:
        # A whole ``drift`` block is also accepted, so a monitor can hand the
        # artifact's block straight to ``drift_threshold``.
        curve = curve["threshold_curve"]
    if isinstance(curve, Mapping):
        sizes = curve.get("sizes")
        thresholds = curve.get("thresholds")
        if sizes is None or thresholds is None:
            raise ValueError("drift curve mapping needs 'sizes' and 'thresholds'")
        pairs = list(zip(sizes, thresholds))
    elif isinstance(curve, Sequence) and not isinstance(curve, (str, bytes)):
        pairs = []
        for point in curve:
            if isinstance(point, Mapping):
                size = point.get("sizes", point.get("n", point.get("size")))
                threshold = point.get("threshold", point.get("thresholds"))
                pairs.append((size, threshold))
            else:
                pairs.append(tuple(point))
    else:
        raise TypeError(f"unsupported drift curve {type(curve).__name__}")
    cleaned = []
    for size, threshold in pairs:
        if size is None or threshold is None:
            continue
        size_f = float(size)
        threshold_f = float(threshold)
        if not (math.isfinite(size_f) and math.isfinite(threshold_f)):
            continue
        cleaned.append((size_f, threshold_f))
    if not cleaned:
        raise ValueError("drift curve carries no finite point")
    cleaned.sort(key=lambda point: point[0])
    return [point[0] for point in cleaned], [point[1] for point in cleaned]


def drift_threshold(curve: Any, n: int | float) -> float:
    """Measured drift threshold at a live sample size ``n``.

    Interpolates linearly in ``log n`` between the measured points and clamps
    at the ends, so a live window smaller than the calibration grid is judged
    at the smallest measured size (the most permissive threshold) rather than
    extrapolated.
    """
    sizes, thresholds = _curve_points(curve)
    value = max(float(n), 1.0)
    if value <= sizes[0]:
        return float(thresholds[0])
    if value >= sizes[-1]:
        return float(thresholds[-1])
    log_value = math.log(value)
    for index in range(1, len(sizes)):
        if value <= sizes[index]:
            low, high = sizes[index - 1], sizes[index]
            weight = (
                (log_value - math.log(low)) / (math.log(high) - math.log(low))
                if high > low
                else 0.0
            )
            return float(
                thresholds[index - 1]
                + weight * (thresholds[index] - thresholds[index - 1])
            )
    return float(thresholds[-1])


def calibrate_drift_threshold(
    panel: pd.DataFrame,
    *,
    sizes: Sequence[int] | None = None,
    replicates: int = DRIFT_BOOTSTRAP_REPLICATES,
    seed: int = 0,
    alarm_budget: float = DRIFT_ALARM_BUDGET,
) -> dict[str, Any]:
    """Measure the null drift distribution of the reference panel by sample size.

    Each live sample size ``n`` is drawn with replacement from the reference
    rows (the sampling distribution of an ``n``-row window from the reference
    regime).  The threshold at that size is the ``1 - alarm_budget`` quantile
    of the resulting drift statistics; the stored curve is the running
    maximum from the largest size down, so a measured wiggle cannot advertise
    a size where more data is *more* alarming.
    """
    if replicates < 2:
        raise ValueError("at least two bootstrap replicates are needed")
    reference = feature_sketch(panel)
    n_reference = int(reference["n"])
    if n_reference < 2:
        raise ValueError("the reference panel carries fewer than two windows")
    size_grid = (
        _sample_size_grid(n_reference) if sizes is None else sorted({int(s) for s in sizes})
    )
    size_grid = [size for size in size_grid if 1 <= size <= n_reference]
    if not size_grid or size_grid[-1] != n_reference:
        size_grid.append(n_reference)
    arrays = {feature: _feature_array(panel, feature) for feature in FEATURES}
    reference_rows = {
        feature: np.asarray(
            [np.nan if value is None else value for value in reference["values"][feature]],
            dtype=np.float64,
        )
        for feature in FEATURES
    }
    scales = {
        feature: float(reference["scales"][feature]) for feature in FEATURES
    }
    active = [
        feature
        for feature in FEATURES
        if np.isfinite(reference_rows[feature]).any()
    ]
    if not active:
        raise ValueError("no feature in the reference panel carries a measured value")
    grid = np.asarray(QUANTILE_GRID, dtype=np.float64)
    rng = np.random.default_rng(seed)
    raw_thresholds: list[float] = []
    for sample_size in size_grid:
        statistics: list[np.ndarray] = []
        for start in range(0, replicates, _BOOTSTRAP_CHUNK):
            count = min(_BOOTSTRAP_CHUNK, replicates - start)
            indices = rng.integers(0, n_reference, size=(count, sample_size))
            total = np.zeros(count)
            for feature in active:
                sampled = arrays[feature][indices]
                with warnings.catch_warnings():
                    # A tiny sample can draw only the feature's NaN rows; that
                    # replicate then contributes no distance for the feature.
                    warnings.simplefilter("ignore", RuntimeWarning)
                    quantiles = np.nanquantile(sampled, grid, axis=1)
                # NumPy expands the quantile grid along the leading axis; the
                # replicate axis is the sampled rows.
                quantiles = quantiles.T
                reference_row = reference_rows[feature]
                scale = scales[feature]
                if not math.isfinite(scale) or scale <= 0.0:
                    scale = 1.0
                standardised = (quantiles - reference_row[None, :]) / scale
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    total += np.nanmean(standardised**2, axis=1)
            statistics.append(np.sqrt(total / len(active)))
        merged = np.concatenate(statistics)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            raw_thresholds.append(
                float(np.nanquantile(merged, 1.0 - alarm_budget))
            )
    # The null is noisier at a smaller n, so the measured curve must not rise
    # with n: take the running maximum from the largest sample down.
    thresholds = list(raw_thresholds)
    for index in range(len(thresholds) - 2, -1, -1):
        thresholds[index] = max(thresholds[index], thresholds[index + 1])
    curve = {
        "sizes": size_grid,
        "thresholds": thresholds,
        "thresholds_raw": raw_thresholds,
    }
    return {
        "n": n_reference,
        "threshold": drift_threshold(curve, n_reference),
        "threshold_curve": curve,
        "method": {
            "statistic": "standardised quantile root-mean-square distance",
            "resampling": "bootstrap with replacement of the reference panel",
            "replicates": int(replicates),
            "alarm_budget": float(alarm_budget),
            "seed": int(seed),
            "quantile_levels": list(QUANTILE_GRID),
            "standardisation": "reference feature 10-90 quantile spread",
            "monotone": "running maximum of the null threshold from the largest n down",
        },
    }
