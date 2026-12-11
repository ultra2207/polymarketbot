"""Structural drift of the live sketch against the artifact reference."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from polymarketbot.strategy.reward.risk_calibration_sketch import (
    QUANTILE_GRID,
    drift_statistic,
    drift_threshold,
)

from .artifact import _finish

#: Model inputs compared for regime drift.  ``mid0`` is deliberately absent:
#: the live universe is selected for reward yield, so its price level differs
#: from the all-market research panel without any change in toxicity.  The
#: artifact's threshold curve was bootstrapped on all five features; excluding
#: the price level makes the test conservative and the log states it.
STRUCTURAL_FEATURES: tuple[str, ...] = ("abs_ofi_sum", "n_events", "d_harm", "micro0")
EXCLUDED_FEATURE = "mid0"


def _reduced_sketch(sketch: Mapping[str, Any]) -> dict[str, Any]:
    """The structural part of a sketch, excluding the price-level feature."""
    grid = [float(level) for level in sketch.get("quantiles") or QUANTILE_GRID]
    values = sketch.get("values") or {}
    scales = sketch.get("scales") or {}
    features = [
        feature
        for feature in STRUCTURAL_FEATURES
        if isinstance(values.get(feature), Sequence)
    ]
    return {
        "features": features,
        "quantiles": grid,
        "n": int(sketch.get("n") or 0),
        "values": {
            feature: list(values[feature])
            for feature in features
            if isinstance(values.get(feature), Sequence)
        },
        "scales": {
            feature: float(scales[feature])
            for feature in features
            if _finish(scales.get(feature)) is not None
        },
    }


def _largest_breach(
    live_sketch: Mapping[str, Any], reference_sketch: Mapping[str, Any]
) -> str:
    """The feature/quantile contributing the largest standardised distance."""
    grid = [float(level) for level in reference_sketch.get("quantiles") or QUANTILE_GRID]
    live_values = live_sketch.get("values") or {}
    reference_values = reference_sketch.get("values") or {}
    reference_scales = reference_sketch.get("scales") or {}
    best: tuple[float, str, float, float, float] | None = None
    for feature in reference_sketch.get("features", ()):
        reference_row = reference_values.get(feature)
        live_row = live_values.get(feature)
        if not reference_row or not live_row:
            continue
        scale = _finish(reference_scales.get(feature)) or 1.0
        if scale <= 0.0:
            scale = 1.0
        for index, (live_value, reference_value) in enumerate(
            zip(live_row, reference_row)
        ):
            live_f = _finish(live_value)
            reference_f = _finish(reference_value)
            if live_f is None or reference_f is None:
                continue
            distance = ((live_f - reference_f) / scale) ** 2
            if best is None or distance > best[0]:
                level = grid[index] if index < len(grid) else float(index)
                best = (distance, feature, level, live_f, reference_f)
    if best is None:
        return "no shared feature value can be compared"
    distance, feature, level, live_f, reference_f = best
    return (
        f"{feature} at q={level:g}: live={live_f:.6g} reference={reference_f:.6g} "
        f"(standardised squared distance {distance:.4g})"
    )


def structural_drift(
    live_sketch: Mapping[str, Any],
    reference_sketch: Mapping[str, Any],
    curve: Any,
    n: int,
) -> tuple[float, float, str]:
    """``(statistic, threshold, breach_detail)`` on the structural features.

    ``breach_detail`` names the largest breaching feature/quantile.  It is an
    empty string when the statistic does not exceed the threshold.
    """
    reduced_live = _reduced_sketch(live_sketch)
    reduced_reference = _reduced_sketch(reference_sketch)
    if not reduced_reference["features"]:
        raise ValueError("the reference sketch carries no structural feature")
    statistic = drift_statistic(reduced_live, reduced_reference)
    threshold = drift_threshold(curve, n)
    detail = "" if statistic <= threshold else _largest_breach(reduced_live, reduced_reference)
    return statistic, threshold, detail


