"""Pooling of the reserve calibration's jump tail and diversification."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from polymarketbot.tools.pooling_stats import quantile_summary
from polymarketbot.tools.refit.pool_common import (
    _mark_unpooled_quantile,
    _merged_or_none,
    _write_pooled_quantile,
)
from polymarketbot.tools.refit.values import _numeric, _path_get, _path_set


def _pool_reserve_fields(
    combined: dict[str, Any],
    payloads: Sequence[Mapping[str, Any]],
    previous: Mapping[str, Any] | None,
    pooling: dict[str, str],
    unreconciled: dict[str, str],
    labels: Sequence[str] = (),
) -> None:
    labels = list(labels)

    # jump_shock_factor is a (1 - alpha) quantile of |horizon shock|, read off
    # the merged per-partition histogram rather than averaged.
    probability = 0.01
    for payload in payloads:
        block = payload.get("sufficient_statistics")
        value = _numeric(block.get("jump_probability")) if isinstance(block, Mapping) else None
        if value is None:
            preference = payload.get("preference")
            value = (
                _numeric(preference.get("jump_probability"))
                if isinstance(preference, Mapping)
                else None
            )
        if value is not None:
            probability = value
            break
    merged, gap = _merged_or_none(payloads, labels, "jump_abs")
    summary = (
        quantile_summary(merged, 1.0 - probability) if merged is not None else None
    )
    if summary is not None:
        _write_pooled_quantile(
            combined,
            field="jump_shock_factor",
            top_path=("jump_shock_factor",),
            summary=summary,
            rule=(
                f"{1.0 - probability:g} quantile of |horizon shock| from the "
                "merged per-partition histogram"
            ),
            pooling=pooling,
            unreconciled=unreconciled,
        )
    else:
        _mark_unpooled_quantile(
            combined,
            previous,
            field="jump_shock_factor",
            top_path=("jump_shock_factor",),
            reason=gap
            or "the merged |horizon shock| CDF has no count at the tail probability",
            pooling=pooling,
            unreconciled=unreconciled,
        )

    # The carried top-level value is the measured statistic; keep its
    # diagnostic mirror consistent instead of leaving the weight-mean copy.
    value = _numeric(combined.get("jump_shock_factor"))
    if value is not None:
        _path_set(combined, ("diagnostics", "jump_abs_quantile"), value)

    # Diversification is 1 - mean pairwise correlation.  The mean correlation
    # pools over disjoint measured pairs, so the pair counts are the weights.
    correlation = 0.0
    pairs = 0.0
    for payload in payloads:
        cell = _path_get(payload, ("diagnostics", "correlation"))
        if not isinstance(cell, Mapping):
            continue
        mean = _numeric(cell.get("mean_correlation"))
        count = _numeric(cell.get("pairs"))
        if mean is None or count is None or count <= 0.0:
            continue
        correlation += mean * count
        pairs += count
    if pairs > 0.0:
        mean_correlation = correlation / pairs
        value = 1.0 - mean_correlation
        _path_set(combined, ("diversification_weight",), value)
        _path_set(combined, ("diagnostics", "correlation", "mean_correlation"), mean_correlation)
        _path_set(combined, ("diagnostics", "correlation", "pairs"), pairs)
        pooling["diversification_weight"] = (
            "1 - pair-weighted mean pairwise correlation of pooled shocks"
        )
