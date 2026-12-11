"""Pooling of the de-skew calibration's gain grid, percentiles and tails."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from polymarketbot.tools.pooling_stats import quantile_summary
from polymarketbot.tools.refit.pool_common import (
    _carry_previous,
    _mark_unpooled_quantile,
    _merged_or_none,
    _missing_note,
    _write_pooled_quantile,
)
from polymarketbot.tools.refit.values import _numeric, _path_set


def _pool_deskew_fields(
    combined: dict[str, Any],
    payloads: Sequence[Mapping[str, Any]],
    previous: Mapping[str, Any] | None,
    pooling: dict[str, str],
    unreconciled: dict[str, str],
    labels: Sequence[str] = (),
) -> None:
    labels = list(labels)

    # ``skew_aggressiveness`` is the argmax of net capture per placement.  The
    # partials carry the summed net and fill counts on the shared gain grid, so
    # the pooled objective at each grid point is sum(net) / sum(placements) and
    # the pooled value is that grid's argmax -- not a mean of per-partition
    # optima.
    cells: dict[float, dict[str, float]] = {}
    placements = 0.0
    missing: list[str] = []
    for payload, label in zip(payloads, labels):
        block = payload.get("sufficient_statistics")
        skew = block.get("skew") if isinstance(block, Mapping) else None
        grid = skew.get("grid") if isinstance(skew, Mapping) else None
        measured = _numeric(skew.get("placements")) if isinstance(skew, Mapping) else None
        if (
            not isinstance(grid, list)
            or not grid
            or measured is None
            or measured <= 0.0
        ):
            missing.append(label)
            continue
        placements += measured
        for entry in grid:
            if not isinstance(entry, Mapping):
                continue
            phi = _numeric(entry.get("phi"))
            net = _numeric(entry.get("net_total"))
            fills = _numeric(entry.get("fills"))
            if phi is None or net is None or fills is None:
                continue
            cell = cells.setdefault(phi, {"net": 0.0, "fills": 0.0})
            cell["net"] += net
            cell["fills"] += fills
    if cells and placements > 0.0 and not missing:
        phi, cell = max(
            cells.items(), key=lambda item: (item[1]["net"] / placements, -item[0])
        )
        _path_set(combined, ("skew_aggressiveness",), phi)
        _path_set(
            combined,
            ("diagnostics", "skew_fills_at_gain"),
            int(cell["fills"]),
        )
        _path_set(
            combined,
            ("diagnostics", "skew_pooled_objective"),
            cell["net"] / placements,
        )
        pooling["skew_aggressiveness"] = (
            "pooled argmax of summed net capture / summed placements over the "
            "merged gain grid"
        )
        unreconciled.pop("skew_aggressiveness", None)
    else:
        reason = (
            "grid argmax of net capture; a mean of per-partition optima is "
            "not the pooled optimum"
        )
        if missing:
            reason = _missing_note(labels, missing, "skew-grid totals")
        _carry_previous(
            combined,
            previous,
            field="skew_aggressiveness",
            top_path=("skew_aggressiveness",),
            note=reason,
            pooling=pooling,
            unreconciled=unreconciled,
            mean_fallback=False,
        )

    # Holding bounds: 10th/90th percentiles of the merged holding histogram,
    # clamped exactly as the fitter clamps them.
    holdings, gap = _merged_or_none(payloads, labels, "holding_seconds")
    for field, quantile, floor, rule in (
        (
            "holding_min_seconds",
            0.10,
            0.1,
            (
                "10th percentile of matched round-trip holding, from the merged "
                "per-partition holding histogram"
            ),
        ),
        (
            "holding_max_seconds",
            0.90,
            1.0,
            (
                "90th percentile of matched round-trip holding, from the merged "
                "per-partition holding histogram"
            ),
        ),
    ):
        summary = quantile_summary(holdings, quantile) if holdings else None
        if summary is not None:
            clamped = max(floor, float(summary["value"]))
            summary = {
                **summary,
                "value": clamped,
                "clamped_to": floor if clamped == floor else None,
            }
            _write_pooled_quantile(
                combined,
                field=field,
                top_path=(field,),
                summary=summary,
                rule=rule,
                pooling=pooling,
                unreconciled=unreconciled,
            )
        else:
            _mark_unpooled_quantile(
                combined,
                previous,
                field=field,
                top_path=(field,),
                reason=gap
                or "the merged holding CDF has no count at this percentile",
                pooling=pooling,
                unreconciled=unreconciled,
            )

    # Expiry fraction: 90th percentile of holding / remaining life.
    expiry, gap = _merged_or_none(payloads, labels, "expiry_fraction")
    expiry_quantile = 0.90
    for payload in payloads:
        block = payload.get("sufficient_statistics")
        value = _numeric(block.get("expiry_quantile")) if isinstance(block, Mapping) else None
        if value is not None:
            expiry_quantile = value
            break
    summary = (
        quantile_summary(expiry, expiry_quantile) if expiry is not None else None
    )
    if summary is not None:
        clamped = min(1.0, max(1e-9, float(summary["value"])))
        summary = {
            **summary,
            "value": clamped,
            "clamped_to": 1.0 if clamped == 1.0 else None,
        }
        _write_pooled_quantile(
            combined,
            field="holding_expiry_fraction",
            top_path=("holding_expiry_fraction",),
            summary=summary,
            rule=(
                f"{expiry_quantile:g} percentile of round-trip holding / "
                "remaining life, from the merged per-partition histogram"
            ),
            pooling=pooling,
            unreconciled=unreconciled,
        )
    else:
        _mark_unpooled_quantile(
            combined,
            previous,
            field="holding_expiry_fraction",
            top_path=("holding_expiry_fraction",),
            reason=gap
            or "the merged expiry-fraction CDF has no count at this percentile",
            pooling=pooling,
            unreconciled=unreconciled,
        )

    # Turnover cycles: median holding / (60 / median per-asset print rate).
    rates, rate_gap = _merged_or_none(payloads, labels, "print_rates_per_min")
    holding_median = quantile_summary(holdings, 0.5) if holdings else None
    rate_median = quantile_summary(rates, 0.5) if rates else None
    if holding_median is not None and rate_median is not None:
        rate = max(float(rate_median["value"]), 1e-9)
        value = max(1e-9, float(holding_median["value"]) * rate / 60.0)
        summary = {
            "value": value,
            "holding_median": holding_median,
            "print_rate_median_per_min": rate_median,
            "resolution_relative": math.hypot(
                float(holding_median.get("resolution_relative") or 0.0),
                float(rate_median.get("resolution_relative") or 0.0),
            ),
        }
        _write_pooled_quantile(
            combined,
            field="holding_turnover_cycles",
            top_path=("holding_turnover_cycles",),
            summary=summary,
            rule=(
                "median of the merged holding histogram / (60 / median of the "
                "merged per-asset print-rate histogram)"
            ),
            pooling=pooling,
            unreconciled=unreconciled,
        )
    else:
        _mark_unpooled_quantile(
            combined,
            previous,
            field="holding_turnover_cycles",
            top_path=("holding_turnover_cycles",),
            reason=gap or rate_gap or "the merged holding or print-rate CDF is empty",
            pooling=pooling,
            unreconciled=unreconciled,
        )

    # Toxicity tails: the (1 - alpha) quantiles of the merged |OFI| and
    # |micro-price drift| histograms.
    alpha = 0.01
    for payload in payloads:
        block = payload.get("sufficient_statistics")
        value = _numeric(block.get("loss_probability")) if isinstance(block, Mapping) else None
        if value is not None:
            alpha = value
            break
    for field, key, rule in (
        (
            "ofi_toxicity_threshold",
            "abs_ofi",
            (
                "1 - alpha quantile of |rolling 10-event CKS OFI| from the "
                "merged per-partition histogram"
            ),
        ),
        (
            "drift_toxicity_cents",
            "abs_drift_cents",
            (
                "1 - alpha quantile of |micro-price drift| in cents from the "
                "merged per-partition histogram"
            ),
        ),
    ):
        merged, gap = _merged_or_none(payloads, labels, key)
        summary = (
            quantile_summary(merged, 1.0 - alpha) if merged is not None else None
        )
        if summary is not None:
            _write_pooled_quantile(
                combined,
                field=field,
                top_path=(field,),
                summary=summary,
                rule=f"{rule} (alpha = {alpha:g})",
                pooling=pooling,
                unreconciled=unreconciled,
            )
        else:
            _mark_unpooled_quantile(
                combined,
                previous,
                field=field,
                top_path=(field,),
                reason=gap
                or "the merged toxicity CDF has no count at the tail probability",
                pooling=pooling,
                unreconciled=unreconciled,
            )
