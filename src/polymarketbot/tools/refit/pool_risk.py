"""Pooling of the risk calibration: OFI quantiles, replay grid and streaks."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from polymarketbot.tools.pooling_stats import quantile_summary
from polymarketbot.tools.refit.pool_common import (
    _mark_unpooled_quantile,
    _merged_or_none,
    _missing_note,
    _write_pooled_quantile,
)
from polymarketbot.tools.refit.values import _numeric, _path_get, _path_set


def _pooled_grid_optimum(
    payloads: Sequence[Mapping[str, Any]],
) -> tuple[float, float, float, dict[str, float]] | None:
    """Event-weighted pooled argmin (lowest regret) over the replay grid."""
    totals: dict[tuple[float, float], tuple[float, float]] = {}
    for payload in payloads:
        replay = payload.get("action_replay")
        grid = replay.get("grid") if isinstance(replay, Mapping) else None
        if not isinstance(grid, list):
            continue
        weight = _numeric(replay.get("events")) if isinstance(replay, Mapping) else None
        if weight is None or weight <= 0.0:
            weight = _numeric(
                _path_get(payload, ("fields", "pull_multiplier", "pull_minus_widen", "n"))
            )
        weight = weight if weight is not None and weight > 0.0 else 1.0
        for entry in grid:
            if not isinstance(entry, Mapping):
                continue
            pull = _numeric(entry.get("pull_multiplier"))
            widen = _numeric(entry.get("widen_offset_multiplier"))
            objective = _numeric(entry.get("objective"))
            if pull is None or widen is None or objective is None:
                continue
            key = (pull, widen)
            weighted, total = totals.get(key, (0.0, 0.0))
            totals[key] = (weighted + objective * weight, total + weight)
    if not totals:
        return None
    best = min(
        totals.items(),
        key=lambda item: item[1][0] / item[1][1] if item[1][1] > 0.0 else math.inf,
    )
    (pull, widen), (weighted, total) = best
    # Average the selected cell's measured summaries too, so the published
    # ``best_grid_point`` describes the pooled cell rather than one partition.
    summary_totals: dict[str, tuple[float, float]] = {}
    for payload in payloads:
        replay = payload.get("action_replay")
        grid = replay.get("grid") if isinstance(replay, Mapping) else None
        if not isinstance(grid, list):
            continue
        weight = _numeric(replay.get("events")) if isinstance(replay, Mapping) else None
        weight = weight if weight is not None and weight > 0.0 else 1.0
        for entry in grid:
            if not isinstance(entry, Mapping):
                continue
            if (
                _numeric(entry.get("pull_multiplier")) != pull
                or _numeric(entry.get("widen_offset_multiplier")) != widen
            ):
                continue
            for name, value in entry.items():
                if name in ("pull_multiplier", "widen_offset_multiplier", "objective"):
                    continue
                number = _numeric(value)
                if number is None:
                    continue
                weighted_sum, total_weight = summary_totals.get(name, (0.0, 0.0))
                summary_totals[name] = (
                    weighted_sum + number * weight,
                    total_weight + weight,
                )
    summary = {
        name: weighted_sum / total_weight
        for name, (weighted_sum, total_weight) in summary_totals.items()
        if total_weight > 0.0
    }
    return pull, widen, weighted / total if total > 0.0 else 0.0, summary


def _pooled_streak(
    payloads: Sequence[Mapping[str, Any]], labels: Sequence[str]
) -> tuple[dict[str, Any] | None, str | None]:
    """Rebuild the run-length distribution from its additive partition sums.

    ``streak_hours`` is the same sample in every partial by construction, so
    partials that measured the same hour set contribute their statistics
    *once*; distinct hour sets are disjoint fills and add.  The threshold is
    then the fitter's own rule applied to the pooled cells.
    """
    groups: dict[tuple[str, ...], tuple[float, Mapping[str, Any]]] = {}
    missing: list[str] = []
    for payload, label in zip(payloads, labels):
        block = payload.get("sufficient_statistics")
        rows = _path_get(payload, ("adverse_streak", "run_length"))
        if not isinstance(block, Mapping) or not isinstance(rows, list) or not rows:
            missing.append(label)
            continue
        if not all(
            isinstance(row, Mapping) and "sum_fill_net" in row for row in rows
        ):
            missing.append(label)
            continue
        fills = _numeric(block.get("streak_fills")) or 0.0
        hours = block.get("streak_hours")
        key = tuple(str(hour) for hour in hours) if isinstance(hours, list) else ()
        current = groups.get(key)
        if current is None or fills > current[0]:
            groups[key] = (fills, payload)
    if missing:
        return None, _missing_note(labels, missing, "additive streak sums")
    if not groups:
        return None, "no partial carries a measured adverse-fill streak"

    cells: dict[int, dict[str, float]] = {}
    fills = 0.0
    adverse = 0.0
    min_cell = 30
    for _sample, payload in groups.values():
        block = payload["sufficient_statistics"]
        min_cell = int(_numeric(block.get("streak_min_cell")) or min_cell)
        streak = payload.get("adverse_streak")
        if isinstance(streak, Mapping):
            fills += _numeric(streak.get("fills")) or 0.0
            adverse += _numeric(streak.get("adverse_fills")) or 0.0
        for row in streak.get("run_length") or ():
            length = int(row.get("streak") or 0)
            cell = cells.setdefault(
                length,
                {"n": 0.0, "sum_net": 0.0, "sum_sq": 0.0, "sum_markout": 0.0},
            )
            cell["n"] += float(row.get("n") or 0)
            cell["sum_net"] += _numeric(row.get("sum_fill_net")) or 0.0
            cell["sum_sq"] += _numeric(row.get("sum_fill_net_sq")) or 0.0
            cell["sum_markout"] += _numeric(row.get("sum_fill_markout")) or 0.0

    from scipy import stats

    rows: list[dict[str, Any]] = []
    threshold: int | None = None
    for length in sorted(cells):
        cell = cells[length]
        n = int(cell["n"])
        if n <= 0:
            continue
        mean = cell["sum_net"] / n
        se = (
            math.sqrt(
                max(cell["sum_sq"] - n * mean * mean, 0.0) / (n - 1) / n
            )
            if n > 1
            else float("nan")
        )
        half = (
            float(stats.t.ppf(0.975, n - 1)) * se
            if n > 1 and math.isfinite(se) and se > 0.0
            else float("nan")
        )
        rows.append(
            {
                "streak": length,
                "n": n,
                "mean_fill_net": mean,
                "mean_fill_markout": cell["sum_markout"] / n,
                "se_fill_net": se,
                "ci95": [mean - half, mean + half] if math.isfinite(half) else None,
            }
        )
        distinguishable = bool(math.isfinite(half) and mean + half < 0.0)
        if (
            threshold is None
            and length >= 1
            and n >= min_cell
            and mean < 0.0
            and distinguishable
        ):
            threshold = length
    return (
        {
            "fills": int(fills),
            "adverse_share": (adverse / fills) if fills > 0 else None,
            "min_cell": min_cell,
            "run_length": rows,
            "threshold": threshold,
        },
        None,
    )


def _pool_risk_fields(
    combined: dict[str, Any],
    payloads: Sequence[Mapping[str, Any]],
    previous: Mapping[str, Any] | None,
    pooling: dict[str, str],
    unreconciled: dict[str, str],
    labels: Sequence[str] = (),
) -> None:
    def coefficients(path: Sequence[str]) -> list[float]:
        return [
            value
            for value in (_numeric(_path_get(payload, path)) for payload in payloads)
            if value is not None
        ]

    # c_depth is a logistic coefficient fitted per partition.  A pooled-panel
    # refit is not derivable from fit outputs, so the pooled coefficient is
    # the median with its spread, never the mean of coefficients.
    depths = coefficients(("ofi", "c_depth"))
    if depths:
        median = statistics.median(depths)
        _path_set(combined, ("ofi", "c_depth"), median)
        _path_set(combined, ("fields", "c_depth", "value"), median)
        _path_set(combined, ("fields", "c_depth", "median"), median)
        _path_set(
            combined,
            ("fields", "c_depth", "estimator"),
            "median of per-partition logistic fits, min/max spread recorded",
        )
        _path_set(
            combined,
            ("fields", "c_depth", "spread"),
            {
                "min": min(depths),
                "max": max(depths),
                "count": len(depths),
            },
        )
        _path_set(combined, ("ofi_model", "c_depth"), median)
        pooling["c_depth"] = (
            "median of per-partition logistic coefficients with min/max spread "
            "(a pooled-panel refit is not in the partials)"
        )

    # z_score is an empirical (1 - trigger_budget) quantile of the
    # standardised OFI.  Each partial carries the histogram of that sample, so
    # the pooled quantile is read off the merged counts: a mean of
    # per-partition quantiles is not the pooled quantile.
    budget = 0.05
    for payload in payloads:
        value = _numeric(_path_get(payload, ("fields", "z_score", "trigger_budget")))
        if value is not None:
            budget = value
            break
    merged, gap = _merged_or_none(payloads, list(labels), "ofi_abs")
    summary = quantile_summary(merged, 1.0 - budget) if merged is not None else None
    if summary is not None:
        _write_pooled_quantile(
            combined,
            field="z_score",
            top_path=("ofi", "z_score"),
            summary=summary,
            rule=(
                "empirical "
                f"{1.0 - budget:g} quantile of the merged per-partition "
                "|standardised 10-event OFI| histogram"
            ),
            pooling=pooling,
            unreconciled=unreconciled,
        )
    else:
        _mark_unpooled_quantile(
            combined,
            previous,
            field="z_score",
            top_path=("ofi", "z_score"),
            reason=gap
            or (
                "the merged standardised-OFI CDF has no count at the trigger "
                f"budget {budget:g}; the histogram's support does not cover it"
            ),
            pooling=pooling,
            unreconciled=unreconciled,
        )

    # v_ref is a geometric mean, so it pools as a weighted geometric mean of
    # the per-partition geometric means, weighted by the volume sample.
    log_sum = 0.0
    weight_sum = 0.0
    for payload in payloads:
        value = _numeric(_path_get(payload, ("ofi", "v_ref")))
        weight = _numeric(_path_get(payload, ("sample_size", "volume_windows")))
        if weight is None:
            weight = _numeric(_path_get(payload, ("sample_size", "windows")))
        if value is None or value <= 0.0 or weight is None or weight <= 0.0:
            continue
        log_sum += math.log(value) * weight
        weight_sum += weight
    if weight_sum > 0.0:
        value = math.exp(log_sum / weight_sum)
        _path_set(combined, ("ofi", "v_ref"), value)
        _path_set(combined, ("fields", "v_ref", "value"), value)
        _path_set(combined, ("ofi_model", "v_ref"), value)
        pooling["v_ref"] = "sample-weighted geometric mean of per-partition geometric means"

    betas = coefficients(("ofi", "beta_vol"))
    if betas:
        median = statistics.median(betas)
        _path_set(combined, ("ofi", "beta_vol"), median)
        _path_set(combined, ("fields", "beta_vol", "value"), median)
        _path_set(combined, ("fields", "beta_vol", "median"), median)
        _path_set(
            combined,
            ("fields", "beta_vol", "estimator"),
            "median of per-partition ratio coefficients, min/max spread recorded",
        )
        _path_set(
            combined,
            ("fields", "beta_vol", "spread"),
            {"min": min(betas), "max": max(betas), "count": len(betas)},
        )
        _path_set(combined, ("ofi_model", "beta_vol"), median)
        pooling["beta_vol"] = (
            "median of per-partition ratio coefficients with min/max spread"
        )

    optimum = _pooled_grid_optimum(payloads)
    if optimum is not None:
        pull, widen, objective, summary = optimum
        _path_set(combined, ("ofi", "pull_multiplier"), pull)
        _path_set(combined, ("ofi", "widen_offset_multiplier"), widen)
        _path_set(combined, ("fields", "pull_multiplier", "value"), pull)
        _path_set(combined, ("fields", "pull_multiplier", "measured_grid_point"), pull)
        _path_set(
            combined,
            ("fields", "pull_multiplier", "estimator"),
            "event-weighted pooled argmin of the per-partition replay grid",
        )
        _path_set(combined, ("fields", "widen_offset_multiplier", "value"), widen)
        _path_set(
            combined,
            ("fields", "widen_offset_multiplier", "measured_grid_point"),
            widen,
        )
        _path_set(
            combined,
            ("fields", "widen_offset_multiplier", "estimator"),
            "event-weighted pooled argmin of the per-partition replay grid",
        )
        for path in (
            ("fields", "pull_multiplier", "best_grid_point"),
            ("fields", "widen_offset_multiplier", "best_grid_point"),
            ("action_replay", "best_grid_point"),
        ):
            _path_set(combined, path + ("pull_multiplier",), pull)
            _path_set(combined, path + ("widen_offset_multiplier",), widen)
            _path_set(combined, path + ("objective",), objective)
            for name, value in summary.items():
                _path_set(combined, path + (name,), value)
        pooling["pull_multiplier"] = (
            "event-weighted pooled argmin (lowest replay regret) over the "
            "per-partition grid"
        )
        pooling["widen_offset_multiplier"] = (
            "event-weighted pooled argmin (lowest replay regret) over the "
            "per-partition grid"
        )
        pooled_note = (
            "pooled replay argmin: the grid cell with the lowest "
            "event-weighted mean regret; per-partition optima are not averaged"
        )
        _path_set(combined, ("fields", "pull_multiplier", "note"), pooled_note)
        _path_set(combined, ("fields", "widen_offset_multiplier", "note"), pooled_note)
    else:
        for name, path in (
            ("pull_multiplier", ("ofi", "pull_multiplier")),
            ("widen_offset_multiplier", ("ofi", "widen_offset_multiplier")),
        ):
            values = coefficients(path)
            if not values:
                continue
            median = statistics.median(values)
            _path_set(combined, path, median)
            _path_set(combined, ("fields", name, "value"), median)
            _path_set(combined, ("fields", name, "median"), median)
            pooling[name] = (
                "median of per-partition grid optima (no replay grid in the partials)"
            )

    # The streak threshold is read off the pooled run-length distribution, not
    # agreed or mediated across per-partition thresholds: the fitter's own
    # "negative with a 95 % interval excluding zero, at least min_cell fills"
    # rule is applied to the summed cells.
    streak, gap = _pooled_streak(payloads, list(labels))
    if streak is not None:
        threshold = streak.get("threshold")
        if threshold is not None:
            _path_set(combined, ("ofi", "consecutive_fills_threshold"), threshold)
            block = _path_get(combined, ("fields", "consecutive_fills_threshold"))
            if isinstance(block, dict):
                block["value"] = int(threshold)
        for name in ("fills", "adverse_share", "min_cell", "run_length", "threshold"):
            _path_set(combined, ("adverse_streak", name), streak.get(name))
        pooling["consecutive_fills_threshold"] = (
            "shortest run whose pooled conditional mean net is negative with "
            "a 95 % Student-t interval excluding zero and at least "
            f"{streak.get('min_cell')} pooled fills"
        )
        unreconciled.pop("consecutive_fills_threshold", None)
    else:
        thresholds = coefficients(("ofi", "consecutive_fills_threshold"))
        if thresholds:
            value = (
                thresholds[0]
                if all(value == thresholds[0] for value in thresholds)
                else statistics.median(thresholds)
            )
            _path_set(combined, ("ofi", "consecutive_fills_threshold"), value)
            _path_set(combined, ("fields", "consecutive_fills_threshold", "value"), value)
            _path_set(combined, ("adverse_streak", "threshold"), value)
            pooling["consecutive_fills_threshold"] = (
                "median of per-partition streak thresholds (unpoolable)"
            )
            unreconciled["consecutive_fills_threshold"] = gap or (
                "the partials carry no additive streak sums"
            )


def _apply_pooled_risk_policy(
    combined: dict[str, Any], payloads: Sequence[Mapping[str, Any]]
) -> None:
    """Derive the risk gate's edge/policy leaves from the *pooled* argmin.

    ``_apply_pooled_agreement`` derives ``at_corner``/``at_boundary`` from
    agreement between partitions, which is wrong once the combiner has chosen
    one pooled grid cell: the pooled optimum at the upper pull edge is a
    corner, and a zero widen offset is the lower boundary.  The per-partition
    evidence lists are kept alongside.
    """
    pull_field = _path_get(combined, ("fields", "pull_multiplier"))
    widen_field = _path_get(combined, ("fields", "widen_offset_multiplier"))
    if not isinstance(pull_field, Mapping) or not isinstance(widen_field, Mapping):
        return
    pulls: set[float] = set()
    widens: set[float] = set()
    for payload in payloads:
        grid = _path_get(payload, ("action_replay", "grid"))
        if not isinstance(grid, list):
            continue
        for entry in grid:
            if not isinstance(entry, Mapping):
                continue
            pull = _numeric(entry.get("pull_multiplier"))
            widen = _numeric(entry.get("widen_offset_multiplier"))
            if pull is not None:
                pulls.add(pull)
            if widen is not None:
                widens.add(widen)
    pull_value = _numeric(_path_get(combined, ("ofi", "pull_multiplier")))
    widen_value = _numeric(_path_get(combined, ("ofi", "widen_offset_multiplier")))
    if (
        pull_value is None
        or widen_value is None
        or not pulls
        or not widens
    ):
        return

    at_corner = pull_value == max(pulls)
    pull_field["at_corner"] = at_corner
    pull_field["corner"] = "never_pull" if at_corner else None
    if at_corner:
        action = "MAINTAIN" if widen_value <= 0.0 else "widen by the measured offset"
        pull_field["policy"] = (
            "never pull at any tested threshold; widen offset measured "
            f"{widen_value:g} -> {action}"
        )
    else:
        pull_field["policy"] = "interior optimum: pull only on the most extreme flow"

    at_boundary = widen_value == min(widens)
    widen_field["at_boundary"] = at_boundary
    if at_boundary and widen_value <= 0.0:
        widen_field["policy"] = (
            "no widening at any tested level: maintain quotes on non-extreme toxicity"
        )
    elif not at_boundary:
        widen_field["policy"] = "interior optimum: widen by the measured offset"

    widen_enabled = widen_value > 0.0
    _path_set(combined, ("ofi", "widen_action_enabled"), widen_enabled)
    widen_field["widen_action_enabled"] = widen_enabled
