"""Shared per-field pooling helpers: carry-forward and merged histograms."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from polymarketbot.tools.pooling_stats import (
    HistogramMismatch,
    is_histogram,
    merge_histograms,
)
from polymarketbot.tools.refit.values import _numeric, _path_get, _path_set


def _missing_note(
    labels: Sequence[str],
    missing: Sequence[str],
    what: str,
    *,
    advice: str = "re-fit those partitions",
) -> str:
    """Name the partitions that lack a statistic and what the partials owe."""
    shown = ", ".join(missing[:6])
    more = "" if len(missing) <= 6 else f" (+{len(missing) - 6} more)"
    return (
        f"{len(missing)} of {len(labels)} partial(s) carry no {what}: "
        f"{shown}{more}; {advice}"
    )


def _carry_previous(
    combined: dict[str, Any],
    previous: Mapping[str, Any] | None,
    *,
    field: str,
    top_path: Sequence[str],
    note: str,
    pooling: dict[str, str],
    unreconciled: dict[str, str],
    mean_fallback: bool = True,
) -> Any:
    """Keep the last published value for a field the partials cannot pool.

    ``field`` names the ``fields.<name>`` metadata block (when one exists);
    ``top_path`` is the live key the loaders read.  The previous artifact is
    the only source of a value measured over the *whole* sample rather than
    derived by averaging per-partition fits.  ``mean_fallback=False`` refuses
    the weighted-mean copy the combiner made: a mean of per-partition
    quantiles is never a published value.
    """
    top = _numeric(_path_get(previous, top_path)) if previous else None
    if top is None and previous:
        top = _numeric(_path_get(previous, ("fields", field, "value")))
    if top is None and mean_fallback:
        top = _numeric(_path_get(combined, top_path))

    carried = _path_get(previous, ("fields", field)) if previous else None
    if not isinstance(carried, dict):
        carried = _path_get(combined, ("fields", field))
    if isinstance(carried, dict):
        carried = copy.deepcopy(carried)
        carried["value"] = top
        carried["unreconciled"] = True
        carried["pooling"] = note
        _path_set(combined, ("fields", field), carried)
    _path_set(combined, top_path, top)
    pooling[field] = "carried forward (unreconciled): " + note
    unreconciled[field] = note
    return top


def _partition_histograms(
    payloads: Sequence[Mapping[str, Any]],
    labels: Sequence[str],
    key: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The partials' histograms for ``key`` and the partitions that lack one."""
    histograms: list[dict[str, Any]] = []
    missing: list[str] = []
    for payload, label in zip(payloads, labels):
        value = _path_get(payload, ("sufficient_statistics", key))
        if is_histogram(value):
            histograms.append(dict(value))
        else:
            missing.append(label)
    return histograms, missing


def _merged_or_none(
    payloads: Sequence[Mapping[str, Any]],
    labels: Sequence[str],
    key: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Merge one field's histograms, or name why the merge cannot be exact."""
    histograms, missing = _partition_histograms(payloads, labels, key)
    if missing:
        return None, _missing_note(
            labels,
            missing,
            f"sufficient statistics for {key}",
            advice="re-fit those partitions instead of carrying a per-partition quantile",
        )
    try:
        return merge_histograms(histograms), None
    except HistogramMismatch as error:
        return None, f"the {key} histograms cannot be merged: {error}"


def _write_pooled_quantile(
    combined: dict[str, Any],
    *,
    field: str,
    top_path: Sequence[str],
    summary: Mapping[str, Any],
    rule: str,
    pooling: dict[str, str],
    unreconciled: dict[str, str],
) -> None:
    """Publish a quantile read off the merged CDF with its bin resolution."""
    value = float(summary["value"])
    _path_set(combined, top_path, value)
    _path_set(combined, ("pooled_quantiles", field), dict(summary))
    block = _path_get(combined, ("fields", field))
    if isinstance(block, dict):
        block["value"] = value
        block["quantile"] = dict(summary)
        block["estimator"] = rule
    pooling[field] = rule
    unreconciled.pop(field, None)


def _mark_unpooled_quantile(
    combined: dict[str, Any],
    previous: Mapping[str, Any] | None,
    *,
    field: str,
    top_path: Sequence[str],
    reason: str,
    pooling: dict[str, str],
    unreconciled: dict[str, str],
) -> None:
    """Keep the last whole-sample value; state the exact missing statistic."""
    _carry_previous(
        combined,
        previous,
        field=field,
        top_path=top_path,
        note=reason,
        pooling=pooling,
        unreconciled=unreconciled,
        mean_fallback=False,
    )
