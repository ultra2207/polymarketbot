"""Reduce complete partials into the live artifact, atomically."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from polymarketbot.tools.refit.config import (
    ARTIFACTS,
    DERIVED_DIR,
    MIN_SAMPLES,
    PARTIALS_ROOT,
    log,
)
from polymarketbot.tools.refit.partitions import Partition, parse_partition
from polymarketbot.tools.refit.pool_deskew import _pool_deskew_fields
from polymarketbot.tools.refit.pool_queue import _pool_queue_fields
from polymarketbot.tools.refit.pool_reserve import _pool_reserve_fields
from polymarketbot.tools.refit.pool_risk import (
    _apply_pooled_risk_policy,
    _pool_risk_fields,
)
from polymarketbot.tools.refit.state import (
    _has_pooling_stats,
    _now_iso,
    _read_partial,
    atomic_write_json,
    partial_problem,
)
from polymarketbot.tools.refit.values import (
    _apply_pooled_agreement,
    _combine_value,
    _numeric,
    _union_keys,
    _weight,
)


def _apply_special_pooling(
    artifact: str,
    combined: dict[str, Any],
    payloads: Sequence[Mapping[str, Any]],
    previous: Mapping[str, Any] | None,
    labels: Sequence[str] = (),
) -> tuple[dict[str, str], dict[str, str]]:
    """Apply the field's own pooling rule instead of a blanket weighted mean."""
    pooling: dict[str, str] = {}
    unreconciled: dict[str, str] = {}
    if artifact == "queue_fit":
        _pool_queue_fields(combined, payloads, previous, pooling, unreconciled)
    elif artifact == "risk_calibration":
        _pool_risk_fields(
            combined, payloads, previous, pooling, unreconciled, labels
        )
    elif artifact == "deskew_calibration":
        _pool_deskew_fields(
            combined, payloads, previous, pooling, unreconciled, labels
        )
    elif artifact == "reserve_calibration":
        _pool_reserve_fields(
            combined, payloads, previous, pooling, unreconciled, labels
        )
    return pooling, unreconciled


def combine_artifact(
    artifact: str,
    *,
    partials_root: str | Path = PARTIALS_ROOT,
    derived_dir: str | Path = DERIVED_DIR,
) -> dict[str, Any] | None:
    """Reduce every complete partial into the live artifact, atomically.

    A partial only enters the reduction when its fitter finished, its window
    records a measured start/end, and its own sample is positive.  The combined
    artifact is only written when the summed sample reaches the fitter's floor
    (:data:`MIN_SAMPLES`); a single thin partition therefore cannot publish a
    fit that the fitter itself would not have accepted.
    """
    root = Path(partials_root) / artifact
    if not root.is_dir():
        return None
    partials: list[tuple[Partition, dict[str, Any]]] = []
    rejected: list[dict[str, str]] = []
    for path in sorted(root.glob("*.json")):
        try:
            partition = parse_partition(path.stem)
        except ValueError:
            continue
        payload = _read_partial(path)
        if payload is None:
            rejected.append({"partition": path.stem, "reason": "unreadable partial"})
            continue
        problem = partial_problem(payload, artifact)
        if problem is not None:
            rejected.append({"partition": partition.label, "reason": problem})
            continue
        partials.append((partition, payload))
    # Exact pooling needs each partial's sufficient statistics. A repository
    # mid-migration may hold only legacy partials (quantiles, no statistics):
    # then the field-level carry path below reports what cannot be pooled,
    # rather than producing no artifact at all. As soon as at least one
    # migrated partial exists, only migrated partials enter the reduction, so a
    # legacy quantile can never be mean-averaged with a pooled one.
    migrated = [
        item for item in partials if _has_pooling_stats(item[1], artifact)
    ]
    if migrated and len(migrated) < len(partials):
        kept = {id(item[1]) for item in migrated}
        for partition, payload in partials:
            if id(payload) not in kept:
                rejected.append(
                    {
                        "partition": partition.label,
                        "reason": "no sufficient statistics; excluded from exact pooling",
                    }
                )
        partials = migrated
    if not partials:
        if rejected:
            log.warning(
                f"not combining {artifact}: no usable partial "
                f"({len(rejected)} rejected, e.g. {rejected[0]['partition']}: "
                f"{rejected[0]['reason']})"
            )
        return None

    partials.sort(key=lambda item: item[0])
    payloads = [payload for _, payload in partials]
    labels = [partition.label for partition, _ in partials]
    weights = [_weight(payload, ARTIFACTS[artifact]) for payload in payloads]
    total_sample = sum(weights)
    minimum = MIN_SAMPLES[artifact]
    if total_sample < minimum:
        log.warning(
            f"not combining {artifact}: {len(partials)} partial(s) cover "
            f"{total_sample:g} < minimum {minimum:g} "
            f"({'.'.join(ARTIFACTS[artifact])}); the fitter's own floor is not met"
        )
        return None

    combined: dict[str, Any] = {
        key: _combine_value(
            [payload.get(key) for payload in payloads], key, weights
        )
        for key in _union_keys(payloads)
        if key not in ("generated_at", "partial", "combination")
    }

    previous = _read_partial(Path(derived_dir) / f"{artifact}.json")
    combined["partitions"] = labels
    pooling, unreconciled = _apply_special_pooling(
        artifact, combined, payloads, previous, labels
    )
    # The merged histograms are the partials' evidence; a weighted mean of
    # their count vectors is meaningless, so the combined artifact carries the
    # per-field quantile summary (``pooled_quantiles``) instead.
    combined.pop("sufficient_statistics", None)

    _apply_pooled_agreement(combined, payloads)
    if artifact == "risk_calibration":
        _apply_pooled_risk_policy(combined, payloads)

    # A corner is not a pooled boolean: it is the boundary of the pooled gain.
    # Taking the first partial's ``corner`` would publish ``corner=true`` next
    # to a positive weighted-mean gain when the set mixes the zero corner with
    # interior fits.
    if "corner" in combined and "skew_aggressiveness" in combined:
        gain = _numeric(combined.get("skew_aggressiveness"))
        if gain is not None:
            combined["corner"] = gain == 0.0

    combined["generated_at"] = _now_iso()
    combined["partial"] = False
    combined.setdefault("window", {})
    if isinstance(combined["window"], dict):
        combined["window"]["partitions"] = [
            partition.window_label for partition, _ in partials
        ]
    combined["combination"] = {
        "method": (
            "per-field pooling: ratio of summed totals for intensities, "
            "seconds-weighted root-mean-square for realised variance, "
            "medians for fitted coefficients, pooled argmax for replay grids, "
            "quantiles read off merged per-partition histograms with their bin "
            "resolution, and last-valid carry-forward marked unreconciled only "
            "for a statistic a partial genuinely lacks"
        ),
        "weight": ".".join(ARTIFACTS[artifact]),
        "sample": total_sample,
        "minimum_sample": minimum,
        "partials": len(partials),
        "partitions": labels,
        "rejected": rejected,
        "pooling": pooling,
        "unreconciled": unreconciled,
        "combined_at": combined["generated_at"],
        "note": (
            "windows are unioned and sample counts are summed; each numeric "
            "field uses the pooling rule recorded in ``pooling``. A field in "
            "``unreconciled`` was not recomputed because a partial carries no "
            "raw observations for that statistic; its last published value is "
            "retained and the reason is recorded."
        ),
    }
    if unreconciled:
        combined["unreconciled_fields"] = sorted(unreconciled)
    atomic_write_json(Path(derived_dir) / f"{artifact}.json", combined)
    log.info(
        f"combined {artifact}: {len(partials)} partial(s) "
        f"{labels[0]}..{labels[-1]} sample={total_sample:g} "
        f"-> {Path(derived_dir) / f'{artifact}.json'}"
    )
    return combined
