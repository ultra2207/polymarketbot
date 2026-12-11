"""Generic JSON-tree helpers shared by the per-field combination."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _weight(payload: Mapping[str, Any], weight_path: Sequence[str]) -> float:
    current: Any = payload
    for key in weight_path:
        if not isinstance(current, Mapping):
            return 1.0
        current = current.get(key)
    number = _numeric(current)
    return number if number is not None and number > 0.0 else 1.0


def _union_keys(values: Sequence[Any]) -> list[str]:
    """Every key of the mappings in ``values``, first-seen order."""
    keys: list[str] = []
    for value in values:
        if isinstance(value, Mapping):
            for key in value:
                if key not in keys:
                    keys.append(key)
    return keys


def _merge_strings(values: Sequence[Any]) -> list[str]:
    """The union of every string list in ``values``, first-seen order."""
    merged: list[str] = []
    for value in values:
        if isinstance(value, list):
            for entry in value:
                if isinstance(entry, str) and entry not in merged:
                    merged.append(entry)
    return merged


def _merge_tree(
    values: Sequence[Any],
    leaf: Callable[[Sequence[Any], Any], Any],
) -> Any:
    """Recurse over mappings and lists; a scalar leaf is ``leaf(values, first)``.

    Partition statistics nest the same way (``window``, ``sample_size``,
    ``source``), so every merge shares this traversal and differs only in how
    it reduces a leaf: the sample counts add, a source label keeps the first.
    """
    first = next((value for value in values if value is not None), None)
    if isinstance(first, Mapping):
        return {
            key: _merge_tree(
                [
                    value.get(key) if isinstance(value, Mapping) else None
                    for value in values
                ],
                leaf,
            )
            for key in _union_keys(values)
        }
    if isinstance(first, list):
        merged: list[Any] = []
        for value in values:
            if isinstance(value, list):
                for entry in value:
                    if entry not in merged:
                        merged.append(entry)
        return merged
    return leaf(values, first)


def _combine_window(values: Sequence[Any]) -> dict[str, Any]:
    dicts = [value for value in values if isinstance(value, Mapping)]
    if not dicts:
        return {}
    result: dict[str, Any] = {}
    for key in _union_keys(dicts):
        items = [item.get(key) for item in dicts if key in item]
        if key == "partitions":
            result[key] = sorted(_merge_strings(items))
            continue
        strings = [item for item in items if isinstance(item, str) and item]
        if strings and ("start" in key or key in ("from", "since")):
            result[key] = min(strings)
        elif strings and ("end" in key or key in ("to", "until")):
            result[key] = max(strings)
        else:
            result[key] = next(
                (item for item in items if item is not None),
                None,
            )
    return result


def _sum_samples(values: Sequence[Any]) -> Any:
    """Add the numeric leaves of a nested structure."""

    def leaf(items: Sequence[Any], first: Any) -> Any:
        numbers = [
            number for number in (_numeric(item) for item in items) if number is not None
        ]
        if numbers:
            total = sum(numbers)
            return int(total) if all(float(item).is_integer() for item in numbers) else total
        return first

    return _merge_tree(values, leaf)


def _merge_source(values: Sequence[Any]) -> Any:
    """Keep the first source label at every leaf; no numeric sum."""
    return _merge_tree(values, lambda _items, first: first)


def _combine_value(
    values: Sequence[Any],
    key: str,
    weights: Sequence[float],
) -> Any:
    present = [value for value in values if value is not None]
    if not present:
        return None
    if key == "window":
        return _combine_window(values)
    if key == "sample_size":
        return _sum_samples(values)
    if key == "partitions":
        return sorted(_merge_strings(values))
    if key == "source":
        return _merge_source(values)
    if key in ("definition", "preference"):
        return present[0]
    if key == "elapsed_s":
        numbers = [number for number in (_numeric(value) for value in values) if number is not None]
        return max(numbers) if numbers else present[0]
    if key == "budget_seconds":
        numbers = [number for number in (_numeric(value) for value in values) if number is not None]
        return max(numbers) if numbers else present[0]

    first = present[0]
    if isinstance(first, Mapping):
        return {
            name: _combine_value(
                [
                    value.get(name) if isinstance(value, Mapping) else None
                    for value in values
                ],
                name,
                weights,
            )
            for name in _union_keys(values)
        }
    if isinstance(first, list):
        if all(
            isinstance(entry, str)
            for value in present
            if isinstance(value, list)
            for entry in value
        ):
            return _merge_strings(values)
        # A diagnostic sample (e.g. queue_value["sample"]) is not poolable.
        return first
    if isinstance(first, bool):
        return first
    numbers = [number for number in (_numeric(value) for value in values) if number is not None]
    if numbers:
        if len(numbers) == 1 or all(number == numbers[0] for number in numbers):
            return numbers[0]
        total_weight = 0.0
        total = 0.0
        for value, weight in zip(values, weights):
            number = _numeric(value)
            if number is None:
                continue
            total += number * weight
            total_weight += weight
        if total_weight > 0.0:
            return total / total_weight
        return sum(numbers) / len(numbers)
    return first


def _leaf_values(
    payloads: Sequence[Mapping[str, Any]],
    *path: str,
) -> list[Any]:
    values: list[Any] = []
    for payload in payloads:
        current: Any = payload
        for key in path:
            if not isinstance(current, Mapping):
                current = None
                break
            current = current.get(key)
        values.append(current)
    return values


def _all_same(values: Sequence[Any]) -> Any:
    """The shared value, or ``None`` when any partial differs or is missing."""
    if not values or any(value is None for value in values):
        return None
    first = values[0]
    return first if all(value == first for value in values) else None


def _all_true(values: Sequence[Any]) -> bool | None:
    if not values or any(value is None for value in values):
        return None
    return all(bool(value) for value in values)


def _numeric_union(values: Sequence[Any]) -> list[float]:
    numbers: set[float] = set()
    for value in values:
        items = value if isinstance(value, list) else [value]
        for item in items:
            number = _numeric(item)
            if number is not None:
                numbers.add(number)
    return sorted(numbers)


#: Boolean leaves that describe per-partition agreement.  A pooled artifact
#: cannot take the first partial's answer: it is true only when every partial
#: agrees.
_AGREEMENT_BOOLS = {
    "at_boundary",
    "monotone_in_pull",
    "pull_at_edge",
    "widen_at_boundary",
}
_AGREEMENT_STRINGS = {"policy", "pull_curve_direction"}


def _apply_pooled_agreement(
    combined: dict[str, Any],
    payloads: Sequence[Mapping[str, Any]],
    path: tuple[str, ...] = (),
) -> None:
    """Derive pooled policy/corner/agreement leaves instead of copying first.

    ``corner`` is the shared corner only when every partial reports the same
    one; otherwise the pooled policy is interior (``corner = None``).
    ``at_corner`` follows that derivation.  ``monotone_in_pull`` and the widen
    boundary are true only when every partial agrees.  Numeric grids are
    unioned; diagnostic lists of dicts are left to the generic combiner.
    """
    for key, value in list(combined.items()):
        if key in ("definition", "preference", "window"):
            # Documentation and the measured span are not pooled policy.
            continue
        values = _leaf_values(payloads, *path, key)
        if key == "corner":
            corner = _all_same(values)
            combined[key] = corner
            if "at_corner" in combined:
                combined["at_corner"] = corner is not None
            continue
        if key == "at_corner":
            if "corner" not in combined:
                combined[key] = _all_true(values)
            continue
        if key in _AGREEMENT_BOOLS:
            combined[key] = _all_true(values)
            continue
        if key in _AGREEMENT_STRINGS:
            same = _all_same(values)
            if same is None and key == "policy":
                same = "mixed policy across partitions; see policy_by_partition"
            elif same is None:
                same = "mixed"
            combined[key] = same
            continue
        if key in ("grid", "pull_grid", "widen_grid"):
            union = _numeric_union(values)
            if union:
                combined[key] = union
            continue
        if isinstance(value, dict):
            _apply_pooled_agreement(value, payloads, path + (key,))


def _path_get(root: Any, path: Sequence[str]) -> Any:
    current = root
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _path_set(root: dict[str, Any], path: Sequence[str], value: Any) -> None:
    current: dict[str, Any] = root
    for key in path[:-1]:
        child = current.get(key)
        if not isinstance(child, dict):
            child = {}
            current[key] = child
        current = child
    current[path[-1]] = value


def _numeric_sum(payloads: Sequence[Mapping[str, Any]], *path: str) -> float:
    total = 0.0
    for payload in payloads:
        number = _numeric(_path_get(payload, path))
        if number is not None:
            total += number
    return total


def _quantile_value(values: Sequence[float], quantile: float) -> float | None:
    ordered = sorted(value for value in values if math.isfinite(value))
    if not ordered:
        return None
    index = min(len(ordered) - 1, max(0, round(quantile * (len(ordered) - 1))))
    return ordered[index]
