"""Arithmetic on measured confidence intervals."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from .artifact import _finish


def _interval_bounds(interval: Any) -> tuple[float, float] | None:
    """Finite ``(low, high)`` bounds of a measured interval, else ``None``."""
    if (
        not isinstance(interval, Sequence)
        or isinstance(interval, (str, bytes))
        or len(interval) < 2
    ):
        return None
    first = _finish(interval[0])
    second = _finish(interval[1])
    if first is None or second is None:
        return None
    return (min(first, second), max(first, second))


def _intervals_overlap(live: Any, reference: Any) -> bool | None:
    """Whether two measured intervals share any value; ``None`` if either is absent."""
    live_bounds = _interval_bounds(live)
    reference_bounds = _interval_bounds(reference)
    if live_bounds is None or reference_bounds is None:
        return None
    return live_bounds[0] <= reference_bounds[1] and reference_bounds[0] <= live_bounds[1]


def _degenerate_interval(interval: Any, *, positive: bool = False) -> str | None:
    """Reason a measured interval cannot identify a coefficient, or ``None``.

    Only measured properties are used: a non-finite or empty interval, or a
    non-positive lower bound for a coefficient that must be positive.  Width
    itself is not judged here; the fit's own standard error does that.
    """
    bounds = _interval_bounds(interval)
    if bounds is None:
        return "missing or non-finite interval"
    low, high = bounds
    if positive and low <= 0.0:
        return f"non-positive lower bound {low:.6g}"
    if high <= low:
        return "empty interval"
    return None


