"""Reading the published artifact: payloads, measured windows, drift curve."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    """The artifact's object, or an empty one when absent or unreadable."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _finish(value: Any) -> float | None:
    """``value`` as a finite float, else ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _window_end(payload: Mapping[str, Any]) -> float | None:
    """Epoch seconds of the artifact's measured ``window.end``, if readable."""
    window = payload.get("window") if isinstance(payload, Mapping) else None
    if not isinstance(window, Mapping):
        return None
    text = window.get("end") or window.get("end_utc")
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        parsed = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _smallest_curve_n(curve: Any) -> int | None:
    """The drift curve's smallest measured sample size, if available."""
    if not isinstance(curve, Mapping):
        return None
    curve = curve.get("threshold_curve", curve)
    sizes = curve.get("sizes") if isinstance(curve, Mapping) else None
    if not isinstance(sizes, Sequence) or isinstance(sizes, (str, bytes)):
        return None
    values = [_finish(size) for size in sizes]
    positive = [value for value in values if value is not None and value > 0.0]
    return int(min(positive)) if positive else None




def _artifact_hours(payload: Mapping[str, Any]) -> list[str] | None:
    """The hour labels an artifact says it was measured over, if present."""
    for key in ("sample_size", "source", "window"):
        block = payload.get(key)
        if not isinstance(block, Mapping):
            continue
        hours = block.get("hours")
        if (
            isinstance(hours, Sequence)
            and not isinstance(hours, (str, bytes))
            and len(hours) > 0
        ):
            return [str(hour) for hour in hours]
    return None


def _window_span_hours(payload: Mapping[str, Any]) -> float | None:
    """Measured ``window.end - window.start`` in hours, or ``None``."""
    window = payload.get("window")
    if not isinstance(window, Mapping):
        return None
    start = _finish(_timestamp(window.get("start") or window.get("start_utc")))
    end = _finish(_timestamp(window.get("end") or window.get("end_utc")))
    if start is None or end is None or end <= start:
        return None
    return (end - start) / 3600.0


def _timestamp(value: Any) -> float | None:
    """Epoch seconds of an ISO-8601 timestamp, or ``None``."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


