"""Reading and writing the fit's JSON artifacts.

The published artifact and the per-run partial share one serialiser, so a
value that cannot be represented as JSON (NaN, numpy scalar) is handled the
same way whichever branch wrote it.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import EVENTS_ROOT, QUEUE_FIT_PATH, TRADES_ROOT


def _read_json(path: Path) -> dict[str, Any]:
    """The artifact's object, or an empty one when it is absent or unreadable."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _interval_text(interval: Sequence[float] | None) -> str:
    """A 95 % interval as text, for an artifact field that must survive a merge."""
    if not interval or len(interval) != 2:
        return "not measured"
    return f"[{float(interval[0]):.6g}, {float(interval[1]):.6g}]"


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_partial(
    path: Path,
    *,
    started: float,
    stage: str,
    hours: Sequence[tuple[str, str]],
    detail: str,
    windows: int,
    events_root: Path = EVENTS_ROOT,
    trades_root: Path = TRADES_ROOT,
) -> int:
    """Record an unfinished bounded run without publishing a measurement.

    The artifact is written ``partial: true`` so the refit combiner skips it: a
    fit that stopped inside its budget has no coefficient to report, and a
    guessed one would reach the live engine.  The finished per-hour work is
    cached, so the next invocation continues from it rather than re-reading the
    tape.
    """
    payload = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - started, 1),
        "partial": True,
        "stage": stage,
        "window": {
            "start": None,
            "end": None,
            "partitions": [f"{date}T{hour}" for date, hour in hours],
        },
        "sample_size": {"windows": int(windows), "hours": len(hours)},
        "source": {"events": str(events_root), "trades": str(trades_root)},
        "definition": {"partial": detail},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)
    print(f"partial after {time.time() - started:.1f}s at stage {stage}: {detail}")
    return 0


def read_accrual_rate(path: Path = QUEUE_FIT_PATH) -> float | None:
    """The measured reward accrual per share per second, or ``None`` if absent."""
    queue_fit = _read_json(path)
    accrual_block = queue_fit.get("reward_accrual_usd_per_share_sec") or {}
    accrual_rate = (
        accrual_block.get("p50") if isinstance(accrual_block, dict) else None
    )
    if accrual_rate is None:
        accrual_rate = queue_fit.get("reward_accrual_usd_per_share_sec")
    return None if accrual_rate is None else float(accrual_rate)
