"""Resumable state, partial bookkeeping and atomic JSON writes."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from polymarketbot.tools.pooling_stats import is_histogram
from polymarketbot.tools.refit.config import (
    _STATE_VERSION,
    ARTIFACTS,
    PARTIALS_ROOT,
    POOLING_STATS_VERSION,
    STATE_PATH,
    log,
)
from polymarketbot.tools.refit.partitions import Partition
from polymarketbot.tools.refit.values import _numeric, _path_get


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _empty_state() -> dict[str, Any]:
    return {
        "version": _STATE_VERSION,
        "updated_at": None,
        "cursor": 0,
        "partitions": {},
        "artifacts": {},
    }


def load_state(path: str | Path = STATE_PATH) -> dict[str, Any]:
    target = Path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _empty_state()
    except (OSError, ValueError) as exc:
        log.warning(f"refit state {target} unreadable ({exc}); starting a fresh cursor")
        return _empty_state()
    if not isinstance(payload, dict):
        return _empty_state()
    state = _empty_state()
    state.update(payload)
    if not isinstance(state.get("partitions"), dict):
        state["partitions"] = {}
    if not isinstance(state.get("artifacts"), dict):
        state["artifacts"] = {}
    return state


def atomic_write_json(path: str | Path, payload: Any) -> None:
    """Write ``payload`` so a reader sees either the old file or the new one."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    text = json.dumps(_finite(payload), indent=2, allow_nan=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, target)


def _finite(value: Any) -> Any:
    """JSON-safe copy: non-finite floats become ``None``."""
    if isinstance(value, dict):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, int):
        return value
    return value


# ---------------------------------------------------------------------------
# Partials
# ---------------------------------------------------------------------------
def partial_path(
    artifact: str,
    partition: Partition,
    partials_root: str | Path = PARTIALS_ROOT,
) -> Path:
    return Path(partials_root) / artifact / f"{partition.label}.json"


def _read_partial(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def partial_is_complete(path: Path) -> bool:
    """A readable object whose fitter did not run out of budget."""
    payload = _read_partial(path)
    if payload is None:
        return False
    return payload.get("partial") is not True


def _window_span(payload: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """``(start, end)`` from either the ``start``/``start_utc`` spelling."""
    window = payload.get("window")
    if not isinstance(window, Mapping):
        return None, None
    start = window.get("start") or window.get("start_utc")
    end = window.get("end") or window.get("end_utc")
    return (
        str(start) if start not in (None, "") else None,
        str(end) if end not in (None, "") else None,
    )


def _sample_value(payload: Mapping[str, Any], artifact: str) -> float | None:
    """The partial's own sample on the weighting path, or ``None``."""
    current: Any = payload
    for key in ARTIFACTS[artifact]:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return _numeric(current)


def partial_problem(payload: Mapping[str, Any], artifact: str) -> str | None:
    """Why a partial cannot enter the combination, or ``None`` when it can.

    A partial is only a measurement when the fitter finished (``partial`` is
    false), it recorded the window it measured, and it reports a positive
    sample on the artifact's own weighting path.
    """
    if payload.get("error") and payload.get("artifact"):
        reason = str(payload["error"]).strip().splitlines()
        tail = reason[-1][:300] if reason else "unknown error"
        return f"failed fit: {tail}"
    if payload.get("partial") is True:
        return "fitter reported partial=true (budget exhausted)"
    start, end = _window_span(payload)
    if start is None or end is None:
        return "window is missing a measured start/end"
    sample = _sample_value(payload, artifact)
    if sample is None or sample <= 0.0:
        return f"sample_size.{'.'.join(ARTIFACTS[artifact])} is missing or not positive"
    return None


_DESKEW_HISTOGRAMS = (
    "holding_seconds",
    "expiry_fraction",
    "print_rates_per_min",
    "abs_ofi",
    "abs_drift_cents",
)


def _has_pooling_stats(payload: Mapping[str, Any], artifact: str) -> bool:
    """Whether a complete partial carries the raw statistics its pool needs.

    Only the three artifacts whose pooled fields are quantiles (or pooled
    counts) are checked: ``queue_fit`` pools ratio-of-sums totals that predate
    this schema, and ``queue_value`` is a replay table.
    """
    if artifact == "queue_fit":
        touch = _path_get(payload, ("fields", "trade_arrival_rate_shares_sec"))
        hurdle = _path_get(payload, ("fields", "annual_capital_hurdle_rate"))
        accrual = _path_get(payload, ("fields", "reward_accrual_usd_per_share_sec"))
        return (
            isinstance(touch, Mapping)
            and _numeric(touch.get("touch_shares")) is not None
            and _numeric(touch.get("active_asset_seconds")) not in (None, 0.0)
            and isinstance(hurdle, Mapping)
            and isinstance(hurdle.get("market_yields"), list)
            and bool(hurdle["market_yields"])
            and isinstance(accrual, Mapping)
            and isinstance(accrual.get("values"), list)
            and bool(accrual["values"])
        )
    if artifact not in (
        "risk_calibration",
        "deskew_calibration",
        "reserve_calibration",
    ):
        return True
    block = payload.get("sufficient_statistics")
    if not isinstance(block, Mapping):
        return False
    if int(block.get("schema") or 0) < POOLING_STATS_VERSION:
        return False
    if artifact == "risk_calibration":
        if not is_histogram(block.get("ofi_abs")):
            return False
        rows = _path_get(payload, ("adverse_streak", "run_length"))
        return isinstance(rows, list) and bool(rows) and all(
            isinstance(row, Mapping) and "sum_fill_net" in row for row in rows
        )
    if artifact == "deskew_calibration":
        if not all(is_histogram(block.get(name)) for name in _DESKEW_HISTOGRAMS):
            return False
        skew = block.get("skew")
        return (
            isinstance(skew, Mapping)
            and isinstance(skew.get("grid"), list)
            and bool(skew["grid"])
        )
    return is_histogram(block.get("jump_abs"))


def _write_failure_marker(
    path: Path,
    artifact: str,
    partition: Partition,
    *,
    detail: str,
    command: Sequence[str] | None,
    timed_out: bool,
) -> None:
    """Leave a ``partial: true`` diagnostic when a fit produced no file.

    An existing readable partial is never overwritten: it is either a complete
    measurement (which a retry failed to replace) or the fitter's own partial
    with its own diagnostics.  This marker exists so a killed subprocess still
    leaves the operator the command, the elapsed time and the error.
    """
    if _read_partial(path) is not None:
        return
    atomic_write_json(
        path,
        {
            "generated_at": _now_iso(),
            "artifact": artifact,
            "partition": partition.label,
            "window": {"start": None, "end": None},
            "partial": True,
            "timed_out": bool(timed_out),
            "error": detail[:4000],
            "command": list(command) if command else None,
        },
    )


def _is_resumable_partial(path: Path) -> bool:
    """A fitter-written ``partial: true`` that can resume next invocation.

    The fitters write their own partial (with a ``stage`` and cached finished
    hours) when they stop inside a budget.  The block's failure marker also has
    ``partial: true`` but carries ``artifact``/``error``/``timed_out``: that is
    a hard failure, not resumable work.
    """
    payload = _read_partial(path)
    return (
        payload is not None
        and payload.get("partial") is True
        and "artifact" not in payload
    )


def _status(state: Mapping[str, Any], partition: Partition, artifact: str) -> str | None:
    entry = state.get("partitions", {}).get(partition.label, {})
    if not isinstance(entry, dict):
        return None
    item = entry.get(artifact)
    if not isinstance(item, dict):
        return None
    status = item.get("status")
    return str(status) if status is not None else None


def _pending(
    state: Mapping[str, Any],
    partition: Partition,
    artifact: str,
    partials_root: Path,
    *,
    retry_failed: bool,
) -> bool:
    status = _status(state, partition, artifact)
    if status in ("failed", "blocked") and not retry_failed:
        return False
    if (
        artifact == "queue_value"
        and not retry_failed
        # Produced by the queue fitter in the same invocation; never schedule
        # it on its own while its producer is recorded as failed.
        and _status(state, partition, "queue_fit") == "failed"
    ):
        return False
    path = partial_path(artifact, partition, partials_root)
    if not partial_is_complete(path):
        return True
    # A complete partial from an older schema carries per-partition quantiles,
    # which cannot be pooled: re-fit that partition rather than carrying them.
    payload = _read_partial(path)
    return payload is not None and not _has_pooling_stats(payload, artifact)


def _mark(
    state: dict[str, Any],
    partition: Partition,
    artifact: str,
    status: str,
    *,
    detail: str | None = None,
    path: Path | None = None,
) -> None:
    entry = state["partitions"].setdefault(partition.label, {})
    item: dict[str, Any] = {"status": status, "at": _now_iso()}
    if detail:
        item["detail"] = detail[:4000]
    if path is not None:
        item["partial"] = str(path)
    entry[artifact] = item
