"""Realized reward calibration: venue-paid vs modelled epoch revenue.

The scanner prices a pool at its published ``rate_per_day`` and the epoch
projection pays ``share * rate``. What the venue actually settles differs
by a measured factor (2026-12-12 live DB: $0.62 settled against $2.18 of
modelled epoch integrals, ratio 0.285). The measurement daemon
(:mod:`polymarketbot.tools.realized_calibration`) publishes that ratio —
per market where settled payout days exist, else one global ratio — and
the allocator scales every pool by it, so MILP prices revenue the venue
epoch actually pays rather than the published list rate.

Freshness follows the operator rule in
:mod:`polymarketbot.strategy.reward.artifact_freshness`: age warns once
past 7 days and the artifact is used anyway; a missing artifact is
absent (uncalibrated list-rate pricing, logged once), never a zero.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.artifact_freshness import warn_if_stale

log = get_logger(__name__)

ARTIFACT_PATH = Path("data/derived/reward_realized_calibration.json")

_CACHE: dict[str, Any] = {"mtime": None, "data": None, "missing_warned": False}


def load_realized_calibration(
    path: str | Path = ARTIFACT_PATH,
) -> dict[str, Any] | None:
    """The calibration artifact, cached on mtime; ``None`` when absent."""
    target = Path(path)
    try:
        mtime = target.stat().st_mtime
    except OSError:
        if not _CACHE["missing_warned"]:
            _CACHE["missing_warned"] = True
            log.warning(
                f"realized reward calibration at {target} is missing; "
                "pricing pools at the published rate_per_day until "
                "polymarketbot.tools.measurement_daemon builds it"
            )
        return None
    if _CACHE["mtime"] == mtime:
        return _CACHE["data"]
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning(f"realized reward calibration unreadable ({exc}); uncalibrated")
        _CACHE.update(mtime=mtime, data=None)
        return None
    if not isinstance(data, dict):
        _CACHE.update(mtime=mtime, data=None)
        return None
    warn_if_stale(target, "realized reward calibration")
    _CACHE.update(mtime=mtime, data=data)
    return data


def realized_ratio_for(
    condition_id: str,
    calibration: dict[str, Any] | None = None,
) -> float | None:
    """Measured venue/modelled ratio for one market, else the global one.

    ``None`` means uncalibrated (no artifact, or no measured history in
    it): the caller prices the published rate unchanged.
    """
    cal = calibration if calibration is not None else load_realized_calibration()
    if cal is None:
        return None
    per_cid = cal.get("per_cid_ratio")
    if isinstance(per_cid, dict):
        value = per_cid.get(str(condition_id or ""))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            ratio = float(value)
            if ratio > 0.0:
                return ratio
    global_ratio = cal.get("global_ratio")
    if isinstance(global_ratio, (int, float)) and not isinstance(global_ratio, bool):
        ratio = float(global_ratio)
        if ratio > 0.0:
            return ratio
    return None
