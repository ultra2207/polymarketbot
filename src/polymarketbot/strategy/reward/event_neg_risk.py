"""Event neg-risk map: which census events are neg-risk on Gamma.

The CLOB rewards payload carries no neg-risk flag per market, so the
scanner cannot tell a neg-risk winner event (pool divided against the
whole event book) from a multi-binary event (pool divided per market)
from census rows alone. The measurement daemon measures it per event
from Gamma (``GET /events/{id}`` -> ``negRisk``) and publishes
``data/derived/event_neg_risk.json``; the scanner's event-denominator
grouping consults this map.

Freshness follows the operator rule: age warns once past 7 days and
the map is used anyway; a missing artifact disables grouping (the
pre-fix per-market pricing) with one warning — never a guessed flag.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.artifact_freshness import warn_if_stale

log = get_logger(__name__)

ARTIFACT_PATH = Path("data/derived/event_neg_risk.json")

_CACHE: dict[str, Any] = {"mtime": None, "data": None, "missing_warned": False}


def load_event_neg_risk(
    path: str | Path = ARTIFACT_PATH,
) -> dict[str, bool] | None:
    """``{event_id_str: neg_risk}`` from the artifact, or ``None``."""
    target = Path(path)
    try:
        mtime = target.stat().st_mtime
    except OSError:
        if not _CACHE["missing_warned"]:
            _CACHE["missing_warned"] = True
            log.warning(
                f"event neg-risk map at {target} is missing; neg-risk "
                "event grouping disabled until "
                "polymarketbot.tools.measurement_daemon builds it"
            )
        return None
    if _CACHE["mtime"] == mtime:
        return _CACHE["data"]
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning(f"event neg-risk map unreadable ({exc}); grouping disabled")
        _CACHE.update(mtime=mtime, data=None)
        return None
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, dict):
        _CACHE.update(mtime=mtime, data=None)
        return None
    warn_if_stale(target, "event neg-risk map")
    result = {str(k): bool(v) for k, v in events.items()}
    _CACHE.update(mtime=mtime, data=result)
    return result
