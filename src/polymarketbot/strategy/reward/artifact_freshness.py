"""Freshness gate for every artifact the live trader reads.

Standing rule (AGENTS.md): no static artifact may power live trading. Every
runtime artifact is rewritten by ``polymarketbot.tools.measurement_daemon``;
a loader that finds its artifact older than the daemon's refresh budget treats
it as absent and the caller refuses the market instead of pricing on a stale
measurement. Age is the file's mtime - all fitters write atomically, so the
mtime is the moment the measurement was produced.
"""

from __future__ import annotations

import time
from pathlib import Path


class StaleArtifactError(ValueError):
    """A required measurement artifact is missing or older than its budget."""


def artifact_age_s(path: str | Path) -> float | None:
    try:
        return max(0.0, time.time() - Path(path).stat().st_mtime)
    except OSError:
        return None


def is_fresh(path: str | Path, max_age_s: float) -> bool:
    age = artifact_age_s(path)
    return age is not None and age <= float(max_age_s)


def require_fresh(path: str | Path, max_age_s: float, what: str) -> None:
    age = artifact_age_s(path)
    if age is None:
        raise StaleArtifactError(
            f"{what} at {path} is missing; run polymarketbot.tools.measurement_daemon"
        )
    if age > float(max_age_s):
        raise StaleArtifactError(
            f"{what} at {path} is stale ({age / 3600.0:.1f}h old, budget "
            f"{float(max_age_s) / 3600.0:.1f}h); run polymarketbot.tools.measurement_daemon"
        )
