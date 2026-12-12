"""Freshness handling for every artifact the live trader reads.

Operator rule (2026-12-12, supersedes the old stale-as-absent budgets):
a daemon artifact's AGE never stops the code. An artifact older than
``STALE_WARN_THRESHOLD_S`` (7 days) logs one warning per file/mtime and
is used anyway — a daemon outage degrades measurement freshness, it
does not halt trading. Only a MISSING or unreadable artifact is absent
(``require_fresh`` raises ``StaleArtifactError`` for missing; loaders
that prefer a soft fallback check ``artifact_age_s`` themselves).

Age is the file's mtime - all fitters write atomically (complete
artifacts only, partials to sidecars), so the mtime is the moment the
measurement was produced.
"""

from __future__ import annotations

import time
from pathlib import Path

from polymarketbot.logs import get_logger

log = get_logger(__name__)

#: Operator-stated stale-warning threshold: warn at 7 days, never refuse.
STALE_WARN_THRESHOLD_S = 604800.0

_WARNED_STALE: set[tuple[str, float]] = set()


class StaleArtifactError(ValueError):
    """A required measurement artifact is missing."""


def artifact_age_s(path: str | Path) -> float | None:
    try:
        return max(0.0, time.time() - Path(path).stat().st_mtime)
    except OSError:
        return None


def is_fresh(path: str | Path, max_age_s: float) -> bool:
    age = artifact_age_s(path)
    return age is not None and age <= float(max_age_s)


def warn_if_stale(
    path: str | Path, what: str, threshold_s: float = STALE_WARN_THRESHOLD_S
) -> None:
    """Warn once per (path, mtime) when an artifact exceeds ``threshold_s``.

    Never raises and never blocks use: age alone must not stop the code.
    """
    target = Path(path)
    try:
        mtime = target.stat().st_mtime
    except OSError:
        return
    age = max(0.0, time.time() - mtime)
    if age <= float(threshold_s):
        return
    key = (str(target), float(mtime))
    if key in _WARNED_STALE:
        return
    _WARNED_STALE.add(key)
    log.warning(
        f"{what} at {target} is {age / 86400.0:.1f}d old "
        f"(> {float(threshold_s) / 86400.0:.0f}d warn threshold); using it "
        "anyway — run polymarketbot.tools.measurement_daemon to refresh"
    )


def require_fresh(path: str | Path, max_age_s: float, what: str) -> None:
    """Presence gate only: missing raises, age warns (never refuses).

    Kept under its historical name for call-site compatibility. ``max_age_s``
    is now the warn threshold, not a refusal budget.
    """
    age = artifact_age_s(path)
    if age is None:
        raise StaleArtifactError(
            f"{what} at {path} is missing; run polymarketbot.tools.measurement_daemon"
        )
    warn_if_stale(path, what, threshold_s=float(max_age_s))
