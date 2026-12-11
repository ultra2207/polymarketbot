"""Decision and measurement value objects shared by the monitor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MonitorState:
    """What the supervisor needs to apply at the next tick boundary."""

    pull: bool = False
    validated: bool = False
    statistic: float | None = None
    threshold: float | None = None
    live_n: int = 0
    last_error: str | None = None
    last_check_ts: float | None = None


@dataclass(frozen=True)
class OfiVerdict:
    """What a live OFI fit says about the artifact's coefficients."""

    status: str
    """``consistent``, ``inconsistent`` or ``inconclusive``."""

    detail: str

    @property
    def consistent(self) -> bool:
        return self.status == "consistent"

    @property
    def inconsistent(self) -> bool:
        return self.status == "inconsistent"

    @property
    def inconclusive(self) -> bool:
        return self.status == "inconclusive"


@dataclass(frozen=True)
class LiveMeasurement:
    """One measured live window: sketch, row count and live OFI fit."""

    sketch: dict[str, Any]
    n: int
    ofi: dict[str, Any] | None
    z_score: float | None
    #: Observed span of the panel's rows, not the requested window: a partition
    #: that has only been recording for a minute must not look like a quiet hour.
    span_hours: float = 1.0
    #: The partition hours this panel was measured from, for live provenance.
    hours: tuple[tuple[str, str], ...] = ()
    #: The measured live panel itself; the live-scoped reference derives its
    #: window, sample count and live drift envelope from it.
    panel: Any | None = None

