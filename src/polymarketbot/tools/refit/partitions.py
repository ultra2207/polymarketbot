"""Tape partitions: the unit of refit work."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from polymarketbot.tools.refit.config import TAPE_ROOT


@dataclass(frozen=True, order=True)
class Partition:
    """One ``date=YYYY-MM-DD/hour=HH`` directory pair."""

    date: str
    hour: str

    @property
    def label(self) -> str:
        return f"{self.date}T{self.hour}"

    @property
    def window_label(self) -> str:
        return f"{self.date} {self.hour}"


def _table_partitions(root: Path) -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()
    if not root.is_dir():
        return found
    for date_dir in root.glob("date=*"):
        if not date_dir.is_dir():
            continue
        date = date_dir.name.split("=", 1)[1]
        for hour_dir in date_dir.glob("hour=*"):
            if not hour_dir.is_dir():
                continue
            if any(hour_dir.glob("*.parquet")):
                found.add((date, hour_dir.name.split("=", 1)[1]))
    return found


def complete_partitions(tape_root: str | Path = TAPE_ROOT) -> list[Partition]:
    """Every date/hour with both an event part and a trade part, oldest first."""
    root = Path(tape_root)
    events = _table_partitions(root / "clob_events")
    trades = _table_partitions(root / "clob_trades")
    return [Partition(date, hour) for date, hour in sorted(events & trades)]


def parse_partition(text: str) -> Partition:
    """Accept ``2026-11-04T01`` or ``2026-11-04 01`` (and ``01:00``)."""
    cleaned = text.strip().replace(" ", "T")
    if "T" not in cleaned:
        raise ValueError(f"not a date/hour partition: {text!r}")
    date, hour = cleaned.split("T", 1)
    hour = hour.split(":", 1)[0].zfill(2)
    if len(date) != 10 or len(hour) != 2 or not hour.isdigit():
        raise ValueError(f"not a date/hour partition: {text!r}")
    return Partition(date, hour)
