"""Locating the contiguous live tape partitions inside a lookback."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path


def _discover_partitions(root: Path) -> list[tuple[str, str]]:
    """Every ``date=/hour=`` partition with at least one part under ``root``."""
    out: list[tuple[str, str]] = []
    for date_dir in sorted(Path(root).glob("date=*")):
        date = date_dir.name.split("=", 1)[1]
        for hour_dir in sorted(date_dir.glob("hour=*")):
            hour = hour_dir.name.split("=", 1)[1]
            if any(hour_dir.glob("*.parquet")):
                out.append((date, hour))
    return out


def _partition_start(partition: tuple[str, str]) -> datetime | None:
    """UTC hour start of a ``(date, hour)`` partition label, or ``None``."""
    date, hour = partition
    try:
        return datetime.strptime(f"{date} {hour}", "%Y-%m-%d %H").replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return None


def live_partitions(
    root: Path,
    hours_back: float,
    now: datetime | None = None,
) -> list[tuple[str, str]]:
    """Partitions inside the real lookback, as one contiguous hourly run.

    Partition names are wall-clock labels, not a recency ordering: a root may
    hold days-old historical tape beside a short current tape.  Only partitions
    whose hour interval intersects ``[now - hours_back, now]`` are eligible,
    and the returned run must be contiguous (no missing hour) so a historical
    partition can never inflate the measured span or join a refit.
    """
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    start = moment - timedelta(hours=float(hours_back))
    candidates: list[tuple[datetime, tuple[str, str]]] = []
    for partition in _discover_partitions(root):
        stamp = _partition_start(partition)
        if stamp is None:
            continue
        if stamp + timedelta(hours=1) <= start or stamp > moment:
            continue
        candidates.append((stamp, partition))
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0])
    run: list[tuple[datetime, tuple[str, str]]] = [candidates[-1]]
    for stamp, partition in reversed(candidates[:-1]):
        if run[0][0] - stamp != timedelta(hours=1):
            break
        run.insert(0, (stamp, partition))
    return [partition for _, partition in run]
