"""Informational row-rate ETA for the live measurement window."""

from __future__ import annotations


def row_budget_eta(
    live_n: int, need: int, observed_hours: float
) -> float | None:
    """Informational seconds until the measured rows/hour reaches ``need``.

    ``observed_hours`` is the span the panel's rows actually cover, so a
    partition that has only been recording for a minute is not mistaken for a
    quiet hour.  A window with no rows yields no measured rate and no ETA.
    This value is logged only; it never changes the gate.
    """
    if live_n <= 0 or need <= 0:
        return None
    span_hours = max(float(observed_hours), 1.0 / 3600.0)
    rows_per_hour = live_n / span_hours
    if rows_per_hour <= 0.0:
        return None
    return max(0, need - live_n) / rows_per_hour * 3600.0
