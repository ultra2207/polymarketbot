"""Endogenous cash reserve for unmerged inventory, from a measured fit.

The reserve is the sum of (a) a tail term for one instantaneous sweep of the
largest exposure and (b) a diversification term that scales with the exposure
vector's L2 norm. Every coefficient is a measurement, not a constant:

* ``jump_shock_factor`` - the measured upper quantile of the mid-price jump
  over the holding horizon (``tools/fit_reserve.py``, ``1 - alpha`` with the
  same ``alpha`` the de-skew fit states).
* ``diversification_weight`` - ``1 -`` the measured average pairwise
  correlation of held-market horizon shocks.

:func:`calculate_endogenous_reserve` has no numeric default: it resolves the
calibration from ``data/derived/reserve_calibration.json`` and raises when that
fit is absent, because reserving a guessed amount would either strand cash or
fail a fill.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger

log = get_logger("rewards_allocator")

RESERVE_CALIBRATION_ARTIFACT = "data/derived/reserve_calibration.json"


@dataclass(frozen=True)
class ReserveCalibration:
    """Fitted coefficients of the endogenous reserve. Every field is required.

    ``tools/fit_reserve.py`` computes them from the recorded CLOB tape; the
    artifact records the window, sample size, definition and source of each.
    """

    jump_shock_factor: float
    diversification_weight: float

    def __post_init__(self) -> None:
        for name in ("jump_shock_factor", "diversification_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"reserve calibration {name} must be finite and non-negative")
        if self.diversification_weight <= 0.0:
            raise ValueError("reserve diversification weight must be positive")


_CALIBRATION_FIELDS: tuple[str, ...] = tuple(
    field.name for field in fields(ReserveCalibration)
)


def load_reserve_calibration(
    path: str | Path = RESERVE_CALIBRATION_ARTIFACT,
) -> ReserveCalibration | None:
    """The fitted reserve coefficients, or ``None`` when no artifact exists."""
    target = Path(path)
    try:
        raw = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"reserve calibration {target} unreadable: {exc}") from exc
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"reserve calibration {target} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"reserve calibration {target} must contain a JSON object")
    missing = [name for name in _CALIBRATION_FIELDS if payload.get(name) is None]
    if missing:
        raise ValueError(f"reserve calibration {target} is missing required fields {missing}")
    values: dict[str, float] = {}
    for name in _CALIBRATION_FIELDS:
        try:
            values[name] = float(payload[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"reserve calibration {target} field {name}={payload[name]!r} is not numeric"
            ) from exc
    return ReserveCalibration(**values)


def calculate_endogenous_reserve(
    allocations: list[dict[str, Any]],
    bankroll_usd: float,
    jump_shock_factor: float | None = None,
    diversification_weight: float | None = None,
    *,
    calibration: ReserveCalibration | None = None,
) -> float:
    """Endogenous cash reserve for unmerged inventory, from measured inputs.

    ``jump_shock_factor`` / ``diversification_weight`` are optional overrides
    for callers that measured them this cycle; ``None`` resolves the fitted
    artifact. There is no fallback number: without either an override or the
    fit, the function refuses to size the reserve.
    """
    calib = calibration if calibration is not None else load_reserve_calibration()
    if calib is None:
        raise ValueError(
            f"no reserve calibration at {RESERVE_CALIBRATION_ARTIFACT}; "
            "run polymarketbot.tools.fit_reserve before sizing a reserve"
        )
    jump = float(calib.jump_shock_factor if jump_shock_factor is None else jump_shock_factor)
    diversification = float(
        calib.diversification_weight
        if diversification_weight is None
        else diversification_weight
    )
    if jump < 0.0 or diversification <= 0.0:
        raise ValueError("reserve coefficients must be filled from a measurement")

    if bankroll_usd <= 0.0:
        return 0.0

    if not allocations:
        return 0.0

    h_values = []
    for a in allocations:
        # A missing capital or mid is unknown, never a default exposure.
        cap = a.get("capital", a.get("allocated_capital"))
        mid = a.get("mid", a.get("mid_price"))
        if cap is None or mid is None:
            continue
        cap = float(cap)
        mid = float(mid)
        if not 0.0 < mid < 1.0 or cap <= 0.0:
            continue
        h_values.append(cap * max(mid, 1.0 - mid))

    if not h_values:
        return 0.0

    # Unified portfolio exposure:
    # 1. stochastic replenishment demand scales as sqrt(sum(h_i^2)), reduced by
    #    the measured diversification weight (1 - average shock correlation);
    # 2. jump shock: one instantaneous unhedged fill on the largest exposure,
    #    sized by the measured horizon-jump quantile.
    diversified_stochastic_demand = (
        math.sqrt(sum(h**2 for h in h_values)) * diversification
    )
    tail_single_sweep = max(h_values) * jump
    optimal_reserve = diversified_stochastic_demand + tail_single_sweep

    # Ceiling: every resting position filling at once needs at most sum(h_i);
    # reserving beyond that is pure cash drag.
    max_simultaneous_demand = sum(h_values)
    bounded_reserve = min(max_simultaneous_demand, optimal_reserve)
    if optimal_reserve > max_simultaneous_demand:
        log.info(
            f"endogenous reserve capped by total exposure: "
            f"optimal={optimal_reserve:.2f} > sum(h_i)={max_simultaneous_demand:.2f} "
            f"(bankroll={bankroll_usd:.2f})"
        )
    return round(bounded_reserve, 2)
