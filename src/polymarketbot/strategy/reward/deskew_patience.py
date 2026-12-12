"""Measured passive-completion patience curve and hold/cross test.

Split from :mod:`polymarketbot.strategy.reward.deskew`: this module owns the
patience artifact (loading/validation), the fitted cell/curve/decision types,
:func:`patience_decision`, and the adverse-rate helper the test consumes. It
imports nothing from the de-skew engine; callers pass the measured adverse
rate and horizon in.
"""

from __future__ import annotations

import itertools
import json
import math
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from polymarketbot.logs import get_logger

log = get_logger("deskew_optimizer")


PATIENCE_ARTIFACT = "data/derived/patience_curve.json"
"""Where the measured passive-completion patience curve is read from.

:mod:`polymarketbot.tools.fit_patience` fits, from the tape, how long the
resting passive legs actually take to complete a one-sided fill, per market
cohort x UTC 6h bucket, and writes this file. An absent or unusable artifact
returns ``None`` from :func:`load_patience_curve` and the optimizer falls
back to its scalar holding gates; no patience number is ever hand-set here.
"""

#: UTC 6-hour bucket labels, in order. Shared vocabulary with the fit.
_PATIENCE_TIME_BUCKETS: tuple[tuple[int, str], ...] = (
    (0, "00-06"),
    (6, "06-12"),
    (12, "12-18"),
    (18, "18-24"),
)


def _patience_time_bucket(utc_hour: int) -> str:
    label = _PATIENCE_TIME_BUCKETS[0][1]
    for start, name in _PATIENCE_TIME_BUCKETS:
        if utc_hour >= start:
            label = name
    return label


@dataclass(frozen=True)
class PatienceCell:
    """One fitted completion curve: CDF over a log-spaced seconds grid."""

    grid_seconds: tuple[float, ...]
    cdf: tuple[float, ...]
    n_fills: int
    median_s: float | None = None
    p90_s: float | None = None
    basis: str = ""
    expected_fraction_completed: tuple[float, ...] = ()
    """F(t): mean cumulative passive fraction completed by each grid time.

    Empty on artifacts fitted before fractional completions were priced;
    the patience test then falls back to the full-completion hazard.
    """

    def cdf_at(self, elapsed_s: float) -> float:
        """Completion share by ``elapsed_s`` (step function on the grid)."""
        value = 0.0
        for t, share in zip(self.grid_seconds, self.cdf, strict=True):
            if t > elapsed_s:
                break
            value = share
        return value

    def fraction_at(self, elapsed_s: float) -> float:
        """Mean completed fraction by ``elapsed_s`` (step on the grid)."""
        if not self.expected_fraction_completed:
            return self.cdf_at(elapsed_s)
        value = 0.0
        for t, share in zip(
            self.grid_seconds, self.expected_fraction_completed, strict=True
        ):
            if t > elapsed_s:
                break
            value = share
        return value

    def floor_seconds(self) -> float:
        """First grid time the priced curve reaches 0.05 (curve-derived floor).

        Derived from F (mean fraction completed) when the cell carries it --
        the quantity the marginal test prices -- else from the
        full-completion CDF. Before the floor, fewer than 5% (fraction /
        fills) had completed, so the test looks ahead to it in one step
        instead of judging on the coarse first grid interval. When the
        curve never reaches 0.05 the floor is the last grid time.
        """
        curve = self.expected_fraction_completed or self.cdf
        for t, share in zip(self.grid_seconds, curve, strict=True):
            if share >= 0.05:
                return float(t)
        return float(self.grid_seconds[-1]) if self.grid_seconds else 0.0


@dataclass(frozen=True)
class PatienceCurve:
    """The fitted patience artifact: per-cell curves plus the pooled curve."""

    cells: dict[str, PatienceCell]
    pooled: PatienceCell | None = None
    horizon_s: float | None = None
    measured_at: str | None = None
    market_cells: dict[str, PatienceCell] = field(default_factory=dict)
    """Per-market cells keyed ``condition_id|bucket`` (own n>=10 fills,
    shrunk toward the cohort cell); empty on pre-market artifacts."""

    def cell_for(
        self, cohort: str | None, utc_hour: int, condition_id: str | None = None
    ) -> tuple[str, PatienceCell] | None:
        """The cell for this market/cohort at ``utc_hour``, degrading down.

        Resolution order: market ``condition_id|bucket`` (when the caller
        carries one and the fit gave that market its own cell), then
        ``cohort|bucket``, ``pooled|bucket``, and finally the pooled curve.
        """
        bucket = _patience_time_bucket(utc_hour)
        if condition_id:
            market_key = f"{condition_id}|{bucket}"
            market_cell = self.market_cells.get(market_key)
            if market_cell is not None:
                return market_key, market_cell
        candidates: list[str] = []
        if cohort:
            candidates.append(f"{cohort}|{bucket}")
        candidates.append(f"pooled|{bucket}")
        for key in candidates:
            cell = self.cells.get(key)
            if cell is not None:
                return key, cell
        if self.pooled is not None:
            return "pooled", self.pooled
        return None


@dataclass(frozen=True)
class PatienceDecision:
    """The hazard-based hold/cross test for one held position."""

    hold: bool
    elapsed_s: float
    dt_s: float
    """Seconds in the tested next step (to the next grid point, or to the
    curve-derived floor when still below it)."""
    hazard: float
    """P(passive completion in the next step | not completed yet)."""
    expected_saving_cents: float
    """``hazard * passive_saving_cents``: expected saving of waiting one step."""
    expected_adverse_cents: float
    """``adverse_rate_cents_per_s * dt_s``: expected adverse drift over the step."""
    passive_saving_cents: float
    adverse_rate_cents_per_s: float
    cell_key: str
    cell_basis: str
    floor_s: float
    p90_s: float | None
    cdf_now: float
    reason: str
    opportunity_cost_cents: float = 0.0
    """Capital opportunity cost of the step, cents/share (see patience_decision)."""
    capital_marginal_rate_per_hour: float | None = None
    """Net EV of redeployed capital, USD per USD per hour; None = not charged."""
    freed_proceeds_cents_per_share: float | None = None
    """Cross proceeds/share that waiting keeps locked, cents/share."""
    delta_fraction: float = 0.0
    """Mean fraction completing in the tested step (ΔF); 0 on hazard fallback."""


_PATIENCE_LOCK = threading.Lock()
_PATIENCE_CACHE: PatienceCurve | None = None
_PATIENCE_CACHE_MTIME: float | None = None
_PATIENCE_CACHE_TRIED = False
_PATIENCE_WARNED_MTIME: float | None = None
_PATIENCE_WARNED_DONE = False


def _warn_patience_once(mtime: float | None, reason: str) -> None:
    global _PATIENCE_WARNED_MTIME, _PATIENCE_WARNED_DONE
    if not _PATIENCE_WARNED_DONE or _PATIENCE_WARNED_MTIME != mtime:
        _PATIENCE_WARNED_DONE = True
        _PATIENCE_WARNED_MTIME = mtime
        log.warning(
            "patience curve %s (data/derived/patience_curve.json); "
            "de-skew holding gates fall back to the scalar fitted bounds",
            reason,
        )


def _parse_patience_cell(raw: object) -> PatienceCell | None:
    """One artifact cell, validated monotone on a strictly rising grid."""
    if not isinstance(raw, dict):
        return None
    grid_raw = raw.get("grid_seconds")
    cdf_raw = raw.get("cdf")
    if not isinstance(grid_raw, list) or not isinstance(cdf_raw, list):
        return None
    if not grid_raw or len(grid_raw) != len(cdf_raw):
        return None
    try:
        grid = tuple(float(v) for v in grid_raw)
        cdf = tuple(float(v) for v in cdf_raw)
        n_fills = int(raw.get("n_fills") or 0)
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(v) or v <= 0.0 for v in grid):
        return None
    if any(b <= a for a, b in itertools.pairwise(grid)):
        return None
    if any(not math.isfinite(v) or v < 0.0 or v > 1.0 for v in cdf):
        return None
    if any(b < a - 1e-9 for a, b in itertools.pairwise(cdf)):
        return None
    if n_fills < 0:
        return None
    def _quantile(name: str) -> float | None:
        value = raw.get(name)
        if value is None:
            return None
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return None
        return parsed if math.isfinite(parsed) and parsed > 0.0 else None
    frac_raw = raw.get("expected_fraction_completed")
    frac: tuple[float, ...] = ()
    if frac_raw is not None:
        if not isinstance(frac_raw, list) or len(frac_raw) != len(grid):
            return None
        try:
            frac = tuple(float(v) for v in frac_raw)
        except (TypeError, ValueError):
            return None
        if any(not math.isfinite(v) or v < 0.0 or v > 1.0 for v in frac):
            return None
        if any(b < a - 1e-9 for a, b in itertools.pairwise(frac)):
            return None
    return PatienceCell(
        grid_seconds=grid,
        cdf=cdf,
        n_fills=n_fills,
        median_s=_quantile("median_s"),
        p90_s=_quantile("p90_s"),
        basis=str(raw.get("basis") or ""),
        expected_fraction_completed=frac,
    )


def load_patience_curve(
    path: str | Path = PATIENCE_ARTIFACT,
) -> PatienceCurve | None:
    """The fitted patience curve, mtime-cached; ``None`` when unusable.

    Mirrors ``fill_economics.load_hour_dow_profile``: cached by file mtime, a
    missing or malformed artifact warns once per file state and returns
    ``None`` so the caller falls back to the scalar fitted holding gates.
    Per-cell grids fall back to the artifact's top-level ``grid_seconds``
    when a cell does not carry its own.
    """
    global _PATIENCE_CACHE, _PATIENCE_CACHE_MTIME, _PATIENCE_CACHE_TRIED
    target = Path(path)
    try:
        mtime = target.stat().st_mtime
    except OSError:
        _warn_patience_once(None, "artifact missing")
        return None
    with _PATIENCE_LOCK:
        if _PATIENCE_CACHE_TRIED and _PATIENCE_CACHE_MTIME == mtime:
            return _PATIENCE_CACHE
    curve: PatienceCurve | None = None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = None
    if isinstance(payload, dict):
        top_grid = payload.get("grid_seconds")
        def _with_grid(raw_cell: object) -> object:
            if isinstance(raw_cell, dict) and isinstance(top_grid, list):
                merged = dict(raw_cell)
                merged.setdefault("grid_seconds", top_grid)
                return merged
            return raw_cell
        cells: dict[str, PatienceCell] = {}
        raw_cells = payload.get("cells")
        if isinstance(raw_cells, dict):
            for key, raw_cell in raw_cells.items():
                parsed = _parse_patience_cell(_with_grid(raw_cell))
                if parsed is not None:
                    cells[str(key)] = parsed
        market_cells: dict[str, PatienceCell] = {}
        raw_market_cells = payload.get("market_cells")
        if isinstance(raw_market_cells, dict):
            for key, raw_cell in raw_market_cells.items():
                parsed = _parse_patience_cell(_with_grid(raw_cell))
                if parsed is not None:
                    market_cells[str(key)] = parsed
        pooled = _parse_patience_cell(_with_grid(payload.get("pooled")))
        horizon_raw = payload.get("horizon_s")
        try:
            horizon_s = float(horizon_raw) if horizon_raw is not None else None
        except (TypeError, ValueError):
            horizon_s = None
        if horizon_s is not None and not (math.isfinite(horizon_s) and horizon_s > 0.0):
            horizon_s = None
        if pooled is not None or cells:
            curve = PatienceCurve(
                cells=cells,
                pooled=pooled,
                horizon_s=horizon_s,
                measured_at=str(payload.get("measured_at") or "") or None,
                market_cells=market_cells,
            )
    if curve is None:
        _warn_patience_once(mtime, "artifact unusable")
    with _PATIENCE_LOCK:
        _PATIENCE_CACHE = curve
        _PATIENCE_CACHE_MTIME = mtime
        _PATIENCE_CACHE_TRIED = True
    return curve


def patience_decision(
    *,
    elapsed_s: float,
    passive_saving_cents: float,
    adverse_rate_cents_per_s: float,
    cohort: str | None = None,
    condition_id: str | None = None,
    utc_hour: int | None = None,
    curve: PatienceCurve | None = None,
    capital_marginal_rate_per_hour: float | None = None,
    freed_proceeds_cents_per_share: float | None = None,
) -> PatienceDecision | None:
    """Hold while waiting one more step pays, cross when it does not.

    The step is to the next grid point of the cell's fitted completion CDF
    (``cohort`` x UTC 6h bucket, degrading to the pooled cells), extended to
    the cell's curve-derived floor while still below it. With
    ``h = (CDF(t+dt) - CDF(t)) / (1 - CDF(t))`` the hazard of passive
    completion in that step:

    * ``expected_saving = delta_F * passive_saving_cents`` where
      ``delta_F = F(t+dt) - F(t)`` is the mean passive fraction completing in
      the step (fractional legs fill part of the excess long before any fill
      completes outright); on a cell with no fraction curve it falls back to
      the full-completion hazard ``h * passive_saving_cents``;
    * ``expected_adverse = adverse_rate_cents_per_s * dt`` -- the adverse
      drift the step carries.
    * ``opportunity_cost = freed_proceeds_cents_per_share *
      capital_marginal_rate_per_hour * dt_hours`` -- capital locked by waiting
      could cross now and redeploy at the marginal net EV rate (USD per USD
      per hour, the caller's MILP shadow price). Units: (cents/share) x
      ($/$/hour) x hours; the dollar conversion cancels, leaving cents/share.
      When either input is absent the term is zero and the reason names the
      omission (``capital_marginal_rate_per_hour``) so logs show it uncharged.

    HOLD while ``expected_saving > expected_adverse + opportunity_cost``:
    the operator's model is purely marginal (ΔF shrinks as completions
    accumulate, so the test self-terminates). The cell p90 remains only as a
    hard outer safety bound -- past the fitted full-completion p90 the test
    never holds, whatever ΔF remains -- because no measured curve supports
    completion claims beyond it. Returns ``None`` when no curve is fitted
    so the caller keeps its scalar gates. Hard safety vetoes (aged
    inventory, affordability, landing-risk pricing, unmeasured-input
    refusals) live in the caller and are never overridden here.
    """
    elapsed = float(elapsed_s)
    saving = float(passive_saving_cents)
    rate = max(0.0, float(adverse_rate_cents_per_s))
    if not math.isfinite(elapsed) or elapsed < 0.0:
        raise ValueError(f"elapsed_s must be finite and non-negative, got {elapsed_s!r}")
    if not math.isfinite(saving) or not math.isfinite(rate):
        raise ValueError("passive saving and adverse rate must be finite")
    marginal_rate = (
        None
        if capital_marginal_rate_per_hour is None
        else float(capital_marginal_rate_per_hour)
    )
    freed = (
        None
        if freed_proceeds_cents_per_share is None
        else float(freed_proceeds_cents_per_share)
    )
    if marginal_rate is not None and (
        not math.isfinite(marginal_rate) or marginal_rate < 0.0
    ):
        raise ValueError("capital_marginal_rate_per_hour must be finite and non-negative")
    if freed is not None and (not math.isfinite(freed) or freed < 0.0):
        raise ValueError("freed_proceeds_cents_per_share must be finite and non-negative")
    active = curve if curve is not None else load_patience_curve()
    if active is None:
        return None
    hour = int(utc_hour) if utc_hour is not None else datetime.now(UTC).hour
    if not 0 <= hour <= 23:
        raise ValueError(f"utc_hour must be in [0, 23], got {utc_hour!r}")
    found = active.cell_for(cohort, hour, condition_id=condition_id)
    if found is None:
        return None
    cell_key, cell = found
    grid = cell.grid_seconds
    floor_s = cell.floor_seconds()
    cdf_now = cell.cdf_at(elapsed)
    if elapsed < floor_s:
        t_next = floor_s
    else:
        t_next = next((t for t in grid if t > elapsed), grid[-1])
    dt_s = max(0.0, float(t_next) - elapsed)
    cdf_next = cell.cdf_at(float(t_next))
    survival = 1.0 - cdf_now
    hazard = 0.0
    if dt_s > 0.0 and survival > 0.0:
        hazard = min(1.0, max(0.0, (cdf_next - cdf_now) / survival))
    if cell.expected_fraction_completed:
        delta_fraction = max(
            0.0,
            cell.fraction_at(float(t_next)) - cell.fraction_at(elapsed),
        )
        expected_saving = delta_fraction * saving
        saving_basis = f"ΔF {delta_fraction:.4f} x {saving:.3f}c/sh"
    else:
        delta_fraction = 0.0
        expected_saving = hazard * saving
        saving_basis = f"hazard {hazard:.4f} x {saving:.3f}c/sh (no fraction curve)"
    expected_adverse = rate * dt_s
    # Opportunity cost of the step, cents/share: freed proceeds (c/share)
    # redeployed at marginal_rate USD-per-USD-per-hour for dt_s/3600 hours.
    # (c/share)*(1/h)*h = c/share -- the $100 conversion cancels. Absent
    # inputs charge zero and are named in the reason, never invented.
    opportunity_cost = 0.0
    if marginal_rate is not None and freed is not None and dt_s > 0.0:
        opportunity_cost = freed * marginal_rate * (dt_s / 3600.0)
    opp_basis = (
        f"opportunity cost {opportunity_cost:.4f}c/sh "
        f"(freed {freed:.3f}c/sh x capital_marginal_rate_per_hour "
        f"{marginal_rate:.6g} x {dt_s / 3600.0:.4f}h)"
        if marginal_rate is not None and freed is not None
        else "opportunity cost not charged (capital_marginal_rate_per_hour "
        "absent, 0.0000c/sh)"
    )
    expected_wait_cost = expected_adverse + opportunity_cost
    p90_limit = float(cell.p90_s) if cell.p90_s is not None else float(grid[-1])
    past_p90 = elapsed >= p90_limit
    hold = bool(dt_s > 0.0 and not past_p90 and expected_saving > expected_wait_cost)
    if past_p90:
        verdict = (
            f"elapsed {elapsed:.1f}s at/past the fitted p90 completion "
            f"{p90_limit:.1f}s of cell {cell_key}"
        )
    elif hold:
        verdict = (
            f"expected saving {expected_saving:.4f}c/sh "
            f"({saving_basis}) exceeds wait cost "
            f"{expected_wait_cost:.4f}c/sh (adverse {expected_adverse:.4f} + "
            f"{opp_basis}) over the next {dt_s:.1f}s"
        )
    else:
        verdict = (
            f"expected saving {expected_saving:.4f}c/sh "
            f"({saving_basis}) does not exceed wait "
            f"cost {expected_wait_cost:.4f}c/sh (adverse {expected_adverse:.4f} + "
            f"{opp_basis}) over the next {dt_s:.1f}s"
        )
    reason = (
        f"measured patience [{cell_key}]: {verdict}; "
        f"CDF({elapsed:.1f}s)={cdf_now:.3f}, floor {floor_s:.1f}s, "
        f"n={cell.n_fills} ({cell.basis})"
    )
    return PatienceDecision(
        hold=hold,
        elapsed_s=elapsed,
        dt_s=dt_s,
        hazard=hazard,
        expected_saving_cents=expected_saving,
        expected_adverse_cents=expected_adverse,
        passive_saving_cents=saving,
        adverse_rate_cents_per_s=rate,
        cell_key=cell_key,
        cell_basis=cell.basis,
        floor_s=floor_s,
        p90_s=cell.p90_s,
        cdf_now=cdf_now,
        reason=reason,
        opportunity_cost_cents=opportunity_cost,
        capital_marginal_rate_per_hour=marginal_rate,
        freed_proceeds_cents_per_share=freed,
        delta_fraction=delta_fraction,
    )


def patience_adverse_rate_cents_per_s(
    *,
    micro_price_drift_cents: float,
    holding_time_seconds: float,
    drift_thresh_cents: float,
    horizon_seconds: float,
) -> float:
    """Measured adverse drift rate, cents/share/second, for the patience test.

    The observed micro-price drift is a cumulative move over the time the
    position has actually been held, so its rate is ``|drift| / elapsed``.
    That rate is floored at the fitted toxicity quantile spread over the
    fitted holding horizon (the ``drift_toxicity_cents`` markout the
    holding-cost path already charges, per measured horizon_seconds): a position
    younger than any measurable drift still carries the adverse walk the
    fit measured for a toxic print. Both terms come from the calibration
    artifact; nothing here is a hand-set rate.
    """
    floor_rate = 0.0
    if math.isfinite(horizon_seconds) and horizon_seconds > 0.0:
        floor_rate = float(drift_thresh_cents) / horizon_seconds
    elapsed = float(holding_time_seconds)
    observed_rate = 0.0
    if math.isfinite(elapsed) and elapsed > 0.0:
        observed_rate = abs(float(micro_price_drift_cents)) / elapsed
    rate = max(observed_rate, floor_rate)
    return rate if math.isfinite(rate) and rate > 0.0 else 0.0
