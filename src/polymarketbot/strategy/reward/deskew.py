"""Production-Grade Dynamic Inventory De-Skewing Optimizer for Polymarket CTF.

Based on 2026 Quantitative Market Making Research (Jane Street, Citadel, Optiver, Wintermute):
1. 24/7 Multi-pathway de-skew optimizer (Passive Skewing vs Synthetic Complete-Set Crossing vs Direct Taker).
2. Dynamic Guéant-Tapia-Manziadi inventory urgency boundary q_crit for bounded [0, 1] prediction markets.
3. Microstructure toxicity sentinel integration (CKS Order Flow Imbalance + Stoikov Micro-Price Drift).
4. Sub-penny synthetic complete-set parity router:
   Compares (1.00 - P_ask(opposite)) vs P_bid(residual) to guarantee lowest-cost de-skewing.
"""

from __future__ import annotations

import itertools
import json
import math
import threading
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

from polymarketbot.logs import get_logger

log = get_logger("deskew_optimizer")


class DeSkewPathway(str, Enum):
    HOLD_STABLE = "HOLD_STABLE"                # Within neutrality zone
    PASSIVE_FADE = "PASSIVE_FADE"              # Tier 1: Skew quotes, collect spread + rewards
    SYNTHETIC_MERGE = "SYNTHETIC_MERGE"        # Tier 2: Buy opposite leg CLOB + CTF merge to USDC
    DIRECT_CROSS = "DIRECT_CROSS"              # Tier 2: Cross bid directly on skewed token


@dataclass(frozen=True)
class DeSkewDecision:
    pathway: DeSkewPathway
    urgency_level: str                         # "LOW", "MEDIUM", "CRITICAL_PANIC"
    target_token: str                          # "YES", "NO", or "NONE"
    action_side: str                           # "BUY" or "SELL"
    order_type: str                            # "LIMIT_MAKER" or "MARKET_TAKER"
    target_price: float
    target_size: float
    expected_cost_bps: float
    synthetic_savings_cents: float
    """Cents per share the chosen decision keeps over its next-best alternative.

    For a Tier-2 cross this is measured against the other exit pathway (and is
    therefore non-negative: the optimizer never selects the worse exit). A
    ``HOLD_STABLE`` decision reports the fitted holding value's advantage over
    the better exit, so an executed de-skew never carries a negative saving.
    """
    reason: str
    measured: bool = True
    """False when a threshold this decision would need was never fitted.

    A de-skew action moves inventory at a measured cost, so it may only fire on
    a fitted threshold. ``measured=False`` means the optimizer had no
    calibration and the decision is ``HOLD_STABLE`` by refusal, never by a
    threshold nobody measured.
    """


DESKEW_CALIBRATION_ARTIFACT = "data/derived/deskew_calibration.json"
"""Where the fitted de-skew coefficients are read from.

The coefficients below are the parameters of an inventory-risk model, not
protocol constants: the venue publishes none of them, and every value an
earlier revision carried was a hand-set placeholder.
:mod:`polymarketbot.tools.fit_deskew_calibration` fits them from the recorded
CLOB tape (inventory path, fill hazard, markout) and writes this file with
the window, sample size, definition and source of every field. An absent
artifact means the fit was never produced, and
:class:`DynamicDeSkewOptimizer` refuses to act.
"""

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

    def cell_for(
        self, cohort: str | None, utc_hour: int
    ) -> tuple[str, PatienceCell] | None:
        """The cell for ``cohort`` at ``utc_hour``, degrading to pooled cells."""
        bucket = _patience_time_bucket(utc_hour)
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
      per hour, the caller's KKT shadow price). Units: (cents/share) x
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
    found = active.cell_for(cohort, hour)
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


@dataclass(frozen=True)
class DeSkewHoldingModel:
    """The fit's measured holding cost, read from the calibration diagnostics.

    ``diagnostics.holding_horizon_seconds`` is the measured median round-trip
    holding time, and each ``diagnostics.inventory_buckets`` entry is the
    realised adverse loss per share over that horizon for a measured inventory
    band. That is the fitted markout a position carries while it is held, so a
    Tier-2 exit has to beat it rather than just beating the other exit.
    """

    horizon_seconds: float
    bucket_losses: tuple[tuple[float, float, float], ...]
    """``(lower_shares, upper_shares, mean_loss_per_share_usd)`` per bucket."""

    def mean_loss_per_share(self, inventory_size: float) -> float:
        """Measured adverse loss per share for this inventory, in USD.

        Inventory outside the measured bands is charged the nearest measured
        band's loss: the fit covers the inventory range it observed, and the
        nearest band is the measured value, not an invented extrapolation.
        """
        if not self.bucket_losses:
            return 0.0
        size = abs(float(inventory_size))
        for lower, upper, loss in self.bucket_losses:
            if lower <= size <= upper:
                return float(loss)
        if size < self.bucket_losses[0][0]:
            return float(self.bucket_losses[0][2])
        return float(self.bucket_losses[-1][2])


@dataclass(frozen=True)
class DeSkewCalibration:
    """Fitted parameters of the de-skew model.

    Every numeric coefficient is required; only ``holding_model`` is optional,
    because older fits never published the inventory-loss ``diagnostics``.

    There are no defaults on purpose: a default here would silently become the
    threshold that moves inventory at a measured execution cost. Sources the fit
    must provide (``data/derived/deskew_calibration.json``):

    * ``gamma`` - risk-aversion coefficient of the Guéant-Tapia-Manziadi model.
    * ``skew_aggressiveness`` - fraction of the half-spread the passive fade
      moves per unit of normalised skew. A fitted zero is a measured corner:
      the tape says never to skew the quote, so the passive fade rests at the
      touch instead of failing validation.
    * the bankroll/absorption fractions that bound ``q_soft``/``q_hard`` and the
      merge batch size, and the holding-time fractions.
    * ``ofi_toxicity_threshold`` / ``drift_toxicity_cents`` - the tape-fitted
      toxicity triggers, the same measurement
      :class:`polymarketbot.risk.unified.UnifiedRiskEngine` consumes.
    """

    gamma: float
    skew_aggressiveness: float
    q_soft_bankroll_fraction: float
    q_hard_risk_fraction: float
    q_hard_absorption_quotes: float
    q_hard_floor_quotes: float
    reserve_usable_fraction: float
    holding_turnover_cycles: float
    holding_expiry_fraction: float
    holding_min_seconds: float
    holding_max_seconds: float
    merge_quote_multiples: float
    merge_bankroll_fraction: float
    merge_min_shares: float
    ofi_toxicity_threshold: float
    drift_toxicity_cents: float
    holding_model: DeSkewHoldingModel | None = None
    """The measured loss-per-share holding model, when the fit published it.

    Absence is not a missing threshold the optimizer may invent: it only means
    the artifact carries no ``diagnostics`` section, and the fitted toxicity
    drift remains the adverse markout on its own.
    """

    def __post_init__(self) -> None:
        # Structural validity only: these are not judgement calls, they are the
        # domain in which the formulas are defined.
        for name in ("gamma", "q_hard_absorption_quotes",
                     "holding_turnover_cycles", "ofi_toxicity_threshold",
                     "drift_toxicity_cents"):
            if not float(getattr(self, name)) > 0.0:
                raise ValueError(f"de-skew calibration {name} must be positive")
        # Zero is the fitted "never skew the quote" corner (the gain grid's
        # lower edge), not a missing value; negative or a full half-spread is
        # outside the domain the passive fade is defined on.
        if not 0.0 <= self.skew_aggressiveness < 1.0:
            raise ValueError(
                "de-skew calibration skew_aggressiveness must be in [0, 1): "
                "zero means the measured policy is never to skew the quote"
            )
        for name in ("q_soft_bankroll_fraction", "q_hard_risk_fraction",
                     "reserve_usable_fraction", "holding_expiry_fraction",
                     "merge_bankroll_fraction"):
            value = float(getattr(self, name))
            if not 0.0 < value <= 1.0:
                raise ValueError(f"de-skew calibration {name} must be in (0, 1]")
        if self.holding_min_seconds <= 0.0 or self.holding_max_seconds < self.holding_min_seconds:
            raise ValueError("de-skew calibration holding bounds are inconsistent")
        if self.holding_model is not None:
            horizon = float(self.holding_model.horizon_seconds)
            if not math.isfinite(horizon) or horizon <= 0.0:
                raise ValueError(
                    "de-skew holding model horizon must be a measured positive seconds"
                )
            if not self.holding_model.bucket_losses:
                raise ValueError("de-skew holding model carries no inventory buckets")
            for lower, upper, loss in self.holding_model.bucket_losses:
                if not (math.isfinite(lower) and math.isfinite(upper) and math.isfinite(loss)):
                    raise ValueError("de-skew holding model bucket is not finite")
                if upper <= lower or loss < 0.0:
                    raise ValueError(
                        "de-skew holding model bucket must have upper > lower and a "
                        "non-negative loss"
                    )


_CALIBRATION_FIELDS: tuple[str, ...] = tuple(
    field.name for field in fields(DeSkewCalibration) if field.name != "holding_model"
)


def _parse_holding_model(payload: dict) -> DeSkewHoldingModel | None:
    """The measured holding model from the artifact diagnostics, or ``None``.

    An absent ``diagnostics`` section is a fit that never published the
    inventory-loss measurement; a present but malformed section is a broken fit
    and raises rather than silently dropping the holding cost.
    """
    diagnostics = payload.get("diagnostics")
    if diagnostics is None:
        return None
    if not isinstance(diagnostics, dict):
        raise TypeError("de-skew calibration diagnostics must be a JSON object")
    buckets = diagnostics.get("inventory_buckets")
    horizon = diagnostics.get("holding_horizon_seconds")
    if buckets is None and horizon is None:
        return None
    if not isinstance(buckets, list) or not buckets or horizon is None:
        raise ValueError(
            "de-skew calibration diagnostics must carry holding_horizon_seconds and "
            "a non-empty inventory_buckets list"
        )
    try:
        horizon_seconds = float(horizon)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"de-skew calibration holding horizon {horizon!r} is not numeric"
        ) from exc
    parsed: list[tuple[float, float, float]] = []
    for bucket in buckets:
        if not isinstance(bucket, dict):
            raise TypeError("de-skew calibration inventory bucket must be a JSON object")
        try:
            lower = float(bucket["lower_shares"])
            upper = float(bucket["upper_shares"])
            loss = float(bucket["mean_loss_per_share"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "de-skew calibration inventory bucket must carry numeric "
                "lower_shares, upper_shares and mean_loss_per_share"
            ) from exc
        parsed.append((lower, upper, loss))
    return DeSkewHoldingModel(horizon_seconds=horizon_seconds, bucket_losses=tuple(parsed))


def load_deskew_calibration(
    path: str | Path = DESKEW_CALIBRATION_ARTIFACT,
) -> DeSkewCalibration | None:
    """The fitted de-skew coefficients, or ``None`` when the artifact is absent.

    The artifact must carry **every** :class:`DeSkewCalibration` field under
    that field's own name. Missing or non-numeric fields are a broken fit and
    raise ``ValueError``: substituting one would put an unmeasured threshold
    behind a decision that moves inventory. An absent file is not an error -
    it means the fit was never produced, and the caller disables de-skewing.
    """
    target = Path(path)
    try:
        raw = target.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"de-skew calibration {target} unreadable: {exc}") from exc

    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"de-skew calibration {target} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"de-skew calibration {target} must contain a JSON object")

    missing = [name for name in _CALIBRATION_FIELDS if payload.get(name) is None]
    if missing:
        raise ValueError(
            f"de-skew calibration {target} is missing required fields {missing}"
        )

    values: dict[str, float] = {}
    for name in _CALIBRATION_FIELDS:
        try:
            value = float(payload[name])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"de-skew calibration {target} field {name}={payload[name]!r} is not numeric"
            ) from exc
        if not math.isfinite(value):
            raise ValueError(
                f"de-skew calibration {target} field {name}={value!r} is not finite"
            )
        values[name] = value

    return DeSkewCalibration(
        **values, holding_model=_parse_holding_model(payload)
    )


#: The venue's published minimum order size in shares (``orderMinSize``). This
#: is a fetched protocol constant, not a model parameter.
VENUE_MIN_ORDER_SHARES = 5.0


@dataclass(frozen=True)
class DynamicThresholds:
    """Dynamically calibrated inventory and execution thresholds."""
    q_soft: float
    q_hard: float
    max_holding_seconds: float
    auto_merge_threshold: float
    reason: str


class DynamicThresholdCalculator:
    """Mathematical calibration of prediction-market inventory and capital limits.

    Every coefficient the formulas use comes from a :class:`DeSkewCalibration`
    (a tape fit). Nothing here has a default: the previous revision carried
    ``gamma=0.02``, ``trades_per_min=0.35``, ``0.20/0.60/0.30 x bankroll``,
    ``3.5 x quote_size``, ``1.5 x q_soft``, ``0.15 x expiry``, ``0.40 x spread``,
    ``850`` and ``1.5c`` - all hand-set, and the print rate alone set every
    ``max_holding_seconds``, i.e. when aged inventory is force-liquidated.
    """

    @staticmethod
    def calculate_bounded_variance(
        mid_price: float,
        time_to_resolution_days: float = 7.0,
    ) -> float:
        """Wright-Fisher bounded variance sigma^2(p, tau) = p * (1 - p) / tau.

        This is the documented variance of a binary contract given its own price
        and its own time to resolution, so it needs no fitted coefficient.
        """
        p = max(0.01, min(0.99, mid_price))
        tau = max(1.0 / 1440.0, time_to_resolution_days)  # Floor at 1 minute
        return (p * (1.0 - p)) / tau

    @classmethod
    def compute_q_soft(
        cls,
        *,
        quote_size: float,
        bankroll: float,
        calibration: DeSkewCalibration,
        mid_price: float,
        time_to_resolution_days: float,
        rewards_min_size: float,
    ) -> float:
        """Scale the Tier 1 passive-fade threshold ``q_soft`` from the fit."""
        sigma_0_sq = 0.25 / 7.0  # reference variance: 50/50 market 7 days out
        sigma_sq = cls.calculate_bounded_variance(mid_price, time_to_resolution_days)

        risk_scale = ((calibration.gamma / max(1e-4, calibration.gamma)) ** 0.5) * (
            (sigma_0_sq / max(1e-4, sigma_sq)) ** 0.25
        )
        raw_soft = quote_size * risk_scale

        q_min = max(rewards_min_size, VENUE_MIN_ORDER_SHARES)
        q_max = max(
            q_min,
            (calibration.q_soft_bankroll_fraction * bankroll) / max(0.10, mid_price),
        )
        return round(max(q_min, min(q_max, raw_soft)), 1)

    @classmethod
    def compute_q_hard(
        cls,
        *,
        quote_size: float,
        bankroll: float,
        cash_reserve: float,
        taker_fee_bps: float,
        calibration: DeSkewCalibration,
        mid_price: float,
        time_to_resolution_days: float,
        spread_cents: float,
        q_soft: float,
    ) -> float:
        """Scale the Tier 2 emergency-taker threshold ``q_hard`` from the fit."""
        # 1. Multi-fill absorption capacity
        q_absorb = calibration.q_hard_absorption_quotes * quote_size

        # 2. Synthetic-cross solvency ceiling: cash to buy the complement.
        spread_dollars = spread_cents / 100.0
        taker_fee = taker_fee_bps / 10_000.0
        # Price domain clamps only (an estimated price must stay inside (0, 1)).
        p_ask_opp = max(0.05, min(0.95, (1.0 - mid_price) + (spread_dollars / 2.0)))
        usable_reserve = max(0.0, cash_reserve * calibration.reserve_usable_fraction)
        q_solvency = (
            usable_reserve / (p_ask_opp * (1.0 + taker_fee)) if p_ask_opp > 0 else q_absorb
        )

        # 3. Bankroll directional risk limit
        q_risk = (calibration.q_hard_risk_fraction * bankroll) / max(0.10, mid_price)

        # 4. Guéant-Tapia-Manziadi theoretical boundary
        sigma_sq = cls.calculate_bounded_variance(mid_price, time_to_resolution_days)
        denom = calibration.gamma * sigma_sq
        friction = (spread_dollars / 2.0) + taker_fee
        q_gtm = (friction / denom) if denom > 0 else q_absorb

        q_hard_cand = min(q_absorb, q_solvency, q_risk, max(q_absorb, q_gtm))

        # Structural dominance: q_hard must exceed q_soft by the fitted margin.
        q_floor = max(
            q_soft + quote_size, calibration.q_hard_floor_quotes * q_soft
        )
        return round(max(q_floor, q_hard_cand), 1)

    @staticmethod
    def compute_holding_time(
        *,
        time_to_expiry_seconds: float,
        trades_per_min: float,
        calibration: DeSkewCalibration,
    ) -> float:
        """Scale the maximum holding duration from the measured print rate.

        ``trades_per_min`` is the market's measured tape rate and has no
        default: it is what turns "how long before our quote would have been
        filled anyway" into seconds. The old 0.35 prints/min placeholder set
        every market's holding horizon.
        """
        if not trades_per_min > 0.0:
            raise ValueError(
                "compute_holding_time needs a measured trades_per_min: a holding "
                "horizon fitted from an assumed print rate force-liquidates on a guess"
            )
        # 1. Turnover-based matching: the fitted number of expected trade cycles.
        tau_turnover = calibration.holding_turnover_cycles * (60.0 / trades_per_min)

        # 2. Expiry pin-risk ceiling: a fitted fraction of the remaining life.
        tau_expiry = calibration.holding_expiry_fraction * max(
            10.0, time_to_expiry_seconds
        )

        tau_cand = min(tau_turnover, tau_expiry)
        return round(
            max(
                calibration.holding_min_seconds,
                min(calibration.holding_max_seconds, tau_cand),
            ),
            1,
        )

    @staticmethod
    def compute_auto_merge_threshold(
        *,
        spread_cents: float,
        quote_size: float,
        bankroll: float,
        calibration: DeSkewCalibration,
    ) -> float:
        """Scale the CTF complete-set auto-merge batch size from the fit."""
        m_quote = calibration.merge_quote_multiples * quote_size
        m_min = calibration.merge_min_shares

        m_bankroll_cap = max(
            m_min, calibration.merge_bankroll_fraction * bankroll
        )

        m_cand = max(m_quote, m_min)
        m_final = min(m_cand, m_bankroll_cap) if m_bankroll_cap >= m_min else m_min
        return round(max(m_min, m_final), 1)

    @classmethod
    def calibrate_all(
        cls,
        *,
        quote_size: float,
        bankroll: float,
        cash_reserve: float,
        taker_fee_bps: float,
        calibration: DeSkewCalibration,
        mid_price: float,
        time_to_resolution_days: float,
        time_to_expiry_seconds: float | None = None,
        spread_cents: float,
        trades_per_min: float,
        rewards_min_size: float,
        category: str = "default",
    ) -> DynamicThresholds:
        """Generate the unified thresholds for every component from the fit."""
        eff_expiry_s = (
            time_to_expiry_seconds
            if time_to_expiry_seconds is not None
            else (time_to_resolution_days * 86400.0)
        )

        q_soft = cls.compute_q_soft(
            quote_size=quote_size,
            bankroll=bankroll,
            calibration=calibration,
            mid_price=mid_price,
            time_to_resolution_days=time_to_resolution_days,
            rewards_min_size=rewards_min_size,
        )
        q_hard = cls.compute_q_hard(
            quote_size=quote_size,
            bankroll=bankroll,
            cash_reserve=cash_reserve,
            taker_fee_bps=taker_fee_bps,
            calibration=calibration,
            mid_price=mid_price,
            time_to_resolution_days=time_to_resolution_days,
            spread_cents=spread_cents,
            q_soft=q_soft,
        )
        tau_holding = cls.compute_holding_time(
            time_to_expiry_seconds=eff_expiry_s,
            trades_per_min=trades_per_min,
            calibration=calibration,
        )
        m_merge = cls.compute_auto_merge_threshold(
            spread_cents=spread_cents,
            quote_size=quote_size,
            bankroll=bankroll,
            calibration=calibration,
        )

        reason = (
            f"Fitted calibration: B=${bankroll:.0f}, S={quote_size:.0f}sh | "
            f"q_soft={q_soft:.1f}, q_hard={q_hard:.1f}, tau={tau_holding:.0f}s, "
            f"M_merge={m_merge:.1f} ({category})"
        )
        return DynamicThresholds(
            q_soft=q_soft,
            q_hard=q_hard,
            max_holding_seconds=tau_holding,
            auto_merge_threshold=m_merge,
            reason=reason,
        )


class DynamicDeSkewOptimizer:
    """Quantitative Dynamic De-Skewing Engine for 24/7 Prediction Markets."""

    def __init__(
        self,
        *,
        quote_size: float,                     # Resting quote size in shares (required)
        bankroll: float,                       # Total capital in USD (required)
        cash_reserve: float,                   # USD held back for de-skewing (required)
        taker_fee_bps: float,                  # Market's fee curve at the quoted mid
        calibration: DeSkewCalibration,        # Tape fit; every coefficient comes from here
        mid_price: float,                      # Measured YES mid the thresholds are priced at
        time_to_resolution_days: float,        # Measured remaining life
        spread_cents: float,                   # Measured two-sided YES spread
        trades_per_min: float,                 # Measured tape print rate
        rewards_min_size: float,               # Market's published reward minimum size
        time_to_expiry_seconds: float | None = None,  # Measured; defaults to days-to-resolution
        direct_cross_flight_s: float | None = None,   # Measured: CLOB rtt + taker hold
        synthetic_merge_flight_s: float | None = None,  # Measured: cross flight + one block
    ) -> None:
        if not (0.0 < mid_price < 1.0):
            raise ValueError(f"mid_price must be in (0, 1), got {mid_price!r}")
        if spread_cents < 0.0:
            raise ValueError(f"spread_cents must be non-negative, got {spread_cents!r}")
        for name, value in (
            ("direct_cross_flight_s", direct_cross_flight_s),
            ("synthetic_merge_flight_s", synthetic_merge_flight_s),
        ):
            if value is not None and (not math.isfinite(float(value)) or float(value) < 0.0):
                raise ValueError(f"{name} must be a measured non-negative seconds")

        self.taker_fee_bps = taker_fee_bps
        self.taker_fee = taker_fee_bps / 10_000.0
        self.quote_size = quote_size
        self.bankroll = bankroll
        self.cash_reserve = cash_reserve
        self.calibration = calibration
        self.rewards_min_size = rewards_min_size
        self.time_to_resolution_days = time_to_resolution_days
        # Measured landing times. ``None`` means the caller has no measurement;
        # the engine then refuses the unmeasured route at execution time
        # (``_await_tier2_landing``), so an unpriced preference cannot fill.
        self.direct_cross_flight_s = (
            None if direct_cross_flight_s is None else float(direct_cross_flight_s)
        )
        self.synthetic_merge_flight_s = (
            None if synthetic_merge_flight_s is None else float(synthetic_merge_flight_s)
        )

        # Every threshold is derived from the fit and this market's measured
        # state; there is no static fallback and no default coefficient.
        calib = DynamicThresholdCalculator.calibrate_all(
            quote_size=quote_size,
            bankroll=bankroll,
            cash_reserve=cash_reserve,
            taker_fee_bps=taker_fee_bps,
            calibration=calibration,
            mid_price=mid_price,
            time_to_resolution_days=time_to_resolution_days,
            time_to_expiry_seconds=time_to_expiry_seconds,
            spread_cents=spread_cents,
            trades_per_min=trades_per_min,
            rewards_min_size=rewards_min_size,
        )
        self.q_soft = calib.q_soft
        self.q_hard = calib.q_hard
        self.max_holding_seconds = calib.max_holding_seconds
        self.auto_merge_threshold = calib.auto_merge_threshold

        # The toxicity sentinels are the same tape fit the risk engine consumes.
        self.gamma = calibration.gamma
        self.ofi_thresh = calibration.ofi_toxicity_threshold
        self.drift_thresh_cents = calibration.drift_toxicity_cents

    def calculate_bounded_variance(
        self,
        mid_price: float,
        time_to_resolution_days: float = 7.0,
    ) -> float:
        """Calculate state-dependent Wright-Fisher variance for binary [0, 1] contracts.

        sigma^2(p, tau) = p * (1 - p) / max(tau, 0.01)
        """
        p = max(0.01, min(0.99, mid_price))
        tau = max(1.0 / 1440.0, time_to_resolution_days)  # Floor at 1 minute
        return (p * (1.0 - p)) / tau

    def compute_critical_inventory(
        self,
        mid_price: float,
        spread_cents: float,
        time_to_resolution_days: float = 7.0,
        holding_time_seconds: float = 0.0,
    ) -> float:
        """Compute the Guéant-Tapia-Manziadi urgency threshold q_crit.

        Beyond q_crit, inventory risk dominates execution friction, mandating active taker execution.
        """
        variance = self.calculate_bounded_variance(mid_price, time_to_resolution_days)
        spread_dollars = spread_cents / 100.0
        friction = (spread_dollars / 2.0) + self.taker_fee

        # Time-decay acceleration: as holding time grows, q_crit compresses
        time_decay_factor = max(0.1, 1.0 - (holding_time_seconds / self.max_holding_seconds))
        effective_gamma = self.gamma / time_decay_factor

        denom = effective_gamma * variance
        if denom <= 0:
            return self.q_hard
        q_crit = friction / denom
        return max(self.q_soft, min(self.q_hard, q_crit))

    def _resolution_days(self, override: float | None) -> float:
        """The measured remaining life, unless the caller prices a fresher one."""
        return (
            self.time_to_resolution_days if override is None else float(override)
        )

    @staticmethod
    def _normal_cvar95_multiplier() -> float:
        """One-sided 95 % CVaR of a standard normal, in standard deviations.

        ``E[Z | Z > z_95] = phi(z_95) / 0.05``. This is the expected shortfall
        the exit prices a landing wait at, not the median move: a route whose
        cost is only known after a block is exposed to the tail.
        """
        z = 1.6448536269514722  # standard normal 95th percentile
        density = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
        return density / 0.05

    def _landing_risk_cents(
        self,
        mid_price: float,
        time_to_resolution_days: float,
        flight_s: float | None,
    ) -> float:
        """CVaR95 price move over a measured landing wait, in cents/share.

        The bounded-variance model gives the contract's variance per day; over
        ``flight_s`` the standard deviation is ``sqrt(var_per_day * dt_days)``.
        Charging the 95 % CVaR of that move prices the block/taker wait the
        synthetic merge pays and the direct cross (CLOB round trip) pays, so
        neither route looks cheaper than the risk it actually carries. Gas is
        not charged: the user's merge path is gasless.
        """
        if flight_s is None or flight_s <= 0.0:
            return 0.0
        variance_per_day = DynamicThresholdCalculator.calculate_bounded_variance(
            mid_price, time_to_resolution_days
        )
        dt_days = float(flight_s) / 86_400.0
        sigma = math.sqrt(max(0.0, variance_per_day * dt_days))
        return self._normal_cvar95_multiplier() * sigma * 100.0

    def _holding_cost_cents(
        self,
        inventory_size: float,
        micro_price_drift_cents: float,
        holding_time_seconds: float,
    ) -> float | None:
        """Fitted adverse markout a held position has already carried.

        Preferred source is ``diagnostics.inventory_buckets``: the realised
        loss per share over the measured ``holding_horizon_seconds`` for the
        band this inventory sits in. A fit that never published that section
        falls back to the fitted ``drift_toxicity_cents`` markout, which is the
        only other adverse move the artifact measures. A live drift above the
        fitted toxicity trigger is the larger measured adverse move and
        governs the holding value.

        The fit measures that markout over **one** horizon, so it is charged
        once per horizon the position has actually been held: an exit is paid
        once, and holding the inventory past the measured round trip repeats
        the measured adverse walk instead of ending it. Run 2026-12-10 held a
        one-sided 11255 NO for 53 minutes (9.6 fitted horizons) while the
        optimizer kept charging the single 0.188c/sh interval against the
        0.4c/sh half-spread, so it held forever and the flatten never happened
        before shutdown. The markout is a first-moment statistic of that walk,
        so over ``N`` measured horizons it scales as ``sqrt(N)`` (the walk's
        own scaling law, not an invented multiple). ``N`` is floored at one,
        so a position younger than the fitted horizon is charged exactly the
        fitted interval.

        ``None`` means the fit carries neither a usable holding model nor a
        usable drift markout: the caller must HOLD rather than price a guess.
        """
        model = self.calibration.holding_model
        if model is not None:
            try:
                cost_cents = float(model.mean_loss_per_share(inventory_size)) * 100.0
                horizon = float(model.horizon_seconds)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(cost_cents) or cost_cents < 0.0:
                return None
            if not math.isfinite(horizon) or horizon <= 0.0:
                return None
        else:
            try:
                cost_cents = float(self.calibration.drift_toxicity_cents)
                horizon = float(self.max_holding_seconds)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(cost_cents) or cost_cents <= 0.0:
                return None
            if not math.isfinite(horizon) or horizon <= 0.0:
                return None
        observed = abs(float(micro_price_drift_cents or 0.0))
        if observed > self.drift_thresh_cents:
            cost_cents = max(cost_cents, observed)
        # The fitted interval repeats for every horizon the position is held;
        # the walk scales as the square root of that count (never below one).
        horizons = max(1.0, float(holding_time_seconds) / horizon)
        return cost_cents * math.sqrt(horizons)

    def _patience_adverse_rate_cents_per_s(
        self,
        micro_price_drift_cents: float,
        holding_time_seconds: float,
    ) -> float:
        """Measured adverse drift rate, cents/share/second, for the patience test.

        The observed micro-price drift is a cumulative move over the time the
        position has actually been held, so its rate is ``|drift| / elapsed``.
        That rate is floored at the fitted toxicity quantile spread over the
        fitted holding horizon (the ``drift_toxicity_cents`` markout the
        holding-cost path already charges, per measured horizon): a position
        younger than any measurable drift still carries the adverse walk the
        fit measured for a toxic print. Both terms come from the calibration
        artifact; nothing here is a hand-set rate.
        """
        model = self.calibration.holding_model
        horizon = (
            float(model.horizon_seconds)
            if model is not None
            else float(self.max_holding_seconds)
        )
        floor_rate = 0.0
        if math.isfinite(horizon) and horizon > 0.0:
            floor_rate = float(self.drift_thresh_cents) / horizon
        elapsed = float(holding_time_seconds)
        observed_rate = 0.0
        if math.isfinite(elapsed) and elapsed > 0.0:
            observed_rate = abs(float(micro_price_drift_cents)) / elapsed
        rate = max(observed_rate, floor_rate)
        return rate if math.isfinite(rate) and rate > 0.0 else 0.0

    def evaluate_skew(
        self,
        shares_yes: float,
        shares_no: float,
        best_bid_yes: float,
        best_ask_yes: float,
        best_bid_no: float,
        best_ask_no: float,
        *,
        holding_time_seconds: float,
        rolling_ofi: float = 0.0,
        micro_price_drift_cents: float = 0.0,
        time_to_resolution_days: float | None = None,
        spendable_cash_usd: float | None = None,
        force_flatten: bool = False,
        patience_cohort: str | None = None,
        patience_utc_hour: int | None = None,
        capital_marginal_rate_per_hour: float | None = None,
    ) -> DeSkewDecision:
        """Evaluate inventory and return the optimal cost-minimizing de-skewing trajectory.

        ``spendable_cash_usd`` is the notional this slot can actually spend on
        a pair-completing BUY right now (the engine's measured headroom, or
        ``None`` when the caller carries no reading). A synthetic merge buys
        the opposite leg and is the only exit that spends cash; when the slot
        cannot fund it the direct cross, which sells the held leg for cash, is
        the only route that can execute. Run 2 (2026-12-10 01:54:56) spent the
        slot's last dollar on a 1220-share NO fill, the optimizer kept choosing
        the 0.11c-cheaper merge BUY, every cross was refused for free cash, and
        the inventory went to the 02:51 shutdown.

        ``force_flatten`` disables both hold branches: a caller that has
        already decided to leave the market (a switch migration blocked by
        inventory) must cross the residual, not price it as a passive leg that
        will complete before the decision to leave.

        ``patience_cohort`` / ``patience_utc_hour`` select the fitted
        passive-completion cell for the Tier-2 patience test. Defaults keep
        the pooled curve: no cohort (the quoting caller does not carry the
        market question into this method) and the current UTC hour from the
        system clock. A fitted curve replaces the scalar holding gates
        below; without one they stand unchanged.
        """
        net_q = shares_yes - shares_no  # q > 0: Long YES; q < 0: Long NO
        abs_q = abs(net_q)
        if not (best_bid_yes and best_ask_yes and best_bid_no and best_ask_no):
            # A missing side means the market cannot be priced; hold rather than
            # invent a 0.50 mid and de-skew against a fabricated spread.
            return DeSkewDecision(
                pathway=DeSkewPathway.HOLD_STABLE,
                urgency_level="LOW",
                target_token="NONE",
                action_side="SELL",
                order_type="LIMIT_MAKER",
                target_price=0.0,
                target_size=0.0,
                expected_cost_bps=0.0,
                synthetic_savings_cents=0.0,
                reason="no two-sided quote; de-skew refused",
            )
        mid_yes = (best_bid_yes + best_ask_yes) / 2.0
        spread_yes_cents = max(0.1, (best_ask_yes - best_bid_yes) * 100.0)

        # Thresholds are always re-calibrated at the current mid from the
        # fitted coefficients and the measured inputs the constructor required.
        eff_q_soft = DynamicThresholdCalculator.compute_q_soft(
            quote_size=self.quote_size,
            bankroll=self.bankroll,
            calibration=self.calibration,
            mid_price=mid_yes,
            time_to_resolution_days=self._resolution_days(time_to_resolution_days),
            rewards_min_size=self.rewards_min_size,
        )
        eff_q_hard = DynamicThresholdCalculator.compute_q_hard(
            quote_size=self.quote_size,
            bankroll=self.bankroll,
            cash_reserve=self.cash_reserve,
            taker_fee_bps=self.taker_fee_bps,
            calibration=self.calibration,
            mid_price=mid_yes,
            time_to_resolution_days=self._resolution_days(time_to_resolution_days),
            spread_cents=spread_yes_cents,
            q_soft=eff_q_soft,
        )
        # The holding horizon is fitted at construction (or supplied per market);
        # it must not silently fall back to a static default here.
        eff_max_holding = self.max_holding_seconds

        # Toxicity Sentinel Check
        is_toxic_flow = (
            abs(rolling_ofi) > self.ofi_thresh
            or abs(micro_price_drift_cents) > self.drift_thresh_cents
        )
        is_aged_inventory = holding_time_seconds >= eff_max_holding

        # 1. Neutrality Check
        if abs_q < eff_q_soft:
            if not is_toxic_flow:
                return DeSkewDecision(
                    pathway=DeSkewPathway.HOLD_STABLE,
                    urgency_level="LOW",
                    target_token="NONE",
                    action_side="NONE",
                    order_type="NONE",
                    target_price=0.0,
                    target_size=0.0,
                    expected_cost_bps=0.0,
                    synthetic_savings_cents=0.0,
                    reason=f"Inventory within neutrality tolerance: q={net_q:.1f} shares",
                )

            # Asymmetric Toxicity Defense for Neutral Inventory:
            # If rolling_ofi > 0 or micro-price drift is upward: toxic buying flow threatens asks (target_token="YES", action_side="SELL", fading/widening ask).
            # If rolling_ofi < 0 or micro-price drift is downward: toxic selling flow threatens bids (target_token="YES", action_side="BUY", fading/widening bid).
            is_buying_threat = (rolling_ofi > 0) or (rolling_ofi == 0.0 and micro_price_drift_cents >= 0.0)
            target_side = "SELL" if is_buying_threat else "BUY"
            target_price = round(best_ask_yes, 3) if target_side == "SELL" else round(best_bid_yes, 3)
            # Signed advantage of resting instead of crossing now: cents per share
            # earned relative to the price an immediate taker cross would pay.
            passive_advantage_cents = (
                (target_price - best_bid_yes) if target_side == "SELL" else (best_ask_yes - target_price)
            ) * 100.0

            return DeSkewDecision(
                pathway=DeSkewPathway.PASSIVE_FADE,
                urgency_level="HIGH",
                target_token="YES",
                action_side=target_side,
                order_type="LIMIT_MAKER",
                target_price=target_price,
                target_size=abs_q,
                expected_cost_bps=0.0,
                synthetic_savings_cents=round(passive_advantage_cents, 3),
                reason="Neutral inventory toxicity detected: fading threatened quote",
            )

        # 3. Urgency Threshold Calculation:
        # Tier 1 (Passive Skew): q_soft <= |q| <= q_hard and toxicity is low
        # Tier 2 (Active Cross): |q| > q_hard OR toxic drift > 1.5c OR aged > max_holding_seconds
        requires_active_liquidation = (
            abs_q > eff_q_hard or is_toxic_flow or is_aged_inventory
        )

        q_crit = eff_q_hard

        # 4. TIER 1: PASSIVE SKEWING (Toxicity Low & Inventory Sub-Critical)
        if not requires_active_liquidation:
            skew_ratio = min(1.0, max(0.0, (abs_q - eff_q_soft) / max(1.0, eff_q_hard - eff_q_soft)))
            if net_q > 0:
                # Excess YES shares (Long YES) -> Tighten ask on YES to sell; pull/widen bid on YES
                skew_offset = (spread_yes_cents * self.calibration.skew_aggressiveness) * skew_ratio
                passive_ask = max(best_bid_yes + 0.001, best_ask_yes - (skew_offset / 100.0))
                target_price = round(passive_ask, 3)
                return DeSkewDecision(
                    pathway=DeSkewPathway.PASSIVE_FADE,
                    urgency_level="MEDIUM",
                    target_token="YES",
                    action_side="SELL",
                    order_type="LIMIT_MAKER",
                    target_price=target_price,
                    target_size=abs_q,
                    expected_cost_bps=0.0,
                    # Cents per share the resting ask earns over crossing at the bid now.
                    synthetic_savings_cents=round((target_price - best_bid_yes) * 100.0, 3),
                    reason=f"Tier 1 Passive Skew: q=+{net_q:.1f} < q_crit({q_crit:.1f}). Fading YES ask to top-of-book.",
                )
            else:
                # Excess NO shares (Long NO) -> Tighten YES bid to buy YES (form complete set); widen/pull NO bid!
                spread_no_cents = max(0.1, (best_ask_no - best_bid_no) * 100.0)
                skew_offset = (spread_no_cents * self.calibration.skew_aggressiveness) * skew_ratio
                # Tighten YES bid towards mid to organically buy YES and complete the set
                tight_yes_bid = min(best_ask_yes - 0.001, best_bid_yes + (skew_offset / 100.0))
                target_price = round(tight_yes_bid, 3)
                return DeSkewDecision(
                    pathway=DeSkewPathway.PASSIVE_FADE,
                    urgency_level="MEDIUM",
                    target_token="YES",
                    action_side="BUY",
                    order_type="LIMIT_MAKER",
                    target_price=target_price,
                    target_size=abs_q,
                    expected_cost_bps=0.0,
                    # Cents per share the resting bid saves over crossing at the ask now.
                    synthetic_savings_cents=round((best_ask_yes - target_price) * 100.0, 3),
                    reason=f"Tier 1 Passive Skew: q={net_q:.1f} (long NO). Pulling NO bid, tightening YES bid to complete pairs.",
                )

        # 4b. HOLD / COMPLETE INSTEAD OF CROSSING
        # A Tier-2 cross pays the half-spread plus the taker fee on every share
        # it moves. When the fitted patience curve exists, the hold test is
        # measured, not scalar: keep waiting while the expected saving of
        # waiting one more grid step (completion hazard x crossing friction
        # avoided) exceeds the expected adverse drift over that step, and
        # while age is below the cell's fitted p90 completion time. The
        # scalar gates below stand only when no curve is fitted. Patience
        # never overrides the hard vetoes: aged inventory and a decided
        # flatten skip it entirely, and the hold-vs-best-exit compare,
        # affordability, landing-risk pricing and unmeasured-input refusals
        # further down are untouched.
        cross_friction_cents = (spread_yes_cents / 2.0) + (self.taker_fee * 100.0)
        expected_adverse_cents = max(
            abs(micro_price_drift_cents), float(self.drift_thresh_cents)
        )
        if net_q > 0:
            # Long YES: direct sells YES at the bid; synthetic buys NO at the
            # ask and merges the set. The inventory being held is YES.
            mid_side = mid_yes
            direct_token, direct_price = "YES", best_bid_yes
            synthetic_token, synthetic_price = "NO", best_ask_no
            side_label = "YES"
        else:
            # Long NO: direct sells NO at the bid; synthetic buys YES at the
            # ask and merges the set.
            mid_no = (best_bid_no + best_ask_no) / 2.0
            mid_side = mid_no
            direct_token, direct_price = "NO", best_bid_no
            synthetic_token, synthetic_price = "YES", best_ask_yes
            side_label = "NO"

        tau_days = self._resolution_days(time_to_resolution_days)
        direct_cents = direct_price * (1.0 - self.taker_fee) * 100.0
        direct_cents -= self._landing_risk_cents(
            mid_side, tau_days, self.direct_cross_flight_s
        )
        synthetic_cents = (
            1.00 - (synthetic_price * (1.0 + self.taker_fee))
        ) * 100.0
        # The synthetic merge waits for a Polygon block on top of the CLOB
        # round trip; the wait is price risk, priced at its CVaR95 tail. Gas is
        # not charged (the merge path is gasless), so latency is the whole
        # fixed cost this route carries beyond the direct cross.
        synthetic_cents -= self._landing_risk_cents(
            mid_side, tau_days, self.synthetic_merge_flight_s
        )
        # A merge BUY is the only exit that spends cash. An unaffordable one is
        # not an alternative at all - the capital gate refuses it on every
        # attempt - so it cannot be the exit holding is measured against.
        synthetic_affordable = (
            spendable_cash_usd is None
            or float(synthetic_price) * abs_q <= float(spendable_cash_usd) + 1e-9
        )
        patience: PatienceDecision | None = None
        if not is_aged_inventory and not force_flatten:
            patience = patience_decision(
                elapsed_s=float(holding_time_seconds),
                passive_saving_cents=cross_friction_cents,
                adverse_rate_cents_per_s=self._patience_adverse_rate_cents_per_s(
                    micro_price_drift_cents, holding_time_seconds
                ),
                cohort=patience_cohort,
                utc_hour=patience_utc_hour,
                capital_marginal_rate_per_hour=capital_marginal_rate_per_hour,
                # Proceeds/share the cross would free now: the better exit
                # priced above (synthetic only when affordable), the same
                # best-exit expression section 5 compares holding against.
                freed_proceeds_cents_per_share=max(
                    direct_cents,
                    synthetic_cents if synthetic_affordable else direct_cents,
                ),
            )
            if patience is not None and patience.hold:
                return DeSkewDecision(
                    pathway=DeSkewPathway.HOLD_STABLE,
                    urgency_level="LOW",
                    target_token="NONE",
                    action_side="NONE",
                    order_type="NONE",
                    target_price=0.0,
                    target_size=0.0,
                    expected_cost_bps=0.0,
                    synthetic_savings_cents=round(patience.expected_saving_cents, 3),
                    reason=f"Tier 2 hold: {patience.reason}",
                )

        # Scalar fallback, curve absent (or a hard veto skipped it): never
        # cross before the fitted minimum round-trip holding time -- a
        # position opened fractions of a second ago is the pair the maker leg
        # is still completing, and crossing it locks in spread plus fee.
        if patience is None:
            holding_floor_s = float(self.calibration.holding_min_seconds)
            if holding_time_seconds < holding_floor_s:
                return DeSkewDecision(
                    pathway=DeSkewPathway.HOLD_STABLE,
                    urgency_level="LOW",
                    target_token="NONE",
                    action_side="NONE",
                    order_type="NONE",
                    target_price=0.0,
                    target_size=0.0,
                    expected_cost_bps=0.0,
                    synthetic_savings_cents=0.0,
                    reason=(
                        f"Tier 2 hold: position held {holding_time_seconds:.2f}s < fitted "
                        f"minimum round-trip holding {holding_floor_s:.2f}s; letting the "
                        "passive leg complete instead of crossing"
                    ),
                )

        # The adverse loss the cross avoids, in cents per share: the measured
        # micro-price drift, floored at the fitted toxicity quantile the tape
        # says a toxic print implies. Below the crossing friction, holding the
        # pair is cheaper than paying the spread plus the fee to leave it.
        # Superseded by the patience test whenever a curve was fitted: a
        # patience cross (past p90, or adverse drift outrunning the expected
        # saving) must not be re-held by this scalar comparison.
        if (
            patience is None
            and is_toxic_flow
            and expected_adverse_cents <= cross_friction_cents
            and not force_flatten
        ):
            return DeSkewDecision(
                pathway=DeSkewPathway.HOLD_STABLE,
                urgency_level="LOW",
                target_token="NONE",
                action_side="NONE",
                order_type="NONE",
                target_price=0.0,
                target_size=0.0,
                expected_cost_bps=0.0,
                synthetic_savings_cents=0.0,
                reason=(
                    f"Tier 2 hold: fitted adverse loss {expected_adverse_cents:.2f}c/sh "
                    f"<= crossing friction {cross_friction_cents:.2f}c/sh "
                    "(half-spread + taker fee); holding the pair instead"
                ),
            )

        # 5. TIER 2: ACTIVE TAKER ROUTING (Synthetic Merge vs Direct Cross vs Hold)
        urgency = "CRITICAL_PANIC" if (is_toxic_flow or abs_q >= eff_q_hard) else "HIGH"

        # Holding is always an alternative to crossing. The fit measures the
        # adverse markout a held position carries over its holding horizon; a
        # cross that earns less than the markout already accrued over the time
        # the inventory has been held is a loss against simply keeping it, no
        # matter which of the two exits it beats. The accrued markout grows
        # with the holding time while the exit cost is paid once, so an aged
        # one-sided position converges on a cross instead of holding forever.
        hold_cost_cents = self._holding_cost_cents(
            abs_q, micro_price_drift_cents, holding_time_seconds
        )
        if hold_cost_cents is None:
            reason = (
                "measured-basis refusal: the fit carries no usable holding "
                "markout/horizon, so the holding alternative cannot be priced; "
                "holding instead of crossing"
            )
            log.warning(
                f"{reason} (q={net_q:+.1f}, aged={is_aged_inventory}, "
                f"toxic={is_toxic_flow})"
            )
            return DeSkewDecision(
                pathway=DeSkewPathway.HOLD_STABLE,
                urgency_level="LOW",
                target_token="NONE",
                action_side="NONE",
                order_type="NONE",
                target_price=0.0,
                target_size=0.0,
                expected_cost_bps=0.0,
                synthetic_savings_cents=0.0,
                measured=False,
                reason=reason,
            )

        hold_cents = mid_side * 100.0 - hold_cost_cents
        best_exit_cents = max(
            direct_cents, synthetic_cents if synthetic_affordable else direct_cents
        )

        # Holding past the fitted maximum holding time is not a measured
        # alternative: ``max_holding_seconds`` is the fitted time by which the
        # market's own print rate would have filled the quote anyway
        # (``compute_holding_time``), and the age trigger above already fires on
        # it. Vetoing that exit here on a one-horizon markout is what kept a
        # one-sided 11255 NO held for 53 minutes on 2026-12-10.
        if (
            hold_cents >= best_exit_cents - 1e-12
            and not is_aged_inventory
            and not force_flatten
        ):
            savings_cents = max(0.0, hold_cents - best_exit_cents)
            return DeSkewDecision(
                pathway=DeSkewPathway.HOLD_STABLE,
                urgency_level="LOW",
                target_token="NONE",
                action_side="NONE",
                order_type="NONE",
                target_price=0.0,
                target_size=0.0,
                expected_cost_bps=0.0,
                synthetic_savings_cents=round(savings_cents, 3),
                reason=(
                    f"Tier 2 hold: fitted holding cost {hold_cost_cents:.3f}c/sh over "
                    f"the {holding_time_seconds:.0f}s held leaves {hold_cents:.3f}c/sh, "
                    f"not worse than the best exit {best_exit_cents:.3f}c/sh "
                    f"(direct {direct_cents:.3f}, synthetic {synthetic_cents:.3f}); "
                    f"holding {abs_q:.0f} {side_label}"
                ),
            )

        # An aged position is crossed even when the one-horizon hold value is
        # higher: past the fitted maximum holding time the fit's own answer is
        # to exit, and the reason must say so rather than claim the cross beat
        # a holding value it did not beat.
        hold_basis = (
            f"past the fitted maximum holding {eff_max_holding:.0f}s "
            f"({holding_time_seconds:.0f}s held), so holding is no longer a "
            "priced alternative"
            if is_aged_inventory and hold_cents >= best_exit_cents - 1e-12
            else f"above the fitted holding value {hold_cents:.3f}c/sh"
        )
        if synthetic_cents >= direct_cents and synthetic_affordable:
            savings_cents = synthetic_cents - direct_cents
            return DeSkewDecision(
                pathway=DeSkewPathway.SYNTHETIC_MERGE,
                urgency_level=urgency,
                target_token=synthetic_token,
                action_side="BUY",
                order_type="MARKET_TAKER",
                target_price=synthetic_price,
                target_size=abs_q,
                expected_cost_bps=(1.0 - (synthetic_cents / 100.0) / mid_side) * 10_000.0,
                synthetic_savings_cents=round(savings_cents, 3),
                reason=(
                    f"Tier 2 Active Synthetic Merge: buying {abs_q:.0f} {synthetic_token} "
                    f"@ ${synthetic_price:.3f} + merge yields {synthetic_cents:.3f}c/sh, "
                    f"{savings_cents:.2f}c/sh over the direct {side_label} bid and "
                    f"{hold_basis}."
                ),
            )
        if synthetic_affordable:
            savings_cents = direct_cents - synthetic_cents
            savings_basis = "over the synthetic merge"
            funding_note = ""
        else:
            # The next-best alternative the direct cross actually keeps is
            # holding: the cheaper synthetic route cannot be funded, and a
            # forced (aged) exit keeps nothing over holding - the fitted
            # holding bound, not a savings edge, is what justifies it.
            savings_cents = max(0.0, direct_cents - hold_cents)
            savings_basis = "over holding"
            funding_note = (
                f" The synthetic merge ({synthetic_cents:.3f}c/sh) needs "
                f"${float(synthetic_price) * abs_q:.2f} of spendable notional and "
                f"this slot can raise ${float(spendable_cash_usd):.2f}."
            )
        return DeSkewDecision(
            pathway=DeSkewPathway.DIRECT_CROSS,
            urgency_level=urgency,
            target_token=direct_token,
            action_side="SELL",
            order_type="MARKET_TAKER",
            target_price=direct_price,
            target_size=abs_q,
            expected_cost_bps=(1.0 - (direct_cents / 100.0) / mid_side) * 10_000.0,
            synthetic_savings_cents=round(savings_cents, 3),
            reason=(
                f"Tier 2 Active Direct Cross: selling {abs_q:.0f} {direct_token} "
                f"@ ${direct_price:.3f} yields {direct_cents:.3f}c/sh, "
                f"{savings_cents:.2f}c/sh {savings_basis}, and {hold_basis}."
                f"{funding_note}"
            ),
        )

