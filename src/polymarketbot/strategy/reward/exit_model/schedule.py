"""Empirical pre-resolution toxicity term structure for scheduled catalysts.

Payoff archetype: a discrete catalyst with a known announcement time (earnings,
FOMC/CPI prints, elections, sports fixtures).  There is no option formula to
differentiate: the informed flow arrives in the hours before the jump and the
book reprices through it, so the loss rate is a **measured** function of hours
to resolution, not a model of an underlying.

Calibration
-----------
``polymarketbot.tools.exit_calibration`` measures, per catalyst category, the hourly
adverse-selection cost per dollar of resting capital in six buckets before the
resolution timestamp ``T`` (7d/48h/24h/12h/4h/1h).  Each bucket carries:

* the taker print rate (fills per hour on the market's tape);
* the mean adverse markout per share (the post-fill drift a maker pays, in
  USD/share, positive part only);
* ``loss_rate_per_usd_hour = print_rate_per_hour * mean_adverse_per_share /
  mean_price`` - the adverse cost per dollar of inventory per hour, which is
  the quantity the reward yield is quoted against.

The category cutoff is the **farthest** bucket at which the measured toxic
loss per hour exceeds the measured alternative liquidity-reward yield
(``data/derived/queue_fit.json`` ``annual_capital_hurdle_rate``, the system's
own measured capital hurdle at a common deployable notional).  Only a bucket
with at least three measured markets can set a cutoff: with fewer, the cohort
"rate" is one market's print, not a category property.  A category with no
such bucket crossing the yield is reported as ``insufficient_data`` and has no
cutoff; the caller then refuses the bucket rather than inventing one.

Bernoulli scaling
-----------------
A binary outcome's payoff variance is ``P(1-P)``.  The measured loss rate was
observed on markets whose prices span the whole support, so the loss priced at
a *specific* market probability is the measured rate scaled by
``4 * P * (1 - P)`` - the ratio of the Bernoulli variance at ``P`` to its
maximum at 0.50.  Risk peaks at 0.50 and falls to 0.36x at 0.10/0.90, which is
why a 0.90 market can be farmed much closer to its resolution than a 0.50
market with the same cutoff.

The module performs one I/O operation: reading the calibration artifact.  It
never fabricates a number: a missing artifact, a missing cutoff or a category
without measured buckets returns ``None`` and the kernel fails safe.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CALIBRATION_ARTIFACT = "data/derived/exit_calibration.json"


@dataclass(frozen=True)
class ToxicityPoint:
    """One measured bucket of the term structure.

    ``tau_high_hours`` is the bucket's far edge: the bucket covers
    ``(tau_low_hours, tau_high_hours]`` and the measured rate is quoted there.
    """

    tau_high_hours: float
    loss_rate_per_usd_hour: float


@dataclass(frozen=True)
class VariancePoint:
    """One measured bucket of contract-price realised variance.

    ``realized_var_per_hour`` is the median across markets of
    ``sum(dP^2) / elapsed_hours`` on the bucket's price series (the same
    measurement the toxicity curve uses), or ``None`` when that bucket had no
    usable price series.  The bucket still spans
    ``(tau_low_hours, tau_high_hours]`` so a missing measurement inside a
    measured bucket is distinguishable from time beyond the measured horizon.
    """

    tau_high_hours: float
    tau_low_hours: float
    realized_var_per_hour: float | None


@dataclass(frozen=True)
class ExitCalibration:
    """Parsed calibration artifact: the pooled curve plus provenance."""

    points: tuple[ToxicityPoint, ...]
    measured_ts: str | None
    n_markets: int
    months_covered: tuple[str, ...]
    category_variances: dict[str, tuple[VariancePoint, ...]] = field(default_factory=dict)

    def rate_at(self, cutoff_hours: float) -> float | None:
        """Measured loss rate at ``cutoff_hours``, log-interpolated.

        The buckets are geometric in tau (7d -> 48h -> 24h -> 12h -> 4h -> 1h),
        so the interpolation between two measured edges is linear in
        ``log(tau)``.  Outside the measured range the nearest edge is held: the
        curve is never extrapolated into a toxicity that was not observed.
        """
        if not math.isfinite(cutoff_hours) or cutoff_hours <= 0.0 or not self.points:
            return None
        points = sorted(self.points, key=lambda point: point.tau_high_hours)
        if cutoff_hours <= points[0].tau_high_hours:
            return points[0].loss_rate_per_usd_hour
        if cutoff_hours >= points[-1].tau_high_hours:
            return points[-1].loss_rate_per_usd_hour
        for left, right in zip(points, points[1:]):
            if left.tau_high_hours <= cutoff_hours <= right.tau_high_hours:
                span = math.log(right.tau_high_hours / left.tau_high_hours)
                if span <= 0.0:
                    return left.loss_rate_per_usd_hour
                weight = math.log(cutoff_hours / left.tau_high_hours) / span
                return left.loss_rate_per_usd_hour + weight * (
                    right.loss_rate_per_usd_hour - left.loss_rate_per_usd_hour
                )
        return None

    def variance_at(self, category: str, tau_hours: float) -> float | None:
        """Measured realised contract variance per hour at ``tau_hours``.

        The bucket is the measured interval containing ``tau_hours``
        (``tau_low < tau <= tau_high``); beyond the farthest measured edge the
        edge bucket is held, matching :meth:`rate_at`'s no-extrapolation rule.
        Missing category, missing bucket or a bucket whose variance was not
        measured returns ``None`` - never a substituted zero.
        """
        if not math.isfinite(tau_hours) or tau_hours <= 0.0:
            return None
        points = self.category_variances.get(str(category))
        if not points:
            return None
        ordered = sorted(points, key=lambda point: point.tau_high_hours)
        for point in ordered:
            if point.tau_low_hours < tau_hours <= point.tau_high_hours:
                return point.realized_var_per_hour
        if tau_hours > ordered[-1].tau_high_hours:
            return ordered[-1].realized_var_per_hour
        return None


_CACHE: dict[tuple[str, int, int], ExitCalibration | None] = {}


def load_exit_calibration(
    path: str | Path = CALIBRATION_ARTIFACT,
) -> ExitCalibration | None:
    """Read the measured term structure, or ``None`` when no artifact exists.

    A present artifact is validated: a malformed curve is an error (the
    measurement was written by the builder and must be trustworthy), while an
    absent one is an honest "not measured yet" and returns ``None`` so the
    caller exits conservatively.
    """
    target = Path(path)
    try:
        stat = target.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"exit calibration {target} unreadable: {exc}") from exc
    key = (str(target.resolve()), stat.st_mtime_ns, stat.st_size)
    if key in _CACHE:
        return _CACHE[key]
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"exit calibration {target} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"exit calibration {target} must contain a JSON object")
    raw_curve = payload.get("toxicity_curve")
    if not isinstance(raw_curve, list) or not raw_curve:
        raise ValueError(f"exit calibration {target} has no toxicity_curve")
    points: list[ToxicityPoint] = []
    for row in raw_curve:
        if not isinstance(row, dict):
            raise TypeError(f"exit calibration {target} curve row is not an object")
        try:
            tau = float(row["tau_high_hours"])
            rate = float(row["loss_rate_per_usd_hour"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"exit calibration {target} curve row missing numeric tau/rate: {row!r}"
            ) from exc
        if not (math.isfinite(tau) and tau > 0.0 and math.isfinite(rate) and rate >= 0.0):
            raise ValueError(
                f"exit calibration {target} curve row out of range: tau={tau!r} rate={rate!r}"
            )
        points.append(ToxicityPoint(tau, rate))
    points.sort(key=lambda point: point.tau_high_hours)
    months = payload.get("months_covered") or []
    category_variances: dict[str, tuple[VariancePoint, ...]] = {}
    raw_categories = payload.get("categories")
    if isinstance(raw_categories, dict):
        for name, row in raw_categories.items():
            if not isinstance(row, dict):
                continue
            raw_buckets = row.get("buckets")
            if not isinstance(raw_buckets, list):
                continue
            parsed: list[VariancePoint] = []
            for bucket in raw_buckets:
                if not isinstance(bucket, dict):
                    continue
                try:
                    tau_high = float(bucket["tau_high_hours"])
                    tau_low = float(bucket.get("tau_low_hours") or 0.0)
                except (KeyError, TypeError, ValueError):
                    continue
                if not (
                    math.isfinite(tau_high)
                    and math.isfinite(tau_low)
                    and tau_high > tau_low >= 0.0
                ):
                    continue
                variance: float | None = None
                raw_var = bucket.get("realized_var_per_hour")
                if raw_var is not None:
                    try:
                        value = float(raw_var)
                    except (TypeError, ValueError):
                        value = None
                    if value is not None and math.isfinite(value) and value > 0.0:
                        variance = value
                parsed.append(VariancePoint(tau_high, tau_low, variance))
            if parsed:
                category_variances[str(name)] = tuple(
                    sorted(parsed, key=lambda point: point.tau_high_hours)
                )
    calibration = ExitCalibration(
        points=tuple(points),
        measured_ts=payload.get("measured_ts"),
        n_markets=int(payload.get("n_markets") or 0),
        months_covered=tuple(str(month) for month in months),
        category_variances=category_variances,
    )
    _CACHE[key] = calibration
    return calibration


def expected_hourly_adverse_usd(
    *,
    mid: float,
    tau_hours: float,
    class_cutoff_hours: float | None,
    position_notional_usd: float,
) -> float | None:
    """Bernoulli-scaled hourly adverse cost at the category cutoff, in USD.

    ``class_cutoff_hours`` is the measured per-category cutoff; ``None`` (a
    category with no bucket above the reward yield) returns ``None`` rather
    than substituting a default.  ``mid`` must be strictly inside ``(0, 1)``
    and ``tau_hours`` positive; a flat position costs zero.
    """
    if mid is None or tau_hours is None or class_cutoff_hours is None:
        return None
    if position_notional_usd is None:
        return None
    p = float(mid)
    tau = float(tau_hours)
    cutoff = float(class_cutoff_hours)
    notional = float(position_notional_usd)
    if not all(math.isfinite(value) for value in (p, tau, cutoff, notional)):
        return None
    if not 0.0 < p < 1.0 or tau <= 0.0 or cutoff <= 0.0 or notional < 0.0:
        return None
    if notional == 0.0:
        return 0.0
    calibration = load_exit_calibration()
    if calibration is None:
        return None
    rate = calibration.rate_at(cutoff)
    if rate is None:
        return None
    # Variance ratio of Bernoulli(P) to its 0.50 maximum: peaks at 1.0, 0.36 at
    # P=0.10/0.90, 0.04 at P=0.01/0.99.
    variance_ratio = 4.0 * p * (1.0 - p)
    return notional * rate * variance_ratio


def realized_var_per_hour(
    *,
    category: str | None,
    tau_hours: float | None,
    path: str | Path = CALIBRATION_ARTIFACT,
) -> float | None:
    """Measured realised contract-price variance per hour at the current bucket.

    ``category`` is the schedule category the gate resolved (crypto, macro,
    politics, sports, ...).  The artifact carries one measured variance per
    bucket and category; the bucket containing ``tau_hours`` is returned
    without interpolation, because variance is a measured within-bucket
    statistic rather than a smooth curve.  A missing category/bucket/variance
    returns ``None``: the caller fails safe instead of assuming calm.
    """
    if category is None or tau_hours is None:
        return None
    calibration = load_exit_calibration(path)
    if calibration is None:
        return None
    return calibration.variance_at(str(category), float(tau_hours))


def calibration_summary(path: str | Path = CALIBRATION_ARTIFACT) -> dict[str, Any]:
    """Diagnostics for the loader: parsed curve and provenance, or the gap."""
    calibration = load_exit_calibration(path)
    if calibration is None:
        return {"available": False, "path": str(path)}
    return {
        "available": True,
        "path": str(path),
        "measured_ts": calibration.measured_ts,
        "n_markets": calibration.n_markets,
        "months_covered": list(calibration.months_covered),
        "toxicity_curve": [
            {
                "tau_high_hours": point.tau_high_hours,
                "loss_rate_per_usd_hour": point.loss_rate_per_usd_hour,
            }
            for point in calibration.points
        ],
    }
