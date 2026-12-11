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

The artifact carries a measured curve per category alongside the pooled curve.
``expected_hourly_adverse_usd`` selects the market's category curve when it has
at least one bucket whose measured cohort reaches the artifact's
``minimum_cohort_markets``, interpolating in ``log(tau)`` between those buckets
and clamping at their edges.  Thin buckets (one or two markets) are excluded:
the pooled curve is used instead and the fallback is logged once per category.
A category the artifact does not carry at all also uses the pooled curve.

The measured hourly rate is winsorized by the builder at ``1 / tau_high_hours``
- a binary position held from the bucket's quoted time to resolution cannot lose
more than its notional - so the rate the loader returns already satisfies
``rate * tau <= 1``.

The module performs one I/O operation: reading the calibration artifact.  It
never fabricates a number: a missing artifact or a missing cutoff returns
``None`` and the kernel fails safe.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger

logger = get_logger(__name__)

log = get_logger("exit_schedule")

CALIBRATION_ARTIFACT = "data/derived/exit_calibration.json"
# The builder's minimum bucket cohort; an artifact that does not declare it is
# read with the same default the measurement uses.
DEFAULT_MIN_COHORT_MARKETS = 3

_THIN_FALLBACK_LOGGED: set[str] = set()


@dataclass(frozen=True)
class ToxicityPoint:
    """One measured bucket of the term structure.

    ``tau_high_hours`` is the bucket's far edge: the bucket covers
    ``(tau_low_hours, tau_high_hours]`` and the measured rate is quoted there.
    ``loss_rate_per_usd_hour`` is the median across markets (the historical
    point estimate); ``loss_rate_p95_per_usd_hour`` is the conservative
    cross-market 95th percentile the exit gate prices a single fill's tail
    with, ``None`` on artifacts (and buckets) that predate the measurement.
    ``n_rates``/``thin`` carry the cohort size the builder measured; a thin
    bucket is never admitted to a category curve.
    """

    tau_high_hours: float
    loss_rate_per_usd_hour: float
    n_rates: int | None = None
    thin: bool | None = None
    loss_rate_p95_per_usd_hour: float | None = None


def _point_rate(point: ToxicityPoint, quantile: str) -> float:
    """Rate carried by one point at the requested quantile.

    ``p95`` is the gate's conservative rate; a bucket an older artifact
    measured without it falls back to the median rather than inventing a
    multiplier.
    """
    if quantile == "p95" and point.loss_rate_p95_per_usd_hour is not None:
        return point.loss_rate_p95_per_usd_hour
    return point.loss_rate_per_usd_hour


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


def _interpolate_rate(
    points: tuple[ToxicityPoint, ...],
    cutoff_hours: float,
    quantile: str = "median",
) -> float | None:
    """Log-tau interpolation over one measured curve, clamped at both edges."""
    if not math.isfinite(cutoff_hours) or cutoff_hours <= 0.0 or not points:
        return None
    ordered = sorted(points, key=lambda point: point.tau_high_hours)
    if cutoff_hours <= ordered[0].tau_high_hours:
        return _point_rate(ordered[0], quantile)
    if cutoff_hours >= ordered[-1].tau_high_hours:
        return _point_rate(ordered[-1], quantile)
    for left, right in zip(ordered, ordered[1:]):
        if left.tau_high_hours <= cutoff_hours <= right.tau_high_hours:
            span = math.log(right.tau_high_hours / left.tau_high_hours)
            left_rate = _point_rate(left, quantile)
            if span <= 0.0:
                return left_rate
            weight = math.log(cutoff_hours / left.tau_high_hours) / span
            return left_rate + weight * (_point_rate(right, quantile) - left_rate)
    return None


@dataclass(frozen=True)
class ExitCalibration:
    """Parsed calibration artifact: the pooled curve plus provenance.

    ``category_curves`` holds the per-category term structures built only from
    buckets whose measured cohort is at least the artifact's
    ``minimum_cohort_markets``.  A thin bucket (fewer measured markets) is not
    a category property, so it is excluded: the curve falls back to the pooled
    curve and logs the fallback once.  A category absent from the mapping is
    unknown (an older artifact or a name outside the calibration) and also uses
    the pooled curve.
    """

    points: tuple[ToxicityPoint, ...]
    measured_ts: str | None
    n_markets: int
    months_covered: tuple[str, ...]
    category_variances: dict[str, tuple[VariancePoint, ...]] = field(default_factory=dict)
    category_curves: dict[str, tuple[ToxicityPoint, ...]] = field(default_factory=dict)
    minimum_cohort_markets: int = DEFAULT_MIN_COHORT_MARKETS

    def rate_at(
        self,
        cutoff_hours: float,
        category: str | None = None,
        *,
        quantile: str = "median",
    ) -> float | None:
        """Measured loss rate at ``cutoff_hours``, log-interpolated.

        The buckets are geometric in tau (7d -> 48h -> 24h -> 12h -> 4h -> 1h),
        so the interpolation between two measured edges is linear in
        ``log(tau)``.  Outside the measured range the nearest edge is held: the
        curve is never extrapolated into a toxicity that was not observed.

        ``quantile="median"`` (the default) is the historical point estimate;
        ``quantile="p95"`` is the conservative cross-market tail rate the exit
        gate prices a single fill with.  A bucket measured without a p95 falls
        back to its median, so an older artifact never gains an invented
        multiplier.

        With ``category`` the market's measured category curve is used when it
        has at least one non-thin bucket.  ``None``, an unknown category, or a
        category whose every bucket is thin falls back to the pooled curve; the
        thin fallback is logged once per category.
        """
        if quantile not in ("median", "p95"):
            raise ValueError(f"quantile must be 'median' or 'p95', got {quantile!r}")
        if category is not None:
            name = str(category)
            points = self.category_curves.get(name)
            if points:
                return _interpolate_rate(points, cutoff_hours, quantile)
            if name in self.category_curves and name not in _THIN_FALLBACK_LOGGED:
                _THIN_FALLBACK_LOGGED.add(name)
                log.warning(
                    f"schedule category {name!r} has no bucket with a measured "
                    f"cohort of at least {self.minimum_cohort_markets} markets; "
                    "falling back to the pooled toxicity curve"
                )
        return _interpolate_rate(self.points, cutoff_hours, quantile)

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


def _p95_rate(raw: Any, target: Path, context: str) -> float | None:
    """Optional measured p95 rate: absent is fine, malformed is an error."""
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"exit calibration {target} {context} has a non-numeric p95 rate: {raw!r}"
        ) from exc
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(
            f"exit calibration {target} {context} p95 rate out of range: {value!r}"
        )
    return value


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
    from polymarketbot.strategy.reward.artifact_freshness import artifact_age_s

    age = artifact_age_s(target)
    if age is not None and age > 604800.0:
        logger.warning(
            f"exit calibration {target} is stale ({age / 86400.0:.1f}d old); "
            "treating as unmeasured - run polymarketbot.tools.measurement_daemon"
        )
        return None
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
        points.append(
            ToxicityPoint(
                tau,
                rate,
                loss_rate_p95_per_usd_hour=_p95_rate(
                    row.get("loss_rate_p95_per_usd_hour"), target, "curve row"
                ),
            )
        )
    points.sort(key=lambda point: point.tau_high_hours)
    months = payload.get("months_covered") or []
    definition = payload.get("definition")
    minimum_cohort = DEFAULT_MIN_COHORT_MARKETS
    if isinstance(definition, dict):
        raw_cohort = definition.get("minimum_cohort_markets")
        if raw_cohort is not None:
            try:
                parsed_cohort = int(raw_cohort)
            except (TypeError, ValueError):
                parsed_cohort = minimum_cohort
            if parsed_cohort >= 1:
                minimum_cohort = parsed_cohort
    category_variances: dict[str, tuple[VariancePoint, ...]] = {}
    category_curves: dict[str, tuple[ToxicityPoint, ...]] = {}
    raw_categories = payload.get("categories")
    if isinstance(raw_categories, dict):
        for name, row in raw_categories.items():
            if not isinstance(row, dict):
                continue
            raw_buckets = row.get("buckets")
            if not isinstance(raw_buckets, list):
                continue
            parsed: list[VariancePoint] = []
            measured_rates: list[ToxicityPoint] = []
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
                raw_n_rates = bucket.get("n_rates")
                try:
                    n_rates = int(raw_n_rates) if raw_n_rates is not None else None
                except (TypeError, ValueError):
                    n_rates = None
                raw_thin = bucket.get("thin")
                if isinstance(raw_thin, bool):
                    thin = raw_thin
                elif n_rates is not None:
                    thin = n_rates < minimum_cohort
                else:
                    # Pre-thin artifacts carry no cohort size; keep their
                    # measured buckets rather than rejecting the artifact.
                    thin = None
                raw_rate = bucket.get("loss_rate_per_usd_hour")
                if raw_rate is not None:
                    try:
                        rate = float(raw_rate)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(
                            f"exit calibration {target} category {name!r} bucket "
                            f"{bucket.get('label')!r} has a non-numeric loss rate: {raw_rate!r}"
                        ) from exc
                    if not (math.isfinite(rate) and rate >= 0.0):
                        raise ValueError(
                            f"exit calibration {target} category {name!r} bucket "
                            f"{bucket.get('label')!r} loss rate out of range: {rate!r}"
                        )
                    # Thin buckets cannot set a category property; they are
                    # dropped so the category curve never prices a one-market
                    # print as if it were the cohort's rate.
                    if thin is not True:
                        measured_rates.append(
                            ToxicityPoint(
                                tau_high,
                                rate,
                                n_rates,
                                thin,
                                _p95_rate(
                                    bucket.get("loss_rate_p95_per_usd_hour"),
                                    target,
                                    f"category {name!r} bucket {bucket.get('label')!r}",
                                ),
                            )
                        )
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
            # A known category is always keyed, even when every bucket was
            # thin: ``rate_at`` logs and uses the pooled curve instead of
            # treating a one-market print as the category's rate.
            category_curves[str(name)] = tuple(
                sorted(measured_rates, key=lambda point: point.tau_high_hours)
            )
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
        category_curves=category_curves,
        minimum_cohort_markets=minimum_cohort,
    )
    _CACHE[key] = calibration
    return calibration


def expected_hourly_adverse_usd(
    *,
    mid: float,
    tau_hours: float,
    class_cutoff_hours: float | None,
    position_notional_usd: float,
    category: str | None = None,
    quantile: str = "p95",
) -> float | None:
    """Bernoulli-scaled hourly adverse cost at the current tau, in USD.

    ``class_cutoff_hours`` is the measured per-category cutoff; ``None`` (a
    category with no bucket above the reward yield) returns ``None`` rather
    than substituting a default.  It also gates the component: the caller must
    not price a market outside the toxic pre-resolution window.  Inside the
    window the rate is read at the **current** ``tau_hours``, not at the
    cutoff, because the term structure is the market's hazard now.

    ``quantile`` selects the curve: the conservative ``p95`` (default) prices a
    single fill's tail; ``median`` is the historical point estimate.  A bucket
    measured without a p95 falls back to its median.

    ``category`` selects the measured per-category curve when it has a
    non-thin bucket; ``None``, an unknown category or an all-thin category
    falls back to the pooled curve (logged once for the thin case).  The
    effective rate is clipped at ``1 / tau`` so the loss over the remaining
    window cannot exceed the notional.  ``mid`` must be strictly inside
    ``(0, 1)`` and ``tau_hours`` positive; a flat position costs zero.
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
    rate = calibration.rate_at(tau, category=category, quantile=quantile)
    if rate is None:
        return None
    # Economic bound applied to the actual remaining window: a binary position
    # cannot lose more than its notional before resolution, so its average
    # hourly loss is at most ``1 / tau``.  This is the same identity the
    # builder winsorizes each bucket at; it also covers a rate clamped from a
    # nearer bucket when the query is farther out.
    rate = min(rate, 1.0 / tau)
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
                "loss_rate_p95_per_usd_hour": point.loss_rate_p95_per_usd_hour,
            }
            for point in calibration.points
        ],
        "category_curves": {
            name: [
                {
                    "tau_high_hours": point.tau_high_hours,
                    "loss_rate_per_usd_hour": point.loss_rate_per_usd_hour,
                    "loss_rate_p95_per_usd_hour": point.loss_rate_p95_per_usd_hour,
                }
                for point in points
            ]
            for name, points in calibration.category_curves.items()
        },
    }
