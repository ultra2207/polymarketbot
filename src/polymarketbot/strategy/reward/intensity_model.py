"""Pooled (empirical-Bayes) fill-intensity model.

Why it exists: a per-market 24 h fill count cannot be estimated from that
market's own tape alone - at ~0.4 fills/day a +/-20% interval needs ~240 days.
The model pools every market-day, learns how the fillable-print rate depends on
market covariates, and then updates each market's prior with its own observed
counts. The result is a per-market posterior mean and a negative-binomial
predictive interval for the next 24 hours.

The statistical model
---------------------
For a market ``i`` with exposure ``d_i`` days and observed fillable prints
``F_i`` (a print at the touch with size at least the reward flow):

    lambda_i ~ Gamma(shape=alpha, rate=alpha / mu_i)        (prior)
    F_i | lambda_i ~ Poisson(lambda_i * d_i)                (counts)
    => F_i ~ NegBin2(size=alpha, mean=mu_i * d_i)           (marginal)
    log(mu_i) = x_i . beta

``alpha`` is the overdispersion: large alpha -> Poisson; small alpha -> the
market's own count dominates the pooled prior. Fitting maximises the marginal
negative-binomial likelihood, so the prior is estimated, not chosen.

The posterior is conjugate:

    lambda_i | F_i ~ Gamma(alpha + F_i, alpha / mu_i + d_i)

and the one-day-ahead predictive is

    F_next ~ NegBin(size=alpha + F_i, prob=(alpha/mu_i + d_i)/(alpha/mu_i + d_i + 1))

whose 95 % quantiles are the prediction interval. Nothing here is a constant:
``beta`` and ``alpha`` come from the fit, ``mu_i`` from the market's covariates,
and the interval from the posterior.

Covariates are market-level summaries measured over the same tape: print rate,
mean print size, tick, time to resolution, Bernoulli variance 4P(1-P), price
volatility and category. Book-dependent covariates (queue position, depth at
the touch, our order size) are deliberately absent until the continuous book
tape has enough history; when they exist they enter the same design matrix.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats

#: Feature vector description; the tool builds rows in this order.
FEATURES: tuple[str, ...] = (
    "log1p_prints_per_day",
    "log1p_mean_print_size",
    "tick",
    "log1p_days_left",
    "bernoulli_variance",
    "log1p_price_vol",
    "cat_earnings",
    "cat_macro",
    "cat_politics",
    "cat_sports",
    "cat_crypto",
)

#: Minimum observable exposure (days) for a zero-fillable market to count as
#: *measured* zero volume rather than insufficient data. One week spans the
#: full hour-of-week cycle. At the 2026-12-11 backfill the zero-fillable
#: markets' honest exposures (listing..window end, capped) had median 9.3d
#: (p25 3.7d, p75 18.7d), so 7d classifies ~60% as measured instead of
#: leaving the long tail prior-driven; the rule-of-three upper bound there
#: is 3/7 ~= 0.43 fills/day, still a meaningful price.
ZERO_VOLUME_MIN_EXPOSURE_DAYS = 7.0


def rule_of_three_upper(exposure_days: float) -> float:
    """95% upper bound on a Poisson rate/days after zero events (``3/n``)."""
    days = float(exposure_days)
    return 3.0 / days if days > 0.0 and math.isfinite(days) else math.inf


def classify_zero_fillable(
    observed_fillable: float, exposure_days: float, *, active: bool = True
) -> str:
    """Split a market's fillable history: measured zero vs insufficient data.

    Returns ``"has_fillable"`` when the market has any fillable print,
    ``"zero_volume_measured"`` when it was observable-and-active for at
    least :data:`ZERO_VOLUME_MIN_EXPOSURE_DAYS` with none, else
    ``"insufficient_data"`` (short exposure: a refusal downstream, never a
    prior-driven rate dressed up as a measurement).
    """
    if float(observed_fillable) > 0.0:
        return "has_fillable"
    if active and float(exposure_days) >= ZERO_VOLUME_MIN_EXPOSURE_DAYS:
        return "zero_volume_measured"
    return "insufficient_data"


@dataclass(frozen=True)
class IntensityModel:
    """Fitted pooled model: covariate coefficients and overdispersion."""

    beta: tuple[float, ...]
    alpha: float
    #: Measured day-level variance inflation (Pearson phi). The Gamma update
    #: assumes Poisson counts; bursty traffic carries less information than a
    #: Poisson count of the same size, so shape and rate are divided by phi.
    phi: float = 1.0
    feature_names: tuple[str, ...] = FEATURES
    fit: dict[str, Any] = field(default_factory=dict)

    def mu(self, x: np.ndarray) -> np.ndarray:
        """Prior mean fillable prints/day for each design row."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return np.exp(x @ np.asarray(self.beta, dtype=float))

    def posterior(
        self, x: np.ndarray | float, fills: float, days: float,
        horizon_days: float = 1.0,
    ) -> dict[str, float]:
        """Posterior mean and 95 % predictive interval over ``horizon_days``."""
        mu = float(
            np.atleast_1d(self.mu(np.asarray([x], dtype=float) if np.isscalar(x) else x))[0]
        )
        phi = max(float(self.phi), 1e-9)
        prior_rate = self.alpha / mu if mu > 0.0 else 0.0
        shape = (self.alpha + float(fills)) / phi
        rate = (prior_rate + float(days)) / phi
        rate_mean = shape / rate if rate > 0.0 else 0.0
        horizon = max(1e-9, float(horizon_days))
        prob = rate / (rate + horizon) if rate > 0.0 else 0.0
        lo = float(stats.nbinom.ppf(0.025, shape, prob)) if 0.0 < prob < 1.0 else 0.0
        hi = float(stats.nbinom.ppf(0.975, shape, prob)) if 0.0 < prob < 1.0 else math.inf
        return {"rate_mean": rate_mean, "mean": rate_mean * horizon, "lo": lo, "hi": hi,
                "mu": mu, "shape": shape, "rate": rate}


def _nb_loglik(params: np.ndarray, X: np.ndarray, y: np.ndarray, exposure: np.ndarray) -> float:
    beta = params[:-1]
    alpha = math.exp(params[-1])
    eta = np.clip(X @ beta, -30.0, 30.0)
    mu_d = np.exp(eta) * exposure
    size = np.full_like(mu_d, alpha)
    prob = size / (size + mu_d)
    return float(np.sum(stats.nbinom.logpmf(y, size, prob)))


def fit_model(
    X: np.ndarray, y: np.ndarray, exposure: np.ndarray, *, max_iter: int = 400
) -> IntensityModel:
    """Maximum-likelihood fit of the marginal negative-binomial (EB prior)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    exposure = np.asarray(exposure, dtype=float)
    if X.ndim != 2 or X.shape[0] != y.shape[0] or y.shape != exposure.shape:
        raise ValueError("design, counts and exposure must share rows")
    # Ridge-stabilised start: OLS on log counts where the count is positive.
    pos = y > 0
    beta0 = np.zeros(X.shape[1])
    if pos.sum() > X.shape[1]:
        beta0 = np.linalg.lstsq(X[pos], np.log(y[pos]), rcond=None)[0]
    start = np.concatenate([beta0, [math.log(1.0)]])

    def objective(p: np.ndarray) -> float:
        val = _nb_loglik(p, X, y, exposure)
        return -val if math.isfinite(val) else 1e18

    res = optimize.minimize(objective, start, method="L-BFGS-B", options={"maxiter": max_iter})
    beta = tuple(float(b) for b in res.x[:-1])
    alpha = float(math.exp(res.x[-1]))
    return IntensityModel(
        beta=beta,
        alpha=alpha,
        fit={
            "log_likelihood": float(-res.fun),
            "converged": bool(res.success),
            "iterations": int(res.nit),
            "markets": int(X.shape[0]),
        },
    )


def predictive_interval(
    model: IntensityModel,
    X: np.ndarray,
    fills: np.ndarray | float,
    days: np.ndarray | float,
    horizon_days: float = 1.0,
) -> dict[str, np.ndarray]:
    """Vectorised posterior mean and 95 % NB predictive quantiles.

    ``days`` is the exposure the counts were observed over; ``horizon_days`` is
    the period being predicted (1 = the next 24 h).
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    fills = np.broadcast_to(np.asarray(fills, dtype=float), X.shape[0])
    days = np.broadcast_to(np.asarray(days, dtype=float), X.shape[0])
    horizon = np.broadcast_to(
        np.asarray(horizon_days, dtype=float), X.shape[0]
    )
    horizon = np.maximum(horizon, 1e-9)
    mu = model.mu(X)
    phi = max(float(model.phi), 1e-9)
    prior_rate = np.divide(model.alpha, mu, out=np.zeros_like(mu), where=mu > 0.0)
    shape = (model.alpha + fills) / phi
    rate = (prior_rate + days) / phi
    rate_mean = np.divide(shape, rate, out=np.zeros_like(shape), where=rate > 0.0)
    prob = np.divide(rate, rate + horizon, out=np.zeros_like(rate), where=rate > 0.0)
    lo = stats.nbinom.ppf(0.025, shape, prob)
    hi = stats.nbinom.ppf(0.975, shape, prob)
    return {
        "mu": mu,
        "rate_mean": rate_mean,
        "mean": rate_mean * horizon,
        "lo": np.asarray(lo),
        "hi": np.asarray(hi),
    }


def coverage_report(
    model: IntensityModel,
    X: np.ndarray,
    y: np.ndarray,
    exposure: np.ndarray,
    horizon_days: np.ndarray | float = 1.0,
) -> dict[str, float]:
    """Held-out calibration: 95 % interval coverage and mean pinball loss."""
    pred = predictive_interval(model, X, y, exposure, horizon_days=horizon_days)
    lo = np.asarray(pred["lo"], dtype=float)
    hi = np.asarray(pred["hi"], dtype=float)
    y = np.asarray(y, dtype=float)
    inside = float(np.mean((y >= lo) & (y <= hi)))
    # Pinball (quantile) loss averaged over the two 95% bounds.
    def pinball(q: float, forecast: np.ndarray, actual: np.ndarray) -> float:
        diff = actual - forecast
        return float(np.mean(np.maximum(q * diff, (q - 1.0) * diff)))

    return {
        "n": float(len(y)),
        "coverage_95": inside,
        "pinball_lo": pinball(0.025, lo, y),
        "pinball_hi": pinball(0.975, hi, y),
        "mean_predicted": float(np.mean(pred["mean"])),
        "mean_observed": float(np.mean(y)),
        "mae": float(np.mean(np.abs(y - pred["mean"]))),
    }

def ratio_quantiles(
    ratios: np.ndarray, q: tuple[float, float] = (0.025, 0.975)
) -> dict[str, float]:
    """Empirical quantiles of the pooled one-day ratio F_day / mu_day.

    The negative-binomial shape cannot reproduce the observed burstiness
    (measured Pearson phi ~ 6.6: many zero days, occasional event spikes), so
    the prediction interval comes from the measured distribution of the daily
    count relative to its prior mean. The mean still comes from the model and
    the market's own counts; the interval is the measured ratio, applied to
    that mean. No distributional assumption is made about the burst process.
    """
    r = np.asarray(ratios, dtype=float)
    r = r[np.isfinite(r) & (r >= 0.0)]
    if r.size == 0:
        return {"q_lo": 0.0, "q_hi": math.inf, "n": 0.0}
    lo, hi = np.quantile(r, q)
    return {"q_lo": float(lo), "q_hi": float(hi), "n": float(r.size)}


def _epoch_seconds(ts: float | datetime) -> float:
    """Epoch seconds for a numeric timestamp or a datetime (naive = UTC)."""
    if isinstance(ts, datetime):
        aware = ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)
        return aware.timestamp()
    return float(ts)


def exposure_fraction(
    profile: list[list[float]] | np.ndarray,
    start_ts: float | datetime,
    end_ts: float | datetime,
) -> float:
    """Mean seasonality multiplier over ``[start_ts, end_ts)``.

    ``profile`` is a 7x24 hour-of-week profile (Monday=0, UTC hour) with
    overall mean 1.0, as written to ``hour_dow_profile.json``. The profile is
    integrated over the UTC hour buckets overlapping the window, partial
    hours weighted by their overlap, weeks tile for windows longer than
    seven days, and the integral is divided by the window length in hours.
    Expected fills in the window are therefore
    ``fills_day * (window_hours / 24) * exposure_fraction(...)``. A uniform
    profile (or any whole number of weeks) returns the profile mean - 1.0
    for a normalised profile. An empty or reversed window returns 0.0.
    Pure function: no I/O.
    """
    arr = np.asarray(profile, dtype=float)
    if arr.shape != (7, 24):
        raise ValueError(f"profile must be 7x24 (dow x hour), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("profile contains non-finite values")
    start = _epoch_seconds(start_ts)
    end = _epoch_seconds(end_ts)
    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError("window bounds must be finite")
    if end <= start:
        return 0.0
    total_hours = (end - start) / 3600.0
    week_mean = float(arr.mean())
    # Exact shortcuts: a constant profile, and any whole number of weeks
    # (the weekly profile tiles, so the integral is weeks * 168 * mean
    # regardless of where the window starts), both equal the mean exactly.
    if float(arr.min()) == float(arr.max()):
        return float(arr.flat[0])
    whole_weeks = round(total_hours / 168.0)
    if whole_weeks >= 1 and math.isclose(
        total_hours, whole_weeks * 168.0, rel_tol=0.0, abs_tol=1e-9
    ):
        return week_mean
    integral = 0.0
    hour_epoch = math.floor(start / 3600.0)
    while hour_epoch * 3600.0 < end:
        bucket_start = hour_epoch * 3600.0
        if bucket_start >= start and bucket_start + 604800.0 <= end:
            integral += 168.0 * week_mean
            hour_epoch += 168
            continue
        overlap_h = (min(bucket_start + 3600.0, end) - max(bucket_start, start)) / 3600.0
        if overlap_h > 0.0:
            # Epoch day 0 (1970-01-01) was a Thursday; Monday is 0 here.
            dow = (hour_epoch // 24 + 3) % 7
            integral += float(arr[dow, hour_epoch % 24]) * overlap_h
        hour_epoch += 1
    return integral / total_hours


_INTENSITY_PATH = (
    Path(__file__).resolve().parents[4] / "data" / "derived" / "market_fill_intensity.json"
)
_INTENSITY_CACHE: dict[str, dict[str, Any]] | None = None
_INTENSITY_CACHE_MTIME: float | None = None
_INTENSITY_MAX_AGE_S = 7200.0


def load_market_intensity(
    path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Per-market intensity rows from the fitted artifact.

    Empty when the artifact is missing or older than the daemon's refresh
    budget: a market without a fresh measured upper bound has no defensible
    fills/day and the pricer refuses it. The file is re-read when a refresh
    lands (mtime change) or after 5 minutes.
    """
    global _INTENSITY_CACHE, _INTENSITY_CACHE_MTIME
    target = Path(path) if path is not None else _INTENSITY_PATH
    try:
        mtime = target.stat().st_mtime
    except OSError:
        _INTENSITY_CACHE = {}
        _INTENSITY_CACHE_MTIME = None
        return {}
    if path is None and _INTENSITY_CACHE is not None and _INTENSITY_CACHE_MTIME == mtime:
        return _INTENSITY_CACHE
    from polymarketbot.strategy.reward.artifact_freshness import artifact_age_s

    if artifact_age_s(target) is None or float(artifact_age_s(target)) > _INTENSITY_MAX_AGE_S:
        _INTENSITY_CACHE = {}
        _INTENSITY_CACHE_MTIME = mtime
        return {}
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        rows = payload.get("markets") or {}
        table = {str(k): v for k, v in rows.items() if isinstance(v, dict)}
    except (OSError, ValueError):
        table = {}
    if path is None:
        _INTENSITY_CACHE = table
        _INTENSITY_CACHE_MTIME = mtime
    return table


def reset_intensity_cache() -> None:
    global _INTENSITY_CACHE, _INTENSITY_CACHE_MTIME
    _INTENSITY_CACHE = None
    _INTENSITY_CACHE_MTIME = None
