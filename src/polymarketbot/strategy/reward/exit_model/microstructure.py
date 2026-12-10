"""Live microstructure circuit breakers for the reward-harvester exit gate.

The bucket models (deadline/binary/schedule) answer "how much adverse-selection
loss is the current inventory exposed to per hour?".  Those models use the
market's *contract* state (price, time, vol).  They cannot see liquidity
disappearing underneath the quote.  This module supplies the three overrides
that fire on live order-book conditions, regardless of payoff archetype:

1. ``kyle_lambda_spike`` - measured Kyle lambda (|dmid| per dollar of signed
   flow) has risen above its own measured baseline.  The bucket models assume
   the historical price-impact coefficient; a live lambda above that baseline
   means the same inventory now absorbs more adverse price movement per unit
   of flow.

2. ``spread_expansion`` - the quoted spread has widened relative to its
   measured baseline.  A widening spread is the book's own volatility /
   toxicity posting; the reward accrual per fill does not rise proportionally,
   so the loss-to-yield ratio deteriorates.

3. ``pool_share_spike`` - our share of the reward pool has risen while our
   capital has not.  The caller passes the share expected at the current
   capital as ``pool_share_baseline``; a live share above it therefore reflects
   competing liquidity being pulled, not our own size increasing.  Remaining
   alone in a pool means quoting into the flow that made the others leave.

All three are *ratios against a measured baseline supplied by the caller*;
this module performs no I/O and holds no thresholds of its own.  ``thresholds``
carries the high-quantile ratio cut-offs measured for this exit model (the
``data/derived/kyle_fit`` flow/impact rows and the exit calibration job); the
legacy ``risk_calibration.json`` is not a source.  A breaker whose threshold
(or whose live/baseline inputs) is unavailable is skipped, and the function
returns ``None`` rather than guessing a constant; the exit kernel then treats
the override as silent, never as a fabricated trigger.

The breaker cut-off is the **p99** ratio, not the p95: a p95 cut-off fires on
one normal window in twenty.  The measured *tail* those breakers protect
against is reported separately as a **CVaR95** expected shortfall.  A caller
must not substitute a p95 ratio or a sample maximum for either; the constants
below name the required estimators.

Deterministic evaluation order: kyle lambda, spread, pool share.  At most one
reason is returned so an override cannot flicker between signals when two fire
on the same sample.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

KYLE_LAMBDA_SPIKE = "kyle_lambda_spike"
SPREAD_EXPANSION = "spread_expansion"
POOL_SHARE_SPIKE = "pool_share_spike"

#: Breaker ratios are the 99th percentile of the live/baseline distribution.
BREAKER_RATIO_QUANTILE = 0.99
#: The tail bound reported alongside them is the 95 % conditional expectation.
TAIL_ESTIMATOR = "cvar95"

@dataclass(frozen=True)
class MicrostructureThresholds:
    """Measured ratio cut-offs for the live circuit breakers.

    Every field is a ratio of the live value to the caller's measured baseline,
    set to the **p99** of that ratio's historical distribution
    (``BREAKER_RATIO_QUANTILE``) over the calibration window.  ``None`` means
    the calibration did not produce that breaker's distribution; the breaker is
    then unavailable instead of falling back to a default.  A p95 ratio is not
    a spike cut and must not be passed here.
    """

    kyle_lambda_ratio: float | None = None
    spread_expansion_ratio: float | None = None
    pool_share_ratio: float | None = None


def _clean_threshold(value: object) -> float | None:
    """Return a usable positive threshold, else ``None``.

    A zero/negative cut-off cannot be "above a measured baseline": a trigger
    would fire at ratio 0, so such a value is treated as unavailable.
    """
    if value is None:
        return None
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        return None
    return threshold if threshold > 0.0 else None


def _threshold(
    thresholds: MicrostructureThresholds | Mapping[str, object] | None,
    key: str,
) -> float | None:
    if thresholds is None:
        return None
    if isinstance(thresholds, Mapping):
        return _clean_threshold(thresholds.get(key))
    return _clean_threshold(getattr(thresholds, key, None))


def _ratio(value: float | None, baseline: float | None) -> float | None:
    """Live/baseline ratio; ``None`` when either side is unusable.

    A non-positive baseline makes the ratio meaningless (no scale to compare
    against), so it is treated as missing data rather than as an infinite
    signal.
    """
    if value is None or baseline is None:
        return None
    try:
        live = float(value)
        base = float(baseline)
    except (TypeError, ValueError):
        return None
    if base <= 0.0 or live < 0.0:
        return None
    return live / base


def override_reason(
    *,
    kyle_lambda: float | None,
    kyle_baseline: float | None,
    spread_cents: float | None,
    spread_baseline_cents: float | None,
    pool_share: float | None,
    pool_share_baseline: float | None,
    thresholds: MicrostructureThresholds | Mapping[str, object] | None = None,
) -> str | None:
    """Return the first live circuit-breaker reason that fires, else ``None``.

    Parameters are all optional: a missing live reading, a missing baseline, or
    a missing measured threshold simply disables the corresponding breaker.
    ``thresholds`` is supplied by integration from calibration (a dataclass or
    a mapping keyed by the field names); this module never invents a cut-off.

    Each breaker fires only when ``live / baseline`` is *strictly greater* than
    its measured threshold; equality is not a spike.
    """
    candidates = (
        (
            KYLE_LAMBDA_SPIKE,
            _ratio(kyle_lambda, kyle_baseline),
            _threshold(thresholds, "kyle_lambda_ratio"),
        ),
        (
            SPREAD_EXPANSION,
            _ratio(spread_cents, spread_baseline_cents),
            _threshold(thresholds, "spread_expansion_ratio"),
        ),
        (
            POOL_SHARE_SPIKE,
            _ratio(pool_share, pool_share_baseline),
            _threshold(thresholds, "pool_share_ratio"),
        ),
    )
    for reason, ratio, threshold in candidates:
        if ratio is None or threshold is None:
            continue
        if ratio > threshold:
            return reason
    return None
