"""Hourly adverse-selection loss for deadline / first-passage markets (bucket C).

Payoff archetype: "Will X happen by T?" - a single jump at a random arrival
time, not a diffusive path.  The gate prices the jump intensity implied by the
market's own probability rather than fitting a volatility surface.

Derivation
----------
Let ``P`` be the market-implied probability that the event happens before the
deadline and ``tau_hours`` the time remaining.  Under a constant-hazard
(exponential) arrival time:

    P = 1 - exp(-lambda * tau)          =>  lambda = -ln(1 - P) / tau

with ``lambda`` in arrivals per hour.

The maker is adversely selected into the jump: when the event arrives, the
side the maker is filled on reprices to its adverse resolution value, a move of
``1 - P`` dollars per dollar of payout exposure held at the mark.  Informed
flow takes the resting quote just before the arrival at intensity
``lambda``, so the expected adverse cost per hour is::

    loss_usd_per_hour = position_notional_usd * lambda * (1 - P)

The assumptions are explicit and measured only through ``P``:

1. The arrival is memoryless over the remaining window; no scheduled timing
   information is used (scheduled catalysts are bucket B, with their own
   empirically fitted term structure).
2. Inventory is short the jump's favourable direction - the standard adverse
   selection of a two-sided maker: the winning side is lifted away and the
   maker keeps the losing side, whose mark moves ``1 - P`` per dollar from the
   current probability to the adverse resolution value.
3. The quote is assumed able to be filled at the touch immediately before the
   jump; fill-probability and flatten-latency effects are handled by the
   kernel's lead-time gate, not double-counted here.
4. ``position_notional_usd`` is payout exposure marked at ``P`` (dollars at
   risk), so no extra division by ``P`` is applied.

The loss peaks at ``P = 1 - 1/e`` (about 0.632) and collapses at both tails:
``P -> 0`` because arrivals become rare, ``P -> 1`` because the remaining
adverse move vanishes.  That is why a 0.90 market can be farmed much closer to
resolution than a 0.50 market at the same ``tau``.

Degenerate inputs return ``None`` rather than a fabricated estimate; the kernel
turns ``None`` into a conservative exit.
"""

from __future__ import annotations

import math


def expected_hourly_adverse_usd(
    *,
    mid: float,
    tau_hours: float,
    position_notional_usd: float,
) -> float | None:
    """Expected adverse-selection cost per hour, in USD.

    ``mid`` is the market-implied probability of YES (must be strictly inside
    ``(0, 1)``); ``tau_hours`` must be positive.  Returns ``None`` when an
    input is non-finite or the formula is undefined (resolved, certain, or
    outside the probability support), and ``0.0`` for a flat position.
    """
    if mid is None or tau_hours is None or position_notional_usd is None:
        return None
    p = float(mid)
    tau = float(tau_hours)
    notional = float(position_notional_usd)
    if not (math.isfinite(p) and math.isfinite(tau) and math.isfinite(notional)):
        return None
    if not 0.0 < p < 1.0:
        return None
    if tau <= 0.0:
        return None
    if notional < 0.0:
        return None
    if notional == 0.0:
        return 0.0
    hazard_per_hour = -math.log1p(-p) / tau
    return notional * hazard_per_hour * (1.0 - p)


def jump_variance_per_hour(*, mid: float | None, tau_hours: float | None) -> float | None:
    """Contract-price variance per hour implied by the first-passage hazard.

    Under the same constant-hazard arrival used by
    :func:`expected_hourly_adverse_usd`, the contract sits at ``P`` and jumps to
    the adverse resolution value when the event arrives, a move of ``1 - P``.
    A Poisson arrival with intensity ``lambda = -ln(1-P) / tau`` produces the
    variance rate of that compound jump::

        var_per_hour = lambda * (1 - P)^2

    (the jump's second moment; its mean rate is ``lambda * (1 - P)``, which is
    exactly the adverse loss per dollar).  The assumption is that the price
    path is the marked probability plus this single jump - no continuous
    diffusion is added, because the archetype is a discrete event whose only
    measured intensity is the market-implied arrival rate.

    Returns ``None`` outside the formula's domain (``P`` not strictly inside
    ``(0, 1)``, non-positive ``tau``, non-finite input), never a fabricated
    zero.
    """
    if mid is None or tau_hours is None:
        return None
    p = float(mid)
    tau = float(tau_hours)
    if not (math.isfinite(p) and math.isfinite(tau)):
        return None
    if not 0.0 < p < 1.0 or tau <= 0.0:
        return None
    hazard_per_hour = -math.log1p(-p) / tau
    variance = hazard_per_hour * (1.0 - p) * (1.0 - p)
    if not math.isfinite(variance) or variance <= 0.0:
        return None
    return float(variance)
