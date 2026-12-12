"""Inventory-variance cost and risk-aversion maths, as pure functions.

The exit gate compares two hourly quantities:

* the expected adverse-selection loss of the resting inventory, priced by the
  payoff bucket (``binary`` / ``deadline`` / ``schedule``), and
* the inventory-variance penalty ``0.5 * gamma * sigma_p_hour^2 * q^2``.

``q`` is the held share count (one share pays $1), ``sigma_p_hour`` is the
contract price standard deviation per hour from the same payoff model, and
``gamma`` is the dollar risk-aversion coefficient.  With ``sigma`` in dollars
per share per sqrt(hour) (numerically the probability standard deviation,
because one share pays $1) and ``q`` in shares, the penalty is

    0.5 * (1/$) * (price^2/hour) * shares^2 = $/hour.

Risk aversion is not a free knob: :func:`gamma_per_usd_from_milp` inverts the
allocator's own marginal condition at the size it actually allocates,

    d(reward)/d(share) = gamma * sigma_p_hour^2 * q*      (at the optimum)

so ``gamma = marginal_reward_per_share / (sigma_p_hour^2 * q*)``.  The
marginal reward comes from the measured pool/competing-score/score-per-dollar
yield at the allocated capital (see ``polymarketbot.strategy.reward.marginal``
for the curve).  A missing reward, sigma or size is unidentifiable and returns
``None``; the caller then refuses the variance term rather than inventing a
coefficient.

That inversion is only identified **once**, at the measured allocation: it is
how ``data/derived/exit_gamma.json`` is derived.  Re-evaluating it at the
*decision* point, with the same held ``q`` and the same ``sigma_p_hour`` the
penalty is about to use, is an algebraic identity:

    0.5 * gamma * sigma^2 * q^2 = 0.5 * marginal * q

which removes the measured sigma from the decision entirely.  The decision
therefore uses a *measured constant* risk aversion (the persisted artifact, or
the labeled ``configs/risk.yaml`` appetite when the artifact is missing), so
the position's own current sigma stays in the variance term and a high-variance
market binds sooner.  :func:`gamma_per_usd_from_milp` defaults to the
``purpose="decision"`` policy and returns ``None`` for it, which makes the
caller fall through to the measured constant instead of fabricating a
sigma-free coefficient; artifact derivation passes ``purpose="artifact"``.

``risk_appetite_gamma_per_usd`` is the documented fallback: when the MILP
inversion is unidentifiable, the stated ``configs/risk.yaml`` appetite is
converted to a coefficient at the measured size, sigma and remaining life.
That is an explicit preference, not a measurement, and the caller labels it.
"""

from __future__ import annotations

import math


def inventory_variance_usd_per_hour(
    *,
    gamma_per_usd: float | None,
    sigma_p_hour: float | None,
    inventory_shares: float | None,
) -> float | None:
    """``0.5 * gamma * sigma^2 * q^2`` in USD per hour.

    A flat or short inventory (``q <= 0``) carries no variance: returns
    ``0.0`` without requiring ``gamma`` or ``sigma``.  A positive inventory
    with a missing, non-finite or non-positive coefficient returns ``None``
    so the kernel can fail safe; it never substitutes zero.
    """
    if inventory_shares is None:
        return None
    q = float(inventory_shares)
    if not math.isfinite(q):
        return None
    if q <= 0.0:
        return 0.0
    if sigma_p_hour is None:
        return None
    sigma = float(sigma_p_hour)
    if not math.isfinite(sigma) or sigma < 0.0:
        return None
    if sigma == 0.0:
        # A model-implied zero (e.g. an already-decided digital) is a measured
        # zero variance, not missing data; no coefficient is needed.
        return 0.0
    if gamma_per_usd is None:
        return None
    gamma = float(gamma_per_usd)
    if not math.isfinite(gamma) or gamma < 0.0:
        return None
    penalty = 0.5 * gamma * sigma * sigma * q * q
    if not math.isfinite(penalty):
        return None
    return float(penalty)


def gamma_per_usd_from_milp(
    *,
    marginal_reward_per_share_usd_hour: float | None,
    sigma_p_hour: float | None,
    inventory_shares: float | None,
    purpose: str = "decision",
) -> float | None:
    """Invert ``dR/dq = gamma * sigma^2 * q`` for the risk-aversion coefficient.

    ``marginal_reward_per_share_usd_hour`` is the allocator's marginal reward
    at the allocated size in USD per share per hour, ``sigma_p_hour`` the same
    payoff model's contract standard deviation per hour, and
    ``inventory_shares`` the allocated share count ``q*``.

    ``purpose="artifact"`` is the allocation-time derivation written to
    ``data/derived/exit_gamma.json``.  ``purpose="decision"`` (the default)
    returns ``None``: inverting at the decision's own held size and sigma is an
    identity that cancels sigma out of ``0.5*gamma*sigma^2*q^2``, so a decision
    must use the measured constant coefficient instead.

    Returns ``None`` when any input is missing or non-positive: the inversion
    is not identified, and zero/negative marginal reward does not pin down a
    positive risk-aversion coefficient.
    """
    if purpose not in ("artifact", "decision"):
        raise ValueError(f"purpose must be 'artifact' or 'decision', got {purpose!r}")
    if purpose == "decision":
        # See the module docstring: this is an identity, not a measured
        # coefficient. The caller must fall through to a measured constant.
        return None
    raw = (marginal_reward_per_share_usd_hour, sigma_p_hour, inventory_shares)
    if any(value is None for value in raw):
        return None
    marginal, sigma, shares = (float(value) for value in raw)
    if not all(math.isfinite(value) for value in (marginal, sigma, shares)):
        return None
    if marginal <= 0.0 or sigma <= 0.0 or shares <= 0.0:
        return None
    gamma = marginal / (sigma * sigma * shares)
    if not math.isfinite(gamma) or gamma <= 0.0:
        return None
    return float(gamma)


def marginal_reward_per_share_usd_hour(
    *,
    marginal_yield_per_dollar_day: float | None,
    capital_per_share: float | None,
) -> float | None:
    """Convert dR/dc (USD per USD per day) to dR/dq (USD per share per hour).

    ``capital_per_share`` is the capital one share commits (the allocator's
    ``capital_per_share``/pair cost, in USD per share), so
    ``dR/dq = dR/dc * capital_per_share`` and the hourly reward divides by 24
    hours per day.
    """
    if marginal_yield_per_dollar_day is None or capital_per_share is None:
        return None
    marginal, capital = float(marginal_yield_per_dollar_day), float(capital_per_share)
    if not (math.isfinite(marginal) and math.isfinite(capital)):
        return None
    if marginal <= 0.0 or capital <= 0.0:
        return None
    value = marginal * capital / 24.0
    return float(value) if math.isfinite(value) else None


def risk_appetite_gamma_per_usd(
    *,
    risk_appetite_usd: float | None,
    sigma_p_hour: float | None,
    inventory_shares: float | None,
    tau_hours: float | None,
) -> float | None:
    """Labeled preference fallback: spend the stated appetite over the horizon.

    The documented ``risk_appetite_usd`` is an absolute worst-case loss, not a
    measured coefficient.  Mapping it onto the variance model assumes the
    appetite is the total variance penalty over the remaining life::

        0.5 * gamma * sigma^2 * q^2 * tau_hours = risk_appetite_usd
        => gamma = 2 * risk_appetite_usd / (sigma^2 * q^2 * tau_hours)

    This is a preference, not a measurement; the caller must label it.  A
    missing or non-positive input returns ``None``.
    """
    raw = (risk_appetite_usd, sigma_p_hour, inventory_shares, tau_hours)
    if any(value is None for value in raw):
        return None
    appetite, sigma, shares, tau = (float(value) for value in raw)
    if not all(math.isfinite(value) for value in (appetite, sigma, shares, tau)):
        return None
    if appetite <= 0.0 or sigma <= 0.0 or shares <= 0.0 or tau <= 0.0:
        return None
    gamma = 2.0 * appetite / (sigma * sigma * shares * shares * tau)
    return float(gamma) if math.isfinite(gamma) and gamma > 0.0 else None


__all__ = [
    "gamma_per_usd_from_milp",
    "inventory_variance_usd_per_hour",
    "marginal_reward_per_share_usd_hour",
    "risk_appetite_gamma_per_usd",
]
