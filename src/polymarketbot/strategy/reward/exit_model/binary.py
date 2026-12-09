"""Hourly adverse-selection loss for cash-or-nothing digitals (bucket A).

Payoff archetype: the contract pays 1 if a diffusive underlying finishes above
a strike ("Will BTC be above $100k on ...?").  The contract is therefore a
digital option; its price is bounded in probability space while its *price
sensitivity* is not, which is what this module prices.

Derivation
----------
Let ``S`` be the underlying, ``K`` the strike, ``sigma`` the annualised
underlying volatility and ``tau_years`` the time to resolution in years.  Under
geometric Brownian motion the risk-neutral probability of finishing above the
strike is the cash-or-nothing digital

    P(S_T > K) = Phi(d2),   d2 = (ln(S/K) + (r - sigma^2/2) tau) / (sigma sqrt(tau))

whose price sensitivity to the underlying is the binary delta

    dP/dS = phi(d2) / (S sigma sqrt(tau_years)).

That delta is in contract dollars per spot dollar.  The underlying's *hourly*
log-return standard deviation is ``sigma / sqrt(HOURS_PER_YEAR)`` (the annual
volatility diluted by time, never used as a per-hour number by itself), so the
dollar standard deviation of a one-hour spot move is
``S sigma / sqrt(HOURS_PER_YEAR)``.  Multiplying the two gives the digital's
hourly price standard deviation::

    sigma_contract_per_hour
        = [phi(d2) / (S sigma sqrt(tau_years))] * [S sigma / sqrt(HOURS_PER_YEAR)]
        = phi(d2) / sqrt(tau_years * HOURS_PER_YEAR)
        = phi(d2) / sqrt(tau_hours)

The annual volatility cancels exactly: what survives is the standard normal
density at ``d2`` compressed by the remaining time.  This is the "contract vol
explodes as tau -> 0 while the underlying vol is constant" term.  It is also
why the digital cannot be priced by multiplying the annual vol: at one hour to
resolution an at-the-money digital can move tens of cents while the underlying
moves a fraction of a percent.

The maker holds inventory through whichever direction the informed move takes,
so the expected adverse markout is the mean absolute move, not the signed mean
(which is zero under the risk-neutral drift)::

    E|Z| = sqrt(2/pi)   for Z ~ N(0, 1)

and the expected adverse-selection cost per hour is::

    loss_usd_per_hour
        = position_notional_usd * sqrt(2/pi) * phi(d2) / sqrt(tau_hours)

``position_notional_usd`` is the dollar payout exposure at the mark (the same
convention as :mod:`deadline`): a unit of exposure loses the contract-price
move in dollars, so no further division by the price is applied.

Risk shape
----------
``phi(d2)`` is maximal at ``d2 = 0``, i.e. at-the-money / ``P = 0.50``, and
decays symmetrically in both tails.  That reproduces the Bernoulli-variance
ordering the exit gate relies on (risk peaks near 0.50 and falls at 0.10/0.90);
at ``P = 0.10`` or ``0.90`` the hourly loss is 44% of its at-the-money value,
so a 0.90 market can be farmed closer to resolution than a coin flip.  It also
resolves the ``tau -> 0`` limit correctly: for a spot away from the strike,
``d2`` diverges and ``phi(d2) -> 0``, so a nearly-decided digital is calm;
only the at-the-money contract is explosive as time runs out.

Rate assumption
---------------
``r`` is the annual risk-free rate.  This repository documents no current rate
artifact (``configs/`` states risk appetite only), so ``r = 0`` is used.  At
horizons of hours to days the carry term is negligible against
``sigma sqrt(tau)`` (a 5% annual rate over one day is 0.014%, versus
percent-level volatility), and inventing a rate would fabricate an input.

Degenerate inputs ``(tau <= 0, S <= 0, K <= 0, sigma <= 0, mid outside (0, 1),
non-finite values)`` return ``None`` rather than a fabricated estimate; the
kernel turns ``None`` into a conservative exit.
"""

from __future__ import annotations

import math

HOURS_PER_YEAR: float = 365.0 * 24.0
"""Hours in a year, used only to dilute the annual volatility to an hourly one."""

RISK_FREE_RATE: float = 0.0
"""Annual carry term; no rate artifact exists in this repository (see module doc)."""

_MEAN_ABS_STANDARD_NORMAL: float = math.sqrt(2.0 / math.pi)
"""E|Z| for a standard normal Z: the expected magnitude of a one-sigma move."""

_INV_SQRT_TWO_PI: float = 1.0 / math.sqrt(2.0 * math.pi)


def _standard_normal_pdf(x: float) -> float:
    """Standard normal density ``phi(x)`` (the binary's spot sensitivity kernel)."""
    return math.exp(-0.5 * x * x) * _INV_SQRT_TWO_PI


def _d2(
    *,
    tau_hours: float | None,
    spot: float | None,
    strike: float | None,
    iv: float | None,
) -> tuple[float, float] | None:
    """``(d2, tau_hours)`` for the digital, or ``None`` outside the domain."""
    raw = (tau_hours, spot, strike, iv)
    if any(value is None for value in raw):
        return None
    tau, spot_price, strike_price, vol = (float(v) for v in raw)
    if not all(
        math.isfinite(value)
        for value in (tau, spot_price, strike_price, vol)
    ):
        return None
    if tau <= 0.0 or spot_price <= 0.0 or strike_price <= 0.0 or vol <= 0.0:
        return None
    tau_years = tau / HOURS_PER_YEAR
    vol_time = vol * math.sqrt(tau_years)
    if not math.isfinite(vol_time) or vol_time <= 0.0:
        return None
    d2 = (
        math.log(spot_price / strike_price)
        + (RISK_FREE_RATE - 0.5 * vol * vol) * tau_years
    ) / vol_time
    if not math.isfinite(d2):
        return None
    return float(d2), tau


def contract_sigma_hour(
    *,
    mid: float | None,
    tau_hours: float | None,
    spot: float | None,
    strike: float | None,
    iv: float | None,
) -> float | None:
    """Contract price standard deviation per hour: ``phi(d2) / sqrt(tau_hours)``.

    This is the surviving term of the digital's sensitivity after the
    underlying's annual volatility cancels (see the module derivation): the
    price of a cash-or-nothing contract has bounded support but unbounded
    sensitivity as ``tau -> 0``.  ``mid`` is validated to be a live contract
    probability and is not substituted for the model-implied probability.

    Returns ``None`` for missing/non-finite/degenerate inputs, never a
    fabricated zero.
    """
    if mid is None or any(value is None for value in (tau_hours, spot, strike, iv)):
        return None
    price = float(mid)
    if not math.isfinite(price) or not 0.0 < price < 1.0:
        return None
    solved = _d2(tau_hours=tau_hours, spot=spot, strike=strike, iv=iv)
    if solved is None:
        return None
    d2, tau = solved
    sigma = _standard_normal_pdf(d2) / math.sqrt(tau)
    if not math.isfinite(sigma) or sigma < 0.0:
        return None
    return float(sigma)


def expected_hourly_adverse_usd(
    *,
    mid: float | None,
    tau_hours: float | None,
    spot: float | None,
    strike: float | None,
    iv: float | None,
    position_notional_usd: float | None,
) -> float | None:
    """Expected adverse-selection cost per hour for a digital, in USD.

    ``mid`` is the market's contract price (the YES probability), required to
    be strictly inside ``(0, 1)``: a resolved contract has no live diffusive
    risk, and the kernel's resolution gate handles it.  ``tau_hours`` is the
    time to resolution in hours, ``spot``/``strike`` are the underlying level
    and the contract's strike, and ``iv`` is the annualised underlying
    volatility (fraction, not percent).  ``position_notional_usd`` is the
    dollar payout exposure at the mark.

    The digital's sensitivity is fully determined by ``(spot, strike, iv,
    tau_hours)``; ``mid`` cannot add information about a diffusive contract and
    is validated rather than substituted for the model-implied probability.

    Returns ``None`` when any input is missing, non-finite, or outside the
    formula's domain (including ``tau_hours <= 0`` and a resolved ``mid``);
    ``0.0`` for a flat position.  Degenerate but well-defined extremes (a
    nearly certain or nearly worthless digital) return their true near-zero
    loss rather than ``None``.
    """
    raw = (mid, tau_hours, spot, strike, iv, position_notional_usd)
    if any(value is None for value in raw):
        return None
    price, tau, spot_price, strike_price, vol, notional = (float(v) for v in raw)
    if not all(
        math.isfinite(value)
        for value in (price, tau, spot_price, strike_price, vol, notional)
    ):
        return None
    if not 0.0 < price < 1.0:
        return None
    if tau <= 0.0:
        return None
    if spot_price <= 0.0 or strike_price <= 0.0 or vol <= 0.0:
        return None
    if notional < 0.0:
        return None
    if notional == 0.0:
        return 0.0

    sigma = contract_sigma_hour(
        mid=price,
        tau_hours=tau,
        spot=spot_price,
        strike=strike_price,
        iv=vol,
    )
    if sigma is None:
        return None

    # Expected absolute move of a one-hour contract-price move, then dollar
    # exposure at the mark.
    loss = notional * _MEAN_ABS_STANDARD_NORMAL * sigma
    if not math.isfinite(loss):
        return None
    return float(loss)
