"""Frozen inputs and outputs of the deterministic reward exit gate.

The exit gate replaces the language-model catalyst exit: timing is decided from
measured market state only.  Everything the gate may read arrives in
:class:`MarketExitInputs`; the gate itself performs no I/O, reads no clock and
mutates nothing.  ``now_ts`` and ``resolution_ts`` are epoch seconds so the
caller owns the clock.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MarketExitInputs:
    """One evaluation of the exit gate for one reward market.

    ``mid`` is the market-implied probability of the YES outcome (the contract
    price).  ``hourly_lr_yield_usd`` is the liquidity-reward accrual rate the
    position is currently earning; it is the breakeven the adverse-loss models
    are compared against.  ``position_notional_usd`` is the dollar exposure at
    risk at the mark, not the order size.

    ``time_to_flatten_s`` is the measured time to unwind the inventory at the
    current book; ``None`` means the caller has not measured it and the kernel
    must fail safe rather than assume it is fast.  ``class_cutoff_hours`` is the
    empirical toxicity cutoff fitted per catalyst category (bucket B) and is
    ignored by the other bucket models.
    """

    condition_id: str
    question: str
    resolution_ts: float
    now_ts: float
    mid: float
    hourly_lr_yield_usd: float
    position_notional_usd: float
    time_to_flatten_s: float | None = None
    tags: tuple[str, ...] = ()
    category: str = ""
    class_cutoff_hours: float | None = None
    underlying_spot: float | None = None
    underlying_strike: float | None = None
    underlying_iv: float | None = None
    #: ``True`` when spot, strike and IV were all enriched (the market is a
    #: price target on a diffusive underlying); ``False`` when only some are
    #: present (wording must not claim diffusive); ``None`` when the caller ran
    #: no enrichment at all (legacy wording-only classification).
    underlying_measured: bool | None = None
    kyle_lambda: float | None = None
    kyle_lambda_baseline: float | None = None
    spread_cents: float | None = None
    spread_baseline_cents: float | None = None
    pool_share: float | None = None
    pool_share_baseline: float | None = None

    # Inventory variance inputs.  ``inventory_shares`` is the *held* share
    # count (each share pays $1), not the planned quote.  ``sigma_p_hour`` is
    # the contract price standard deviation per hour from the matching payoff
    # model (binary/deadline/schedule); ``gamma_per_usd`` is the dollar
    # risk-aversion coefficient in 1/$.  Both stay ``None`` when unmeasured:
    # the kernel exits conservatively instead of assuming zero risk.
    inventory_shares: float = 0.0
    sigma_p_hour: float | None = None
    gamma_per_usd: float | None = None

    @property
    def tau_hours(self) -> float:
        """Hours until the resolution deadline, derived from the two epochs."""
        return (self.resolution_ts - self.now_ts) / 3600.0


@dataclass(frozen=True)
class ExitDecision:
    """The gate's verdict plus the numbers it was reached from.

    ``reason`` is a stable, greppable token: ``override:<name>``,
    ``past_resolution``, ``missing_time_to_flatten``,
    ``time_to_flatten_exceeds_resolution``, ``no_components``,
    ``missing_component_inputs``, ``missing_inventory_variance_inputs``,
    ``adverse_loss_exceeds_yield`` or ``below_breakeven``.  ``lead_seconds``
    is the flatten lead the verdict was gated on.  ``components`` carries the
    computed hourly loss per component, the adverse max, the inventory
    variance term, the total and the threshold for post-hoc analysis; it is
    diagnostics only.
    """

    exit: bool
    reason: str
    lead_seconds: float
    components: dict[str, float]
