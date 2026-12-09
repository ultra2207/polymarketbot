"""Deterministic, finance-derived exit gate for reward-market inventory.

The gate prices the marginal adverse-selection cost of holding a reward
position per hour and exits when it exceeds the marginal liquidity-reward
yield for the same hour.  No language model participates in the decision.

Bucket models are separate modules so each owner can land its own calibration:

* :mod:`deadline` - first-passage ("will X happen by T?") hazard loss.
* ``binary`` - cash-or-nothing digital on a diffusive underlying.
* ``schedule`` - scheduled discrete catalyst, empirical toxicity term
  structure.
* ``microstructure`` - live Kyle-lambda/spread/pool-share circuit breakers.

The kernel only knows the frozen inputs, the classification and generic
callables, so it imports no bucket module.
"""

from polymarketbot.strategy.reward.exit_model.kernel import (
    PayoffClass,
    classify_payoff,
    decide,
)
from polymarketbot.strategy.reward.exit_model.types import ExitDecision, MarketExitInputs

__all__ = [
    "ExitDecision",
    "MarketExitInputs",
    "PayoffClass",
    "classify_payoff",
    "decide",
]
