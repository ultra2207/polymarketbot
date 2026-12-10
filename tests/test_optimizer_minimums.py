"""Venue minimums enter the optimizers as constraints, not post-hoc checks.

Corrected contract: the CLOB order floor is 5 shares AND $1.00 notional per
leg; ``rewards_min_size`` is a reward-scoring threshold, not an order floor;
shares are fractional at 2 decimals; the allocator's activation is the
reward-eligible lot priced from the measured pair cost.
"""

from __future__ import annotations

import pytest

from polymarketbot.strategy.reward.allocator_candidates import activation_lot_capital
from polymarketbot.strategy.sizing import derive_quote_size


def test_size_is_the_budget_target_above_the_clob_floor() -> None:
    size = derive_quote_size(
        initial_cash=1000.0,
        mid_price=0.50,
        min_size=0.0,
        reserve_pct=0.0,
        cycles_budget=100.0,
        order_min_usd=5.0,
    )
    # $10 budget target (1000 / 100) is above the 5-share floor.
    assert size == pytest.approx(10.0)


def test_skewed_market_does_not_raise_the_floor_from_a_usd_notional() -> None:
    size = derive_quote_size(
        initial_cash=1000.0,
        mid_price=0.30,
        min_size=0.0,
        reserve_pct=0.0,
        cycles_budget=100.0,
        order_min_usd=5.0,
    )
    # $1/0.30 = 3.33 shares, below 5: the floor stays 5; the budget target is 10.
    assert size == pytest.approx(10.0)


def test_rewards_min_size_is_not_an_order_floor() -> None:
    size = derive_quote_size(
        initial_cash=1000.0,
        mid_price=0.50,
        min_size=20.0,
        reserve_pct=0.0,
        cycles_budget=100.0,
        order_min_usd=5.0,
    )
    # rewards_min_size=20 only affects reward scoring; the order target is the
    # $10 budget.
    assert size == pytest.approx(10.0)


def test_unfundable_pair_returns_zero_not_a_sub_minimum_order() -> None:
    size = derive_quote_size(
        initial_cash=4.0,
        mid_price=0.50,
        min_size=0.0,
        reserve_pct=0.0,
        cycles_budget=100.0,
        order_min_usd=5.0,
    )
    # $4 cannot fund 5 shares at a $1 pair.
    assert size == 0.0


def test_activation_lot_is_the_clob_floor() -> None:
    # The venue floor is 5 shares; capital_per_share defaults to the $1 par.
    assert (
        activation_lot_capital(
            {"min_size": 20.0, "real_mid": 0.50, "lot_price": 0.49, "order_min_usd": 5.0}
        )
        == pytest.approx(5.0)
    )


def test_activation_lot_clears_one_dollar_on_the_cheap_leg() -> None:
    # A $0.05 cheap leg needs 20 shares for $1.00.
    assert (
        activation_lot_capital(
            {
                "min_size": 5.0,
                "real_mid": 0.05,
                "lot_price": 0.05,
                "order_min_usd": 5.0,
                "capital_per_share": 1.0,
            }
        )
        == pytest.approx(20.0)
    )
