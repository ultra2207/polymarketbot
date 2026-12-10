"""Order floors, reward lots and fractional share sizing.

Corrected contract (operator-verified):

* the CLOB order floor is **5 shares AND $1.00 notional per order** - the
  published ``orderMinSize`` of 5 is a share count, not $5;
* ``rewards_min_size`` is the reward campaign's scoring threshold in shares
  (typically 20-200) and is **not** an order floor;
* shares are fractional at 2 decimal places (12.34 valid, 12.345 not);
* the optimizer's unit is the reward-eligible lot, priced from the measured
  pair cost; the CLOB floor is the venue feasibility bound;
* no wallet-wide $1/day payout hurdle exists.
"""

from __future__ import annotations

import math

import pytest

from polymarketbot.strategy.reward.allocator import LiquidityRewardsAllocator
from polymarketbot.strategy.reward.allocator_candidates import (
    candidate_min_pair_notional,
    candidate_pair_lot,
    parse_candidates,
)
from polymarketbot.strategy.reward.quote_candidates import reward_candidates
from polymarketbot.strategy.sizing import derive_quote_size
from polymarketbot.strategy.venue.reads import Market

MIN_SIZE = 20.0


def _candidate(
    *,
    capital_per_share: float = 1.0,
    order_min_usd: float = 0.0,
    legs: list[dict] | None = None,
    min_size: float = MIN_SIZE,
    tick_size: float = 0.01,
) -> dict:
    cand = {
        "condition_id": "0xpair",
        "question": "pair",
        "daily_pool": 500.0,
        "competing_score": 100.0,
        "max_spread": 4.0,
        "min_size": min_size,
        "real_mid": 0.50,
        "tick_size": tick_size,
        "spread_offset_cents": 1.0,
        "lot_price": 0.50,
        "capital_per_share": capital_per_share,
    }
    if order_min_usd:
        cand["order_min_usd"] = order_min_usd
    if legs is not None:
        cand["legs"] = legs
    return cand


def _legs(yes_price: float, no_price: float) -> list[dict]:
    return [
        {"outcome": "YES", "price": yes_price},
        {"outcome": "NO", "price": no_price},
    ]


def _solve(candidates: list[dict], bankroll: float):
    allocator = LiquidityRewardsAllocator(reserve_pct=0.0)
    return allocator.optimize_allocation_milp(
        candidates,
        bankroll_usd=bankroll,
        use_endogenous_reserve=False,
    )


# ---------------------------------------------------------------------------
# The CLOB order floor: 5 shares AND $1.00 per leg
# ---------------------------------------------------------------------------


def test_pair_lot_is_the_clob_floor_not_the_reward_minimum() -> None:
    cand = _candidate(legs=_legs(0.48, 0.53))
    shares, notional, estimated = candidate_pair_lot(cand)
    assert estimated is False
    # 5 shares, not rewards_min_size (20).
    assert shares == pytest.approx(5.0)
    assert notional == pytest.approx(5.0 * (0.48 + 0.53))
    assert candidate_min_pair_notional(cand) == pytest.approx((notional, False))


def test_pair_lot_derives_legs_from_mid_and_offset_on_the_clob_floor() -> None:
    floor, estimated = candidate_min_pair_notional(_candidate())
    assert estimated is True
    # mid 0.50, one-cent distance: 0.49 + 0.49 per pair share, 5 shares.
    assert floor == pytest.approx(5.0 * 0.98)


def test_one_dollar_notional_sets_the_lot_on_a_cheap_leg() -> None:
    # A $0.05 leg needs 20 shares for $1.00; 20 > 5 so the notional binds.
    cand = _candidate(legs=_legs(0.05, 0.93), order_min_usd=5.0)
    shares, notional, _estimated = candidate_pair_lot(cand)
    assert shares == pytest.approx(20.0)
    assert notional == pytest.approx(20.0 * (0.05 + 0.93))


def test_order_minimum_is_shares_and_never_raises_above_five() -> None:
    # order_min_usd carries the published 5 (shares). It cannot push the lot
    # above the $1 notional floor.
    cand = _candidate(legs=_legs(0.23, 0.71), order_min_usd=5.0)
    shares, _notional, _ = candidate_pair_lot(cand)
    assert shares == pytest.approx(5.0)


def test_rewards_min_size_does_not_raise_the_order_floor() -> None:
    low = candidate_pair_lot(_candidate(legs=_legs(0.50, 0.50), min_size=20.0))
    high = candidate_pair_lot(_candidate(legs=_legs(0.50, 0.50), min_size=200.0))
    assert low is not None and high is not None
    assert low[0] == pytest.approx(5.0)
    assert high[0] == pytest.approx(5.0)


def test_unusable_leg_price_falls_back_to_the_measured_mid() -> None:
    # Invalid measured legs are replaced by the mid-derived pair (estimated),
    # never by a zero-share floor.
    cand = _candidate(legs=_legs(0.0, 1.0))
    shares, notional, estimated = candidate_pair_lot(cand)
    assert estimated is True
    assert shares == pytest.approx(5.0)
    assert notional == pytest.approx(5.0 * 0.98)


def test_unusable_leg_and_mid_refuses_to_invent_a_lot() -> None:
    cand = _candidate(legs=_legs(0.0, 1.0))
    cand["real_mid"] = 0.0
    assert candidate_pair_lot(cand) is None


# ---------------------------------------------------------------------------
# The optimizer unit: the reward-eligible lot
# ---------------------------------------------------------------------------


def test_parse_prices_the_reward_lot_in_shares() -> None:
    # rewards_min_size = 20 shares; the measured pair is 0.49 + 0.49 = 0.98.
    parsed, _ = parse_candidates([_candidate(legs=_legs(0.49, 0.49))], usable_capital=100.0)
    assert len(parsed) == 1
    assert parsed[0]["c_min"] == pytest.approx(20.0 * 0.98)
    assert parsed[0]["c_reward"] == pytest.approx(20.0 * 0.98)


def test_allocation_below_the_reward_lot_emits_no_slice() -> None:
    result = _solve([_candidate()], bankroll=19.59)
    assert result.allocations == []
    assert result.total_allocated == 0.0


def test_allocation_at_the_reward_lot_emits_fractional_shares() -> None:
    result = _solve([_candidate()], bankroll=19.60)
    assert len(result.allocations) == 1
    allocation = result.allocations[0]
    assert allocation.allocated_capital == pytest.approx(19.60)
    assert allocation.quote_size == pytest.approx(20.0)
    assert allocation.quote_size == math.floor(allocation.quote_size * 100.0) / 100.0


def test_large_allocation_sizes_on_the_cent_grid_without_float_drift() -> None:
    result = _solve(
        [_candidate(capital_per_share=0.50, legs=_legs(0.25, 0.25))], bankroll=1000.0
    )
    assert len(result.allocations) == 1
    allocation = result.allocations[0]
    expected = math.floor(allocation.allocated_capital / 0.50 * 100.0 + 1e-6) / 100.0
    assert allocation.quote_size == pytest.approx(expected)
    assert allocation.quote_size == pytest.approx(2000.0)


# ---------------------------------------------------------------------------
# derive_quote_size: CLOB floor, 0.01 shares
# ---------------------------------------------------------------------------


def test_derive_quote_size_uses_the_clob_floor_and_the_cent_grid() -> None:
    # $4.90 cannot fund the 5-share CLOB floor at a $1 pair; $5.00 can.
    assert derive_quote_size(initial_cash=4.90, mid_price=0.50, min_size=MIN_SIZE) == 0.0
    assert derive_quote_size(initial_cash=5.00, mid_price=0.50, min_size=MIN_SIZE) == pytest.approx(5.0)
    # $19.60 is a legal (sub-reward) fractional quote, not a refusal.
    assert derive_quote_size(initial_cash=19.60, mid_price=0.50, min_size=MIN_SIZE) == pytest.approx(19.6)
    assert derive_quote_size(initial_cash=1000.0, mid_price=0.50, min_size=MIN_SIZE) == pytest.approx(1000.0)


# ---------------------------------------------------------------------------
# Live candidate path
# ---------------------------------------------------------------------------


def _market() -> Market:
    return Market(
        condition_id="0xPARITY",
        question="Parity market",
        outcomes=("Yes", "No"),
        token_ids=("TOK_YES", "TOK_NO"),
        tick=0.01,
        min_order=5.0,
        daily_reward=200.0,
        reward_max_spread_cents=5.0,
        reward_min_size=MIN_SIZE,
        fee_schedule=None,
        neg_risk=False,
        closed=False,
        uma_status="open",
    )


def _books(yes_bid: float, yes_ask: float) -> dict:
    return {
        "TOK_YES": {
            "bids": [{"price": str(yes_bid), "size": "100"}],
            "asks": [{"price": str(yes_ask), "size": "100"}],
        },
        "TOK_NO": {
            "bids": [{"price": str(round(1.0 - yes_ask, 2)), "size": "100"}],
            "asks": [{"price": str(round(1.0 - yes_bid, 2)), "size": "100"}],
        },
    }


def test_quote_candidate_lot_uses_its_measured_legs_at_the_clob_floor() -> None:
    candidates = reward_candidates([_market()], _books(0.49, 0.51), [])
    assert len(candidates) == 1
    cand = candidates[0]
    shares, notional, estimated = candidate_pair_lot(cand)
    assert estimated is False  # the candidate carries both measured legs
    assert shares == pytest.approx(5.0)
    # Both legs rest at min(bid + tick, ask - tick) = 0.50.
    assert notional == pytest.approx(5.0)
