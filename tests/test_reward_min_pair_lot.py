"""The rewards minimum pair lot is an optimizer constraint, not a venue surprise.

``rewards_min_size`` is a share count per leg; funding a matched pair needs
``min_size x (best_ask_yes + best_ask_no)`` dollars. A slice below that cannot
be quoted, so the allocator refuses it before the quoter and sizes in whole
shares - never 19.68 shares that the venue suppresses.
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
) -> dict:
    cand = {
        "condition_id": "0xpair",
        "question": "pair",
        "daily_pool": 500.0,
        "competing_score": 100.0,
        "max_spread": 4.0,
        "min_size": MIN_SIZE,
        "real_mid": 0.50,
        "tick_size": 0.01,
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
        floor_target=0.0,
        enforce_aggregate_floor=False,
    )


def test_min_pair_notional_uses_the_measured_leg_prices() -> None:
    cand = _candidate(legs=_legs(0.48, 0.53))
    shares, notional, estimated = candidate_pair_lot(cand)
    assert estimated is False
    assert shares == 20
    assert notional == pytest.approx(MIN_SIZE * (0.48 + 0.53))
    assert candidate_min_pair_notional(cand) == pytest.approx((notional, False))


def test_min_pair_notional_derives_the_leg_prices_from_mid_and_offset() -> None:
    floor, estimated = candidate_min_pair_notional(_candidate())
    assert estimated is True
    # mid 0.50, one-cent distance: 0.49 + 0.49 per pair share.
    assert floor == pytest.approx(MIN_SIZE * 0.98)


def test_order_minimum_raises_the_integer_share_floor() -> None:
    # $5 per leg at a $0.23 cheap leg needs 22 whole shares, not 20.
    cand = _candidate(legs=_legs(0.23, 0.71), order_min_usd=5.0)
    shares, notional, _estimated = candidate_pair_lot(cand)
    assert shares == 22
    assert notional == pytest.approx(22 * (0.23 + 0.71))


def test_parse_sets_c_min_to_the_concrete_pair_lot() -> None:
    parsed, _ = parse_candidates(
        [_candidate(legs=_legs(0.49, 0.49))], usable_capital=100.0, floor_target=0.0
    )
    assert len(parsed) == 1
    # The pair lot ($19.60) and the activation lot at $1.00 pair capital ($20)
    # both bind; the optimizer takes the larger.
    assert parsed[0]["c_min"] == pytest.approx(MIN_SIZE)


def test_allocation_below_the_pair_lot_emits_no_slice() -> None:
    # $19.60 cannot fund 20 shares per leg at a $1.00 combined ask.
    result = _solve([_candidate()], bankroll=19.60)
    assert result.allocations == []
    assert result.total_allocated == 0.0


def test_allocation_at_the_pair_lot_emits_twenty_whole_shares() -> None:
    result = _solve([_candidate()], bankroll=20.00)
    assert len(result.allocations) == 1
    allocation = result.allocations[0]
    # The slice is now the integer notional it actually rests (20 x 0.98),
    # not the dollar level the solver granted inside it.
    assert allocation.allocated_capital == pytest.approx(20 * 0.98)
    assert allocation.quote_size == 20.0
    assert allocation.quote_size == math.floor(allocation.quote_size)


def test_large_allocation_sizes_in_whole_shares_without_float_drift() -> None:
    # $1000 at a $0.50 combined pair cost is 2000 shares per leg, exactly -
    # no 1999.9999999 or 2000.0000001 leaking into the venue's size check.
    result = _solve(
        [_candidate(capital_per_share=0.50, legs=_legs(0.25, 0.25))], bankroll=1000.0
    )
    assert len(result.allocations) == 1
    allocation = result.allocations[0]
    expected = math.floor(allocation.allocated_capital / 0.50 + 1e-9)
    assert allocation.quote_size == float(expected)
    assert float(allocation.quote_size).is_integer()
    assert allocation.quote_size == 2000.0


def test_derive_quote_size_refuses_sub_minimum_and_returns_whole_shares() -> None:
    # $19.60 cannot fund the venue's 20-share minimum pair: refuse, do not
    # hand the venue a sub-minimum size to suppress.
    assert derive_quote_size(initial_cash=19.60, mid_price=0.50, min_size=MIN_SIZE) == 0.0
    assert derive_quote_size(initial_cash=20.00, mid_price=0.50, min_size=MIN_SIZE) == 20.0
    assert derive_quote_size(initial_cash=1000.0, mid_price=0.50, min_size=MIN_SIZE) == 1000.0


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


def test_mid_derived_floor_refuses_below_the_lot_and_funds_at_it() -> None:
    # The live KKT path feeds candidates without per-leg prices; the measured
    # mid and quote distance give a $0.98 pair, so a 20-share lot is $19.60.
    cand = _candidate(capital_per_share=0.97)
    assert _solve([cand], bankroll=19.50).allocations == []
    result = _solve([_candidate(capital_per_share=0.97)], bankroll=19.60)
    assert len(result.allocations) == 1
    allocation = result.allocations[0]
    assert allocation.allocated_capital == pytest.approx(19.60)
    assert allocation.quote_size == 20.0


def test_quote_candidate_lot_uses_its_measured_legs() -> None:
    candidates = reward_candidates([_market()], _books(0.49, 0.51), [])
    assert len(candidates) == 1
    cand = candidates[0]
    shares, notional, estimated = candidate_pair_lot(cand)
    assert estimated is False  # the candidate carries both measured legs
    assert shares == 20
    # Both legs rest at min(bid + tick, ask - tick) = 0.50.
    assert notional == pytest.approx(20.0)
