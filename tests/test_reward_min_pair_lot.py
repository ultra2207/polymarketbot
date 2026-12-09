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
    parse_candidates,
)
from polymarketbot.strategy.reward.quote_candidates import reward_candidates
from polymarketbot.strategy.sizing import derive_quote_size
from polymarketbot.strategy.venue.reads import Market

MIN_SIZE = 20.0


def _candidate(
    *,
    capital_per_share: float = 1.0,
    ask_yes: float | None = 0.50,
    ask_no: float | None = 0.50,
) -> dict:
    cand = {
        "condition_id": "0xpair",
        "question": "pair",
        "daily_pool": 500.0,
        "competing_score": 100.0,
        "max_spread": 4.0,
        "min_size": MIN_SIZE,
        "real_mid": 0.50,
        "spread_offset_cents": 1.0,
        "lot_price": 0.50,
        "capital_per_share": capital_per_share,
    }
    if ask_yes is not None:
        cand["best_ask_yes"] = ask_yes
    if ask_no is not None:
        cand["best_ask_no"] = ask_no
    return cand


def _solve(candidates: list[dict], bankroll: float):
    allocator = LiquidityRewardsAllocator(reserve_pct=0.0)
    return allocator.optimize_allocation_milp(
        candidates,
        bankroll_usd=bankroll,
        use_endogenous_reserve=False,
        floor_target=0.0,
        enforce_aggregate_floor=False,
    )


def test_min_pair_notional_uses_both_live_asks() -> None:
    floor, estimated = candidate_min_pair_notional(_candidate(ask_yes=0.48, ask_no=0.53))
    assert estimated is False
    assert floor == pytest.approx(MIN_SIZE * (0.48 + 0.53))


def test_min_pair_notional_falls_back_to_the_definitional_dollar() -> None:
    cand = _candidate()
    cand.pop("best_ask_yes")
    floor, estimated = candidate_min_pair_notional(cand)
    assert estimated is True
    assert floor == MIN_SIZE  # a binary pair redeems for exactly $1.00


def test_parse_sets_c_min_to_the_rewards_pair_lot() -> None:
    parsed, _ = parse_candidates([_candidate()], usable_capital=100.0, floor_target=0.0)
    assert len(parsed) == 1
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
    assert allocation.allocated_capital == pytest.approx(20.00)
    assert allocation.quote_size == 20.0
    assert allocation.quote_size == math.floor(allocation.quote_size)


def test_large_allocation_sizes_in_whole_shares_without_float_drift() -> None:
    # $1000 at a $0.50 combined pair cost is 2000 shares per leg, exactly -
    # no 1999.9999999 or 2000.0000001 leaking into the venue's size check.
    result = _solve([_candidate(capital_per_share=0.50, ask_yes=0.25, ask_no=0.25)], bankroll=1000.0)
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


def test_fallback_floor_refuses_and_accepts_at_the_same_dollar_threshold() -> None:
    # The live KKT path feeds candidates without per-leg asks; the definitional
    # $1.00 combined pair still makes $19.60 unquotable and $20.00 a 20-share lot.
    cand = _candidate(capital_per_share=0.97, ask_yes=None, ask_no=None)
    assert _solve([cand], bankroll=19.60).allocations == []
    result = _solve([_candidate(capital_per_share=0.97, ask_yes=None, ask_no=None)], bankroll=20.00)
    assert len(result.allocations) == 1
    allocation = result.allocations[0]
    assert allocation.allocated_capital == pytest.approx(20.00)
    assert allocation.quote_size == 20.0
    assert allocation.quote_size == math.floor(20.00 / 0.97 + 1e-9)


def test_quote_candidate_carries_the_measured_pair_lot() -> None:
    candidates = reward_candidates([_market()], _books(0.49, 0.51), [])
    assert len(candidates) == 1
    cand = candidates[0]
    assert cand["best_ask_yes"] == pytest.approx(0.51)
    assert cand["best_ask_no"] == pytest.approx(0.51)
    assert cand["min_pair_notional"] == pytest.approx(MIN_SIZE * 1.02)
    floor, estimated = candidate_min_pair_notional(cand)
    assert estimated is False
    assert floor == pytest.approx(cand["min_pair_notional"])
