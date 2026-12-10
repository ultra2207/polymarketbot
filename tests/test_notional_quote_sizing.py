"""The venue minimum is a notional, so both legs quote at one share count."""

from __future__ import annotations

import pytest

from polymarketbot.live.supervisor.sizing import matched_pair_quote_size


def test_five_share_floor_clears_the_one_dollar_notional() -> None:
    size, cost = matched_pair_quote_size(
        configured_size=5.0,
        mid_price=0.50,
        spread_offset_cents=0.5,
        tick_size=0.01,
        min_order_usd=5.0,
    )
    # The CLOB floor is 5 shares AND $1.00/leg; at ~$0.49 a leg, 5 shares is
    # $2.45 per leg, so the share floor binds and the size stays 5.
    assert size == 5.0
    assert cost == 5.0


def test_skewed_market_sizes_the_cheap_leg_not_equal_dollars() -> None:
    # 0.30 / 0.70: the cheap leg is 0.29, needing $1/0.29 = 3.45 shares, below
    # the 5-share floor, so BOTH legs carry 5 shares. Equal dollars would be a
    # directional residual, not a pair.
    size, cost = matched_pair_quote_size(
        configured_size=5.0,
        mid_price=0.30,
        spread_offset_cents=0.5,
        tick_size=0.01,
        min_order_usd=5.0,
    )
    assert size == 5.0
    assert cost == pytest.approx(4.95)


def test_a_sub_five_cent_leg_raises_the_share_count_for_one_dollar() -> None:
    # $1 / 0.04 = 25 shares: the notional floor binds above the 5-share floor.
    size, cost = matched_pair_quote_size(
        configured_size=5.0,
        mid_price=0.05,
        spread_offset_cents=0.5,
        tick_size=0.01,
        min_order_usd=5.0,
    )
    # The 0.05 bid rounds down to 0.04 and the post-only step takes it to
    # 0.03, so $1 / 0.03 = 33.34 shares (0.01 grid).
    assert size == pytest.approx(33.34)
    assert cost == pytest.approx(32.6732, abs=1e-3)


def test_configured_size_above_the_floor_is_kept() -> None:
    size, cost = matched_pair_quote_size(
        configured_size=20.0,
        mid_price=0.50,
        spread_offset_cents=0.5,
        tick_size=0.01,
        min_order_usd=5.0,
    )
    assert size == 20.0
    assert cost == 20.0


def test_missing_venue_minimum_does_not_invent_one() -> None:
    size, _ = matched_pair_quote_size(
        configured_size=5.0,
        mid_price=0.50,
        spread_offset_cents=0.5,
        tick_size=0.01,
        min_order_usd=0.0,
    )
    assert size == 5.0
