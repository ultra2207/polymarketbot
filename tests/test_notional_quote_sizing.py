"""The venue minimum is a notional, so both legs quote at one share count."""

from __future__ import annotations

import pytest

from polymarketbot.live.supervisor.sizing import (
    fit_pair_to_budget,
    matched_pair_quote_size,
    reward_bounded_pair_size,
)
from polymarketbot.strategy.sizing import FillPolicyRow, FillPolicyTable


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


def test_a_finer_scanner_tick_cannot_leave_the_lot_short() -> None:
    # The engine rounds every order to the 0.001 market tick and submits the
    # cheap leg at 0.0420. The scanner's 0.0001 tick modeled 0.0421, i.e.
    # 23.76 shares - one grid step below the venue floor 23.81 the engine
    # checks the order against.
    size, cost = matched_pair_quote_size(
        configured_size=23.76,
        mid_price=0.044,
        spread_offset_cents=0.1,
        tick_size=0.0001,
        min_order_usd=5.0,
    )
    assert size == 23.81
    assert cost == pytest.approx(23.81 * (0.043 + 0.955))


def test_a_cap_that_funds_only_the_sub_floor_count_refuses_the_slice() -> None:
    # $23.76 funds 23.76 shares at the 0.998 pair price, but the venue lot is
    # 23.81 shares and costs $23.762. There is no sub-floor quote: the slice
    # is refused rather than rest at a count the CLOB rejects.
    size, cost, cap = fit_pair_to_budget(
        pair_size=23.81,
        pair_cost=23.81 * 0.998,
        budget_usd=23.76,
        total_wallet_usd=23.76,
        min_floor_size=23.81,
        allow_resize=True,
    )
    assert (size, cost) == (0.0, 0.0)
    assert cap == pytest.approx(23.76)


def _fill_policy(p_fill: float) -> FillPolicyTable:
    return FillPolicyTable(
        horizon_s=400.0,
        scope="tick=0.001|band=4.5",
        rows=tuple(
            FillPolicyRow(
                ticks=k,
                p_fill=p_fill,
                p_fill_stderr=0.0,
                p_fill_ci_low=p_fill,
                p_fill_ci_high=p_fill,
                adverse_markout_cents=5.0,
                adverse_markout_stderr_cents=0.0,
                markout_fills=100,
                trials=1_000,
            )
            for k in range(46)
        ),
    )


def _reward_bound(pool: float, p_fill: float) -> tuple[float, str]:
    return reward_bounded_pair_size(
        mid_price=0.0442,
        max_spread_cents=4.5,
        spread_offset_cents=0.1,
        tick_size_cents=0.1,
        daily_reward_pool=pool,
        competing_score=1_400.0,
        maker_fee_usd_per_share=0.0,
        trades_per_min=2.0,
        fill_rows=_fill_policy(p_fill),
        min_floor_size=0.0,
    )


def test_reward_bound_is_lifted_to_the_venue_lot_when_it_still_pays() -> None:
    # The net-maximum is 23.78 shares; the cheap leg's venue lot is 23.81.
    # Resting the extra 0.03 shares still nets $15.86/day against $15.61 of
    # fill risk, so the cap is lifted instead of dropping the slot.
    cap, reason = _reward_bound(1_000.0, 0.060688)
    assert cap == 23.81
    assert "venue lot" in reason


def test_reward_bound_refuses_a_venue_lot_that_does_not_pay() -> None:
    # The net-maximum is ~3 shares; the venue lot's 23.81 shares would pay
    # $160/day of fill risk for a $159/day pool share. The slice is refused.
    cap, reason = _reward_bound(10_000.0, 0.624)
    assert cap == 0.0
    assert "venue lot" in reason
