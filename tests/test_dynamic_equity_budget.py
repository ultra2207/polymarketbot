"""Tests for dynamic percentage-based budget tracking, joint active/new KKT scaling,
mid-scan equity-shift interruption, and two-sided drawdown contraction."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from polymarketbot.fees import FeeSchedule
from polymarketbot.live.engine import RealMoneyTradingEngine
from polymarketbot.live.supervisor.context import Deps, RunContext
from polymarketbot.live.supervisor.loop import (
    _rebalance_single_engine_to_budget,
    sync_balances,
)
from polymarketbot.live.supervisor.portfolio import (
    MarketSlot,
    PortfolioCoordinator,
    rebalance_active_portfolio,
)
from polymarketbot.live.supervisor.sizing import sync_dynamic_sizing_cap
from polymarketbot.strategy.sizing import derive_quote_size


def _make_engine(tmp_path, cid: str, yes_tok: str, no_tok: str, cash: float) -> RealMoneyTradingEngine:
    return RealMoneyTradingEngine(
        condition_id=cid,
        asset_id_yes=yes_tok,
        asset_id_no=no_tok,
        initial_cash=cash,
        budget_pct=0.85,
        quote_size=max(5.0, cash / 2.0),
        spread_offset_cents=2.0,
        daily_reward_rate=100.0,
        rewards_max_spread_cents=4.0,
        rewards_min_size=5.0,
        auto_merge_threshold=10.0,
        db_path=tmp_path / f"{cid}.db",
        ledger_path=tmp_path / f"{cid}.json",
        dry_run=True,
        fee_schedule=FeeSchedule(rate=0.0, exponent=0.0, rebate_rate=0.0, source="test"),
    )


def _make_ctx(tmp_path, *, wallet: float = 1000.0, budget_pct: float = 0.85) -> RunContext:
    args = SimpleNamespace(
        max_budget=None,
        budget_pct=budget_pct,
        spread_offset=2.0,
        quote_size=None,
        reward_refresh_interval=60.0,
    )
    deps = Deps(
        credentials_cls=object,
        clob_cls=object,
        ctf_cls=object,
        feed_cls=object,
        engine_cls=RealMoneyTradingEngine,
        resolve_market_details=lambda *a, **k: {},
        derive_quote_size=derive_quote_size,
        optimize_spread_offset=lambda *a, **k: (2.0, None),
        cancel_attempts=3,
        cancel_backoff=0.1,
    )
    clob = SimpleNamespace(_mock_balance_usd=wallet, get_balance=lambda: {"available": wallet})
    return RunContext(
        args=args,
        deps=deps,
        dry_run=True,
        clob_client=clob,
        total_wallet=wallet,
        budget_pct=budget_pct,
        trading_bankroll=round(wallet * budget_pct, 2),
    )


def _slot(
    tmp_path,
    cid: str,
    yes_tok: str,
    no_tok: str,
    *,
    cap: float,
    daily_reward: float,
    comp_score: float,
    min_size: float = 10.0,
    mid: float = 0.50,
    order_min_usd: float = 5.0,
) -> MarketSlot:
    eng = _make_engine(tmp_path, cid, yes_tok, no_tok, cap)
    # Pair cost around 0.48 + 0.48 = 0.96 -> quote_sz ~ floor(cap / 0.96)
    quote_sz = float(int(cap / 0.96))
    eng.quote_size = quote_sz
    eng.daily_reward_rate = daily_reward
    eng.rewards_min_size = min_size
    mkt = {
        "condition_id": cid,
        "question": f"Market {cid}",
        "token_yes": yes_tok,
        "token_no": no_tok,
        "mid_price": mid,
        "tick_size": 0.01,
        "tick_size_cents": 1.0,
        "max_spread": 4.0,
        "min_size": min_size,
        "order_min_usd": order_min_usd,
        "daily_reward": daily_reward,
        "p_fill": 0.0,
        "stay_fraction": 1.0,
        "fill_yield_usd_per_usd_per_day": 0.0,
        "explicit_event_ts": 1_900_000_000.0,
        "explicit_event_source": "question_date",
    }
    return MarketSlot(
        market=mkt,
        engine=eng,
        allocated_capital_usd=cap,
        quote_sz=quote_sz,
        spread_off=2.0,
        comp_score=comp_score,
    )


def test_lr_growth_prefers_existing_when_delta_below_new_fixed_min_cost_and_opens_new_when_large(tmp_path):
    """Example 1: small post-reset surplus upsizes existing trade; large surplus opens new market too."""
    ctx = _make_ctx(tmp_path, wallet=1000.0, budget_pct=0.85)
    slot_a = _slot(tmp_path, "cid_a", "ya", "na", cap=850.0, daily_reward=120.0, comp_score=200.0, min_size=10.0)
    try:
        coord = PortfolioCoordinator(
            budget_cap_usd=850.0,
            total_wallet_usd=1000.0,
            venue_free_cash=1000.0,
            dry_run=True,
        )
        coord.attach_slot(slot_a)
        ctx.portfolio = coord
        ctx.slots = [slot_a]

        new_candidate = {
            "condition_id": "cid_new",
            "question": "New Market B",
            "daily_pool": 150.0,
            "competing_score": 100.0,
            "real_mid": 0.50,
            "tick_size": 0.01,
            "max_spread": 4.0,
            # Fixed minimum cost = 100 shares * 0.96 = $96 -> unaffordable with +$34 delta.
            "min_size": 100.0,
            "spread_offset_cents": 2.0,
            "capital_per_share": 0.96,
            "score_per_usd": 1.0 / 0.96,
            "order_min_usd": 5.0,
            "p_fill": 0.0,
            "stay_fraction": 1.0,
            "fill_yield_usd_per_usd_per_day": 0.0,
            "explicit_event_ts": 1_900_000_000.0,
            "explicit_event_source": "question_date",
        }

        # Case 1a: +$40 LR payout (wallet 1000 -> 1040, deployable 850 -> 884, +$34 free).
        # Cannot pay $96 fixed entry lot for cid_new, so invests +$34 cleanly into slot_a.
        changed, old_c, new_c = sync_dynamic_sizing_cap(ctx, 1040.0)
        assert changed and old_c == pytest.approx(850.0) and new_c == pytest.approx(884.0)
        new_plans = rebalance_active_portfolio(
            ctx,
            new_candidates=[new_candidate],
            skip_neg_risk=True,
            now=100.0,
        )
        assert new_plans == []
        assert slot_a.allocated_capital_usd > 850.0
        assert slot_a.quote_sz > float(int(850.0 / 0.96))

        # Case 1b: Huge +$500 boost (wallet 1040 -> 1540, deployable 1309).
        # Clears cid_new's $96 fixed min cost easily and returns plan to open cid_new.
        changed2, _, new_c2 = sync_dynamic_sizing_cap(ctx, 1540.0)
        assert changed2 and new_c2 == pytest.approx(1309.0)
        new_plans2 = rebalance_active_portfolio(
            ctx,
            new_candidates=[new_candidate],
            skip_neg_risk=True,
            now=200.0,
        )
        assert len(new_plans2) == 1
        assert new_plans2[0]["condition_id"] == "cid_new"
        assert new_plans2[0]["allocated_capital_usd"] >= 96.0
    finally:
        slot_a.engine.close()


def test_equity_change_interrupts_in_flight_trade_planning(tmp_path):
    """Example 2: equity change cancels stale in-flight rescan task and forces immediate replan."""
    async def _run() -> None:
        ctx = _make_ctx(tmp_path, wallet=1000.0, budget_pct=0.85)
        slot_a = _slot(tmp_path, "cid_a", "ya", "na", cap=850.0, daily_reward=100.0, comp_score=200.0)
        try:
            coord = PortfolioCoordinator(
                budget_cap_usd=850.0,
                total_wallet_usd=1000.0,
                venue_free_cash=1000.0,
                dry_run=True,
            )
            coord.attach_slot(slot_a)
            ctx.portfolio = coord
            ctx.slots = [slot_a]
            ctx.last_balance_sync = 0.0
            ctx.last_market_switch_scan = 1000.0

            # Start an in-flight background rescan holding stale $850 budget.
            in_flight = asyncio.create_task(asyncio.sleep(10.0))
            ctx.rescan_task = in_flight
            ctx.rescan_plan_budget_usd = 850.0

            # Simulate 5:30 AM LR payout arriving on CLOB balance (+$200 -> equity $1200 -> cap $1020).
            coord.venue_free_cash = 1200.0
            slot_a.engine.cash = 1200.0
            await sync_balances(ctx, now=1020.0)
            await asyncio.sleep(0)  # yield so cancelled task finalizes

            assert in_flight.cancelled()
            assert ctx.rescan_task is None
            assert ctx.trading_bankroll == pytest.approx(1020.0)
            assert ctx.portfolio.effective_portfolio_cap == pytest.approx(1020.0)
            assert ctx.budget_rebalance_needed is True
            assert ctx.last_market_switch_scan == 0.0
        finally:
            if ctx.rescan_task is not None and not ctx.rescan_task.done():
                ctx.rescan_task.cancel()
            slot_a.engine.close()

    asyncio.run(_run())


def test_adverse_drawdown_cuts_weakest_slots_two_sidedly_and_avoids_double_pnl_subtraction(tmp_path):
    """Drawdown shrinks budget and cuts two-sidedly where marginal profit drops least."""
    ctx = _make_ctx(tmp_path, wallet=1000.0, budget_pct=0.85)
    # High-yield market A ($500) + lower-yield market B ($350) -> committed $850
    slot_a = _slot(tmp_path, "cid_a", "ya", "na", cap=500.0, daily_reward=300.0, comp_score=100.0, min_size=10.0)
    slot_b = _slot(tmp_path, "cid_b", "yb", "nb", cap=350.0, daily_reward=40.0, comp_score=400.0, min_size=10.0)
    try:
        coord = PortfolioCoordinator(
            budget_cap_usd=850.0,
            total_wallet_usd=1000.0,
            venue_free_cash=1000.0,
            dry_run=True,
        )
        coord.attach_slot(slot_a)
        coord.attach_slot(slot_b)
        ctx.portfolio = coord
        ctx.slots = [slot_a, slot_b]

        # Simulate realized adverse fills on A: -200 loss lowers equity 1000 -> 800, cap 850 -> 680.
        slot_a.engine.realized_pnl = -200.0
        changed, old_c, new_c = sync_dynamic_sizing_cap(ctx, 800.0)
        assert changed and old_c == pytest.approx(850.0) and new_c == pytest.approx(680.0)

        rebalance_active_portfolio(ctx, new_candidates=[], skip_neg_risk=True, now=300.0)
        active_caps = sum(s.allocated_capital_usd for s in ctx.slots if not s.draining)
        assert active_caps <= 680.0 + 1e-6

        # slot_b (far weaker yield) absorbed the cut / drain, while slot_a retained priority.
        assert slot_a.allocated_capital_usd >= slot_b.allocated_capital_usd or slot_b.draining
        # Ensure realized_pnl=-200 is NOT double-subtracted inside available_cash_for_engine!
        assert coord.available_cash_for_engine(slot_a.engine) == pytest.approx(slot_a.allocated_capital_usd, abs=1.0)
    finally:
        slot_a.engine.close()
        slot_b.engine.close()


def test_single_engine_dynamic_two_sided_scaling(tmp_path):
    """Single-market runner scales pair size both up on LR payout and down on equity drop."""
    ctx = _make_ctx(tmp_path, wallet=200.0, budget_pct=0.85)
    eng = _make_engine(tmp_path, "cid_single", "ys", "ns", cash=170.0)
    try:
        ctx.engine = eng
        ctx.market = {
            "condition_id": "cid_single",
            "mid_price": 0.50,
            "tick_size": 0.01,
            "min_size": 5.0,
            "order_min_usd": 5.0,
        }
        ctx.spread_off = 2.0
        ctx.quote_sz = 175.0
        eng.quote_size = 175.0

        changed_up, _, cap_up = sync_dynamic_sizing_cap(ctx, 300.0)
        assert changed_up and cap_up == pytest.approx(255.0)
        _rebalance_single_engine_to_budget(ctx, now=100.0)
        up_size = eng.quote_size
        assert up_size > 175.0

        changed_down, _, cap_down = sync_dynamic_sizing_cap(ctx, 100.0)
        assert changed_down and cap_down == pytest.approx(85.0)
        _rebalance_single_engine_to_budget(ctx, now=200.0)
        assert 5.0 <= eng.quote_size < up_size
    finally:
        eng.close()


def test_crowding_rotation_drains_crowded_slot_and_ignores_minor_noise(tmp_path):
    """Multi-market mode rotates a slot whose competing_score surged when another pool clears hurdle."""
    from polymarketbot.live.supervisor.portfolio import rotate_crowded_slots

    ctx = _make_ctx(tmp_path, wallet=1000.0, budget_pct=0.85)
    # Fully deployed into two slots ($500 + $350 = $850, free_cap = $0)
    slot_a = _slot(tmp_path, "cid_crowded", "ya", "na", cap=500.0, daily_reward=100.0, comp_score=2000.0, min_size=10.0)
    slot_b = _slot(tmp_path, "cid_good", "yb", "nb", cap=350.0, daily_reward=250.0, comp_score=200.0, min_size=10.0)
    slot_a.market["days_to_resolution"] = 30.0
    slot_b.market["days_to_resolution"] = 30.0
    slot_a.engine.clob_client = SimpleNamespace(last_clob_rtt_ms=50.0)
    slot_b.engine.clob_client = SimpleNamespace(last_clob_rtt_ms=50.0)
    try:
        coord = PortfolioCoordinator(
            budget_cap_usd=850.0,
            total_wallet_usd=1000.0,
            venue_free_cash=1000.0,
            dry_run=True,
        )
        coord.attach_slot(slot_a)
        coord.attach_slot(slot_b)
        ctx.portfolio = coord
        ctx.slots = [slot_a, slot_b]

        weak_cand = {
            "condition_id": "cid_weak_cand",
            "question": "Barely better",
            "daily_pool": 102.0,
            "competing_score": 2000.0,
            "real_mid": 0.50,
            "tick_size": 0.01,
            "max_spread": 4.0,
            "min_size": 10.0,
            "spread_offset_cents": 2.0,
            "capital_per_share": 0.96,
            "score_per_usd": 1.0 / 0.96,
            "order_min_usd": 5.0,
            "days_left": 30.0,
            "yes_token": "yw",
            "p_fill": 0.0,
            "stay_fraction": 1.0,
            "fill_yield_usd_per_usd_per_day": 0.0,
            "explicit_event_ts": 1_900_000_000.0,
            "explicit_event_source": "question_date",
        }
        # First verify tiny yield gain is rejected by 2.5% crossing friction
        rotated_none = rotate_crowded_slots(
            ctx,
            candidates=[weak_cand],
            skip_neg_risk=True,
            now=100.0,
            friction_fn=lambda **_k: 0.025,
        )
        assert rotated_none is None
        assert not slot_a.draining and not slot_b.draining

        # Now add an uncrowded high-yield candidate ($300/d, D=150) -> drains crowded slot_a
        strong_cand = {
            **weak_cand,
            "condition_id": "cid_uncrowded",
            "question": "Uncrowded Gem",
            "daily_pool": 300.0,
            "competing_score": 150.0,
            "yes_token": "yu",
        }
        rotated = rotate_crowded_slots(
            ctx,
            candidates=[weak_cand, strong_cand],
            skip_neg_risk=True,
            now=200.0,
            friction_fn=lambda **_k: 0.01,
        )
        assert rotated is slot_a
        assert slot_a.draining is True
        assert slot_a.drain_reason == "crowding_rotation"
        # Multi-slot rotation drains every slot the same candidate out-yields
        # inside the measured cancel/replace window; the old one-slot-per-scan
        # return hid slot_b, which this candidate also beats on live yield.
        assert slot_b.draining is True
        assert slot_b.drain_reason == "crowding_rotation"
    finally:
        slot_a.engine.close()
        slot_b.engine.close()
