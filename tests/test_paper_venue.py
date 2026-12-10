"""Tests for the unified paper venue (PaperClobClient + PaperCtfClient + live runner delegation)."""

from __future__ import annotations

import threading
import time

import pytest

from polymarketbot.fees import FeeSchedule, maker_fee_rebate, schedule_for_market
from polymarketbot.live.engine import RealMoneyTradingEngine
from polymarketbot.live.paper_venue import (
    PaperClobClient,
    PaperCtfClient,
    PaperVenueState,
)


def _zero_fee() -> FeeSchedule:
    return schedule_for_market({"conditionId": "0xpaper_test", "feesEnabled": False})


def _fee_bearing() -> FeeSchedule:
    return schedule_for_market(
        {
            "conditionId": "0xpaper_fee",
            "feesEnabled": True,
            "feeSchedule": {"rate": 0.0625, "exponent": 1, "rebateRate": 0.25},
        }
    )


def test_paper_clob_rtt_refusal_and_post_only_at_landing() -> None:
    state = PaperVenueState(initial_cash=1000.0, _injected_rtt_ms=None)
    # Prevent fallback network probe when testing unmeasured refusal explicitly
    state.rtt_probe = None
    state.register_market("0xcid1", "1001", "1002", tick_size=0.01, fee_schedule=_zero_fee())
    state.on_book("1001", bids=[(0.48, 100.0)], asks=[(0.52, 100.0)], ts=100.0)
    clob = PaperClobClient(state)

    unmeasured = clob.place_order("1001", "BUY", 0.49, 20.0, post_only=True)
    assert not unmeasured.success
    assert "unmeasured" in (unmeasured.error_message or "").lower()

    # With measured RTT, simulate ask crossing our bid DURING flight
    state._injected_rtt_ms = 60.0

    def _cross_during_flight() -> None:
        time.sleep(0.015)
        state.on_book("1001", bids=[(0.48, 100.0)], asks=[(0.49, 50.0)], ts=100.02)

    t = threading.Thread(target=_cross_during_flight, daemon=True)
    t.start()
    crossed = clob.place_order("1001", "BUY", 0.49, 20.0, post_only=True)
    t.join(timeout=1.0)
    assert not crossed.success
    assert "cross" in (crossed.error_message or "").lower()


def test_paper_engine_full_live_stack_fifo_fill_rebate_and_ctf_merge(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "polymarketbot.live.paper_venue.load_measured_block_interval_s",
        lambda: 0.01,
    )
    state = PaperVenueState(initial_cash=500.0, uses_relayer=True, _injected_rtt_ms=10.0)
    sched = _fee_bearing()
    cid = "0xpaper_test_cid"
    state.register_market(
        cid,
        "10001",
        "10002",
        tick_size=0.01,
        fee_schedule=sched,
        daily_reward_rate=50.0,
        max_spread_cents=4.0,
        min_size=10.0,
    )

    clob = PaperClobClient(state)
    ctf = PaperCtfClient(state, uses_relayer=True)

    eng = RealMoneyTradingEngine(
        condition_id=cid,
        asset_id_yes="10001",
        asset_id_no="10002",
        clob_client=clob,
        ctf_client=ctf,
        initial_cash=500.0,
        quote_size=10.0,
        spread_offset_cents=1.0,
        daily_reward_rate=50.0,
        rewards_max_spread_cents=4.0,
        rewards_min_size=10.0,
        auto_merge_threshold=10.0,
        fee_schedule=sched,
        db_path=str(tmp_path / "live_paper.db"),
        ledger_path=str(tmp_path / "live_paper.ledger.json"),
        dry_run=False,
    )
    try:
        preflight = eng.preflight_check()
        assert preflight.ready_for_live is True
        assert eng.dry_run is False

        now = time.time()
        state.on_book("10001", bids=[(0.48, 20.0)], asks=[(0.52, 100.0)], ts=now)
        state.on_book("10002", bids=[(0.48, 20.0)], asks=[(0.52, 100.0)], ts=now)
        eng.on_book_update("YES", [(0.48, 20.0)], [(0.52, 100.0)], timestamp=now)
        eng.on_book_update("NO", [(0.48, 20.0)], [(0.52, 100.0)], timestamp=now)
        eng.risk_manager.record_heartbeat(now)
        eng.trading_enabled = True

        # Place resting YES and NO bids through QuoteMixin._set_quote (exact live quoting path!)
        eng._set_quote("YES", "BUY", 0.48, 10.0, now)
        eng._set_quote("NO", "BUY", 0.48, 10.0, now)
        oid_y = eng.active_quotes["BUY_YES"]["order_id"]
        oid_n = eng.active_quotes["BUY_NO"]["order_id"]
        # Both simulated CLOB free balance and engine cash reflect locked BUY reserves immediately
        assert clob.get_balance()["available"] == pytest.approx(500.0 - 9.60)
        assert eng.get_cash() == pytest.approx(500.0 - 9.60)

        # Advance book past 3.5s eligibility and confirm simulated UTC-day reward accrual & scoring dict
        state.on_book("10001", bids=[(0.48, 20.0)], asks=[(0.52, 100.0)], ts=now + 10.0)
        rew = clob.get_daily_rewards()
        assert rew["daily_combined_usd"] > 0.0
        assert rew["source"] == "simulated"
        score_res = clob.get_order_scoring(oid_y)
        assert isinstance(score_res, dict) and score_res["scoring"] is True
        eng.sync_rewards(force=True)
        assert eng.verified_scoring_orders.get(oid_y) is True

        # Print smaller than queue ahead (15 < 20) must NOT fill our resting orders
        assert state.on_trade("10001", 0.48, 15.0, "SELL", ts=now + 1.0) == []
        # Print clearing queue ahead (15 + 15 = 30 -> 10 overflow) fills YES 10 shares, NO fills similarly
        fills_y = state.on_trade("10001", 0.48, 15.0, "SELL", ts=now + 2.0)
        assert fills_y == [(oid_y, 10.0)]
        assert state.on_trade("10002", 0.48, 30.0, "SELL", ts=now + 2.0) == [(oid_n, 10.0)]

        # Cancel on an already-filled order must fail (never fake-cancel a filled order!)
        assert clob.cancel_order(oid_y) is False

        # Live OrderSyncMixin reconciles exchange fills, credits rebates, and triggers PaperCtfClient merge!
        from polymarketbot.strategy.onchain.settlement import SettlementRoute

        monkeypatch.setattr(eng, "_resolve_settlement_route", lambda: (SettlementRoute.CTF_MERGE, None))
        reconciled = eng.sync_live_orders_and_fills(timestamp=now + 3.0)
        assert len(reconciled) == 2
        expected_rebate = 2.0 * maker_fee_rebate(0.48, 10.0, sched)
        assert eng.total_merges == 1
        assert eng.shares_yes == pytest.approx(0.0)
        assert eng.shares_no == pytest.approx(0.0)
        # Paid $9.60 for 10 YES+NO sets, merged for $10.00, earned rebates -> equity = $500 + $0.40 + rebates
        assert eng.cash == pytest.approx(500.0 + 0.40 + expected_rebate)
        assert clob.get_balance()["available"] == pytest.approx(500.0 + 0.40 + expected_rebate)
    finally:
        eng.close()


def test_paper_main_delegates_to_unified_live_runner(monkeypatch, tmp_path) -> None:
    from polymarketbot.paper import main as paper_main

    captured: dict[str, object] = {}

    async def _fake_runner(args) -> int:
        captured["args"] = args
        return 0

    monkeypatch.setattr(paper_main, "run_live_runner_async", _fake_runner)
    rc = paper_main.main(
        [
            "--capital", "3000",
            "--duration", "1800",
            "--interval", "10",
            "--fresh",
            "--db", str(tmp_path / "paper_engine.db"),
        ]
    )
    assert rc == 0
    ns = captured["args"]
    assert ns.paper is True
    assert ns.live is False
    assert ns.dry_run is False
    assert ns.initial_cash == pytest.approx(3000.0)
    assert ns.duration == pytest.approx(1800.0)
    assert ns.poll_interval == pytest.approx(10.0)
    assert ns.multi_market is True
    assert ns.llm_catalyst is False
    assert ns.start_bonsai_server is False
    assert ns.no_catalyst is False


def test_paper_get_order_returns_completed_record_after_leaving_live_book() -> None:
    state = PaperVenueState(initial_cash=100.0, _injected_rtt_ms=1.0)
    state.register_market("0xpaper_taker", "2001", "2002", tick_size=0.01, fee_schedule=_zero_fee())
    state.on_book("2001", bids=[(0.48, 100.0)], asks=[(0.49, 100.0)], ts=time.time())
    clob = PaperClobClient(state)

    res = clob.place_order("2001", "BUY", 0.49, 5.0, post_only=False)
    assert res.success and res.status == "MATCHED"
    oid = res.order_id
    record = clob.get_order(oid)
    assert record is not None and record["status"] == "MATCHED"

    # Even if the live book no longer carries the row, the venue's order
    # history still answers for a known completed order.
    removed = state.orders.pop(oid)
    try:
        history = clob.get_order(oid)
    finally:
        state.orders[oid] = removed
    assert history is not None and history["status"] == "MATCHED"
    assert float(history["size_matched"]) == pytest.approx(5.0)


def test_paper_cancel_then_sync_resolves_order_without_false_orphan(tmp_path) -> None:
    from loguru import logger as _loguru

    cid = "0xpaper_cancel"
    state = PaperVenueState(initial_cash=100.0, _injected_rtt_ms=2.0)
    state.register_market(cid, "3001", "3002", tick_size=0.01, fee_schedule=_zero_fee())
    state.on_book("3001", bids=[(0.48, 100.0)], asks=[(0.52, 100.0)], ts=time.time())
    clob = PaperClobClient(state)
    ctf = PaperCtfClient(state, uses_relayer=False)
    eng = RealMoneyTradingEngine(
        condition_id=cid,
        asset_id_yes="3001",
        asset_id_no="3002",
        clob_client=clob,
        ctf_client=ctf,
        initial_cash=100.0,
        quote_size=10.0,
        spread_offset_cents=1.0,
        auto_merge_threshold=1.0,
        fee_schedule=_zero_fee(),
        db_path=str(tmp_path / "paper_cancel.db"),
        ledger_path=str(tmp_path / "paper_cancel.ledger.json"),
        dry_run=False,
    )
    try:
        placed = clob.place_order("3001", "BUY", 0.49, 10.0, post_only=True)
        assert placed.success and placed.status == "LIVE"
        oid = placed.order_id
        eng.active_quotes["BUY_YES"] = {
            "quote_id": "BUY_YES",
            "order_id": oid,
            "market": cid,
            "token_side": "YES",
            "side": "BUY",
            "price": 0.49,
            "size": 10.0,
            "size_matched": 0.0,
            "is_taker": False,
            "status": "LIVE",
        }
        assert oid not in state.terminal_orders

        assert clob.cancel_order(oid) is True
        record = clob.get_order(oid)
        assert record is not None and record["status"] == "CANCELED"

        records: list[str] = []
        sink = _loguru.add(lambda message: records.append(str(message)), level="CRITICAL")
        try:
            fills = eng.sync_live_orders_and_fills()
        finally:
            _loguru.remove(sink)

        assert fills == []
        assert eng.fills_history == []
        assert "BUY_YES" not in eng.active_quotes
        assert eng.shares_yes == 0.0
        assert not any("left the open list" in message for message in records)
    finally:
        eng.close()


def test_paper_venue_crossing_trade_replay_fills_resting_bid() -> None:
    """A public print through our resting bid fills it; accounting is gas-free.

    This is the fill path the paper stack relies on: ``on_trade`` attributes a
    print to the tracked order and releases exactly the filled shares' locked
    collateral. The gas removal (5eda265) touched only merge/redeem, so a maker
    fill must move shares and locks and leave free cash untouched.
    """
    state = PaperVenueState(initial_cash=100.0, _injected_rtt_ms=5.0)
    state.register_market(
        "0xreplay",
        "3001",
        "3002",
        tick_size=0.01,
        fee_schedule=_zero_fee(),
        min_size=20.0,
    )
    clob = PaperClobClient(state)
    state.on_book("3001", bids=[(0.46, 50.0)], asks=[(0.52, 50.0)], ts=100.0)

    placed = clob.place_order("3001", "BUY", 0.47, 20.0, post_only=True, min_order_usd=5.0)
    assert placed.success is True and placed.status == "LIVE"
    cash_before = state.free_usdc
    locked_before = state.locked_usdc
    assert locked_before == pytest.approx(20.0 * 0.47)

    # A print at a price below our bid (through it) is a taker sweeping down
    # into resting bids: the tracked order fills.
    assert state.on_trade("3001", 0.52, 20.0, "BUY", ts=100.5) == []
    fills = state.on_trade("3001", 0.46, 20.0, "SELL", ts=101.0)
    assert fills == [(placed.order_id, 20.0)]
    assert state.erc1155_balances["3001"] == pytest.approx(20.0)
    assert state.locked_usdc == pytest.approx(0.0)
    # Maker fill: no gas, no fee on a zero-fee market, free cash unchanged.
    assert state.free_usdc == pytest.approx(cash_before)
    assert locked_before - state.locked_usdc == pytest.approx(20.0 * 0.47)


def test_paper_venue_enforces_the_dollar_notional_floor() -> None:
    """The venue floor is $1.00 notional, not the 5-share ``orderMinSize``.

    A $1.50 order clears the protocol floor. Passing the market's share count
    (5) as dollars made every $1-$5 order look sub-minimum and rejected it.
    """
    state = PaperVenueState(initial_cash=100.0, _injected_rtt_ms=5.0)
    state.register_market(
        "0xfloor",
        "4001",
        "4002",
        tick_size=0.01,
        fee_schedule=_zero_fee(),
        min_size=5.0,
    )
    clob = PaperClobClient(state)
    accepted = clob.place_order("4001", "BUY", 0.05, 30.0, post_only=True, min_order_usd=1.0)
    assert accepted.success is True and accepted.status == "LIVE"
    rejected = clob.place_order("4001", "BUY", 0.05, 30.0, post_only=True, min_order_usd=5.0)
    assert rejected.success is False
    assert "below min_order_usd" in (rejected.error_message or "")


def test_paper_venue_rest_book_read_returns_the_same_book_as_the_feed() -> None:
    """The paper venue's REST book read mirrors the public ``/book`` payload."""
    state = PaperVenueState(initial_cash=1000.0, _injected_rtt_ms=1.0)
    state.register_market("0xbook", "4101", "4102", tick_size=0.01)
    clob = PaperClobClient(state)
    state.on_book(
        "4101",
        bids=[(0.48, 100.0), (0.47, 50.0)],
        asks=[(0.52, 70.0), (0.53, 30.0)],
        ts=time.time(),
    )

    yes_book = clob.get_order_book("4101")
    assert [
        (float(level["price"]), float(level["size"])) for level in yes_book["bids"]
    ] == [(0.48, 100.0), (0.47, 50.0)]
    assert [
        (float(level["price"]), float(level["size"])) for level in yes_book["asks"]
    ] == [(0.52, 70.0), (0.53, 30.0)]

    # A token whose own side never printed reads the complementary depth the
    # simulated matcher crosses: YES bid 0.48 == NO ask 0.52.
    no_book = clob.get_order_book("4102")
    assert [
        (float(level["price"]), float(level["size"])) for level in no_book["bids"]
    ] == [(0.48, 70.0), (0.47, 30.0)]
    assert [
        (float(level["price"]), float(level["size"])) for level in no_book["asks"]
    ] == [(0.52, 100.0), (0.53, 50.0)]


def test_paper_venue_records_a_settled_reward_day_as_money_received() -> None:
    """A paid reward day is cash and a payout; today's accrual is neither.

    Run 2026-12-10 04:29-05:33: the venue had paid $43.14 of rewards into the
    wallet, yet ``reward_payouts`` was empty and the snapshot's ``total_rewards``
    reported $35.4779 of *modelled* accrual. The venue now keeps the per-market
    split of the days it actually paid, so a payout can be recorded as money
    received, and the balance read publishes the cumulative counter under the
    same lock as the cash it credited.
    """
    from datetime import UTC, datetime, timedelta

    from polymarketbot.strategy.reward.accrual import RewardDayAccrual

    paid = 43.14
    now = time.time()
    yesterday = datetime.fromtimestamp(now, UTC).date() - timedelta(days=1)
    day_start = datetime(
        yesterday.year, yesterday.month, yesterday.day, tzinfo=UTC
    ).timestamp()

    state = PaperVenueState(initial_cash=100_000.0, _injected_rtt_ms=1.0)
    state.rtt_probe = None
    accrual = RewardDayAccrual("0xcid1")
    accrual.record(day_start, paid)  # anchors the clock at the day's start
    accrual.record(day_start + 86_400.0, paid)  # one full UTC day at that rate
    state.day_accruals["0xcid1"] = accrual
    assert accrual.pending_utc_day(yesterday) == pytest.approx(paid)
    state.last_accrual_ts = now - 60.0

    summary = state.reward_summary(now=now)

    assert summary["total_settled_usd"] == pytest.approx(paid)
    assert summary["daily_combined_usd"] == pytest.approx(0.0)
    assert summary["settled_breakdown"] == [
        {
            "date": yesterday.isoformat(),
            "condition_id": "0xcid1",
            "earned_usd": pytest.approx(paid),
        }
    ]
    # The payout is in the wallet, and the counter travels with it.
    assert state.free_usdc == pytest.approx(100_000.0 + paid)
    balance = PaperClobClient(state).get_balance()
    assert float(balance["available"]) == pytest.approx(100_000.0 + paid)
    assert float(balance["settled_rewards_usd"]) == pytest.approx(paid)

    # Settling is once per day: a second read reports the same money, not more.
    again = state.reward_summary(now=now + 60.0)
    assert again["total_settled_usd"] == pytest.approx(paid)
    assert again["settled_breakdown"] == summary["settled_breakdown"]
    assert state.free_usdc == pytest.approx(100_000.0 + paid)
