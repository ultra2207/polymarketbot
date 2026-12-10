"""Fractional 0.01-share sizing and the CLOB order floor.

Operator-verified contract:

* the CLOB order floor is 5 shares AND $1.00 notional per leg - the published
  ``orderMinSize`` of 5 is a share count, not $5;
* ``rewards_min_size`` is the reward campaign's scoring threshold and is not
  an order floor;
* shares are fractional at 2 decimals; the optimizer's unit is the
  reward-eligible lot, priced from the measured pair cost;
* no wallet-wide $1/day payout hurdle exists.
"""

from __future__ import annotations

import math
import time

import pytest

from polymarketbot.fees import schedule_for_market
from polymarketbot.live.base import BaseMarketMakingEngine, PositionView
from polymarketbot.live.quoting import (
    clear_live_pair_lots,
    clear_unfunded_latches,
    latch_unfunded,
    publish_live_pair_lot,
)
from polymarketbot.strategy.reward.allocator import LiquidityRewardsAllocator
from polymarketbot.strategy.reward.allocator_candidates import candidate_pair_lot
from polymarketbot.strategy.sizing import minimum_pair_shares


def _fee_schedule():
    return schedule_for_market({"conditionId": "0xFLOOR", "feesEnabled": False})


# ---------------------------------------------------------------------------
# The floor formula
# ---------------------------------------------------------------------------


def test_floor_is_the_clob_five_share_minimum() -> None:
    # rewards_min_size is a scoring threshold, not an order floor.
    assert minimum_pair_shares(rewards_min_size=20.0) == 5.0
    assert minimum_pair_shares(rewards_min_size=200.0) == 5.0


def test_floor_clears_the_one_dollar_notional_on_every_leg() -> None:
    # $1 at $0.47 needs 2.13 shares, so the 5-share floor wins.
    assert minimum_pair_shares(rewards_min_size=20.0, min_order_usd=5.0, leg_prices=[0.47, 0.47]) == 5.0
    # Asymmetric pair: the cheap leg sets the $1 term (10 shares).
    assert minimum_pair_shares(rewards_min_size=20.0, min_order_usd=5.0, leg_prices=[0.10, 0.90]) == 10.0


def test_tiny_leg_price_computes_its_true_thousand_share_floor() -> None:
    # A 0.001 leg needs 1,000 shares for $1.00.
    assert minimum_pair_shares(rewards_min_size=200.0, min_order_usd=5.0, leg_prices=[0.001, 0.999]) == 1000.0


def test_unusable_leg_price_refuses_to_invent_a_floor() -> None:
    assert minimum_pair_shares(rewards_min_size=20.0, min_order_usd=5.0, leg_prices=[0.0]) == 0.0
    # No leg prices: the 5-share floor still applies (the $1 leg term is
    # unknown, not inventable).
    assert minimum_pair_shares(rewards_min_size=20.0, min_order_usd=5.0, leg_prices=[]) == 5.0


# ---------------------------------------------------------------------------
# Allocator hard constraint
# ---------------------------------------------------------------------------


def _candidate(
    *,
    leg_yes: float,
    leg_no: float,
    min_size: float,
    order_min_usd: float = 5.0,
    capital_per_share: float | None = None,
) -> dict:
    pair_cost = leg_yes + leg_no
    return {
        "condition_id": "0xfloor",
        "question": "floor market",
        "daily_pool": 500.0,
        "competing_score": 100.0,
        "max_spread": 4.0,
        "min_size": min_size,
        "real_mid": leg_yes,
        "spread_offset_cents": 1.0,
        "lot_price": min(leg_yes, leg_no),
        "capital_per_share": pair_cost if capital_per_share is None else capital_per_share,
        "order_min_usd": order_min_usd,
        "legs": [
            {"outcome": "YES", "price": leg_yes},
            {"outcome": "NO", "price": leg_no},
        ],
    }


@pytest.fixture(autouse=True)
def _fresh_live_lots():
    clear_live_pair_lots()
    clear_unfunded_latches()
    yield
    clear_live_pair_lots()
    clear_unfunded_latches()


def _solve(candidates: list[dict], bankroll: float):
    return LiquidityRewardsAllocator(reserve_pct=0.0).optimize_allocation_milp(
        candidates,
        bankroll_usd=bankroll,
        use_endogenous_reserve=False,
    )


def test_a_seven_dollar_slice_is_never_allocated() -> None:
    # Pair 0.94, 20 shares, $5/leg: the concrete lot is $18.80.
    result = _solve([_candidate(leg_yes=0.47, leg_no=0.47, min_size=20.0)], bankroll=7.0)
    assert result.allocations == []


def test_a_tiny_leg_market_is_dropped_by_the_allocator() -> None:
    # 5,000 shares at a $0.001/$0.999 pair is a $5,000 lot: not fundable here.
    cand = _candidate(leg_yes=0.001, leg_no=0.999, min_size=200.0, capital_per_share=1.0)
    result = _solve([cand], bankroll=59.64)
    assert result.allocations == []


def test_a_fundable_lot_is_not_truncated_by_the_allocator() -> None:
    # $19.80 funds 21 whole shares at 0.94; the allocator emits the slice and
    # the quoter clamps it to the configured 20 (never below the 20-share floor).
    result = _solve([_candidate(leg_yes=0.47, leg_no=0.47, min_size=20.0)], bankroll=19.80)
    assert len(result.allocations) == 1
    # 0.01-share grid: floor(19.80 / 0.94, 0.01) = 21.06.
    assert result.allocations[0].quote_size == pytest.approx(
        math.floor(19.80 / 0.94 * 100.0 + 1e-6) / 100.0
    )


def test_a_cent_leg_pair_is_not_selected_with_a_thirteen_dollar_slice() -> None:
    # G10k #2: 0x02ff56d5 live cheap leg 0.01, pair 0.670. The integer floor is
    # ceil(5 / 0.01) = 500 shares ($335), far above the $13.41 slice.
    cand = _candidate(leg_yes=0.01, leg_no=0.66, min_size=20.0)
    shares, notional, _estimated = candidate_pair_lot(cand)
    # $1 at a $0.01 leg = 100 shares (the $5 notional reading was wrong).
    assert shares == pytest.approx(100.0)
    assert notional == pytest.approx(100.0 * 0.67)
    assert _solve([cand], bankroll=13.41).allocations == []


def test_a_cent_leg_pair_is_not_selected_with_a_twenty_five_dollar_slice() -> None:
    # 0x02390985: same 0.01 leg at a 0.430 pair, $25.54 slice.
    cand = _candidate(leg_yes=0.01, leg_no=0.42, min_size=20.0)
    assert candidate_pair_lot(cand)[0] == pytest.approx(100.0)
    assert _solve([cand], bankroll=25.54).allocations == []


def test_mid_only_candidate_whose_live_leg_moves_to_a_cent_is_dropped_and_redistributed() -> None:
    # The next solve sees the active slot's mid pinned at 0.99: the tick-clamped
    # live lot is 500 shares ($497.50), its $13.41 allocation cannot cover it,
    # and the solve must drop it and fund the healthy candidate instead.
    active = {
        "condition_id": "0xstuck",
        "question": "stuck",
        "daily_pool": 500.0,
        "competing_score": 100.0,
        "max_spread": 4.0,
        "min_size": 20.0,
        "real_mid": 0.99,
        "spread_offset_cents": 0.0,
        "tick_size": 0.01,
        "lot_price": 0.01,
        "capital_per_share": 0.995,
        "order_min_usd": 5.0,
        "already_active": True,
        "existing_capital_usd": 13.41,
    }
    healthy = _candidate(leg_yes=0.47, leg_no=0.47, min_size=20.0)
    healthy["condition_id"] = "0xhealthy"
    result = _solve([active, healthy], bankroll=100.0)
    ids = {allocation.condition_id for allocation in result.allocations}
    assert "0xstuck" not in ids
    assert "0xhealthy" in ids


def test_live_cent_leg_slots_are_dropped_with_the_engine_observed_floor() -> None:
    # G10k #3: the engine observed these integer floors on the live book while
    # the candidate mids looked quotable. The next solve must price the slot
    # from the observation and refuse it at the existing allocation.
    cases = [
        # cid, leg_yes, leg_no, floor, min_size, existing cap, budget
        ("0x02cb0433", 0.25, 0.39, 20, 20.0, 7.01, 5.0),
        ("0x013529f8", 0.01, 0.72, 500, 20.0, 55.08, 100.0),
        ("0x020e66dd", 0.02, 0.67, 250, 20.0, 19.65, 100.0),
        ("0x79047bbe", 0.742, 0.001, 5000, 200.0, 729.68, 100.0),
    ]
    for cid, leg_yes, leg_no, floor, min_size, cap, budget in cases:
        publish_live_pair_lot(
            cid, leg_yes=leg_yes, leg_no=leg_no, floor_shares=floor
        )
        cand = _candidate(leg_yes=0.49, leg_no=0.49, min_size=min_size)
        cand.update(
            condition_id=cid,
            already_active=True,
            existing_capital_usd=cap,
        )
        shares, notional, _estimated = candidate_pair_lot(cand)
        # max(candidate lot, engine-observed floor x live pair price): the
        # benign candidate legs never shrink an observed live floor.
        benign_shares = 5.0  # the CLOB floor, not rewards_min_size
        assert shares == pytest.approx(max(benign_shares, float(floor)))
        assert notional == pytest.approx(
            max(benign_shares * 0.98, floor * (leg_yes + leg_no))
        )
        assert _solve([cand], bankroll=budget).allocations == []


def test_active_slot_dropped_on_live_floor_redistributes_to_healthy() -> None:
    publish_live_pair_lot(
        "0x79047bbe", leg_yes=0.742, leg_no=0.001, floor_shares=5000
    )
    stuck = _candidate(leg_yes=0.49, leg_no=0.49, min_size=200.0)
    stuck.update(
        condition_id="0x79047bbe",
        already_active=True,
        existing_capital_usd=729.68,
    )
    healthy = _candidate(leg_yes=0.47, leg_no=0.47, min_size=20.0)
    healthy["condition_id"] = "0xhealthy"
    result = _solve([stuck, healthy], bankroll=100.0)
    ids = {allocation.condition_id for allocation in result.allocations}
    assert "0x79047bbe" not in ids
    assert "0xhealthy" in ids


# ---------------------------------------------------------------------------
# Quoting layer: never floor below the integer minimum
# ---------------------------------------------------------------------------


class _HarnessEngine(BaseMarketMakingEngine):
    """Minimal engine: real neutral-quoting path, in-memory execution hooks."""

    def __init__(
        self,
        tmp_path,
        *,
        cash: float,
        quote_size: float = 20.0,
        rewards_min_size: float = 20.0,
        min_order_usd: float = 5.0,
        spread_offset_cents: float = 3.0,
    ) -> None:
        self.cash = float(cash)
        self.position = PositionView(condition_id="0xFLOOR")
        self.placed: list[tuple[str, float, float, float]] = []
        self.canceled: list[str] = []
        super().__init__(
            condition_id="0xFLOOR",
            asset_id_yes="YES_TOKEN",
            asset_id_no="NO_TOKEN",
            quote_size=quote_size,
            spread_offset_cents=spread_offset_cents,
            daily_reward_rate=28.80,
            rewards_max_spread_cents=4.0,
            rewards_min_size=rewards_min_size,
            institutional_mode=True,
            db_path=tmp_path / "floor.db",
            ledger_path=tmp_path / "floor_ledger.json",
            fee_schedule=_fee_schedule(),
            bankroll_usd=self.cash,
            cash_reserve_usd=0.0,
        )
        self.quote_tick_size = 0.01
        # The venue's per-order USDC notional is wired after construction, as
        # the live market-configuration step does.
        self.min_order_usd = float(min_order_usd)

    def _set_quote(self, token_side, quote_side, price, size, ts) -> None:
        qid = f"{quote_side}_{token_side}".upper()
        self.placed.append((qid, price, size, ts))
        self.active_quotes[qid] = {
            "quote_id": qid,
            "token_side": token_side.upper(),
            "side": quote_side.upper(),
            "price": price,
            "size": size,
            "timestamp": ts,
            "status": "ACTIVE",
        }

    def _cancel_quote(self, qid: str) -> None:
        if qid in self.active_quotes:
            self.active_quotes.pop(qid)
            self.canceled.append(qid)

    def cancel_all_quotes(self) -> None:
        self.canceled.extend(self.active_quotes.keys())
        self.active_quotes.clear()

    def _execute_tier2_taker_deskew(self, decision, ts) -> None:
        return None

    def trigger_ctf_merge(self, amount_sets=None):
        return None

    def trigger_ctf_split(self, amount_usdc):
        return None

    def get_cash(self) -> float:
        return self.cash

    def get_position(self, condition_id=None) -> PositionView:
        return self.position

    def get_equity(self, prices=None) -> float:
        return self.cash

    def _unrealized_pnl(self) -> float:
        return 0.0


def _book(engine: _HarnessEngine) -> None:
    # 0.49/0.51 touch on both legs; a 3c distance puts both bids at 0.47, so the
    # matched pair costs 0.94 per share and $19.80 funds 21.06 shares.
    for side in ("YES", "NO"):
        engine._best_bids[side] = 0.49
        engine._best_asks[side] = 0.51


def _engine(tmp_path, *, cash: float, **kwargs) -> _HarnessEngine:
    eng = _HarnessEngine(tmp_path, cash=cash, **kwargs)
    _book(eng)
    return eng


def test_affordable_fraction_quotes_the_floor_twenty_not_nineteen(monkeypatch, tmp_path) -> None:
    engine = _engine(tmp_path, cash=19.80)
    monkeypatch.setattr(engine, "_micro_leg_decision", lambda *a, **k: (False, 0.0, 1.0))
    try:
        engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1000.0)
        sizes = {qid: size for qid, _price, size, _ts in engine.placed}
        assert sizes["BUY_YES"] == 20.0
        assert sizes["BUY_NO"] == 20.0
        assert min(sizes.values()) >= 20.0
    finally:
        engine.close()


def test_unfunded_latch_is_tick_quantized_and_floor_sensitive() -> None:
    # The key is (floor, pair price at the venue tick): float noise inside one
    # tick is one state; a genuine floor move re-arms once.
    assert latch_unfunded("0xquant", floor_shares=20, pair_price=0.970, tick=0.01)
    assert not latch_unfunded("0xquant", floor_shares=20, pair_price=0.9700001, tick=0.01)
    assert not latch_unfunded("0xquant", floor_shares=20, pair_price=0.9699999, tick=0.01)
    assert latch_unfunded("0xquant", floor_shares=500, pair_price=0.9700001, tick=0.01)
    assert not latch_unfunded("0xquant", floor_shares=500, pair_price=0.9699999, tick=0.01)


def test_unfunded_state_logs_and_cancels_once_across_float_drift(monkeypatch, tmp_path) -> None:
    from loguru import logger as loguru_logger

    monkeypatch.setattr(
        _HarnessEngine, "_micro_leg_decision", lambda *a, **k: (False, 0.0, 1.0)
    )
    engine = _HarnessEngine(tmp_path, cash=4.0)
    _book(engine)
    for qid in ("BUY_YES", "BUY_NO", "SELL_YES", "SELL_NO"):
        side, token = qid.split("_")
        engine.active_quotes[qid] = {
            "quote_id": qid,
            "token_side": token,
            "side": side,
            "price": 0.47,
            "size": 20.0,
            "timestamp": 990.0,
            "status": "ACTIVE",
        }
    messages: list[str] = []
    sink = loguru_logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        # Mid drift below one tick must not re-arm the latch: one log, one
        # cancel round (four quote ids), and no further churn.
        for ts, mid in ((1000.0, 0.50), (1001.0, 0.5000001), (1002.0, 0.4999999)):
            engine._execute_neutral_maker_quoting(mid, 0.49, 0.51, ts)
        assert engine.active_quotes == {}
        assert engine.canceled == ["BUY_YES", "BUY_NO", "SELL_YES", "SELL_NO"]
        assert sum("below the CLOB floor" in m for m in messages) == 1
    finally:
        loguru_logger.remove(sink)
        engine.close()


def test_unfunded_latch_survives_an_engine_rebuild(monkeypatch, tmp_path) -> None:
    from loguru import logger as loguru_logger

    monkeypatch.setattr(
        _HarnessEngine, "_micro_leg_decision", lambda *a, **k: (False, 0.0, 1.0)
    )
    messages: list[str] = []
    sink = loguru_logger.add(lambda m: messages.append(str(m)), level="WARNING")
    first = _HarnessEngine(tmp_path, cash=4.0)
    second = None
    try:
        _book(first)
        first._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1000.0)
        first.close()
        # Same condition id, rebuilt engine (selection/rotation rebuild): the
        # stable unfunded state must not log a second time.
        second = _HarnessEngine(tmp_path, cash=4.0)
        _book(second)
        second._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1001.0)
        assert second._min_size_suppressed is True
        assert sum("below the CLOB floor" in m for m in messages) == 1
    finally:
        loguru_logger.remove(sink)
        if second is not None:
            second.close()


def test_unfunded_log_fires_once_across_cash_drift(monkeypatch, tmp_path) -> None:
    from loguru import logger as loguru_logger

    engine = _engine(tmp_path, cash=4.00)
    monkeypatch.setattr(engine, "_micro_leg_decision", lambda *a, **k: (False, 0.0, 1.0))
    messages: list[str] = []
    sink = loguru_logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        for ts, cash in ((1000.0, 4.00), (1001.0, 4.01), (1002.0, 4.02)):
            engine.cash = cash
            engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, ts)
        assert engine.placed == []
        assert sum("below the CLOB floor" in m for m in messages) == 1
    finally:
        loguru_logger.remove(sink)
        engine.close()


def test_sub_five_share_slot_is_unfunded_and_never_retried(monkeypatch, tmp_path) -> None:
    engine = _engine(tmp_path, cash=4.0)
    monkeypatch.setattr(engine, "_micro_leg_decision", lambda *a, **k: (False, 0.0, 1.0))
    try:
        engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1000.0)
        assert engine.placed == []
        assert engine.active_quotes == {}
        assert engine._min_size_suppressed is True
        assert engine._quote_floor_unfunded is True
        # A second tick with the same cash neither places nor re-cancels/logs.
        cancels: list[str] = []
        original_cancel = engine._cancel_quote
        engine._cancel_quote = lambda qid: (cancels.append(qid), original_cancel(qid))[1]
        engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1001.0)
        assert engine.placed == []
        assert cancels == []
    finally:
        engine.close()


def test_streak_reduction_below_the_floor_suppresses_the_leg(monkeypatch, tmp_path) -> None:
    engine = _engine(tmp_path, cash=100.0)
    # YES leg's micro-risk streak asks for a 0.24x size: 20 * 0.24 = 4.80,
    # below the 5-share CLOB floor, so the leg is suppressed rather than placed
    # at 4.80. NO keeps the full size.
    def _decision(asset_id, side, price, mid, ts, label):
        return (False, 0.0, 0.24 if "YES" in str(label) else 1.0)

    monkeypatch.setattr(engine, "_micro_leg_decision", _decision)
    try:
        engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1000.0)
        placed = {qid: size for qid, _price, size, _ts in engine.placed}
        assert "BUY_YES" not in placed
        assert placed["BUY_NO"] == 20.0
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Solve-time property: every emitted slice is quotable at the venue's prices
# ---------------------------------------------------------------------------


def _quotable_candidate() -> dict:
    # YES 0.47 / NO 0.50 at a 2c offset on a 0.485 mid: pair 0.97, so the
    # 20-share lot is $19.40 and each leg clears the $5 exchange minimum.
    cand = _candidate(leg_yes=0.47, leg_no=0.50, min_size=20.0)
    cand["tick_size"] = 0.01
    return cand


def _assert_every_slice_is_quotable(result) -> None:
    for allocation in result.allocations:
        # 0.01-share grid, CLOB floor, and $1.00 notional on each leg.
        assert allocation.quote_size == pytest.approx(
            math.floor(allocation.quote_size * 100.0 + 1e-6) / 100.0
        )
        assert allocation.quote_size >= 5.0 - 1e-9
        assert allocation.quote_size * 0.97 <= allocation.allocated_capital + 1e-9
        assert allocation.quote_size * 0.47 >= 1.0 - 1e-9
        assert allocation.quote_size * 0.50 >= 1.0 - 1e-9


def test_every_emitted_slice_is_quotable_at_the_venue_prices() -> None:
    result = _solve([_quotable_candidate()], bankroll=20.50)
    assert len(result.allocations) == 1
    _assert_every_slice_is_quotable(result)


def test_slice_below_the_integer_lot_is_excluded() -> None:
    cand = _quotable_candidate()
    assert _solve([cand], bankroll=19.00).allocations == []
    funded = _solve([cand], bankroll=19.40).allocations
    assert len(funded) == 1
    assert funded[0].quote_size == 20.0
    _assert_every_slice_is_quotable(_solve([cand], bankroll=19.40))


def test_kkt_fallback_emits_the_same_quotable_count(monkeypatch) -> None:
    from polymarketbot.strategy.reward import allocator as allocator_module

    monkeypatch.setattr(allocator_module, "solve_milp", lambda *a, **k: None)
    result = _solve([_quotable_candidate()], bankroll=20.50)
    assert result.solver_name == "KKT_WATER_FILLING"
    assert len(result.allocations) == 1
    _assert_every_slice_is_quotable(result)


# ---------------------------------------------------------------------------
# Quote path: one refusal per market, then rotate
# ---------------------------------------------------------------------------


def test_cap_aware_quoting_places_a_seven_dollar_fractional_pair(monkeypatch, tmp_path) -> None:
    # The engine's wallet holds $1,000 but the slot's slice is $7: at a $0.94
    # pair that is 7.44 shares, above the 5-share CLOB floor, so the pair is
    # placed at 7.44 - fractional, not refused.
    engine = _engine(tmp_path, cash=1000.0)
    monkeypatch.setattr(engine, "_micro_leg_decision", lambda *a, **k: (False, 0.0, 1.0))
    engine._dynamic_budget_cap = 7.0
    engine._dynamic_pnl_baseline = 0.0
    try:
        engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1000.0)
        sizes = {qid: size for qid, _price, size, _ts in engine.placed}
        assert sizes == {"BUY_YES": 7.44, "BUY_NO": 7.44}
        assert getattr(engine, "_min_size_rotation_pending", False) is False
    finally:
        engine.close()


def test_cap_aware_quoting_places_the_full_pair_inside_the_slice(monkeypatch, tmp_path) -> None:
    engine = _engine(tmp_path, cash=1000.0)
    monkeypatch.setattr(engine, "_micro_leg_decision", lambda *a, **k: (False, 0.0, 1.0))
    engine._dynamic_budget_cap = 19.80
    engine._dynamic_pnl_baseline = 0.0
    try:
        engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1000.0)
        sizes = {qid: size for qid, _price, size, _ts in engine.placed}
        assert sizes == {"BUY_YES": 20.0, "BUY_NO": 20.0}
        assert getattr(engine, "_min_size_rotation_pending", False) is False
    finally:
        engine.close()


def test_quote_refusal_fires_once_then_rotates(tmp_path) -> None:
    from loguru import logger as loguru_logger
    from polymarketbot.fees import schedule_for_market
    from polymarketbot.live.engine import RealMoneyTradingEngine
    from polymarketbot.live.paper_venue import PaperClobClient, PaperCtfClient, PaperVenueState

    cid = "0xlots"
    state = PaperVenueState(initial_cash=500.0, uses_relayer=True, _injected_rtt_ms=10.0)
    state.register_market(
        cid,
        "20001",
        "20002",
        tick_size=0.01,
        fee_schedule=schedule_for_market({"conditionId": cid, "feesEnabled": False}),
        min_size=20.0,
    )
    clob = PaperClobClient(state)
    ctf = PaperCtfClient(state, uses_relayer=True)
    engine = RealMoneyTradingEngine(
        condition_id=cid,
        asset_id_yes="20001",
        asset_id_no="20002",
        clob_client=clob,
        ctf_client=ctf,
        initial_cash=500.0,
        quote_size=20.0,
        spread_offset_cents=1.0,
        daily_reward_rate=50.0,
        rewards_max_spread_cents=4.0,
        rewards_min_size=20.0,
        min_order_usd=5.0,
        fee_schedule=schedule_for_market({"conditionId": cid, "feesEnabled": False}),
        db_path=str(tmp_path / "lot_refusal.db"),
        ledger_path=str(tmp_path / "lot_refusal.ledger.json"),
        dry_run=False,
    )
    messages: list[str] = []
    sink = loguru_logger.add(lambda m: messages.append(str(m)), level="WARNING")
    try:
        now = time.time()
        state.on_book("20001", bids=[(0.48, 20.0)], asks=[(0.52, 100.0)], ts=now)
        state.on_book("20002", bids=[(0.48, 20.0)], asks=[(0.52, 100.0)], ts=now)
        engine.on_book_update("YES", [(0.48, 20.0)], [(0.52, 100.0)], timestamp=now)
        engine.on_book_update("NO", [(0.48, 20.0)], [(0.52, 100.0)], timestamp=now)
        engine.risk_manager.record_heartbeat(now)
        engine.trading_enabled = True

        # The KKT cap is one share short of the 20-share lot at this leg price.
        engine._set_quote("YES", "BUY", 0.48, 4.0, now)
        assert engine._min_size_rotation_pending is True
        assert engine._min_size_suppressed is True
        assert engine.active_quotes == {}
        assert sum("cannot be quoted" in m for m in messages) == 1

        # The partner leg (and any retry) is not quoted again: one refusal per
        # market, then the slot is left flat for rescue/rotation.
        engine._set_quote("NO", "BUY", 0.50, 4.0, now + 1.0)
        assert engine.active_quotes == {}
        assert sum("cannot be quoted" in m for m in messages) == 1
    finally:
        loguru_logger.remove(sink)
        engine.close()


def test_unfundable_slot_is_rotated_despite_accrued_rewards(monkeypatch, tmp_path) -> None:
    from polymarketbot.live.supervisor.switch import _hostile_market_reason_for_engine

    engine = _engine(tmp_path, cash=7.0)
    engine._min_size_rotation_pending = True
    # Rewards accrued before the refusal are not evidence the slot can still
    # earn: it cannot place a quote, so the supervisor must rescue or rotate it
    # rather than keeping it because its historical accrual is positive.
    engine.actual_market_reward_usd = 1.234
    market = {
        "condition_id": "0xFLOOR",
        "auto_selected": True,
        "token_yes": "YES_TOKEN",
        "token_no": "NO_TOKEN",
    }
    try:
        assert (
            _hostile_market_reason_for_engine(engine, market, 1000.0)
            == "insufficient_lot_cash"
        )
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Total integer capital reconciliation (gate #14: 87.02% vs 85% cap)
# ---------------------------------------------------------------------------


def _funded_book(n: int, *, cap: float, pair_sum: float = 0.97, lot: int = 20):
    funded = []
    for i in range(n):
        m = {
            "P": 500.0,
            "D": 100.0,
            "alpha": 1.0,
            "pair_sum": pair_sum,
            "lot_shares": lot,
            "capital_per_share": pair_sum,
            "existing_capital_usd": 0.0,
            "marginal_at_floor": 1.0 - i * 1e-6,
            "cand": {"condition_id": f"0xlot{i:04d}"},
        }
        funded.append((m, cap))
    return funded


def test_rounded_lots_over_the_cap_trim_the_lowest_value_tail() -> None:
    from polymarketbot.strategy.reward.allocator_candidates import (
        reconcile_integer_capital,
    )

    # 340 slices granted $18.75 each but resting 20 whole shares at 0.97 =
    # $19.40 each: integer notional $6,596 vs a $6,445 cap (87.0% of the
    # wallet on an 85% cap). The tail is trimmed; surviving slices keep their
    # whole-share lot, never a sub-lot shrink.
    funded = _funded_book(340, cap=18.75)
    base = 6445.0
    kept = reconcile_integer_capital(funded, base, label="TEST")
    assert 0 < len(kept) < 340
    # Never shrink a slice below its lot: every survivor rests the full lot.
    assert all(cap == pytest.approx(19.40) for _m, cap in kept)
    assert sum(cap for _m, cap in kept) <= base + 1e-9
    # The tail dropped is the lowest marginal yield (value order).
    kept_ids = {m["cand"]["condition_id"] for m, _cap in kept}
    dropped = {m["cand"]["condition_id"] for m, _c in funded} - kept_ids
    assert dropped == {f"0xlot{i:04d}" for i in range(len(kept), 340)}


def test_rounded_lots_under_the_cap_are_unchanged() -> None:
    from polymarketbot.strategy.reward.allocator_candidates import (
        reconcile_integer_capital,
    )

    funded = _funded_book(340, cap=18.75)  # $6,596 integer notional
    kept = reconcile_integer_capital(funded, 7000.0, label="TEST")
    assert len(kept) == 340
    assert {m["cand"]["condition_id"] for m, _c in kept} == {
        m["cand"]["condition_id"] for m, _c in funded
    }
    assert sum(cap for _m, cap in kept) == pytest.approx(340 * 19.40)


def test_fitted_pair_never_exceeds_the_slice_plus_measured_slack() -> None:
    from polymarketbot.live.supervisor.sizing import (
        SMALL_OVERAGE_TOLERANCE_USD,
        fit_pair_to_budget,
    )

    size, cost, cap = fit_pair_to_budget(
        pair_size=1000.0,
        pair_cost=1000.0 * 0.97,
        budget_usd=1000.0,
        total_wallet_usd=50_000.0,
        min_floor_size=20.0,
        allow_resize=True,
    )
    assert size >= 20.0
    assert cost <= 1000.0 + SMALL_OVERAGE_TOLERANCE_USD + 1e-9
    assert cap <= 1000.0 + SMALL_OVERAGE_TOLERANCE_USD + 1e-9


# ---------------------------------------------------------------------------
# Reward/queue economics, not the KKT slice, bound the resting pair
# ---------------------------------------------------------------------------

_RUN_DAY_POOL = 1_035.0     # venue rewardsDailyRate for the 2026-12-10 NO market
_RUN_COMPETING = 1_406.0    # measured in-band competing score at the fill
_RUN_MARKOUT_CENTS = 3.0    # measured adverse markout of a filled leg
_RUN_P_FILL = 0.0365        # measured per-placement fill probability at 1.5c


def _run_fill_policy():
    from polymarketbot.strategy.sizing import FillPolicyRow, FillPolicyTable

    return FillPolicyTable(
        horizon_s=400.0,
        scope="tick=1.0|band=3.5",
        rows=tuple(
            FillPolicyRow(
                ticks=k,
                p_fill=_RUN_P_FILL,
                p_fill_stderr=0.001,
                p_fill_ci_low=0.0,
                p_fill_ci_high=_RUN_P_FILL,
                adverse_markout_cents=_RUN_MARKOUT_CENTS,
                adverse_markout_stderr_cents=0.0,
                markout_fills=10,
                trials=1_000,
            )
            for k in range(5)
        ),
    )


def _run_measured_inputs():
    return {
        "competing_score": _RUN_COMPETING,
        "mid_price": 0.655,
        "trades_per_min": 2.0,
        "capital_usd": 10_917.35,
        "maker_fee_usd_per_share": 0.0,
        "fill_rows": _run_fill_policy(),
    }


def _run_market():
    return {
        "condition_id": "0x46375e6b36",
        "token_yes": "111",
        "token_no": "222",
        "mid_price": 0.655,
        "tick_size": 0.01,
        "tick_size_cents": 1.0,
        "daily_reward": _RUN_DAY_POOL,
        "max_spread": 3.5,
        "min_size": 20.0,
        "order_min_usd": 5.0,
        "competing_score_override": _RUN_COMPETING,
    }


def _run_context(monkeypatch, *, allocation_usd: float, configured_size: float):
    from types import SimpleNamespace

    from polymarketbot.live.supervisor import sizing as sizing_mod

    monkeypatch.setattr(
        sizing_mod, "measure_spread_inputs", lambda **kwargs: _run_measured_inputs()
    )
    monkeypatch.setattr(sizing_mod, "markout_tail_cents", lambda *a, **k: None)
    from polymarketbot.live.supervisor import portfolio as portfolio_mod

    monkeypatch.setattr(portfolio_mod, "markout_tail_cents", lambda *a, **k: None)
    args = SimpleNamespace(
        daily_reward=None,
        max_spread=None,
        min_size=None,
        competing_score=None,
        quote_size=None,
        spread_offset=None,
    )
    deps = SimpleNamespace(
        derive_quote_size=lambda **kwargs: configured_size,
        optimize_spread_offset=lambda **kwargs: (1.5, {}),
    )
    return SimpleNamespace(
        args=args,
        market=_run_market(),
        deps=deps,
        trading_bankroll=allocation_usd,
        total_wallet=allocation_usd,
        l2_session=None,
        comp_score=_RUN_COMPETING,
        quote_sz=0.0,
        spread_off=0.0,
        daily_rew=0.0,
        max_spr=0.0,
        min_sz=0.0,
        competing_override=False,
        spread_policy={},
    )


def test_slice_sized_pair_is_what_produced_the_11255_share_order() -> None:
    from polymarketbot.live.supervisor.sizing import (
        fit_pair_to_budget,
        matched_pair_quote_size,
    )

    # The old path: the slot was granted $10,917.35 and ``fit_pair_to_budget``
    # grew the pair to spend the whole slice at 0.64/0.33 ($0.97 a share).
    size, cost = matched_pair_quote_size(
        configured_size=10_917.0,
        mid_price=0.655,
        spread_offset_cents=1.5,
        tick_size=0.01,
        min_order_usd=5.0,
    )
    fitted, fitted_cost, cap = fit_pair_to_budget(
        pair_size=size,
        pair_cost=cost,
        budget_usd=10_917.35,
        total_wallet_usd=100_000.0,
        min_floor_size=20.0,
        allow_resize=True,
    )
    assert fitted == 11_255.0
    assert fitted_cost == pytest.approx(10_917.35, abs=0.01)
    assert fitted * 0.64 > 7_000.0   # the $7,203.20 NO resting notional
    assert cap > 10_000.0


def test_reward_bound_caps_the_pair_to_the_measured_break_even() -> None:
    from polymarketbot.live.supervisor.sizing import reward_bounded_pair_size

    cap, reason = reward_bounded_pair_size(
        mid_price=0.655,
        max_spread_cents=3.5,
        spread_offset_cents=1.5,
        tick_size_cents=1.0,
        daily_reward_pool=_RUN_DAY_POOL,
        competing_score=_RUN_COMPETING,
        maker_fee_usd_per_share=0.0,
        trades_per_min=2.0,
        fill_rows=_run_fill_policy(),
        min_floor_size=20.0,
    )
    # The pool's diminishing share against 1,406 competing score cannot pay for
    # the fills a slice-sized pair attracts; the break-even is ~34 shares, not
    # the 11,255 the $10,917 capital slice allowed.
    assert 20.0 <= cap <= 40.0
    assert "fill risk" in reason


def test_queue_fill_multiplier_orders_the_shield() -> None:
    from polymarketbot.fill_model import queue_fill_multiplier

    front = queue_fill_multiplier(0.0, 20_000.0, 34.0)
    deep = queue_fill_multiplier(1.0, 20_000.0, 34.0)
    assert 0.0 < deep < front
    assert queue_fill_multiplier(None) == 1.0


def test_queue_shield_tightens_the_reward_bound() -> None:
    from polymarketbot.live.supervisor.sizing import reward_bounded_pair_size

    inputs = {
        "mid_price": 0.655,
        "max_spread_cents": 3.5,
        "spread_offset_cents": 1.5,
        "tick_size_cents": 1.0,
        "daily_reward_pool": _RUN_DAY_POOL,
        "competing_score": _RUN_COMPETING,
        "maker_fee_usd_per_share": 0.0,
        "trades_per_min": 2.0,
        "fill_rows": _run_fill_policy(),
        "min_floor_size": 20.0,
    }
    base, _ = reward_bounded_pair_size(**inputs)
    front, front_reason = reward_bounded_pair_size(
        **inputs,
        queue_ratio=0.0,
        queue_level_size_shares=20_000.0,
        quote_size_shares=34.0,
    )
    deep, deep_reason = reward_bounded_pair_size(
        **inputs,
        queue_ratio=1.0,
        queue_level_size_shares=20_000.0,
        quote_size_shares=34.0,
    )
    assert base > 0.0
    # Front of the level is the most fill-exposed reading: a tighter cap than
    # the same book with the whole level ahead of us.
    assert front < deep
    assert "queue x" in front_reason and "queue x" in deep_reason


def test_markout_tail_is_measured() -> None:
    from polymarketbot.strategy.reward.fill_measurement import markout_tail_cents

    tail = markout_tail_cents(0.01)
    assert tail is not None and tail > 0.0


def test_markout_tail_tightens_the_reward_bound() -> None:
    from polymarketbot.live.supervisor.sizing import reward_bounded_pair_size

    inputs = {
        "mid_price": 0.655,
        "max_spread_cents": 3.5,
        "spread_offset_cents": 1.5,
        "tick_size_cents": 1.0,
        "daily_reward_pool": _RUN_DAY_POOL,
        "competing_score": _RUN_COMPETING,
        "maker_fee_usd_per_share": 0.0,
        "trades_per_min": 2.0,
        "fill_rows": _run_fill_policy(),
        "min_floor_size": 20.0,
    }
    base, _ = reward_bounded_pair_size(**inputs)
    tailed, reason = reward_bounded_pair_size(**inputs, tail_markout_cents=8.0)
    assert tailed < base
    assert "tail=8.00c" in reason


def _run2_fill_policy(*, p_fill: float, p_fill_ci_high: float):
    from polymarketbot.strategy.sizing import FillPolicyRow, FillPolicyTable

    # The actual 2026-12-10 01:54:53 artifact row: 2 fills in 47 trials at
    # 1c, markout 2.5c, zero measured dispersion.
    return FillPolicyTable(
        horizon_s=400.0,
        scope="tick=0.01|band=3.5",
        rows=tuple(
            FillPolicyRow(
                ticks=k,
                p_fill=p_fill,
                p_fill_stderr=0.02944248536262399,
                p_fill_ci_low=0.01174802937056972,
                p_fill_ci_high=p_fill_ci_high,
                adverse_markout_cents=2.5,
                adverse_markout_stderr_cents=0.0,
                markout_fills=2,
                trials=47,
            )
            for k in range(4)
        ),
    )


def test_thin_fill_sample_cannot_justify_the_run_pair() -> None:
    from polymarketbot.live.supervisor.sizing import reward_bounded_pair_size

    # Run 2 at 01:53:51: pool $1172/day, competing score 947, 2 fills in 47
    # trials, mid 0.57 and a 1c quote. The point estimate justified 1,220
    # shares ($695 NO notional); the same evidence's 95% upper fill rate does
    # not pay for even the venue lot, so the thin sample must refuse.
    cap, reason = reward_bounded_pair_size(
        mid_price=0.57,
        max_spread_cents=3.5,
        spread_offset_cents=1.0,
        tick_size_cents=1.0,
        daily_reward_pool=1_172.0,
        competing_score=947.0,
        maker_fee_usd_per_share=0.0,
        trades_per_min=2.0,
        fill_rows=_run2_fill_policy(p_fill=0.0425531914893617, p_fill_ci_high=0.1424878719385944),
        min_floor_size=200.0,
    )
    assert cap == 0.0
    assert "no size pays" in reason
    assert "95%" in reason


def test_point_estimate_of_the_same_row_is_the_unjustified_1220() -> None:
    from polymarketbot.live.supervisor.sizing import reward_bounded_pair_size

    # The same measured inputs priced at the point estimate reproduce the
    # resting pair the run actually carried; this pins what the confidence
    # bound is correcting, not a size the code should emit.
    cap, reason = reward_bounded_pair_size(
        mid_price=0.57,
        max_spread_cents=3.5,
        spread_offset_cents=1.0,
        tick_size_cents=1.0,
        daily_reward_pool=1_172.0,
        competing_score=947.0,
        maker_fee_usd_per_share=0.0,
        trades_per_min=2.0,
        fill_rows=_run2_fill_policy(p_fill=0.0425531914893617, p_fill_ci_high=0.0425531914893617),
        min_floor_size=200.0,
    )
    assert 1_200.0 <= cap <= 1_230.0
    assert "fill risk" in reason


def test_reward_bound_refuses_a_pool_that_cannot_pay_its_fills() -> None:
    from polymarketbot.live.supervisor.sizing import reward_bounded_pair_size

    cap, reason = reward_bounded_pair_size(
        mid_price=0.655,
        max_spread_cents=3.5,
        spread_offset_cents=1.5,
        tick_size_cents=1.0,
        daily_reward_pool=1.0,
        competing_score=_RUN_COMPETING,
        maker_fee_usd_per_share=0.0,
        trades_per_min=2.0,
        fill_rows=_run_fill_policy(),
        min_floor_size=20.0,
    )
    assert cap == 0.0
    assert "no size pays" in reason or "below the venue lot" in reason


def test_size_market_for_allocation_cannot_emit_the_slice_sized_pair(monkeypatch) -> None:
    from polymarketbot.live.supervisor.portfolio import size_market_for_allocation

    ctx = _run_context(monkeypatch, allocation_usd=10_917.35, configured_size=11_255.0)
    sized = size_market_for_allocation(
        ctx,
        market=ctx.market,
        allocation_usd=10_917.35,
        remaining_wallet_slack_usd=0.0,
    )
    assert sized is not None
    quote_size, spread_off, effective_cap, _policy, _comp = sized
    assert spread_off == 1.5
    # The KKT slice is a ceiling; the measured reward/queue break-even binds.
    assert quote_size <= 40.0
    assert effective_cap <= 40.0
    assert quote_size * 0.64 < 34.0   # NO leg notional, was $7,203.20
    assert quote_size * 0.97 <= 40.0  # matched-pair notional


def test_size_market_for_allocation_fits_a_thirty_four_dollar_slice(monkeypatch) -> None:
    from polymarketbot.live.supervisor.portfolio import size_market_for_allocation

    ctx = _run_context(monkeypatch, allocation_usd=34.0, configured_size=11_255.0)
    sized = size_market_for_allocation(
        ctx,
        market=ctx.market,
        allocation_usd=34.0,
        remaining_wallet_slack_usd=0.0,
    )
    assert sized is not None
    quote_size, _spread_off, effective_cap, _policy, _comp = sized
    # Shares are 0.01-lots, so the invariant is notional <= cap, not
    # shares <= cap: at a 0.97 pair, 34.89 shares cost $33.84.
    assert quote_size * 0.97 <= 34.0 + 1e-6
    assert effective_cap <= 34.0 + 1e-9


def test_apply_quote_sizing_caps_the_engine_quote_too(monkeypatch) -> None:
    from polymarketbot.live.supervisor.sizing import apply_quote_sizing

    ctx = _run_context(monkeypatch, allocation_usd=10_917.35, configured_size=11_255.0)
    assert apply_quote_sizing(ctx) is None
    assert ctx.quote_sz <= 40.0
    assert ctx.quote_sz * 0.64 < 34.0


def _resize_slot(*, no_shares: float = 1220.0, avg_cost_no: float = 0.57):
    from types import SimpleNamespace

    from polymarketbot.live.supervisor.portfolio import MarketSlot

    class _Engine:
        realized_pnl = 0.0

        def __init__(self) -> None:
            self.halted = False

        def get_position(self, condition_id=None):
            return SimpleNamespace(
                shares_yes=0.0,
                shares_no=no_shares,
                avg_cost_yes=0.0,
                avg_cost_no=avg_cost_no,
            )

        def _unrealized_pnl(self) -> float:
            return 0.0

        def halt_trading(self, reason, cancel=True) -> None:
            self.halted = True

    market = {
        "condition_id": "0x46375e6b36",
        "quote_size": 1220.0,
        "spread_offset_cents": 1.0,
    }
    return MarketSlot(
        market=market,
        engine=_Engine(),
        allocated_capital_usd=1195.60,
        quote_sz=1220.0,
        spread_off=1.0,
        spread_policy=None,
        comp_score=2056.55,
    )


def test_reward_shrink_never_marks_held_inventory_unfunded(monkeypatch) -> None:
    from types import SimpleNamespace

    from polymarketbot.live.supervisor import portfolio as portfolio_mod

    slot = _resize_slot()
    ctx = SimpleNamespace(total_wallet=100_000.0, l2_session=None)
    seen: dict = {}

    def _size(*args, **kwargs):
        seen.update(kwargs)
        # The 01:54:56 resize: fresh epoch score 2056, bound $492.94 / 503sh.
        return 503.0, 1.0, 492.94, {}, 2056.55

    monkeypatch.setattr(portfolio_mod, "size_market_for_allocation", _size)
    monkeypatch.setattr(portfolio_mod, "sync_engine_capital_limits", lambda *a, **k: None)

    assert portfolio_mod.apply_slot_capital_allocation(ctx, slot, 492.94) is True
    # 1220 NO at 0.57 cost $695.40; the slice may not fall below it or the
    # quote path reads cash $0 and the de-skew cannot price the sleeve.
    assert slot.allocated_capital_usd == pytest.approx(695.40, abs=0.01)
    assert seen["competing_score_override"] == pytest.approx(2056.55)


def test_zero_reward_bound_keeps_held_inventory_funded(monkeypatch) -> None:
    from types import SimpleNamespace

    from polymarketbot.live.supervisor import portfolio as portfolio_mod

    slot = _resize_slot()
    ctx = SimpleNamespace(total_wallet=100_000.0, l2_session=None)
    monkeypatch.setattr(portfolio_mod, "size_market_for_allocation", lambda *a, **k: None)
    monkeypatch.setattr(portfolio_mod, "sync_engine_capital_limits", lambda *a, **k: None)

    assert portfolio_mod.apply_slot_capital_allocation(ctx, slot, 200.0) is False
    assert slot.draining is True
    assert slot.allocated_capital_usd == pytest.approx(695.40, abs=0.01)
    assert slot.engine.halted is True


def _nvidia_run3_fill_policy():
    from polymarketbot.strategy.sizing import FillPolicyRow, FillPolicyTable

    # 2026-12-10 04:14:38, tick=0.001 band=4.5, depth 1: mean adverse markout
    # -0.2527c with 0.1376c dispersion over 37 fills. The 95% UCB is -0.026c.
    row = FillPolicyRow(
        ticks=1,
        p_fill=0.29365079365079366,
        p_fill_stderr=0.02,
        p_fill_ci_low=0.24,
        p_fill_ci_high=0.3783319096878027,
        adverse_markout_cents=-0.2527027027027023,
        adverse_markout_stderr_cents=0.13758516780559904,
        markout_fills=37,
        trials=126,
    )
    return FillPolicyTable(
        horizon_s=400.0,
        scope="tick=0.001|band=4.5",
        rows=tuple(FillPolicyRow(**{**row.__dict__, "ticks": k}) for k in range(6)),
    )


def test_negative_markout_dispersion_still_bounds_the_run3_nvidia_pair() -> None:
    from polymarketbot.live.supervisor.sizing import reward_bounded_pair_size

    # Run 3: pool $64/day, score 1451, 0.15c quote at a 0.15 mid. The raw
    # allocation-derived pair was 6,224 shares; the mean markout is negative
    # but its dispersion is not zero, so the measured bound must remain finite.
    cap, reason = reward_bounded_pair_size(
        mid_price=0.15,
        max_spread_cents=4.5,
        spread_offset_cents=0.15,
        tick_size_cents=0.1,
        daily_reward_pool=64.0,
        competing_score=1_451.0,
        maker_fee_usd_per_share=0.0,
        trades_per_min=2.0,
        fill_rows=_nvidia_run3_fill_policy(),
        min_floor_size=20.0,
    )
    assert cap == 0.0
    assert "no size pays" in reason
    assert "markout<=0.23c" in reason


def test_negative_markout_bound_is_never_infinite() -> None:
    from polymarketbot.live.supervisor.sizing import reward_bounded_pair_size

    # Even against a thin measured competing book, the dispersion keeps the
    # bound finite; it cannot fall back to "allocation is the only bound".
    cap, reason = reward_bounded_pair_size(
        mid_price=0.15,
        max_spread_cents=4.5,
        spread_offset_cents=0.15,
        tick_size_cents=0.1,
        daily_reward_pool=64.0,
        competing_score=211.0,
        maker_fee_usd_per_share=0.0,
        trades_per_min=2.0,
        fill_rows=_nvidia_run3_fill_policy(),
        min_floor_size=20.0,
    )
    assert 20.0 <= cap < 100.0
    assert "fill risk" in reason
