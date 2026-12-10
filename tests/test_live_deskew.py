"""Tier-2 de-skew capital recycling, flight accounting and whipsaw refusal."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from polymarketbot.fees import FeeSchedule
from polymarketbot.live.engine.accounting import AccountingMixin
from polymarketbot.live.engine.deskew import DeskewMixin, Tier2Flight
from polymarketbot.live.engine.markout import RealMoneyFillRecord
from polymarketbot.live.quoting import QuotingMixin
from polymarketbot.live.store import StoreMixin
from polymarketbot.live.supervisor.portfolio import MarketSlot, PortfolioCoordinator
from polymarketbot.strategy.reward.deskew import (
    DeSkewDecision,
    DeSkewPathway,
    DynamicDeSkewOptimizer,
    load_deskew_calibration,
)
from polymarketbot.strategy.venue.clob import OrderPlacementResult


class _CashEngine(DeskewMixin, AccountingMixin):
    """Engine stub whose cash follows the venue-free collateral contract.

    ``_locked_already_in_balance = False`` is the real CLOB wallet reading:
    ``cash`` is the free balance, a resting BUY's collateral was already
    deducted when it was placed, and a confirmed cancel releases it back.
    """

    def __init__(
        self,
        *,
        cash: float,
        resting_bid: tuple[float, float] | None,
        shares_yes: float = 0.0,
        avg_cost_yes: float = 0.0,
    ) -> None:
        self.cash = float(cash)
        self.dry_run = False
        self._locked_already_in_balance = False
        self._portfolio_coordinator = None
        self.condition_id = "0xmarket"
        self.active_quotes: dict[str, dict] = {}
        self.locked_cash = 0.0
        self.shares_yes = float(shares_yes)
        self.avg_cost_yes = float(avg_cost_yes)
        self.shares_no = 0.0
        self.avg_cost_no = 0.0
        self.risk_manager = type(
            "Risk",
            (),
            {
                "config": type(
                    "Cfg",
                    (),
                    {
                        "max_position_cost_per_market": None,
                        "max_portfolio_inventory_usd": None,
                        "allow_short": False,
                    },
                )(),
                "kill_switch_active": False,
                "portfolio_state": type("State", (), {"is_halted": False})(),
            },
        )()
        if resting_bid is not None:
            price, size = resting_bid
            self.active_quotes["q_bid"] = {
                "quote_id": "q_bid",
                "market": self.condition_id,
                "token_side": "NO",
                "side": "BUY",
                "price": float(price),
                "size": float(size),
                "size_matched": 0.0,
            }

    def _cancel_quote(self, qid: str) -> None:
        """Mimic ``QuotesMixin._cancel_quote`` on a confirmed cancellation."""
        qdata = self.active_quotes.get(qid)
        if not qdata:
            return
        self._release_reserved_cash(qdata)
        self.active_quotes.pop(qid, None)
        self.locked_cash = self._compute_locked_cash()

    def _inventory_value(self) -> float:
        return self.shares_yes * self.avg_cost_yes


def test_pair_completing_cross_recycles_its_own_resting_collateral():
    """Alloc 19.60, inventory 14.80, locked 5.00: the 5.40 cross must fund."""
    allocation_usd = 19.60
    inventory_usd = 14.80
    locked_usd = 5.00
    cross_size = 20.0
    cross_price = 0.27
    notional_usd = cross_size * cross_price

    assert notional_usd == pytest.approx(5.40)
    assert allocation_usd - inventory_usd < notional_usd

    engine = _CashEngine(
        cash=allocation_usd - inventory_usd,
        resting_bid=(locked_usd / cross_size, cross_size),  # exactly $5.00 locked
        shares_yes=cross_size,
        avg_cost_yes=inventory_usd / cross_size,
    )
    assert engine.get_locked_cash() == pytest.approx(locked_usd)

    # Starved while the engine's own bid still holds the collateral.
    refusal = DeskewMixin._taker_risk_refusal(engine, "NO", "BUY", cross_size, cross_price)
    assert refusal is not None and "free cash" in refusal
    assert engine.get_cash() < notional_usd

    # The cross replaces that bid: its collateral comes back before the gate.
    DeskewMixin._cancel_replaced_tier2_quotes(engine, "NO", "BUY")
    assert engine.get_locked_cash() == pytest.approx(0.0)
    assert engine.get_cash() == pytest.approx(9.80)
    assert (
        DeskewMixin._taker_risk_refusal(engine, "NO", "BUY", cross_size, cross_price)
        is None
    )

    # Booking the cross never takes free cash negative.
    engine._reserve_cash_for_buy(cross_size, cross_price)
    assert engine.get_cash() == pytest.approx(4.40)
    assert engine.get_cash() >= 0.0


def test_portfolio_funds_a_pair_completing_cross_from_free_cash():
    """Alloc 19.60, 20 NO at cost 14.80, venue free 5.40: the 5.40 cross funds."""
    allocation_usd = 19.60
    inventory_usd = 14.80
    cross_size = 20.0
    cross_price = 0.27
    notional_usd = cross_size * cross_price
    venue_free = 5.40

    engine = _CashEngine(cash=venue_free, resting_bid=None)
    engine.shares_no = cross_size
    engine.avg_cost_no = inventory_usd / cross_size
    coord = PortfolioCoordinator(
        budget_cap_usd=allocation_usd,
        total_wallet_usd=allocation_usd,
        venue_free_cash=venue_free,
        dry_run=False,
    )
    coord.attach_slot(
        MarketSlot(
            market={"condition_id": "0xmarket", "question": "Pair completion"},
            engine=engine,
            allocated_capital_usd=allocation_usd,
            quote_sz=cross_size,
            spread_off=1.0,
        )
    )

    # The plain slice view is starved by the inventory it already paid for.
    assert coord.available_cash_for_engine(engine) == pytest.approx(4.80)
    assert notional_usd > coord.available_cash_for_engine(engine)

    # Completing the pair is risk-reducing: the held NO's basis is recycled and
    # only the unhedged part would consume slice cash, so the venue's free
    # collateral is what funds the leg.
    assert (
        coord.pair_completion_headroom(engine, "YES", cross_size, cross_price)
        == pytest.approx(venue_free)
    )
    assert (
        DeskewMixin._taker_risk_refusal(engine, "YES", "BUY", cross_size, cross_price)
        is None
    )

    # The whole notional still has to exist in cash at the venue.
    assert (
        DeskewMixin._taker_risk_refusal(engine, "YES", "BUY", cross_size, 0.30)
        is not None
    )
    # An unpaired BUY gets no relief from the paired basis.
    bare = _CashEngine(cash=4.80, resting_bid=None)
    bare._portfolio_coordinator = None
    assert (
        coord.pair_completion_headroom(bare, "YES", 5.40 / 0.27, 0.27)
        == pytest.approx(4.80)
    )

    # Booking the cross never takes free cash negative.
    engine._reserve_cash_for_buy(cross_size, cross_price)
    assert engine.get_cash() >= 0.0


def test_a_pair_completing_buy_nets_the_matched_shares_out_of_both_caps():
    """Run evidence: 20 NO @ $0.74 held, inventory $102.22, cap $102.09.

    The old gate charged the whole YES leg ($102.22 + $5.40 = $107.62) and
    refused 12 times. Those 20 YES shares complete the held NO, so they are a
    set worth par: the matched basis leaves the measured inventory and only
    the unhedged remainder adds cost.
    """
    cap = 102.09
    owned_no = 20.0
    avg_no = 0.74
    price = 0.27
    inventory_value = 102.22
    assert inventory_value + owned_no * price > cap  # the measured refusal

    engine = _CashEngine(cash=100.0, resting_bid=None)
    engine.shares_no = owned_no
    engine.avg_cost_no = avg_no
    engine._inventory_value = lambda: inventory_value
    cfg = engine.risk_manager.config
    cfg.max_position_cost_per_market = cap
    cfg.max_portfolio_inventory_usd = cap

    # Fully paired: the complete set adds no directional inventory.
    assert (
        DeskewMixin._taker_risk_refusal(engine, "YES", "BUY", owned_no, price) is None
    )

    # Half the cross is unhedged; that part, and only that part, is charged.
    assert (
        DeskewMixin._taker_risk_refusal(engine, "YES", "BUY", owned_no + 10.0, price)
        is None
    )

    # 180 unhedged shares at $0.27 still breach the inventory cap.
    refusal = DeskewMixin._taker_risk_refusal(
        engine, "YES", "BUY", owned_no + 180.0, price
    )
    assert refusal is not None and "inventory" in refusal


def test_a_pair_completing_buy_counts_the_unhedged_remainder_once():
    """Per-market cost: matched shares are not charged twice, unhedged are."""
    engine = _CashEngine(cash=100.0, resting_bid=None)
    engine.shares_yes = 10.0
    engine.avg_cost_yes = 0.60
    engine.shares_no = 20.0
    engine.avg_cost_no = 0.74
    cfg = engine.risk_manager.config
    cfg.max_position_cost_per_market = 10.0

    # 25 YES: 20 pair with the held NO, 5 unhedged at $0.50 = $2.50 added to
    # the already-owned $6.00 YES basis.
    assert DeskewMixin._taker_risk_refusal(engine, "YES", "BUY", 25.0, 0.50) is None
    # 60 YES: 40 unhedged at $0.50 = $20.00, taking the cost to $26 above $10.
    refusal = DeskewMixin._taker_risk_refusal(engine, "YES", "BUY", 60.0, 0.50)
    assert refusal is not None and "cost" in refusal


def test_a_repeated_refusal_logs_once_per_deskew_interval():
    """The same refused cross fired 12 warnings in 6 seconds; report it once."""
    calls: list[tuple] = []

    class _Engine(_CashEngine):
        trading_enabled = True
        market_closed = False
        deskew_min_interval_s = 30.0
        tick_size = 0.01
        _deskew_order = None
        _last_deskew_attempt_ts = -1e9
        _last_clob_rtt_ms = None
        quote_size = 100.0

        def has_fresh_book(self, token_side, max_age=None):
            return True

        def _marketable_price(self, token_side, side):
            return self.price

        def round_quote_price(self, price, token_side):
            return float(price)

        def _tier2_target_size(self, decision, target_token, target_side):
            return 20.0

        def _await_tier2_landing(self, pathway):
            raise AssertionError("a refused cross must not pay the flight")

        def _taker_risk_refusal(self, *args):
            calls.append(args)
            return "taker BUY $5.4000 exceeds free cash $0.0000"

    stub = _Engine(cash=0.0, resting_bid=None)
    stub.price = 0.27

    class _Decision:
        target_token = "NO"
        action_side = "BUY"
        pathway = DeSkewPathway.DIRECT_CROSS
        target_price = 0.27
        target_size = 20.0
        synthetic_savings_cents = 0.0
        reason = "test"

    messages: list[str] = []
    from loguru import logger

    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        assert DeskewMixin._execute_tier2_taker_deskew(stub, _Decision(), 100.0) is True
        # Same size and book inside the deskew interval: not even re-gated.
        assert DeskewMixin._execute_tier2_taker_deskew(stub, _Decision(), 105.0) is True
        assert len(calls) == 1
        assert len([m for m in messages if "exceeds free cash" in m]) == 1

        # Interval elapsed: one new attempt and one new line.
        assert DeskewMixin._execute_tier2_taker_deskew(stub, _Decision(), 140.0) is True
        assert len(calls) == 2
        assert len([m for m in messages if "exceeds free cash" in m]) == 2

        # A book move is a new decision even inside the interval.
        stub.price = 0.28
        assert DeskewMixin._execute_tier2_taker_deskew(stub, _Decision(), 141.0) is True
        assert len(calls) == 3
        lines = [m for m in messages if "exceeds free cash" in m]
        assert len(lines) == 3

        # ... and the new decision is itself deduped until it changes.
        assert DeskewMixin._execute_tier2_taker_deskew(stub, _Decision(), 142.0) is True
        assert len(calls) == 3
        assert len([m for m in messages if "exceeds free cash" in m]) == 3
    finally:
        logger.remove(sink)


def test_cross_is_refused_before_the_flight_sleep(monkeypatch):
    """A capital refusal must not pay the ~1.6 s flight first."""

    class _Engine(_CashEngine):
        trading_enabled = True
        market_closed = False
        deskew_min_interval_s = 0.0
        _deskew_order = None
        _last_deskew_attempt_ts = -1e9
        _last_clob_rtt_ms = None
        quote_size = 100.0

        def has_fresh_book(self, token_side, max_age=None):
            return True

        def _marketable_price(self, token_side, side):
            return 0.27

        def round_quote_price(self, price, token_side):
            return float(price)

        def _tier2_target_size(self, decision, target_token, target_side):
            return 20.0

        def _await_tier2_landing(self, pathway):
            raise AssertionError("the cross slept before it was approved")

    stub = _Engine(cash=0.0, resting_bid=None)

    class _Decision:
        target_token = "NO"
        action_side = "BUY"
        pathway = DeSkewPathway.DIRECT_CROSS
        target_price = 0.27
        target_size = 20.0
        synthetic_savings_cents = 0.0
        reason = "test"

    assert DeskewMixin._execute_tier2_taker_deskew(stub, _Decision(), 1.0) is True


def test_flight_log_carries_the_block_interval(monkeypatch):
    """clob rtt + taker delay + block = flight, and that sum is what was slept."""
    slept: list[float] = []
    monkeypatch.setattr(
        "polymarketbot.live.engine.deskew.time.sleep", lambda s: slept.append(float(s))
    )
    monkeypatch.setattr(
        "polymarketbot.live.engine.deskew.load_measured_block_interval_s",
        lambda: 2.0,
    )

    class _Engine(DeskewMixin):
        def _measured_clob_rtt_s(self):
            return 0.2

        def _taker_delay_s(self):
            return 0.25

    messages: list[str] = []
    from loguru import logger

    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        flight = DeskewMixin._await_tier2_landing(_Engine(), DeSkewPathway.SYNTHETIC_MERGE)
    finally:
        logger.remove(sink)

    assert flight == Tier2Flight(clob_rtt_s=0.2, taker_delay_s=0.25, block_s=2.0)
    assert slept == [0.2, 0.25, 2.0]
    assert flight.total_s == pytest.approx(sum(slept))

    line = next(message for message in messages if "Tier 2 flight" in message)
    assert "clob rtt 0.200s" in line
    assert "taker delay 0.250s" in line
    assert "block 2.000s" in line
    assert "= 2.450s" in line


def _production_optimizer(**overrides) -> DynamicDeSkewOptimizer:
    calibration = load_deskew_calibration()
    assert calibration is not None, "the shipped de-skew calibration must load"
    kwargs: dict[str, object] = {
        "quote_size": 20.0,
        "bankroll": 3000.0,
        "cash_reserve": 0.0,
        "taker_fee_bps": 0.0,
        "calibration": calibration,
        "mid_price": 0.49,
        "time_to_resolution_days": 7.0,
        "spread_cents": 1.0,
        "trades_per_min": 0.5,
        "rewards_min_size": 5.0,
    }
    kwargs.update(overrides)
    return DynamicDeSkewOptimizer(**kwargs)  # type: ignore[arg-type]


def test_a_fresh_position_is_never_crossed():
    """The 0.62 s buy->sell whipsaw: hold and let the pair complete instead."""
    optimizer = _production_optimizer()
    floor_s = optimizer.calibration.holding_min_seconds
    assert floor_s > 1.0  # the fitted P10 round-trip holding, not a hand value

    def evaluate(holding_s: float):
        return optimizer.evaluate_skew(
            shares_yes=0.0,
            shares_no=120.0,
            best_bid_yes=0.48,
            best_ask_yes=0.50,
            best_bid_no=0.50,
            best_ask_no=0.52,
            holding_time_seconds=holding_s,
            micro_price_drift_cents=3.0,
        )

    fresh = evaluate(0.62)
    assert fresh.pathway == DeSkewPathway.HOLD_STABLE
    assert "minimum round-trip holding" in fresh.reason

    seasoned = evaluate(floor_s)
    assert seasoned.pathway in (
        DeSkewPathway.SYNTHETIC_MERGE,
        DeSkewPathway.DIRECT_CROSS,
    )


def test_a_toxic_cross_must_clear_its_own_friction():
    """Toxic drift worth less than the half-spread + fee is held, not crossed."""
    calibration = load_deskew_calibration()
    assert calibration is not None
    optimizer = _production_optimizer()

    # Four-cent spread -> 2c half-spread; the drift is above the fitted
    # toxicity trigger but below that friction, so the cross is not worth it.
    decision = optimizer.evaluate_skew(
        shares_yes=0.0,
        shares_no=120.0,
        best_bid_yes=0.47,
        best_ask_yes=0.51,
        best_bid_no=0.49,
        best_ask_no=0.53,
        holding_time_seconds=60.0,
        micro_price_drift_cents=1.5,
    )
    assert decision.pathway == DeSkewPathway.HOLD_STABLE
    assert "crossing friction" in decision.reason


def test_g3k_aged_inventory_holds_instead_of_a_negative_savings_cross():
    """A cross that loses to holding is still a hold *inside* the fitted bound.

    The fitted holding model prices a held position at the measured mean loss
    for its inventory band; with the 2c book the best exit earns less than
    that, so both pathways lose to simply keeping the inventory - for as long
    as the fit says the inventory may be kept. 2026-12-10 showed the other
    half of this rule: a position held past the fitted maximum holding is not
    a holding alternative at all (the age trigger above already fires), and a
    11255-share one-sided NO was held for 53 minutes because this node vetoed
    that exit on a single-horizon markout. Same book, before the bound.
    """
    optimizer = _production_optimizer(taker_fee_bps=75.0)
    decision = optimizer.evaluate_skew(
        shares_yes=204.0,
        shares_no=0.0,
        best_bid_yes=0.25,
        best_ask_yes=0.26,
        best_bid_no=0.74,
        best_ask_no=0.75,
        holding_time_seconds=optimizer.max_holding_seconds * 0.5,
    )
    assert decision.pathway == DeSkewPathway.HOLD_STABLE
    assert decision.measured is True
    assert decision.synthetic_savings_cents >= 0.0
    assert "fitted holding cost" in decision.reason

    # One second past the fitted maximum holding: the fit's own answer is the
    # exit, and the reported savings still come from the measured exit pair.
    aged = optimizer.evaluate_skew(
        shares_yes=204.0,
        shares_no=0.0,
        best_bid_yes=0.25,
        best_ask_yes=0.26,
        best_bid_no=0.74,
        best_ask_no=0.75,
        holding_time_seconds=optimizer.max_holding_seconds,
    )
    assert aged.pathway in (DeSkewPathway.SYNTHETIC_MERGE, DeSkewPathway.DIRECT_CROSS)
    assert aged.synthetic_savings_cents >= 0.0
    assert "no longer a priced alternative" in aged.reason


def test_an_unusable_holding_model_holds_on_a_measured_basis(monkeypatch):
    """No fitted holding markout means no cross, with the refusal logged."""
    optimizer = _production_optimizer()
    monkeypatch.setattr(optimizer, "_holding_cost_cents", lambda *args: None)

    messages: list[str] = []
    from loguru import logger

    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        decision = optimizer.evaluate_skew(
            shares_yes=204.0,
            shares_no=0.0,
            best_bid_yes=0.25,
            best_ask_yes=0.26,
            best_bid_no=0.74,
            best_ask_no=0.75,
            holding_time_seconds=3000.0,
        )
    finally:
        logger.remove(sink)

    assert decision.pathway == DeSkewPathway.HOLD_STABLE
    assert decision.measured is False
    assert "measured-basis refusal" in decision.reason
    assert any("measured-basis refusal" in line for line in messages)


class _ExecEngine(_CashEngine):
    """Live-path stub with a displayed depth snapshot and no real flight."""

    def __init__(
        self,
        *,
        shares_yes: float,
        price: float = 0.25,
        depth: dict | None = None,
        quote_size: float = 200.0,
    ) -> None:
        super().__init__(
            cash=1000.0,
            resting_bid=None,
            shares_yes=shares_yes,
            avg_cost_yes=price,
        )
        self.trading_enabled = True
        self.market_closed = False
        self.dry_run = False
        self.deskew_min_interval_s = 30.0
        self.tick_size = 0.01
        self.quote_size = float(quote_size)
        self._deskew_order = None
        self._last_deskew_attempt_ts = -1e9
        self._last_clob_rtt_ms = 0.001
        self.fee_schedule = FeeSchedule(rate=0.0)
        self.neg_risk = False
        self.fee_rate_bps = 0
        self.min_order_usd = 1.0
        self.asset_id_yes = "1111"
        self.asset_id_no = "2222"
        self._book_depth = depth or {}
        self._book_ts = {"YES": 1e12, "NO": 1e12}
        self._best_bids = {"YES": price, "NO": round(1.0 - price, 4)}
        self._best_asks = {"YES": round(price + 0.01, 4), "NO": round(1.0 - price + 0.01, 4)}
        self._prices: list[float] = []
        self.placed: list[dict] = []
        self.fills_history: list[RealMoneyFillRecord] = []
        self.fill_next = 0.0
        self.clob_client = type("Clob", (), {"place_order": self._place})()

    def _place(self, **kwargs) -> OrderPlacementResult:
        self.placed.append(dict(kwargs))
        return OrderPlacementResult(
            success=True,
            order_id=f"deskew_{len(self.placed)}",
            status="LIVE",
            side=str(kwargs["side"]),
            price=float(kwargs["price"]),
            size=float(kwargs["size"]),
            is_dry_run=False,
        )

    def has_fresh_book(self, token_side, max_age=None) -> bool:
        return True

    def get_best_bid_ask(self, token_side):
        tok = str(token_side).upper()
        return self._best_bids.get(tok), self._best_asks.get(tok)

    def _marketable_price(self, token_side, side):
        if self._prices:
            return self._prices.pop(0)
        bid, ask = self.get_best_bid_ask(token_side)
        return ask if str(side).upper() == "BUY" else bid

    def round_quote_price(self, price, token_side):
        return float(price)

    def _await_tier2_landing(self, pathway):
        return Tier2Flight(clob_rtt_s=0.0, taker_delay_s=0.0)

    def _record_deskew_event(self, decision, ts):
        return None

    def sync_live_orders_and_fills(self, timestamp=None):
        """Book the configured slice against the tracked deskew order once."""
        order = self._deskew_order
        if order is None or self.fill_next <= 0.0:
            return []
        qid = str(order.get("quote_id", ""))
        tracked = self.active_quotes.get(qid)
        if tracked is not None:
            fill = float(self.fill_next)
            tracked["size_matched"] = fill
            self.fills_history.append(
                RealMoneyFillRecord(
                    fill_id="fill_partial",
                    timestamp=float(timestamp or 0.0),
                    condition_id=self.condition_id,
                    token_side=str(order["token_side"]),
                    side=str(order["side"]),
                    fill_price=float(order["price"]),
                    fill_size=fill,
                    is_maker=False,
                    order_id=str(order["order_id"]),
                    notes="partial deskew fill",
                )
            )
            if str(order["side"]).upper() == "SELL":
                self.shares_yes -= fill
            else:
                self.shares_no += fill
        self.active_quotes.pop(qid, None)
        self.fill_next = 0.0
        return []


def _sell_decision(size: float = 204.0, *, savings: float = 0.25) -> DeSkewDecision:
    return DeSkewDecision(
        pathway=DeSkewPathway.DIRECT_CROSS,
        urgency_level="CRITICAL_PANIC",
        target_token="YES",
        action_side="SELL",
        order_type="MARKET_TAKER",
        target_price=0.25,
        target_size=size,
        expected_cost_bps=0.0,
        synthetic_savings_cents=savings,
        reason="test",
    )


def test_executable_depth_is_the_displayed_size_at_the_touched_side():
    engine = _ExecEngine(
        shares_yes=204.0,
        depth={
            "YES": ([(0.25, 14.0), (0.24, 300.0)], [(0.26, 7.0), (0.27, 80.0)]),
        },
    )
    assert DeskewMixin._displayed_executable_depth(engine, "YES", "SELL", 0.25) == pytest.approx(14.0)
    assert DeskewMixin._displayed_executable_depth(engine, "YES", "BUY", 0.26) == pytest.approx(7.0)


def test_tier2_size_is_bounded_by_the_displayed_depth():
    engine = _ExecEngine(
        shares_yes=204.0,
        depth={"YES": ([(0.25, 14.0)], [(0.26, 300.0)])},
    )
    decision = _sell_decision(204.0)

    assert DeskewMixin._execute_tier2_taker_deskew(engine, decision, 100.0) is True

    assert len(engine.placed) == 1
    assert engine.placed[0]["size"] == pytest.approx(14.0)
    # The intended inventory exit stays visible so the residual can be priced.
    assert engine._deskew_order["size"] == pytest.approx(14.0)
    assert engine._deskew_order["target_size"] == pytest.approx(204.0)


def test_a_depth_limited_slice_reconciles_and_redecides_the_residual():
    engine = _ExecEngine(
        shares_yes=204.0,
        depth={"YES": ([(0.25, 14.0)], [(0.26, 300.0)])},
    )
    decision = _sell_decision(204.0)

    assert DeskewMixin._execute_tier2_taker_deskew(engine, decision, 100.0) is True
    first_order = dict(engine._deskew_order)

    messages: list[str] = []
    from loguru import logger

    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        engine.fill_next = 14.0
        # The retry interval has elapsed; the venue booked the 14-share slice.
        assert DeskewMixin._execute_tier2_taker_deskew(engine, decision, 131.0) is True
    finally:
        logger.remove(sink)

    reconciled = next(m for m in messages if "fill reconciled" in m)
    assert "filled 14.00 / target 204.00" in reconciled
    assert "residual 190.00" in reconciled
    # The residual re-enters the router with a fresh 190-share inventory exit.
    assert len(engine.placed) == 2
    assert first_order["order_id"] != engine._deskew_order["order_id"]
    assert engine._deskew_order["target_size"] == pytest.approx(190.0)
    assert engine.placed[1]["size"] == pytest.approx(14.0)


def test_landing_slippage_beyond_measured_refuses_the_cross():
    engine = _ExecEngine(
        shares_yes=204.0,
        depth={"YES": ([(0.25, 500.0)], [(0.26, 500.0)])},
    )
    # Decision reads 0.25; the book gaps to 0.20 before landing while the
    # decision-time spread is only 1c, so 5c of adverse move is unmeasured.
    engine._prices = [0.25, 0.20]
    decision = _sell_decision(204.0)

    messages: list[str] = []
    from loguru import logger

    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        assert DeskewMixin._execute_tier2_taker_deskew(engine, decision, 100.0) is True
    finally:
        logger.remove(sink)

    assert engine.placed == []
    assert any("measured slippage" in line for line in messages)


def test_an_empty_displayed_book_refuses_rather_than_firing_blind():
    engine = _ExecEngine(
        shares_yes=204.0,
        depth={"YES": ([(0.20, 40.0)], [(0.26, 40.0)])},
    )
    decision = _sell_decision(204.0)

    messages: list[str] = []
    from loguru import logger

    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        assert DeskewMixin._execute_tier2_taker_deskew(engine, decision, 100.0) is True
    finally:
        logger.remove(sink)

    assert engine.placed == []
    assert any("no displayed depth" in line for line in messages)


def test_a_negative_savings_cross_never_reaches_the_venue():
    """The G3k #2 decision (-0.37c savings) is refused at the execution gate."""
    engine = _ExecEngine(
        shares_yes=204.0,
        depth={"YES": ([(0.25, 500.0)], [(0.26, 500.0)])},
    )
    decision = _sell_decision(204.0, savings=-0.370)

    messages: list[str] = []
    from loguru import logger

    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        assert DeskewMixin._execute_tier2_taker_deskew(engine, decision, 100.0) is True
    finally:
        logger.remove(sink)

    assert engine.placed == []
    assert engine._deskew_order is None
    assert any("negative versus holding" in line for line in messages)


def test_a_book_refresh_flight_is_not_logged_as_a_cross(monkeypatch):
    """The flatten pays a round trip to re-read a book; that is not a cross.

    Run 4 logged three "Tier 2 flight ... before the cross is priced" lines for
    a run that placed no order at all, so the audit counted phantom attempts.
    """
    engine = _ExecEngine(shares_yes=0.0)
    engine._last_clob_rtt_ms = 0.001
    monkeypatch.setattr(
        "polymarketbot.live.engine.deskew.time.sleep", lambda _s: None
    )

    from loguru import logger

    messages: list[str] = []
    sink = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    try:
        flight = DeskewMixin._await_tier2_landing(
            engine, DeSkewPathway.DIRECT_CROSS, purpose="the book is re-read"
        )
    finally:
        logger.remove(sink)

    assert flight is not None
    line = next(m for m in messages if "Tier 2 flight" in m)
    assert "before the book is re-read" in line
    assert "cross" not in line


def test_an_unfunded_slot_sells_its_one_sided_leg_instead_of_a_merge_buy():
    """Run 2 (2026-12-10 01:54:56): cash $0.00, 1220 NO, nothing exited.

    The merge BUY was 0.11c cheaper and needs ~$520 the slot no longer had, so
    every cross was refused for free cash. Cash is a measured input: when the
    only affordable exit is the one that sells the held leg, that is the route.
    """
    optimizer = _one_sided_11255_optimizer()
    aged = optimizer.max_holding_seconds

    funded = _one_sided_no_11255_decision(
        optimizer, aged, spendable_cash_usd=92_740.74, shares_no=1_220.0
    )
    assert funded.pathway == DeSkewPathway.SYNTHETIC_MERGE

    unfunded = _one_sided_no_11255_decision(
        optimizer, aged, spendable_cash_usd=0.0, shares_no=1_220.0
    )
    assert unfunded.pathway == DeSkewPathway.DIRECT_CROSS
    assert (unfunded.target_token, unfunded.action_side) == ("NO", "SELL")
    assert unfunded.target_size == pytest.approx(1_220.0)
    # The executor refuses a cross whose savings are negative; a forced exit
    # carries no savings edge, it carries the fitted holding bound.
    assert unfunded.synthetic_savings_cents >= 0.0
    assert "needs $" in unfunded.reason and "spendable notional" in unfunded.reason


class _OneSidedEngine(_ExecEngine, StoreMixin):
    """Live-path stub whose one-sided inventory is recorded to a real database.

    ``_record_deskew_event`` is the engine's own writer, so the rows this test
    reads back are the rows a run would have written.
    """

    _record_deskew_event = QuotingMixin._record_deskew_event

    def __init__(
        self,
        db_path,
        *,
        shares_no: float,
        avg_cost_no: float,
        cash: float,
        quote_size: float = 46.75,
    ) -> None:
        super().__init__(shares_yes=0.0, price=0.0, quote_size=quote_size)
        self.db_path = Path(db_path)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_sqlite()
        self.shares_no = float(shares_no)
        self.avg_cost_no = float(avg_cost_no)
        self.cash = float(cash)
        # The book the run held the position in: YES 0.356 / 0.364,
        # NO 0.636 / 0.644 (the fitted median spread, 0.78c, at a 0.36 YES mid).
        self._best_bids = {"YES": 0.356, "NO": 0.636}
        self._best_asks = {"YES": 0.364, "NO": 0.644}
        self._book_depth = {"YES": ([], [(0.364, 50_000.0)]), "NO": ([(0.636, 50_000.0)], [])}

    def deskew_rows(self) -> list[tuple]:
        cur = self._conn.execute(
            "SELECT pathway, urgency, target_token, action_side, price, size, reason "
            "FROM deskew_events ORDER BY id"
        )
        try:
            return list(cur.fetchall())
        finally:
            cur.close()


def _one_sided_11255_optimizer() -> DynamicDeSkewOptimizer:
    """The measured inputs the 2026-12-10 slot ran with: a 0.36 YES mid, the
    fitted 0.8c spread, 46.75-share quotes and this market's fee curve."""
    return _production_optimizer(
        mid_price=0.36,
        quote_size=46.75,
        bankroll=92_740.74,
        spread_cents=0.8,
        trades_per_min=0.08,
        taker_fee_bps=41.0,
    )


def _one_sided_no_11255_decision(
    optimizer: DynamicDeSkewOptimizer,
    holding_time_seconds: float,
    *,
    spendable_cash_usd: float | None = None,
    shares_no: float = 11_255.0,
) -> DeSkewDecision:
    """The decision the 2026-12-10 run needed for its one-sided NO."""
    return optimizer.evaluate_skew(
        shares_yes=0.0,
        shares_no=shares_no,
        best_bid_yes=0.356,
        best_ask_yes=0.364,
        best_bid_no=0.636,
        best_ask_no=0.644,
        holding_time_seconds=holding_time_seconds,
        micro_price_drift_cents=0.0,
        spendable_cash_usd=spendable_cash_usd,
    )


def test_a_one_sided_11255_no_is_crossed_at_the_fitted_holding_bound():
    """2026-12-10 00:29-01:22:56: NO 11255 one-sided, no de-skew until shutdown.

    The fitted round trip is 332.9s and the fitted maximum holding 264s, yet
    the position sat for 53 minutes because the holding alternative was priced
    over a single horizon against an exit paid once. Past the fitted maximum
    holding the fit's own answer is the exit, so the optimizer must route the
    whole inventory instead of holding it.
    """
    optimizer = _one_sided_11255_optimizer()

    fresh = _one_sided_no_11255_decision(optimizer, 5.0)
    assert fresh.pathway == DeSkewPathway.HOLD_STABLE
    assert "fitted holding cost" in fresh.reason

    # Inside the fitted bound holding is still the measured answer.
    inside = _one_sided_no_11255_decision(optimizer, optimizer.max_holding_seconds * 0.5)
    assert inside.pathway == DeSkewPathway.HOLD_STABLE

    aged = _one_sided_no_11255_decision(optimizer, optimizer.max_holding_seconds)
    assert aged.pathway == DeSkewPathway.SYNTHETIC_MERGE
    assert (aged.target_token, aged.action_side) == ("YES", "BUY")
    # The whole one-sided inventory is routed, not a multiple of a quote.
    assert aged.target_size == pytest.approx(11_255.0)
    assert "no longer a priced alternative" in aged.reason


def test_the_11255_cross_is_placed_and_recorded_before_any_shutdown(tmp_path):
    """The de-skew must act inside the run and leave its attempt in the table."""
    engine = _OneSidedEngine(
        tmp_path / "engine.db",
        shares_no=11_255.0,
        avg_cost_no=0.64,
        cash=92_740.74,
    )
    optimizer = _one_sided_11255_optimizer()
    decision = _one_sided_no_11255_decision(optimizer, optimizer.max_holding_seconds)
    assert decision.pathway == DeSkewPathway.SYNTHETIC_MERGE

    assert DeskewMixin._execute_tier2_taker_deskew(engine, decision, 1000.0) is True

    # One marketable BUY of the whole one-sided leg, two quotes no longer.
    assert len(engine.placed) == 1
    placed = engine.placed[0]
    assert (placed["side"], float(placed["size"])) == ("BUY", pytest.approx(11_255.0))
    assert placed["post_only"] is False
    assert engine._deskew_order is not None

    rows = engine.deskew_rows()
    assert len(rows) == 1
    pathway, urgency, token, side, price, size, reason = rows[0]
    assert (pathway, token, side) == ("SYNTHETIC_MERGE", "YES", "BUY")
    assert urgency == "CRITICAL_PANIC"
    assert size == pytest.approx(11_255.0)
    assert price == pytest.approx(0.364)
    # The row states what the landing decided, not just that a decision existed.
    assert reason.startswith("cross approved after the")
    assert "Tier 2 Active Synthetic Merge" in reason


def test_a_refused_landing_is_recorded_even_though_nothing_was_placed(tmp_path):
    """2026-12-10 01:22:55/56: three flights paid, no row, nothing placed."""
    engine = _OneSidedEngine(
        tmp_path / "engine.db",
        shares_no=11_255.0,
        avg_cost_no=0.64,
        cash=92_740.74,
    )
    optimizer = _one_sided_11255_optimizer()
    decision = _one_sided_no_11255_decision(optimizer, optimizer.max_holding_seconds)
    # The book moved 3.6c against the cross while it was in flight: the
    # decision-time ask is 0.364, the ask the cross would land on is 0.400.
    engine._prices = [0.364, 0.400]

    assert DeskewMixin._execute_tier2_taker_deskew(engine, decision, 1000.0) is True

    assert engine.placed == []
    rows = engine.deskew_rows()
    assert len(rows) == 1
    assert rows[0][4] == pytest.approx(0.400)
    assert rows[0][5] == pytest.approx(11_255.0)
    assert rows[0][6].startswith("landing refused:")


def test_slice_starved_cross_names_the_bound_that_refused_it():
    """Run #5 (04:40-04:53): "exceeds free cash $0.0000" while ~$500 was free.

    The zero was the exhausted KKT slice, not the wallet's free collateral, and
    the line never said which bound bound it. The refusal now reports every
    bound the headroom is the minimum of.
    """
    # The slice is already spent: $19.60 of resting bids on $19.60 allocated.
    engine = _CashEngine(cash=5.0, resting_bid=(0.50, 39.20))
    coord = PortfolioCoordinator(
        budget_cap_usd=19.60,
        total_wallet_usd=19.60,
        venue_free_cash=500.0,
        dry_run=False,
    )
    coord.attach_slot(
        MarketSlot(
            market={"condition_id": engine.condition_id, "question": "Starved"},
            engine=engine,
            allocated_capital_usd=19.60,
            quote_sz=20.0,
            spread_off=1.0,
        )
    )
    engine._portfolio_coordinator = coord

    # A $6.00 unpaired YES cross against an exhausted slice, with cash free.
    refusal = DeskewMixin._taker_risk_refusal(engine, "YES", "BUY", 20.0, 0.30)

    assert refusal is not None
    assert "slice headroom" in refusal
    assert "venue free cash $500.00" in refusal
    assert "portfolio $" in refusal and "slice $" in refusal
