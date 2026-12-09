"""Tier-2 de-skew capital recycling, flight accounting and whipsaw refusal."""

from __future__ import annotations

import pytest

from polymarketbot.live.engine.accounting import AccountingMixin
from polymarketbot.live.engine.deskew import DeskewMixin, Tier2Flight
from polymarketbot.live.supervisor.portfolio import MarketSlot, PortfolioCoordinator
from polymarketbot.strategy.reward.deskew import (
    DeSkewPathway,
    DynamicDeSkewOptimizer,
    load_deskew_calibration,
)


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
        "gas_cost_usd": 0.0016,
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
