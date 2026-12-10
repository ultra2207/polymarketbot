"""Live accounting tests for RealMoneyTradingEngine.

Everything here runs against local fakes: no CLOB REST, no RPC, no network.
"""

from __future__ import annotations

import time

import pytest

from polymarketbot.fees import schedule_for_market
from polymarketbot.live.engine import RealMoneyTradingEngine
from polymarketbot.live.paper_venue import (
    PaperClobClient,
    PaperCtfClient,
    PaperVenueState,
)
from polymarketbot.live.supervisor.portfolio import MarketSlot, PortfolioCoordinator
from polymarketbot.risk.manager import RiskManager
from polymarketbot.risk.models import CircuitBreakerReason, RiskConfig
from polymarketbot.strategy.onchain.ctf import MergeExecutionResult
from polymarketbot.strategy.onchain.settlement import (
    NEGRISK_ADAPTER,
    NEGRISK_MERGE_SELECTOR,
    ROUTER,
    ROUTER_MERGE_SELECTOR,
    SettlementRoute,
)
from polymarketbot.strategy.reward.deskew import DeSkewDecision, DeSkewPathway
from polymarketbot.strategy.venue.clob import ClobAPIError, OrderPlacementResult


class FakeCredentials:
    is_configured = True
    has_signing_key = True
    address = "0xMAKER"

    def validate_formatting(self) -> list[str]:
        return []


class FakeChain:
    def block_number(self) -> int:
        return 1


class FakeClob:
    dry_run = False
    order_version = 2
    _order_version = 2
    maker_address = "0xMAKER"
    signer_address = "0xMAKER"

    def __init__(self, available: float = 100.0) -> None:
        self.available = available
        self.credentials = FakeCredentials()
        self.open_orders: list[dict] = []
        self.venue_orders: list[dict] | None = None
        self.order_by_id: dict[str, dict] = {}
        self.balance_error: Exception | None = None
        self.open_orders_error: Exception | None = None
        self.get_order_error: Exception | None = None
        self.cancel_order_result = True
        self.placed: list[dict] = []

    def get_balance(self) -> dict:
        if self.balance_error is not None:
            raise self.balance_error
        return {
            "available": self.available,
            "locked": 0.0,
            "allowance": 1_000_000.0,
            "raw": {},
        }

    def get_allowances(self) -> dict:
        return {"approved": True, "collateral": 1_000_000.0, "conditional": 0.0, "raw": {}}

    def get_open_orders(self, market=None, *, order_id=None, max_pages=20) -> list[dict]:
        if self.open_orders_error is not None:
            raise self.open_orders_error
        orders = self.venue_orders if self.venue_orders is not None else self.open_orders
        if order_id:
            return [o for o in orders if o.get("id") == order_id]
        if market:
            return [o for o in orders if o.get("market") in (None, market)]
        return list(orders)

    def get_order(self, order_id: str):
        if self.get_order_error is not None:
            raise self.get_order_error
        return self.order_by_id.get(order_id)

    def cancel_order(self, order_id: str) -> bool:
        if not self.cancel_order_result:
            return False
        self.open_orders = [o for o in self.open_orders if o.get("id") != order_id]
        self.order_by_id.pop(order_id, None)
        return True

    def place_order(self, token_id, side, price, size, **kwargs) -> OrderPlacementResult:
        order_id = f"ord_{len(self.placed) + 1}"
        self.placed.append(
            {
                "token_id": token_id,
                "side": side,
                "price": price,
                "size": size,
                **kwargs,
            }
        )
        return OrderPlacementResult(
            success=True,
            order_id=order_id,
            status="LIVE",
            side=side,
            price=price,
            size=size,
            is_dry_run=False,
        )

    def get_total_rewards(self) -> dict:
        return {"reward_income_usd": 0.0, "maker_rebates_usd": 0.0, "source": "simulated"}

    def get_daily_rewards(self, date=None) -> dict:
        return {"daily_combined_usd": 0.0, "source": "simulated"}

    def get_order_scoring(self, order_id: str) -> dict:
        return {"scoring": False}


class FakeCtf:
    dry_run = False
    private_key = "0xPRIVATEKEYMUSTNEVERLEAK"
    is_settlement_enabled = False

    def __init__(self) -> None:
        self.chain_client = FakeChain()
        self.position_balances: dict[str, float] = {}
        self.balance_error: Exception | None = None
        self.merge_result: MergeExecutionResult | None = None
        self.merge_calls: list[dict] = []
        self.settle_calls: list[dict] = []

    def get_pol_balance(self, address: str) -> float:
        return 1.0

    def get_position_balance(self, token_id: str, address: str) -> float:
        if self.balance_error is not None:
            raise self.balance_error
        return float(self.position_balances.get(str(token_id), 0.0))

    def merge_positions(self, condition_id, amount_shares, **kwargs) -> MergeExecutionResult:
        self.merge_calls.append(
            {"condition_id": condition_id, "amount_shares": amount_shares, **kwargs}
        )
        if self.merge_result is not None:
            return self.merge_result
        return MergeExecutionResult(
            success=True,
            tx_hash="0xmock",
            condition_id=condition_id,
            complete_sets_merged=amount_shares,
            usdc_unlocked=amount_shares,
            is_dry_run=False,
        )

    def execute_settlement(
        self, calldata, *, to_address, condition_id, amount_shares, **kwargs
    ) -> MergeExecutionResult:
        self.settle_calls.append(
            {
                "calldata": calldata,
                "to_address": to_address,
                "condition_id": condition_id,
                "amount_shares": amount_shares,
                **kwargs,
            }
        )
        return MergeExecutionResult(
            success=True,
            tx_hash="0xroute",
            condition_id=condition_id,
            complete_sets_merged=amount_shares,
            usdc_unlocked=amount_shares,
            is_dry_run=False,
            status="success",
        )


def make_engine(tmp_path, *, cash: float = 100.0, clob=None, ctf=None,
                condition_id: str = "0xCOND"):
    clob = clob or FakeClob(available=cash)
    ctf = ctf or FakeCtf()
    engine = RealMoneyTradingEngine(
        condition_id=condition_id,
        asset_id_yes="1111",
        asset_id_no="2222",
        clob_client=clob,
        ctf_client=ctf,
        initial_cash=cash,
        db_path=tmp_path / "engine.db",
        ledger_path=tmp_path / "ledger.json",
        dry_run=True,
        auto_merge_threshold=1.0,
        spread_offset_cents=0.50,
        # A realistic reward band. The 1c provisional default makes the 0.49
        # mid the only scorable price (the queue front), which the queue-aware
        # placement refuses; these tests assert reservation accounting.
        rewards_max_spread_cents=4.0,
        # The fixture market declares fees disabled; its schedule is derived
        # from that payload (a measured zero), never assumed.
        fee_schedule=schedule_for_market(
            {"conditionId": condition_id, "feesEnabled": False}
        ),
    )
    engine.resume_trading()
    return engine, clob, ctf


def go_live(engine: RealMoneyTradingEngine) -> None:
    engine.dry_run = False
    engine._locked_already_in_balance = False
    engine._cost_basis_unknown = False


def quote(order_id="ord_1", *, side="BUY", size=10.0, price=0.4, matched=0.0):
    return {
        "quote_id": f"{side}_YES",
        "order_id": order_id,
        "market": "0xCOND",
        "token_side": "YES",
        "side": side,
        "price": price,
        "size": size,
        "size_matched": matched,
        "is_taker": False,
        "status": "LIVE",
    }


# ---------------------------------------------------------------------------
# Order reconciliation: confirmed facts only
# ---------------------------------------------------------------------------


def test_open_order_api_failure_books_no_phantom_fill(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0
    engine.shares_yes = 0.0
    engine.active_quotes["BUY_YES"] = quote(matched=0.0)
    clob.open_orders_error = ClobAPIError("429 Too Many Requests", status_code=429, path="/data/orders")

    fills = engine.sync_live_orders_and_fills()

    assert fills == []
    assert engine.cash == pytest.approx(100.0)
    assert engine.shares_yes == 0.0
    assert "BUY_YES" in engine.active_quotes
    assert engine.fills_history == []


def test_vanished_order_unverifiable_stays_tracked(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.active_quotes["BUY_YES"] = quote(matched=2.0)
    clob.open_orders = []
    clob.get_order_error = ClobAPIError("503 unavailable", status_code=503, path="/data/orders")

    fills = engine.sync_live_orders_and_fills()

    assert fills == []
    assert "BUY_YES" in engine.active_quotes
    assert engine.active_quotes["BUY_YES"]["size_matched"] == pytest.approx(2.0)
    assert engine.shares_yes == 0.0


def test_vanished_order_matched_books_exact_delta_at_exchange_price(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine._locked_already_in_balance = True
    engine.cash = 100.0
    engine.shares_yes = 0.0
    engine.avg_cost_yes = 0.0
    engine.active_quotes["BUY_YES"] = quote(price=0.40, size=10.0, matched=2.0)
    clob.open_orders = []
    clob.order_by_id["ord_1"] = {
        "id": "ord_1",
        "market": "0xCOND",
        "status": "MATCHED",
        "size_matched": "5",
        "original_size": "10",
        "price": "0.42",
    }

    fills = engine.sync_live_orders_and_fills()

    assert len(fills) == 1
    assert fills[0].fill_size == pytest.approx(3.0)
    assert fills[0].fill_price == pytest.approx(0.42)
    assert engine.shares_yes == pytest.approx(3.0)
    assert engine.avg_cost_yes == pytest.approx(0.42)
    assert engine.cash == pytest.approx(100.0 - 3.0 * 0.42)
    assert "BUY_YES" not in engine.active_quotes


def test_vanished_matched_but_not_terminal_stays_tracked(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.active_quotes["BUY_YES"] = quote(price=0.40, size=10.0, matched=2.0)
    clob.open_orders = []
    clob.order_by_id["ord_1"] = {
        "id": "ord_1",
        "market": "0xCOND",
        "status": "LIVE",
        "size_matched": "4",
        "original_size": "10",
        "price": "0.40",
    }

    fills = engine.sync_live_orders_and_fills()

    assert len(fills) == 1
    assert "BUY_YES" in engine.active_quotes
    assert engine.active_quotes["BUY_YES"]["size_matched"] == pytest.approx(4.0)


def test_open_order_fill_is_booked_at_exchange_price_not_local_quote(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0
    engine.active_quotes["BUY_YES"] = quote(price=0.40, size=10.0, matched=1.0)
    clob.open_orders = [
        {
            "id": "ord_1",
            "market": "0xCOND",
            "status": "LIVE",
            "size_matched": "4",
            "original_size": "10",
            "price": "0.38",
        }
    ]

    fills = engine.sync_live_orders_and_fills()

    assert len(fills) == 1
    assert fills[0].fill_price == pytest.approx(0.38)
    assert fills[0].fill_size == pytest.approx(3.0)


def _loguru_records(level: str):
    from loguru import logger as _loguru

    records: list[str] = []
    sink = _loguru.add(lambda message: records.append(str(message)), level=level)
    return _loguru, sink, records


def test_locally_cancelled_order_without_venue_record_is_not_an_orphan(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.active_quotes["BUY_YES"] = quote(matched=0.0)
    engine.active_quotes["BUY_YES"]["status"] = "CANCELLING"
    clob.open_orders = []
    clob.order_by_id.pop("ord_1", None)

    _loguru, sink, records = _loguru_records("INFO")
    try:
        fills = engine.sync_live_orders_and_fills()
    finally:
        _loguru.remove(sink)

    assert fills == []
    assert "BUY_YES" not in engine.active_quotes
    assert not any("left the open list" in message for message in records)
    assert any("resolved cancelled" in message for message in records)


def test_venue_acknowledged_cancel_missing_record_resolves_cancelled(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.active_quotes["BUY_YES"] = quote(matched=0.0)
    engine._mark_order_cancel_acked("ord_1")
    clob.open_orders = []
    clob.order_by_id.pop("ord_1", None)

    _loguru, sink, records = _loguru_records("CRITICAL")
    try:
        fills = engine.sync_live_orders_and_fills()
    finally:
        _loguru.remove(sink)

    assert fills == []
    assert "BUY_YES" not in engine.active_quotes
    assert not any("left the open list" in message for message in records)
    assert engine.shares_yes == 0.0


def test_venue_cancelled_record_drops_order_without_booking_a_fill(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.active_quotes["BUY_YES"] = quote(price=0.40, size=10.0, matched=0.0)
    clob.open_orders = []
    clob.order_by_id["ord_1"] = {
        "id": "ord_1",
        "market": "0xCOND",
        "status": "CANCELED",
        "size_matched": "0",
        "original_size": "10",
        "price": "0.40",
    }

    _loguru, sink, records = _loguru_records("INFO")
    try:
        fills = engine.sync_live_orders_and_fills()
    finally:
        _loguru.remove(sink)

    assert fills == []
    assert engine.fills_history == []
    assert engine.shares_yes == 0.0
    assert "BUY_YES" not in engine.active_quotes
    assert any("venue record says cancelled" in message for message in records)


def test_missing_order_without_any_cancel_record_stays_critical_and_tracked(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.active_quotes["BUY_YES"] = quote(matched=2.0)
    clob.open_orders = []
    clob.order_by_id.pop("ord_1", None)

    _loguru, sink, records = _loguru_records("CRITICAL")
    try:
        fills = engine.sync_live_orders_and_fills()
    finally:
        _loguru.remove(sink)

    assert fills == []
    assert "BUY_YES" in engine.active_quotes
    assert engine.active_quotes["BUY_YES"]["size_matched"] == pytest.approx(2.0)
    assert any("left the open list" in message for message in records)


# ---------------------------------------------------------------------------
# Cash / locked / equity
# ---------------------------------------------------------------------------


def test_balance_api_failure_leaves_cash_unchanged(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0
    clob.balance_error = ClobAPIError("429 rate limited", status_code=429, path="/balance-allowance")

    balances = engine.sync_live_balances()

    assert engine.cash == pytest.approx(100.0)
    assert balances["cash"] == pytest.approx(100.0)


def test_locked_cash_is_counted_once_both_calibrations(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    go_live(engine)
    engine.shares_yes = 0.0
    engine.shares_no = 0.0
    engine.active_quotes["BUY_YES"] = quote(price=0.5, size=10.0, matched=2.0)

    assert engine.get_locked_cash() == pytest.approx(4.0)

    engine._locked_already_in_balance = False
    # Mode A: placement already deducted the reserve from free cash.
    engine.cash = 96.0
    assert engine.get_cash() == pytest.approx(96.0)
    # The reservation is display state: a resting BUY moves cash into locked
    # collateral. Equity is the position ledger, so it cannot move by it.
    assert engine.get_equity() == pytest.approx(100.0)

    engine._locked_already_in_balance = True
    # Mode B: raw endpoint balance already includes the reserve: free cash is net.
    engine.cash = 100.0
    assert engine.get_cash() == pytest.approx(96.0)
    assert engine.get_locked_cash() == pytest.approx(4.0)
    assert engine.get_equity() == pytest.approx(100.0)
    assert engine.locked_cash == pytest.approx(4.0)


def prime_yes_book(engine: RealMoneyTradingEngine) -> None:
    # The fixture book's mid is 0.49. These accounting tests pass 0.49 as the
    # quote price; the queue-aware placement joins the 0.48 touch instead, so
    # the assertions below read the placed price from ``active_quotes``.
    engine._book_ts["YES"] = time.time()
    engine._best_bids["YES"] = 0.48
    engine._best_asks["YES"] = 0.50


@pytest.mark.parametrize("includes_locked", [False, True])
def test_cash_ledger_place_and_fill_equity_invariant(tmp_path, includes_locked):
    engine, _clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine._locked_already_in_balance = includes_locked
    engine.cash = 100.0
    prime_yes_book(engine)

    engine._set_quote("YES", "BUY", 0.49, 20.0, time.time())

    qdata = engine.active_quotes["BUY_YES"]
    reserve = qdata["size"] * qdata["price"]
    assert engine.get_locked_cash() == pytest.approx(reserve)
    if includes_locked:
        # Endpoint balance includes the reserve: raw cash unchanged, free drops.
        assert engine.cash == pytest.approx(100.0)
        assert engine.get_cash() == pytest.approx(100.0 - reserve)
    else:
        # Endpoint balance is net: local cash reserved at placement.
        assert engine.cash == pytest.approx(100.0 - reserve)
        assert engine.get_cash() == pytest.approx(100.0 - reserve)
    assert engine.get_equity() == pytest.approx(100.0)

    qdata["size_matched"] = qdata["size"]
    engine._apply_fill("YES", "BUY", qdata["size"], qdata["price"], ts=time.time())

    # A fill consumes the reserve in both modes; free cash and equity are unchanged.
    assert engine.cash == pytest.approx(100.0 - reserve)
    assert engine.get_locked_cash() == pytest.approx(0.0)
    assert engine.get_cash() == pytest.approx(100.0 - reserve)
    # The fill is at the placed (back-of-queue) price, marked at the 0.49 mid.
    assert engine.get_equity() == pytest.approx(
        100.0 + qdata["size"] * (0.49 - qdata["price"])
    )


@pytest.mark.parametrize("includes_locked", [False, True])
def test_cash_ledger_cancel_restores_reservation(tmp_path, includes_locked):
    engine, _clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine._locked_already_in_balance = includes_locked
    engine.cash = 100.0
    prime_yes_book(engine)
    engine._set_quote("YES", "BUY", 0.49, 20.0, time.time())
    assert "BUY_YES" in engine.active_quotes

    engine._cancel_quote("BUY_YES")

    assert "BUY_YES" not in engine.active_quotes
    assert engine.cash == pytest.approx(100.0)
    assert engine.get_locked_cash() == pytest.approx(0.0)
    assert engine.get_cash() == pytest.approx(100.0)
    assert engine.get_equity() == pytest.approx(100.0)


def test_cancel_all_quotes_restores_mode_b_reservation(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine._locked_already_in_balance = False
    engine.cash = 100.0
    prime_yes_book(engine)
    engine._set_quote("YES", "BUY", 0.49, 20.0, time.time())
    qdata = engine.active_quotes["BUY_YES"]
    clob.open_orders = [{"id": qdata["order_id"], "market": "0xCOND", "status": "LIVE"}]

    assert engine.cancel_all_quotes() is True
    assert engine.cash == pytest.approx(100.0)
    assert engine.get_equity() == pytest.approx(100.0)


def test_equity_uses_avg_cost_when_book_is_stale(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 96.0  # the 10 shares at 0.40 were paid for
    engine.shares_yes = 10.0
    engine.avg_cost_yes = 0.40
    engine.shares_no = 0.0
    engine._book_ts["YES"] = 0.0
    engine._book_ts["NO"] = 0.0

    # With no fresh book the inventory is marked at its own cost basis, so the
    # ledger reports no unrealized move: anchor 100 + realized 0 − fees 0 + 0.
    assert engine.get_equity() == pytest.approx(100.0)


def test_equity_uses_fresh_mid_and_normalises_complementary_book(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 98.0  # the 20 shares at 0.10 were paid for
    engine.shares_yes = 10.0
    engine.shares_no = 10.0
    engine.avg_cost_yes = 0.10
    engine.avg_cost_no = 0.10
    engine._book_ts["YES"] = time.time()
    engine._book_ts["NO"] = time.time()
    engine._best_bids["YES"], engine._best_asks["YES"] = 0.39, 0.41
    engine._best_bids["NO"], engine._best_asks["NO"] = 0.51, 0.53

    # |0.40 + 0.52 - 1| = 0.08 > 0.02 -> NO marked at 1 - 0.40 = 0.60.
    # Ledger: anchor 100 + realized 0 − fees 0 + (10 marks − 2 basis) = 108.
    assert engine.get_equity() == pytest.approx(100.0 + 10.0 * 0.40 + 10.0 * 0.60 - 2.0)


# ---------------------------------------------------------------------------
# Portfolio equity: the position-ledger identity, never the reservation view
# ---------------------------------------------------------------------------

#: Fixed epoch so breaker-window assertions are deterministic.
TA_TS = 1_700_000_000.0


def _ledger_identity(engine: RealMoneyTradingEngine) -> float:
    """anchor + realized + inventory marked to the mid (fees are inside realized)."""
    return (
        float(engine.initial_equity)
        + float(engine.realized_pnl)
        + engine._unrealized_pnl()
    )


def _coordinator_for(tmp_path, engine: RealMoneyTradingEngine) -> PortfolioCoordinator:
    coord = PortfolioCoordinator(
        budget_cap_usd=100.0,
        total_wallet_usd=100.0,
        venue_free_cash=100.0,
        dry_run=False,
    )
    coord.attach_slot(
        MarketSlot(
            market={"condition_id": "0xCOND", "question": "Ledger market"},
            engine=engine,
            allocated_capital_usd=100.0,
            quote_sz=20.0,
            spread_off=2.0,
        )
    )
    return coord


def test_deposit_needs_a_settled_sync_and_a_reservation_does_not_move_equity(tmp_path):
    engine, _clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0
    engine._locked_already_in_balance = False
    engine.trading_enabled = True
    prime_yes_book(engine)
    assert engine.get_equity() == pytest.approx(100.0)

    # A free-cash read moving is reservation churn, not capital: the on-demand
    # balance never moves equity.
    engine.cash += 50.0
    assert engine.get_equity() == pytest.approx(100.0)
    assert engine.external_flows_usd == pytest.approx(0.0)

    # Only an authoritative settled balance books external capital.
    assert engine.settle_venue_balance(150.0, locked=0.0) == pytest.approx(50.0)
    assert engine.get_equity() == pytest.approx(150.0)
    assert engine.realized_pnl == pytest.approx(0.0)
    telemetry = engine.get_telemetry()
    assert telemetry["external_flows_usd"] == pytest.approx(50.0)
    assert telemetry["total_pnl"] == pytest.approx(0.0)

    # A resting BUY only moves notional between free and locked collateral.
    engine._set_quote("YES", "BUY", 0.49, 20.0, time.time())
    placed = float(engine.active_quotes["BUY_YES"]["price"])
    assert engine.get_locked_cash() == pytest.approx(20.0 * placed)
    assert engine.get_equity() == pytest.approx(150.0)
    engine._cancel_quote("BUY_YES")
    assert engine.get_equity() == pytest.approx(150.0)


def test_daily_loss_is_account_level_not_slot_level(tmp_path):
    """A slot's slice-sized mark must not halt its market; the wallet breaker must.

    G3k #3 tripped ``DAILY_LOSS_LIMIT`` on a $218.81 slot for a $14.30 intraday
    mark while the account was down $20 on $3000 (0.7%).
    """
    engine, _clob, _ = make_engine(tmp_path, cash=200.0)
    go_live(engine)
    engine.cash = 200.0
    engine._locked_already_in_balance = False
    engine.trading_enabled = True
    coord = PortfolioCoordinator(
        budget_cap_usd=3000.0,
        total_wallet_usd=3000.0,
        venue_free_cash=3000.0,
        dry_run=False,
    )
    coord.attach_slot(
        MarketSlot(
            market={"condition_id": "0xCOND", "question": "Slot breaker"},
            engine=engine,
            allocated_capital_usd=200.0,
            quote_sz=20.0,
            spread_off=2.0,
        )
    )

    slot_rm = engine.risk_manager
    assert slot_rm.config.daily_loss_breaker_enabled is False

    # 200 shares at a 0.50 basis marked at 0.405: a $19 intraday mark on a $200
    # slice (9.5% > the 5% slot limit) and below the $20 slot drawdown limit.
    engine.shares_yes = 200.0
    engine.avg_cost_yes = 0.50
    engine._best_bids["YES"], engine._best_asks["YES"] = 0.40, 0.41
    engine._book_ts["YES"] = time.time()
    assert engine._unrealized_pnl() == pytest.approx(-19.0)
    slot_equity = engine.get_equity()
    assert slot_equity == pytest.approx(181.0)

    slot_rm.update_portfolio_pnl(
        current_equity=slot_equity,
        realized_pnl=0.0,
        unrealized_pnl=-19.0,
        timestamp=TA_TS,
    )
    assert slot_rm.portfolio_state.daily_loss_usd == pytest.approx(19.0)
    assert slot_rm.portfolio_state.is_halted is False
    assert not any(
        e.reason == CircuitBreakerReason.DAILY_LOSS_LIMIT
        for e in slot_rm.portfolio_state.circuit_breaker_events
    )

    # The account manager ($3000 wallet, $150 = 5% limit) trips at $151.
    account_status = coord.evaluate_account_risk(
        current_equity=3000.0 - 151.0,
        realized_pnl=0.0,
        unrealized_pnl=-151.0,
        timestamp=TA_TS,
    )
    assert account_status.value == "HALTED"
    assert coord.risk_manager.portfolio_state.is_halted is True
    assert any(
        e.reason == CircuitBreakerReason.DAILY_LOSS_LIMIT
        for e in coord.risk_manager.portfolio_state.circuit_breaker_events
    )
    # The account halt reaches every slot so no market keeps quoting through it.
    assert slot_rm.portfolio_state.is_halted is True

    # A real 5% account loss still trips on a fresh account manager.
    account_rm = RiskManager(RiskConfig(total_bankroll_usd=3000.0))
    status = account_rm.update_portfolio_pnl(
        current_equity=3000.0 - 150.0,
        realized_pnl=0.0,
        unrealized_pnl=-150.0,
        timestamp=TA_TS,
    )
    assert status.value == "HALTED"
    assert any(
        e.reason == CircuitBreakerReason.DAILY_LOSS_LIMIT
        for e in account_rm.portfolio_state.circuit_breaker_events
    )


def test_drawdown_is_account_level_not_slot_level(tmp_path):
    """An account mark must not be consumed against a slot's slice.

    G10k #4 tripped ``MAX_DRAWDOWN_LIMIT`` eight times on a $145.20 slot
    ($14.52 = 10%) for a $24 account loss on $10,000 (0.24%).
    """
    engine, _clob, _ = make_engine(tmp_path, cash=145.0)
    go_live(engine)
    engine.cash = 145.0
    engine._locked_already_in_balance = False
    engine.trading_enabled = True
    coord = PortfolioCoordinator(
        budget_cap_usd=10000.0,
        total_wallet_usd=10000.0,
        venue_free_cash=10000.0,
        dry_run=False,
    )
    coord.attach_slot(
        MarketSlot(
            market={"condition_id": "0xCOND", "question": "Slot drawdown"},
            engine=engine,
            allocated_capital_usd=145.2,
            quote_sz=20.0,
            spread_off=2.0,
        )
    )

    slot_rm = engine.risk_manager
    assert slot_rm.config.daily_loss_breaker_enabled is False
    assert slot_rm.config.max_drawdown_breaker_enabled is False
    assert slot_rm.config.max_drawdown_usd == pytest.approx(14.5)
    assert coord.risk_manager.config.max_drawdown_usd == pytest.approx(1000.0)

    # The account is down $24; the slot sees the same mark against its $145.20
    # slice (16.6%), above both its daily-loss and drawdown limits.
    slot_rm.update_portfolio_pnl(
        current_equity=145.2 - 24.0,
        realized_pnl=0.0,
        unrealized_pnl=-24.0,
        timestamp=TA_TS,
    )
    assert slot_rm.portfolio_state.cumulative_drawdown_usd == pytest.approx(24.0)
    assert slot_rm.portfolio_state.cumulative_drawdown_pct > 0.10
    assert slot_rm.portfolio_state.is_halted is False
    assert not any(
        e.reason
        in (CircuitBreakerReason.MAX_DRAWDOWN_LIMIT, CircuitBreakerReason.DAILY_LOSS_LIMIT)
        for e in slot_rm.portfolio_state.circuit_breaker_events
    )

    # A $24 account mark on $10,000 does not halt the account either.
    coord.evaluate_account_risk(
        current_equity=10000.0 - 24.0,
        realized_pnl=0.0,
        unrealized_pnl=-24.0,
        timestamp=TA_TS,
    )
    assert coord.risk_manager.portfolio_state.is_halted is False

    # A genuine 10% account drawdown ($1,001 from the $10,000 peak) HALTs. The
    # day started at the lower close (a multi-day drawdown), so the daily-loss
    # breaker is not the one under test here.
    account_rm = coord.risk_manager
    account_rm.portfolio_state.day_start_equity_usd = 10000.0 - 1001.0
    status = coord.evaluate_account_risk(
        current_equity=10000.0 - 1001.0,
        realized_pnl=0.0,
        unrealized_pnl=-1001.0,
        timestamp=TA_TS,
    )
    assert status.value == "HALTED"
    assert account_rm.portfolio_state.is_halted is True
    assert any(
        e.reason == CircuitBreakerReason.MAX_DRAWDOWN_LIMIT
        for e in account_rm.portfolio_state.circuit_breaker_events
    )
    # The account halt reaches every slot so no market keeps quoting through it.
    assert slot_rm.portfolio_state.is_halted is True


def test_portfolio_equity_is_continuous_through_reserve_fill_cancel_replace(tmp_path):
    engine, _clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0
    engine._locked_already_in_balance = False
    engine.trading_enabled = True
    coord = _coordinator_for(tmp_path, engine)
    prime_yes_book(engine)

    def snapshot_equity() -> float:
        telemetry = coord.get_portfolio_telemetry()
        # The coordinator's equity is the slot ledger: same anchor, same PnL.
        assert telemetry["equity"] == pytest.approx(round(_ledger_identity(engine), 2))
        return float(telemetry["equity"])

    assert snapshot_equity() == pytest.approx(100.0)

    # 1. Reserve: a resting BUY moves cash into locked collateral.
    engine._set_quote("YES", "BUY", 0.49, 20.0, time.time())
    placed = float(engine.active_quotes["BUY_YES"]["price"])
    assert engine.get_locked_cash() == pytest.approx(20.0 * placed)
    assert snapshot_equity() == pytest.approx(100.0)

    # 2. Partial fill: the reservation becomes inventory at the fill price.
    engine._apply_fill("YES", "BUY", 8.0, 0.49, ts=time.time())
    engine.active_quotes["BUY_YES"]["size_matched"] = 8.0
    assert engine.shares_yes == pytest.approx(8.0)
    assert snapshot_equity() == pytest.approx(100.0)

    # 3. Cancel the remainder: the release must not create or destroy equity.
    engine._cancel_quote("BUY_YES")
    assert "BUY_YES" not in engine.active_quotes
    assert engine.get_locked_cash() == pytest.approx(0.0)
    assert snapshot_equity() == pytest.approx(100.0)

    # 4. Replace at the same price, then move the mark: only the mark moves
    #    equity, by exactly shares x (mark - basis).
    engine._set_quote("YES", "BUY", 0.49, 20.0, time.time())
    assert snapshot_equity() == pytest.approx(100.0)
    engine._best_bids["YES"], engine._best_asks["YES"] = 0.44, 0.46
    engine._book_ts["YES"] = time.time()
    assert snapshot_equity() == pytest.approx(100.0 + 8.0 * (0.45 - 0.49))

    # The run-level identity, on the recorded evidence numbers:
    #   3000 − 0.3664 (realized) − 0.0461 (fees) − 1.80 (marks) = 2997.7875
    assert pytest.approx(2997.7875) == 3000.0 - 0.3664 - 0.0461 - 1.80


def test_portfolio_deposit_raises_equity_but_a_reservation_does_not(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0
    engine._locked_already_in_balance = False
    engine.trading_enabled = True
    coord = _coordinator_for(tmp_path, engine)
    prime_yes_book(engine)
    assert coord.get_portfolio_telemetry()["equity"] == pytest.approx(100.0)

    # A venue deposit arrives between balance syncs: it is capital, not PnL.
    clob.available = 150.0
    coord.sync_venue_balance(clob)
    telemetry = coord.get_portfolio_telemetry()
    assert telemetry["equity"] == pytest.approx(150.0)
    assert telemetry["external_flows_usd"] == pytest.approx(50.0)
    assert telemetry["realized_pnl"] == pytest.approx(0.0)

    # A resting BUY moves notional between free and locked collateral; the next
    # venue read sees the reserve gone from free cash but still ours, so no new
    # capital flow is booked and equity does not move.
    engine._set_quote("YES", "BUY", 0.49, 20.0, time.time())
    placed = float(engine.active_quotes["BUY_YES"]["price"])
    assert engine.get_locked_cash() == pytest.approx(20.0 * placed)
    clob.available = float(coord.venue_free_cash)
    coord.sync_venue_balance(clob)
    telemetry = coord.get_portfolio_telemetry()
    assert telemetry["equity"] == pytest.approx(150.0)
    assert telemetry["external_flows_usd"] == pytest.approx(50.0)


def _paper_engine(tmp_path, cash: float = 500.0):
    """Live engine over the real simulated venue (no fakes, no network)."""
    cid = "0xpaper_eq"
    sched = schedule_for_market({"conditionId": cid, "feesEnabled": False})
    state = PaperVenueState(initial_cash=cash, uses_relayer=True, _injected_rtt_ms=5.0)
    state.register_market(
        cid,
        "1111",
        "2222",
        tick_size=0.01,
        fee_schedule=sched,
        daily_reward_rate=50.0,
        max_spread_cents=4.0,
        min_size=10.0,
    )
    clob = PaperClobClient(state)
    ctf = PaperCtfClient(state, uses_relayer=True)
    engine = RealMoneyTradingEngine(
        condition_id=cid,
        asset_id_yes="1111",
        asset_id_no="2222",
        clob_client=clob,
        ctf_client=ctf,
        initial_cash=cash,
        quote_size=10.0,
        spread_offset_cents=1.0,
        daily_reward_rate=50.0,
        rewards_max_spread_cents=4.0,
        rewards_min_size=10.0,
        auto_merge_threshold=10.0,
        fee_schedule=sched,
        db_path=tmp_path / "paper_eq.db",
        ledger_path=tmp_path / "paper_eq.ledger.json",
        dry_run=False,
    )
    coord = PortfolioCoordinator(
        budget_cap_usd=cash,
        total_wallet_usd=cash,
        venue_free_cash=cash,
        dry_run=False,
    )
    coord.attach_slot(
        MarketSlot(
            market={"condition_id": cid, "question": "Paper equity"},
            engine=engine,
            allocated_capital_usd=cash,
            quote_sz=10.0,
            spread_off=1.0,
        )
    )
    return engine, state, clob, coord


def test_paper_venue_place_cancel_replace_keeps_equity_constant(tmp_path):
    """The real simulated venue, through the real quote path: no fills, no merges.

    Every quote reserves and releases collateral in the venue state. Equity is
    the position-ledger identity, so none of that churn may move it.
    """
    engine, state, clob, coord = _paper_engine(tmp_path)
    now = time.time()
    for tok in ("YES", "NO"):
        state.on_book("1111" if tok == "YES" else "2222", [(0.48, 20.0)], [(0.52, 100.0)], ts=now)
        engine.on_book_update(
            tok,
            [(0.48, 20.0)],
            [(0.52, 100.0)],
            timestamp=now,
        )
    engine.risk_manager.record_heartbeat(now)
    engine.trading_enabled = True

    def equity() -> float:
        return float(coord.get_portfolio_telemetry()["equity"])

    baseline = equity()
    assert baseline == pytest.approx(500.0, abs=0.01)

    # Place both legs, sync the venue balance mid-reservation, replace one leg
    # (cancel + place), then cancel both. No fill is possible: the books never
    # trade and the bids sit below the asks.
    engine._set_quote("YES", "BUY", 0.48, 10.0, now)
    engine._set_quote("NO", "BUY", 0.48, 10.0, now)
    assert equity() == pytest.approx(baseline, abs=0.01)

    coord.sync_venue_balance(clob)
    assert equity() == pytest.approx(baseline, abs=0.01)

    engine._set_quote("YES", "BUY", 0.47, 10.0, now + 1.0)
    assert equity() == pytest.approx(baseline, abs=0.01)

    coord.sync_venue_balance(clob)
    assert equity() == pytest.approx(baseline, abs=0.01)

    engine._cancel_quote("BUY_YES")
    engine._cancel_quote("BUY_NO")
    assert equity() == pytest.approx(baseline, abs=0.01)

    assert engine.shares_yes == 0.0
    assert engine.shares_no == 0.0
    assert engine.total_merges == 0
    assert coord.get_portfolio_telemetry()["external_flows_usd"] == pytest.approx(0.0)


def test_slot_reanchor_does_not_book_an_external_flow(tmp_path):
    """The 06:01:24 +$2 event: a re-based slice is not capital.

    ``apply_slot_capital_allocation`` rewrites ``engine.initial_equity``; the
    old flow detector compared anchor-inclusive ledger cash with venue
    collateral, so a $2 re-anchor was booked as a $2 deposit.
    """
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0
    engine._locked_already_in_balance = False
    engine.trading_enabled = True
    coord = _coordinator_for(tmp_path, engine)
    prime_yes_book(engine)
    assert coord.get_portfolio_telemetry()["equity"] == pytest.approx(100.0)

    engine.initial_equity += 2.0
    clob.available = float(coord.venue_free_cash)
    coord.sync_venue_balance(clob)
    telemetry = coord.get_portfolio_telemetry()
    assert telemetry["equity"] == pytest.approx(100.0, abs=0.01)
    assert telemetry["external_flows_usd"] == pytest.approx(0.0)


def _fake_slot_engine(cid: str, *, mark: float, shares: float, realized: float):
    """Minimal slot engine exposing only what portfolio telemetry reads."""

    class _Fake:
        condition_id = cid

        def __init__(self) -> None:
            self.cash = 0.0
            self.realized_pnl = realized
            self.fees_paid_usd = 0.0
            self.shares_yes = shares
            self.shares_no = 0.0
            self.avg_cost_yes = 0.5
            self.avg_cost_no = 0.0
            self.initial_equity = 10.0
            self.mark = mark
            self.total_rewards_credited = 0.0

        def get_cash(self) -> float:
            return self.cash

        def _compute_locked_cash(self) -> float:
            return 0.0

        def _unrealized_pnl(self) -> float:
            return (self.mark - self.avg_cost_yes) * self.shares_yes

        def get_telemetry(self) -> dict:
            return {
                "mode": "REAL_MONEY",
                "locked_cash": 0.0,
                "market_value": self.mark * self.shares_yes,
                "realized_pnl": self.realized_pnl,
                "unrealized_pnl": self._unrealized_pnl(),
                "shares_yes": self.shares_yes,
                "shares_no": 0.0,
                "fees_paid": 0.0,
                "total_merges": 0,
                "total_splits": 0,
                "total_volume_usd": 0.0,
                "modelled_rewards": 0.0,
                "actual_market_reward_usd": 0.0,
                "actual_daily_rewards_usd": 0.0,
                "actual_rewards_usd": 0.0,
                "actual_rebates_usd": 0.0,
                "daily_yield_usd": 0.0,
                "active_quotes": [],
                "latest_deskew": None,
            }

    return _Fake()


def _paper_balance_clob(available: float):
    class _Clob:
        is_simulated = True

        def __init__(self) -> None:
            self.available = available

        def get_balance(self) -> dict:
            return {"available": self.available, "locked": 0.0}

    return _Clob()


def test_many_slots_with_marks_at_different_timestamps_never_cry_ledger_leak():
    """The G10k shape: ~200 slots, marks from different books, big fills.

    Equity is the ledger identity; the per-slot reservation valuation is never
    compared with it, so a mark that lands a few seconds after another market's
    cannot produce a CRITICAL about a phantom ledger leak. The venue reads that
    bracket the fills reconcile exactly (same interval, same books).
    """
    from loguru import logger as _loguru

    coord = PortfolioCoordinator(
        budget_cap_usd=10000.0,
        total_wallet_usd=10000.0,
        venue_free_cash=10000.0,
        dry_run=False,
    )
    clob = _paper_balance_clob(10000.0)
    engines = []
    for i in range(200):
        eng = _fake_slot_engine(
            f"0x{i:040x}", mark=0.40 + (i % 7) * 0.01, shares=1.0, realized=0.0
        )
        engines.append(eng)
        coord.attach_slot(
            MarketSlot(
                market={"condition_id": eng.condition_id, "question": f"M{i}"},
                engine=eng,
                allocated_capital_usd=10.0,
                quote_sz=10.0,
                spread_off=1.0,
            )
        )

    records: list[str] = []
    sink = _loguru.add(lambda message: records.append(message), level="CRITICAL")
    try:
        clob.available = 10000.0 + sum(e.realized_pnl for e in engines)
        coord.sync_venue_balance(clob)
        first = coord.get_portfolio_telemetry()
        # The one-time anchor is the wallet view: cash plus the slots' marks.
        anchor = 10000.0 + sum(e.mark * e.shares_yes for e in engines)
        assert first["equity"] == pytest.approx(round(anchor, 2))
        pnl0 = sum(e.realized_pnl + e._unrealized_pnl() for e in engines)
        # The observed fills: change realized and marks between snapshots,
        # with each slot's mark effectively from its own book timestamp.
        for step in range(5):
            for i, eng in enumerate(engines):
                eng.realized_pnl += 0.01 * (i % 5) - 0.02
                eng.mark = 0.40 + (i % 7) * 0.01 + 0.001 * step
            # The venue's cash moves by the fills' ledger effect in the same
            # interval, so the settlement reconciliation has nothing to explain.
            clob.available = 10000.0 + sum(e.realized_pnl for e in engines)
            coord.sync_venue_balance(clob)
            telemetry = coord.get_portfolio_telemetry()
            expected = first["equity"] + (
                sum(e.realized_pnl + e._unrealized_pnl() for e in engines) - pnl0
            )
            assert telemetry["equity"] == pytest.approx(round(expected, 2))
            assert "reservation_equity" not in telemetry
    finally:
        _loguru.remove(sink)

    assert not [m for m in records if "EQUITY" in m or "CASH RECONCILIATION" in m]


def _two_hundred_slot_portfolio():
    coord = PortfolioCoordinator(
        budget_cap_usd=10000.0,
        total_wallet_usd=10000.0,
        venue_free_cash=10000.0,
        dry_run=False,
    )
    engines = []
    for i in range(200):
        eng = _fake_slot_engine(
            f"0x{i:040x}", mark=0.40 + (i % 7) * 0.01, shares=1.0, realized=0.0
        )
        engines.append(eng)
        coord.attach_slot(
            MarketSlot(
                market={"condition_id": eng.condition_id, "question": f"M{i}"},
                engine=eng,
                allocated_capital_usd=10.0,
                quote_sz=10.0,
                spread_off=1.0,
            )
        )
    return coord, engines


def test_reservation_timing_between_venue_reads_is_not_a_leak():
    """A quote placed and cancelled between two reads is not a cash leak.

    The G10k run showed an antisymmetric ±$7.60 pair across two 15 s reads with
    no fills between them: a BUY reservation's free/locked split settled one
    read late. The interval contains venue actions, so both legs are timing.
    """
    from loguru import logger as _loguru

    coord, engines = _two_hundred_slot_portfolio()
    clob = _paper_balance_clob(10000.0)
    base = 10000.0 + sum(e.realized_pnl for e in engines)

    records: list[tuple[str, str]] = []

    def _record(message) -> None:
        records.append((message.record["level"].name, message))

    level_sink = _loguru.add(_record, level="INFO")
    try:
        clob.available = base
        coord.sync_venue_balance(clob)
        first = coord.get_portfolio_telemetry()  # anchor + reconciliation snapshot

        # Quote lands: the venue's free cash drops by the reserve before the
        # local locked figure is visible at the next read.
        reserve = 7.60
        coord.on_buy_reserved(engines[0], reserve)
        clob.available = base - reserve
        coord.sync_venue_balance(clob)

        # Quote cancelled: free cash returns while the ledger cash is unchanged.
        coord.on_buy_released(engines[0], reserve)
        clob.available = base
        coord.sync_venue_balance(clob)
        telemetry = coord.get_portfolio_telemetry()
    finally:
        _loguru.remove(level_sink)

    criticals = [m for level, m in records if level == "CRITICAL"]
    assert criticals == []
    reconciliation = [
        str(m) for level, m in records if "CASH RECONCILIATION" in str(m)
    ]
    assert any("-7.6000" in m for m in reconciliation)
    assert any("+7.6000" in m for m in reconciliation)
    # Equity is the ledger identity throughout; the reservation swing never
    # moves it and no reservation value is published.
    assert telemetry["equity"] == pytest.approx(first["equity"])


def test_simulated_venue_cash_leak_is_critical_and_never_moves_equity(tmp_path):
    from loguru import logger as _loguru

    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0
    engine._locked_already_in_balance = False
    engine.trading_enabled = True
    coord = _coordinator_for(tmp_path, engine)
    prime_yes_book(engine)
    clob.is_simulated = True
    coord.get_portfolio_telemetry()  # one-time anchor + reconciliation snapshot

    # A genuine reservation-cash leak: the simulated venue's collateral grows
    # with no fill, merge or reward to explain it.
    clob.available = 108.22
    records: list[str] = []
    sink = _loguru.add(lambda message: records.append(message), level="CRITICAL")
    try:
        coord.sync_venue_balance(clob)
        telemetry = coord.get_portfolio_telemetry()
    finally:
        _loguru.remove(sink)

    assert any("CASH RECONCILIATION" in message for message in records)
    assert any("8.22" in message for message in records)
    # The ledger stays the single published equity; the leak is not capital.
    assert telemetry["equity"] == pytest.approx(100.0)
    assert telemetry["total_wallet_balance"] == pytest.approx(100.0)
    assert telemetry["external_flows_usd"] == pytest.approx(0.0)


def test_six_basis_point_book_loss_cannot_trip_a_3000_daily_breaker():
    rm = RiskManager(RiskConfig(total_bankroll_usd=3000.0, daily_loss_limit_usd=0.97))
    rm.portfolio_state.day_start_equity_usd = 3000.0

    # 0.06% of a $3000 bankroll is $1.80: above the $0.97 left over from a
    # $19.35 slot slice, far below the 5% ($150) the bankroll sets.
    equity = 3000.0 * (1.0 - 0.0006)
    status = rm.update_portfolio_pnl(
        current_equity=equity,
        realized_pnl=0.0,
        unrealized_pnl=equity - 3000.0,
        timestamp=TA_TS,
    )

    assert rm.portfolio_state.is_halted is False
    assert status.value == "HEALTHY"
    assert rm.portfolio_state.daily_loss_usd == pytest.approx(1.80)


def test_slot_daily_loss_limit_floors_at_one_measured_pair_notional():
    # $19.35 slice, the $0.97 limit sync_engine_capital_limits derives from it,
    # and a venue per-order minimum of $1.00 per leg (2 legs per matched pair).
    rm = RiskManager(RiskConfig(total_bankroll_usd=19.35, daily_loss_limit_usd=0.97))
    rm.daily_loss_floor_usd = 2.0 * 1.0
    rm.portfolio_state.day_start_equity_usd = 19.35

    # 75% of the slice marked down $1.80 ($19.35 -> $17.55) is mark noise.
    rm.update_portfolio_pnl(
        current_equity=17.55, realized_pnl=0.0, unrealized_pnl=-1.80, timestamp=TA_TS
    )
    assert rm.portfolio_state.is_halted is False

    # A loss larger than one viable pair still trips the slot breaker.
    rm.update_portfolio_pnl(
        current_equity=16.85, realized_pnl=0.0, unrealized_pnl=-2.50, timestamp=TA_TS + 1.0
    )
    assert rm.portfolio_state.is_halted is True


# ---------------------------------------------------------------------------
# Fill accounting
# ---------------------------------------------------------------------------


def test_buy_fills_track_weighted_average_cost(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    go_live(engine)
    engine._locked_already_in_balance = True
    engine.cash = 100.0
    engine.shares_yes = 0.0
    engine.avg_cost_yes = 0.0

    engine._apply_fill("YES", "BUY", 10.0, 0.40, ts=time.time(), is_taker=True)
    engine._apply_fill("YES", "BUY", 10.0, 0.60, ts=time.time(), is_taker=True)

    assert engine.shares_yes == pytest.approx(20.0)
    assert engine.avg_cost_yes == pytest.approx(0.50)
    assert engine.cash == pytest.approx(90.0)
    assert engine.total_volume_traded_usd == pytest.approx(10.0)


def test_sell_fill_books_realized_pnl_against_average_cost(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 90.0
    engine.shares_yes = 20.0
    engine.avg_cost_yes = 0.50

    engine._apply_fill("YES", "SELL", 5.0, 0.70, ts=time.time())

    assert engine.realized_pnl == pytest.approx(1.0)
    assert engine.shares_yes == pytest.approx(15.0)
    assert engine.avg_cost_yes == pytest.approx(0.50)
    assert engine.cash == pytest.approx(93.5)


def test_oversell_is_clamped_and_never_creates_a_short(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0
    engine.shares_yes = 5.0
    engine.avg_cost_yes = 0.40

    engine._apply_fill("YES", "SELL", 10.0, 0.60, ts=time.time())

    assert engine.shares_yes == pytest.approx(0.0)
    assert engine.shares_yes >= 0.0
    assert engine.cash == pytest.approx(103.0)
    assert engine.total_volume_traded_usd == pytest.approx(3.0)
    assert engine.realized_pnl == pytest.approx(1.0)


def test_taker_fee_is_netted_into_realized_and_the_snapshot_identity(tmp_path):
    """The reported run's exact round trip: 62 @0.33 maker in, 62 @0.321613
    taker out with a $0.13527 fee. Equity must move by the fee too, once."""
    import sqlite3

    engine, _clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine._locked_already_in_balance = True  # reported balance includes the reserve
    engine.cash = 100.0
    engine.initial_equity = 100.0

    engine._apply_fill("YES", "BUY", 62.0, 0.33, ts=time.time(), is_taker=False)
    engine._apply_fill(
        "YES", "SELL", 62.0, 0.321613, fee_usd=0.13527, ts=time.time(), is_taker=True
    )

    # Gross (0.321613 - 0.33) x 62 = -0.519994, net of the fee -> -0.655264.
    assert engine.realized_pnl == pytest.approx(-0.65527, abs=1e-5)
    assert engine.fees_paid_usd == pytest.approx(0.13527)
    assert engine.shares_yes == pytest.approx(0.0)
    assert engine.get_equity() == pytest.approx(100.0 - 0.65527, abs=1e-5)
    assert engine.cash == pytest.approx(engine.get_equity(), abs=1e-5)

    engine.flush_ledger()
    conn = sqlite3.connect(tmp_path / "engine.db")
    row = conn.execute(
        "select equity, realized_pnl, unrealized_pnl, fees_paid "
        "from portfolio_snapshots order by id desc limit 1"
    ).fetchone()
    conn.close()

    capital = 100.0
    identity_delta = abs(row[0] - (capital + row[1] + row[2]))
    assert identity_delta <= 0.01
    # The snapshot publishes the fee actually paid, not zero.
    assert row[3] == pytest.approx(0.13527)


def test_maker_rebate_stays_net_and_positive(tmp_path):
    import sqlite3

    engine, _clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine._locked_already_in_balance = True
    engine.cash = 100.0
    engine.initial_equity = 100.0

    # Maker rebate credits PnL, the later taker fee debits it: both netted.
    engine._apply_fill(
        "YES", "BUY", 62.0, 0.33, ts=time.time(), is_taker=False, maker_rebate_usd=0.05
    )
    engine._apply_fill(
        "YES", "SELL", 62.0, 0.34, fee_usd=0.02, ts=time.time(), is_taker=True
    )

    expected = 0.05 + (0.34 - 0.33) * 62.0 - 0.02
    assert engine.realized_pnl == pytest.approx(expected)
    assert engine.realized_pnl > 0.0
    assert engine.get_equity() == pytest.approx(100.0 + expected)

    engine.flush_ledger()
    conn = sqlite3.connect(tmp_path / "engine.db")
    row = conn.execute(
        "select equity, realized_pnl, unrealized_pnl, fees_paid "
        "from portfolio_snapshots order by id desc limit 1"
    ).fetchone()
    conn.close()
    assert abs(row[0] - (100.0 + row[1] + row[2])) <= 0.01
    assert row[3] == pytest.approx(0.02)


# ---------------------------------------------------------------------------
# Tier-2 de-skew
# ---------------------------------------------------------------------------


def test_tier2_places_order_but_books_no_fill(tmp_path, monkeypatch):
    from polymarketbot.live.engine import deskew as live_deskew_mod

    monkeypatch.setattr(live_deskew_mod, "load_measured_block_interval_s", lambda: 0.001)
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    # The tier-2 cross pays this engine's measured flight; the persisted p50 is
    # deliberately not a substitute, so the fixture declares its own sample.
    engine._last_clob_rtt_ms = 0.001
    engine.cash = 100.0
    engine.shares_yes = 0.0
    engine.shares_no = 0.0
    engine._book_ts["YES"] = time.time()
    engine._best_bids["YES"], engine._best_asks["YES"] = 0.48, 0.50
    engine._deskew_order = None
    engine._last_deskew_attempt_ts = 0.0

    decision = DeSkewDecision(
        pathway=DeSkewPathway.SYNTHETIC_MERGE,
        urgency_level="LOW",
        target_token="YES",
        action_side="BUY",
        order_type="MARKET_TAKER",
        target_price=0.52,
        target_size=5.0,
        expected_cost_bps=0.0,
        synthetic_savings_cents=0.2,
        reason="test",
    )
    engine._execute_tier2_taker_deskew(decision, time.time())

    assert len(clob.placed) == 1
    assert clob.placed[0]["post_only"] is False
    assert engine.fills_history == []
    # Placement reserves collateral (net-balance mode) but books no fill.
    assert engine.cash == pytest.approx(100.0 - 5.0 * 0.50)
    assert engine.get_locked_cash() == pytest.approx(5.0 * 0.50)
    assert engine.get_equity() == pytest.approx(100.0)
    assert engine.shares_yes == 0.0
    # The in-flight taker has no public accessor; the DESKEW_* quote below is
    # the public observable of the placement.
    assert engine._deskew_order is not None
    assert any(qid.startswith("DESKEW_YES_") for qid in engine.active_quotes)


def test_a_flat_engine_writes_no_deskew_rows(tmp_path):
    """Run 4 (2026-12-10 04:29-05:33): 0 fills, 0 positions, 0 rows is correct.

    With no inventory the optimizer holds, no Tier-2 cross is decided, and no
    attempt exists to record. Three "Tier 2 flight" lines in the run window
    came from the unit suite writing into the live log, not from this engine.
    """
    from polymarketbot.strategy.reward.deskew import (
        DynamicDeSkewOptimizer,
        load_deskew_calibration,
    )

    calibration = load_deskew_calibration()
    assert calibration is not None
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 3_000.0
    engine.shares_yes = 0.0
    engine.shares_no = 0.0
    engine.deskew_optimizer = DynamicDeSkewOptimizer(
        quote_size=46.75,
        bankroll=3_000.0,
        cash_reserve=0.0,
        taker_fee_bps=41.0,
        calibration=calibration,
        mid_price=0.36,
        time_to_resolution_days=7.0,
        spread_cents=1.0,
        trades_per_min=0.08,
        rewards_min_size=200.0,
    )
    now = time.time()
    engine._best_bids = {"YES": 0.35, "NO": 0.64}
    engine._best_asks = {"YES": 0.36, "NO": 0.65}
    engine._book_ts = {"YES": now, "NO": now}
    engine._book_depth = {
        "NO": ([(0.64, 5_000.0)], []),
        "YES": ([], [(0.36, 5_000.0)]),
    }

    # A whole minute of ticks on a flat engine.
    for tick in range(6):
        engine.evaluate_quotes(now + tick * 10.0)

    assert engine.latest_deskew_decision.pathway.value == "HOLD_STABLE"
    assert [p for p in clob.placed if not p["post_only"]] == []

    import sqlite3

    conn = sqlite3.connect(tmp_path / "engine.db")
    try:
        rows = list(conn.execute("SELECT COUNT(*) FROM deskew_events"))
    finally:
        conn.close()
    assert rows[0][0] == 0


def _run2_aged_no_slot(tmp_path):
    """The run-2 slot at 02:47: 1220 one-sided NO, cash $0.00, an hour held."""
    from polymarketbot.strategy.reward.deskew import (
        DynamicDeSkewOptimizer,
        load_deskew_calibration,
    )

    calibration = load_deskew_calibration()
    assert calibration is not None

    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    # The slot spent its last dollar on the 1220-share NO fill.
    engine.cash = 0.0
    engine.shares_yes = 0.0
    engine.shares_no = 1_220.0
    engine.avg_cost_no = 0.57
    # Held an hour: past every fitted holding bound.
    engine._inventory_since = time.time() - 3_600.0
    engine._last_clob_rtt_ms = 0.001
    engine.deskew_optimizer = DynamicDeSkewOptimizer(
        quote_size=46.75,
        bankroll=92_740.74,
        cash_reserve=0.0,
        taker_fee_bps=41.0,
        calibration=calibration,
        mid_price=0.36,
        time_to_resolution_days=7.0,
        spread_cents=0.8,
        trades_per_min=0.08,
        rewards_min_size=200.0,
    )
    now = time.time()
    # A 1-cent-tick book: YES 0.35/0.36, NO 0.64/0.65.
    engine._best_bids = {"YES": 0.35, "NO": 0.64}
    engine._best_asks = {"YES": 0.36, "NO": 0.65}
    engine._book_ts = {"YES": now, "NO": now}
    engine._book_depth = {
        "NO": ([(0.64, 5_000.0)], []),
        "YES": ([], [(0.36, 5_000.0)]),
    }
    return engine, clob, now


def _assert_sold_the_one_sided_no(engine, clob, tmp_path):
    """One marketable SELL of the whole leg, recorded before any shutdown."""
    import sqlite3

    assert len(clob.placed) == 1
    placed = clob.placed[0]
    assert placed["side"] == "SELL"
    assert placed["token_id"] == "2222"
    assert float(placed["size"]) == pytest.approx(1_220.0)
    assert placed["post_only"] is False

    conn = sqlite3.connect(tmp_path / "engine.db")
    try:
        rows = list(
            conn.execute(
                "SELECT pathway, target_token, action_side, price, size, reason "
                "FROM deskew_events ORDER BY id"
            )
        )
    finally:
        conn.close()
    assert rows, "the attempt must be recorded, not only the shutdown flatten"
    pathway, token, side, price, size, reason = rows[-1]
    assert (pathway, token, side) == ("DIRECT_CROSS", "NO", "SELL")
    assert size == pytest.approx(1_220.0)
    assert price == pytest.approx(0.64)
    assert "cross approved" in reason


def test_an_unfunded_slot_still_crosses_its_one_sided_inventory(tmp_path):
    """Run 2 (2026-12-10): cash $0.00, 1220 NO one-sided, nothing exited for 56 min.

    The slot set ``_min_size_rotation_pending`` three seconds after the fill
    and ``evaluate_quotes`` returned at that latch on every later tick, so the
    de-skew never ran. The latch is a *quote* gate; the exit must still go
    through, and with no free cash it must be the cross that sells the leg.
    """
    engine, clob, now = _run2_aged_no_slot(tmp_path)
    engine._min_size_rotation_pending = True

    engine.evaluate_quotes(now)

    _assert_sold_the_one_sided_no(engine, clob, tmp_path)


def test_a_pair_completing_merge_is_still_funded_by_its_own_slice(tmp_path):
    """The run-2 slot could fund the merge by pairing; only the routing was blind.

    ``pair_completion_headroom`` credits the 1220 NO basis the YES leg pairs
    off, so the $439 merge is affordable from a $492.94 slice even at $0 free
    cash. Quoting plain slice cash as the spendable notional would have sent it
    down the dearer direct exit.
    """
    engine, clob, now = _run2_aged_no_slot(tmp_path)
    coord = PortfolioCoordinator(
        budget_cap_usd=100_000.0,
        total_wallet_usd=100_000.0,
        venue_free_cash=100_000.0,
        dry_run=False,
    )
    coord.attach_slot(
        MarketSlot(
            market={"condition_id": engine.condition_id, "question": "Run 2"},
            engine=engine,
            allocated_capital_usd=492.94,
            quote_sz=46.75,
            spread_off=1.0,
        )
    )
    engine._portfolio_coordinator = coord

    engine.evaluate_quotes(now)

    assert engine.latest_deskew_decision.pathway == DeSkewPathway.SYNTHETIC_MERGE
    assert len(clob.placed) == 1
    placed = clob.placed[0]
    assert (placed["side"], placed["token_id"]) == ("BUY", "1111")
    assert float(placed["size"]) == pytest.approx(1_220.0)


def test_a_drained_slot_still_crosses_its_one_sided_inventory(tmp_path):
    """A drain halt stops new quotes; it must not strand the inventory.

    Every ``halt_trading`` caller in the supervisor passes ``cancel=False``
    (resting orders stay live), and the feed tick returned on
    ``trading_enabled`` before ``evaluate_quotes``, so a halt for feed staleness
    or a budget drawdown also stopped the only path that could exit.
    """
    engine, clob, now = _run2_aged_no_slot(tmp_path)
    engine.halt_trading("budget drawdown", cancel=False)
    assert engine.trading_enabled is False and engine.drain_halt is True

    engine.evaluate_quotes(now)

    # No maker quote is attempted while halted...
    assert [p for p in clob.placed if p["post_only"]] == []
    # ...but the one-sided inventory still exits.
    _assert_sold_the_one_sided_no(engine, clob, tmp_path)

    engine.resume_trading()
    assert engine.drain_halt is False


def test_tier2_does_not_stack_while_order_is_unresolved(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine._last_clob_rtt_ms = 0.001
    engine._book_ts["YES"] = time.time()
    engine._best_bids["YES"], engine._best_asks["YES"] = 0.48, 0.50
    engine._deskew_order = None
    engine._last_deskew_attempt_ts = 0.0
    decision = DeSkewDecision(
        pathway=DeSkewPathway.DIRECT_CROSS,
        urgency_level="LOW",
        target_token="YES",
        action_side="BUY",
        order_type="MARKET_TAKER",
        target_price=0.50,
        target_size=5.0,
        expected_cost_bps=0.0,
        synthetic_savings_cents=0.1,
        reason="test",
    )
    now = time.time()
    engine._execute_tier2_taker_deskew(decision, now)
    assert len(clob.placed) == 1

    engine._execute_tier2_taker_deskew(decision, now + 1.0)
    assert len(clob.placed) == 1


def test_tier2_dry_run_still_books_simulated_fill(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    engine.cash = 100.0
    engine.shares_yes = 0.0
    engine._book_ts["YES"] = time.time()
    engine._best_bids["YES"], engine._best_asks["YES"] = 0.48, 0.50
    decision = DeSkewDecision(
        pathway=DeSkewPathway.DIRECT_CROSS,
        urgency_level="LOW",
        target_token="YES",
        action_side="BUY",
        order_type="MARKET_TAKER",
        target_price=0.50,
        target_size=4.0,
        expected_cost_bps=0.0,
        synthetic_savings_cents=0.1,
        reason="test",
    )

    engine._execute_tier2_taker_deskew(decision, time.time())

    assert engine.shares_yes == pytest.approx(4.0)
    assert engine.cash == pytest.approx(98.0)
    assert len(engine.fills_history) == 1


# ---------------------------------------------------------------------------
# Merges / splits
# ---------------------------------------------------------------------------


def test_merge_disabled_does_not_mutate_state(tmp_path):
    engine, _, ctf = make_engine(tmp_path)
    go_live(engine)
    ctf.is_settlement_enabled = False
    engine.cash = 100.0
    engine.shares_yes = 40.0
    engine.shares_no = 40.0

    result = engine.trigger_ctf_merge()

    assert result is None
    assert engine.cash == pytest.approx(100.0)
    assert engine.shares_yes == pytest.approx(40.0)
    assert engine.shares_no == pytest.approx(40.0)
    assert engine.total_merges == 0
    assert ctf.merge_calls == []


def test_merge_failure_does_not_mutate_state(tmp_path):
    engine, _, ctf = make_engine(tmp_path)
    go_live(engine)
    ctf.is_settlement_enabled = True
    ctf.position_balances = {"1111": 40.0, "2222": 40.0}
    ctf.merge_result = MergeExecutionResult(
        success=False,
        tx_hash="",
        condition_id="0xCOND",
        complete_sets_merged=0.0,
        usdc_unlocked=0.0,
        error="rpc failed",
    )
    engine.cash = 100.0
    engine.shares_yes = 40.0
    engine.shares_no = 40.0

    result = engine.trigger_ctf_merge()

    assert result is not None and result.success is False
    assert engine.cash == pytest.approx(100.0)
    assert engine.shares_yes == pytest.approx(40.0)
    assert engine.shares_no == pytest.approx(40.0)
    assert engine.total_merges == 0
    assert len(ctf.merge_calls) == 1


def test_merge_unverifiable_balances_aborts_without_mutation(tmp_path):
    engine, _, ctf = make_engine(tmp_path)
    go_live(engine)
    ctf.is_settlement_enabled = True
    ctf.balance_error = RuntimeError("rpc down")
    engine.cash = 100.0
    engine.shares_yes = 40.0
    engine.shares_no = 40.0

    assert engine.trigger_ctf_merge() is None
    assert engine.total_merges == 0
    assert ctf.merge_calls == []
    assert engine.shares_yes == pytest.approx(40.0)


def test_live_split_refuses_without_mutation(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0
    engine.shares_yes = 0.0
    engine.shares_no = 0.0

    result = engine.trigger_ctf_split(10.0)

    assert result["success"] is False
    assert engine.cash == pytest.approx(100.0)
    assert engine.shares_yes == 0.0
    assert engine.shares_no == 0.0


# ---------------------------------------------------------------------------
# Rewards, preflight, cancellation
# ---------------------------------------------------------------------------


def test_credit_reward_does_not_change_live_cash(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    go_live(engine)
    engine.cash = 100.0

    engine.credit_reward(12.5, "0xCOND", note="epoch")

    assert engine.cash == pytest.approx(100.0)


def test_credit_reward_still_credits_simulated_cash(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    engine.cash = 100.0

    engine.credit_reward(12.5, "0xCOND", note="epoch")

    assert engine.cash == pytest.approx(112.5)


def test_preflight_never_mutates_dry_run_and_never_exposes_key(tmp_path):
    engine, clob, ctf = make_engine(tmp_path)
    engine.dry_run = False
    clob.available = 123.45

    report = engine.preflight_check()

    assert engine.dry_run is False
    assert report.dry_run_mode is False
    assert report.order_version == 2
    assert report.free_cash == pytest.approx(123.45)
    assert report.wallet_address == "0xMAKER"
    assert ctf.private_key not in report.summary()
    assert "PRIVATEKEYMUSTNEVERLEAK" not in report.summary()


def test_preflight_balance_failure_is_not_ready_without_mutation(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    engine.dry_run = False
    clob.balance_error = ClobAPIError("429 rate limited", status_code=429, path="/balance-allowance")

    report = engine.preflight_check()

    assert engine.dry_run is False
    assert report.ready_for_live is False
    assert any("balance query failed" in rec for rec in report.recommendations)


def test_cancel_all_quotes_returns_false_when_venue_still_lists_order(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.active_quotes["BUY_YES"] = quote()
    still_listed = {"id": "ord_1", "market": "0xCOND", "status": "LIVE"}
    clob.open_orders = [still_listed]
    clob.venue_orders = [still_listed]

    assert engine.cancel_all_quotes() is False
    assert "BUY_YES" in engine.active_quotes
    assert engine.active_quotes["BUY_YES"]["status"] == "CANCELLING"


def test_cancel_all_quotes_returns_true_when_venue_confirms_empty(tmp_path):
    engine, clob, _ = make_engine(tmp_path)
    go_live(engine)
    engine.active_quotes["BUY_YES"] = quote()
    still_listed = {"id": "ord_1", "market": "0xCOND", "status": "LIVE"}
    clob.open_orders = [still_listed]
    clob.order_by_id["ord_1"] = still_listed

    assert engine.cancel_all_quotes() is True
    assert engine.active_quotes == {}


# ---------------------------------------------------------------------------
# Dry-run fill model
# ---------------------------------------------------------------------------


def test_dry_run_quote_fills_only_remaining_size_once(tmp_path):
    engine, _clob, _ = make_engine(tmp_path)
    engine.cash = 100.0
    engine.shares_yes = 0.0
    engine.active_quotes["BUY_YES"] = quote(size=10.0, price=0.50, matched=0.0)
    engine.active_quotes["BUY_YES"]["order_id"] = "mock_1"
    engine._book_ts["YES"] = 0.0
    engine._book_ts["NO"] = 0.0

    now = time.time()
    engine.on_trade_update("YES", 0.49, 4.0, "SELL", now)
    engine.on_trade_update("YES", 0.49, 4.0, "SELL", now + 1.0)
    engine.on_trade_update("YES", 0.49, 4.0, "SELL", now + 2.0)

    sizes = [f.fill_size for f in engine.fills_history]
    assert sizes == pytest.approx([4.0, 4.0, 2.0])
    assert engine.shares_yes == pytest.approx(10.0)
    assert "BUY_YES" not in engine.active_quotes


def test_dry_run_quote_requires_correct_taker_direction(tmp_path):
    engine, _, _ = make_engine(tmp_path)
    engine.cash = 100.0
    engine.shares_yes = 0.0
    engine.active_quotes["BUY_YES"] = quote(size=10.0, price=0.50, matched=0.0)
    engine._book_ts["YES"] = 0.0

    # A taker BUY printing through the bid must not fill our bid.
    engine.on_trade_update("YES", 0.40, 5.0, "BUY", time.time())

    assert engine.fills_history == []
    assert engine.shares_yes == 0.0


# ---------------------------------------------------------------------------
# Settlement routing: the engine must target the ledger that minted the
# position, not always CTF.
# ---------------------------------------------------------------------------

COND_V2 = "0x" + "11" * 31 + "00"
COND_NEGRISK = "0x" + "44" * 32


def _ready_live_merge(engine, ctf, monkeypatch, route, meta):
    go_live(engine)
    ctf.is_settlement_enabled = True
    engine._settlement_route_cache = (route, meta)
    engine.shares_yes = engine.shares_no = 5.0
    engine._last_merge_ts = 0.0
    monkeypatch.setattr(
        "polymarketbot.live.engine.merge.verify_route",
        lambda *args, **kwargs: (True, "ok"),
    )


def test_live_merge_dispatches_v2_to_router(tmp_path, monkeypatch):
    engine, _, ctf = make_engine(tmp_path, condition_id=COND_V2)
    _ready_live_merge(
        engine, ctf, monkeypatch, SettlementRoute.ROUTER_MERGE, {"version": "v2"}
    )
    try:
        res = engine.trigger_ctf_merge()
        assert res is not None and res.success
        assert ctf.merge_calls == []
        call = ctf.settle_calls[0]
        assert call["to_address"] == ROUTER
        assert call["calldata"].startswith("0x" + ROUTER_MERGE_SELECTOR)
        assert call["amount_shares"] == pytest.approx(5.0)
        assert engine.total_merges == 1
        assert engine.shares_yes == pytest.approx(0.0)
    finally:
        engine.close()


def test_live_merge_dispatches_v1_negrisk_to_adapter(tmp_path, monkeypatch):
    engine, _, ctf = make_engine(tmp_path, condition_id=COND_NEGRISK)
    _ready_live_merge(
        engine,
        ctf,
        monkeypatch,
        SettlementRoute.NEGRISK_MERGE,
        {
            "version": "v1",
            "neg_risk": True,
            "neg_risk_market_id": COND_NEGRISK,
        },
    )
    try:
        # Live must refuse when the chain cannot back the sets: the adapter
        # pulls the CTF outcome tokens, and this fake holds none.
        assert engine.trigger_ctf_merge() is None
        assert ctf.settle_calls == []

        # Funded holder: the same route must now dispatch to the adapter.
        ctf.position_balances = {"1111": 5.0, "2222": 5.0}
        res = engine.trigger_ctf_merge()
        assert res is not None and res.success
        assert ctf.merge_calls == []
        call = ctf.settle_calls[0]
        assert call["to_address"] == NEGRISK_ADAPTER
        assert call["calldata"].startswith("0x" + NEGRISK_MERGE_SELECTOR)
    finally:
        engine.close()


def test_live_merge_refuses_unencodable_condition(tmp_path, monkeypatch):
    engine, _, ctf = make_engine(tmp_path)  # 0xCOND is not a valid bytes31 id
    _ready_live_merge(
        engine, ctf, monkeypatch, SettlementRoute.ROUTER_MERGE, {"version": "v2"}
    )
    try:
        assert engine.trigger_ctf_merge() is None
        assert ctf.settle_calls == []
        assert ctf.merge_calls == []
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# Maker rebate credit: exactly once per fill
# ---------------------------------------------------------------------------


def test_maker_rebate_is_credited_to_cash_and_equity_exactly_once(tmp_path):
    """Run 2026-12-09 09:44-09:58: five maker fills credited $0.3656 of rebates.

    The rebate is income the venue pays on a maker fill. Cash must carry it, and
    realized PnL (which equity is built from) must carry it, but only once: a
    second credit to either side breaks ``equity - capital == realized +
    unrealized``, which is the identity every snapshot asserts.
    """
    from polymarketbot.fees import FeeSchedule

    engine, _clob, _ctf = make_engine(tmp_path)
    # Live collateral contract: a resting BUY's notional was reserved at
    # placement, so the fill moves only the fee and the rebate.
    go_live(engine)
    engine.fee_schedule = FeeSchedule(
        rate=0.25, exponent=2.0, rebate_rate=0.20, source="test"
    )
    try:
        size, price = 20.0, 0.50
        rebate = engine._maker_rebate(size, price)
        assert rebate > 0.0
        cash_before = engine.cash

        engine._apply_fill("YES", "BUY", size, price, maker_rebate_usd=rebate)

        assert engine.cash == pytest.approx(cash_before + rebate)
        assert engine.realized_pnl == pytest.approx(rebate)
        assert engine.actual_rebates_usd == pytest.approx(rebate)
        assert engine.rebates_credited_usd == pytest.approx(rebate)
        telemetry = engine.get_telemetry()
        assert telemetry["rebates_credited_usd"] == pytest.approx(round(rebate, 4))

        # A second fill credits its own rebate once; nothing accumulates twice.
        engine._apply_fill("YES", "BUY", size, price, maker_rebate_usd=rebate)
        assert engine.realized_pnl == pytest.approx(2.0 * rebate)
        assert engine.rebates_credited_usd == pytest.approx(2.0 * rebate)
    finally:
        engine.close()


def test_portfolio_snapshot_reports_rebates_as_reward_income(tmp_path):
    """A snapshot row must not read total_rewards=0.0 after rebates were credited."""
    from polymarketbot.fees import FeeSchedule

    engine, _clob, _ctf = make_engine(tmp_path)
    engine.fee_schedule = FeeSchedule(
        rate=0.25, exponent=2.0, rebate_rate=0.20, source="test"
    )
    try:
        rebate = engine._maker_rebate(20.0, 0.50)
        engine._apply_fill("YES", "BUY", 20.0, 0.50, maker_rebate_usd=rebate)
        coord = PortfolioCoordinator(
            budget_cap_usd=100.0,
            total_wallet_usd=100.0,
            venue_free_cash=100.0,
            dry_run=False,
        )
        coord.attach_slot(
            MarketSlot(
                market={"condition_id": "0xCOND", "question": "Rebate"},
                engine=engine,
                allocated_capital_usd=100.0,
                quote_sz=20.0,
                spread_off=1.0,
            )
        )
        engine._portfolio_coordinator = coord

        coord.flush_portfolio_ledger()

        row = engine._conn.execute(
            "SELECT total_rewards, realized_pnl "
            "FROM portfolio_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert row[0] == pytest.approx(rebate, abs=1e-6)
        # Equity is still driven by realized PnL: the rebate is not added twice.
        assert row[1] == pytest.approx(engine.realized_pnl, abs=1e-6)
        assert engine.realized_pnl == pytest.approx(rebate, abs=1e-6)
    finally:
        engine._portfolio_coordinator = None
        engine.close()


def test_settled_reward_income_is_cash_equity_and_a_recorded_payout(tmp_path, monkeypatch):
    """Run 2026-12-10 04:29-05:33: $43.14 settled, equity still $100,000.00.

    The wallet was flat and the venue had paid $43.14 of liquidity rewards into
    it, so the shutdown summary read ``Equity $100000.00 | cash $100043.14``,
    the last snapshot published the same equity, and ``reward_payouts`` held no
    row while ``total_rewards`` showed the $35.4779 *modelled* accrual. Mark-to-
    par equity is cash + the position's market value, a settled payout is
    recorded once it is paid, and ``total_rewards`` is money received.
    """
    settled = 43.14
    settled_day = "2026-12-09"

    class _SimulatedVenue:
        """Venue read: collateral and its own payout counter, one observation."""

        is_simulated = True

        def __init__(self, available: float, paid: float) -> None:
            self.available = available
            self.paid = paid

        def get_balance(self) -> dict:
            return {
                "available": self.available,
                "locked": 0.0,
                "settled_rewards_usd": self.paid,
            }

    class _Recorder:
        def __init__(self) -> None:
            self.records: list[tuple[str, str]] = []

        def __getattr__(self, level: str):
            return lambda message: self.records.append((level, str(message)))

    engine, _clob, _ctf = make_engine(tmp_path, cash=100_000.0)
    go_live(engine)
    engine.cash = 100_000.0
    engine.trading_enabled = True
    coord = PortfolioCoordinator(
        budget_cap_usd=100_000.0,
        total_wallet_usd=100_000.0,
        venue_free_cash=100_000.0,
        dry_run=False,
    )
    coord.attach_slot(
        MarketSlot(
            market={"condition_id": "0xCOND", "question": "Flat"},
            engine=engine,
            allocated_capital_usd=100_000.0,
            quote_sz=20.0,
            spread_off=1.0,
        )
    )
    engine._portfolio_coordinator = coord
    try:
        anchor = coord.get_portfolio_telemetry()
        assert anchor["equity"] == pytest.approx(100_000.0)
        assert anchor["market_value"] == pytest.approx(0.0)

        recorder = _Recorder()
        monkeypatch.setattr("polymarketbot.live.supervisor.portfolio.log", recorder)
        # The venue paid a completed UTC day into the wallet.
        engine.sync_rewards(
            force=True,
            total_data={
                "reward_income_usd": settled,
                "maker_rebates_usd": 0.0,
                "source": "simulated",
            },
            daily_data={
                "date": settled_day,
                "daily_combined_usd": 0.0,
                "source": "simulated",
                "settled_breakdown": [
                    {"date": settled_day, "condition_id": "0xCOND", "earned_usd": settled}
                ],
            },
        )
        coord.sync_venue_balance(_SimulatedVenue(100_000.0 + settled, settled))
        telemetry = coord.get_portfolio_telemetry()

        # Equity is cash + market value, and the payout is capital, not PnL.
        assert telemetry["cash"] == pytest.approx(100_000.0 + settled)
        assert telemetry["market_value"] == pytest.approx(0.0)
        assert telemetry["equity"] == pytest.approx(100_000.0 + settled)
        assert telemetry["equity"] == pytest.approx(
            telemetry["cash"] + telemetry["market_value"]
        )
        assert telemetry["total_pnl"] == pytest.approx(0.0, abs=1e-9)
        # total_rewards is the money received, never the modelled accrual.
        assert telemetry["total_rewards"] == pytest.approx(settled)
        assert telemetry["modelled_rewards"] == pytest.approx(0.0)

        row = engine._conn.execute(
            "SELECT cash, market_value, equity, total_pnl, total_rewards, "
            "external_flows_usd FROM portfolio_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert float(row[0]) == pytest.approx(100_000.0 + settled)
        assert float(row[1]) == pytest.approx(0.0)
        assert float(row[2]) == pytest.approx(100_000.0 + settled)
        assert float(row[3]) == pytest.approx(0.0, abs=1e-9)
        assert float(row[4]) == pytest.approx(settled)
        # The payout is published as capital: equity − capital is not PnL.
        assert float(row[5]) == pytest.approx(settled)
        # The shutdown summary prints the ledger the snapshot published.
        assert float(row[2]) == pytest.approx(telemetry["equity"])
        assert float(row[0]) == pytest.approx(telemetry["cash"])

        paid = engine._conn.execute(
            "SELECT date, condition_id, usd FROM reward_payouts"
        ).fetchall()
        assert len(paid) == 1
        assert paid[0][0] == settled_day
        assert paid[0][1] == "0xCOND"
        assert float(paid[0][2]) == pytest.approx(settled)
        # The payout is booked exactly once, not once per reward sync.
        coord.sync_venue_balance(_SimulatedVenue(100_000.0 + settled, settled))
        assert coord.get_portfolio_telemetry()["equity"] == pytest.approx(
            100_000.0 + settled
        )

        # Today's accrual is not money: it must not become a payout row.
        engine.sync_rewards(
            force=True,
            total_data={
                "reward_income_usd": settled,
                "maker_rebates_usd": 0.0,
                "source": "simulated",
            },
            daily_data={
                "date": "2026-12-10",
                "daily_combined_usd": 41.425,
                "source": "simulated",
                "market_breakdown": [{"condition_id": "0xCOND", "earned_usd": 41.425}],
            },
        )
        assert (
            engine._conn.execute("SELECT count(*) FROM reward_payouts").fetchone()[0] == 1
        )
        assert not [rec for rec in recorder.records if rec[0] == "critical"]
    finally:
        engine._portfolio_coordinator = None
        engine.close()


# ---------------------------------------------------------------------------
# Binary marks: par, not an impossible "price"
# ---------------------------------------------------------------------------


def test_binary_tokens_mark_within_par_at_every_price(tmp_path):
    """A YES/NO share is a claim on par, so its mark is a probability.

    The 2026-12-09 audit reported an unpaired 94-share NO position marked at
    $624.68 on a $39.48 basis. A binary token can never be worth more than par
    per share, so the mark must track the price in [0, 1] and never exceed it.
    """
    engine, _clob, _ctf = make_engine(tmp_path, cash=100.0)
    go_live(engine)
    try:
        engine.shares_no = 94.0
        engine.avg_cost_no = 0.42
        now = time.time()
        for price in (0.0, 0.01, 0.25, 0.42, 0.50, 0.99, 1.0):
            engine._best_bids["NO"] = price
            engine._best_asks["NO"] = price
            engine._book_ts["NO"] = now
            engine._best_bids.pop("YES", None)
            engine._best_asks.pop("YES", None)
            mark_yes, mark_no = engine._mark_prices()
            assert mark_no == pytest.approx(price)
            assert mark_yes == pytest.approx(1.0 - price)
            value = engine._inventory_value()
            assert value == pytest.approx(94.0 * price)
            assert 0.0 <= value <= 94.0
            # A single share can never be marked above par.
            assert value / 94.0 <= 1.0

        # The same bound holds for the YES side.
        engine.shares_no = 0.0
        engine.shares_yes = 7.0
        engine.avg_cost_yes = 0.42
        for price in (0.0, 0.42, 0.87, 1.0):
            engine._best_bids["YES"] = price
            engine._best_asks["YES"] = price
            engine._book_ts["YES"] = now
            value = engine._inventory_value()
            assert value == pytest.approx(7.0 * price)
            assert 0.0 <= value <= 7.0
    finally:
        engine.close()


def test_impossible_cost_basis_is_rejected_at_the_mark_source(tmp_path):
    """A cost basis that is not a probability is not a mark.

    94 NO shares bought at $0.42 have a $39.48 basis. A corrupt basis (a
    per-cent figure, a bad reconciliation row) must not become a $624.68 mark:
    the source carries the position at par, which is the ceiling a binary share
    can ever reach, and logs the corrupt basis.
    """
    engine, _clob, _ctf = make_engine(tmp_path, cash=100.0)
    go_live(engine)
    try:
        engine.shares_no = 94.0
        engine.avg_cost_no = 6.6455  # not a binary price
        # No book at all: the fallback is the only mark available.
        mark_yes, mark_no = engine._mark_prices()
        assert mark_no == pytest.approx(1.0)
        assert mark_yes == pytest.approx(0.0)
        value = engine._inventory_value()
        assert value == pytest.approx(94.0)
        assert value <= engine.shares_no
        assert value < 624.68

        # A valid basis is still the mark: no book, cost $0.42, value $39.48.
        engine.avg_cost_no = 0.42
        assert engine._inventory_value() == pytest.approx(39.48)
    finally:
        engine.close()


def test_resolved_binary_token_marks_at_par(tmp_path):
    """Resolution prints 1.00/0.00, so par must be an allowed mark."""
    engine, _clob, _ctf = make_engine(tmp_path, cash=100.0)
    go_live(engine)
    try:
        engine.shares_no = 94.0
        engine.avg_cost_no = 0.42
        now = time.time()
        # Winning NO token quotes par; a tradeable inside-spread price it is
        # not, but it is exactly what the position redeems for.
        engine._best_bids["NO"] = 1.0
        engine._best_asks["NO"] = 1.0
        engine._book_ts["NO"] = now
        assert engine._inventory_value() == pytest.approx(94.0)

        # A closed market's last book is final even when it stops updating.
        engine._book_ts["NO"] = now - 3600.0
        engine.market_closed = True
        assert engine._inventory_value() == pytest.approx(94.0)

        # The losing side of the same resolution is worth zero.
        engine.shares_no = 0.0
        engine.shares_yes = 94.0
        engine.avg_cost_yes = 0.58
        engine._best_bids["YES"] = 0.0
        engine._best_asks["YES"] = 0.0
        engine._book_ts["YES"] = now - 3600.0
        assert engine._inventory_value() == pytest.approx(0.0)
    finally:
        engine.close()


def test_snapshot_equity_matches_the_shutdown_summary_ledger(tmp_path):
    """The last snapshot row and the shutdown summary are one ledger.

    Run 2026-12-09 13:39-13:56: the last SQLite snapshot read $49996.06 while
    the shutdown summary printed $50022.66. Same cash, same rewards, same
    fees — the 1330-share YES mark moved from its book mid to its cost basis
    when the book went stale between the two reads. The snapshot must include
    the value the summary reports, not one read earlier.
    """
    engine, _clob, _ctf = make_engine(tmp_path, cash=100.0)
    go_live(engine)
    try:
        engine.cash = 100.0
        engine._locked_already_in_balance = False
        engine.trading_enabled = True
        coord = _coordinator_for(tmp_path, engine)
        prime_yes_book(engine)
        coord.get_portfolio_telemetry()  # one-time anchor, before any fill

        # Cash leaves by the taker fee and returns as a maker rebate; the
        # positions land at 8 YES shares on a 0.49 basis.
        engine._apply_fill("YES", "BUY", 4.0, 0.49, fee_usd=0.12, is_taker=True)
        engine._apply_fill("YES", "BUY", 4.0, 0.49, maker_rebate_usd=0.03)
        # A fresh book marks the position away from its basis.
        engine._best_bids["YES"] = 0.44
        engine._best_asks["YES"] = 0.46
        engine._book_ts["YES"] = time.time()

        coord.flush_portfolio_ledger()
        row = engine._conn.execute(
            "SELECT equity, market_value, unrealized_pnl "
            "FROM portfolio_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert float(row[0]) == pytest.approx(round(engine.get_equity(), 2))

        # Shutdown happens once the book has gone stale: the mark falls back to
        # the cost basis, so the summary's equity differs from that row unless
        # the summary publishes the ledger it prints.
        engine._book_ts["YES"] = time.time() - 3600.0
        summary = coord.get_portfolio_telemetry()
        last = engine._conn.execute(
            "SELECT equity, cash, market_value, unrealized_pnl, realized_pnl, "
            "fees_paid, total_rewards "
            "FROM portfolio_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()

        assert float(last[0]) == pytest.approx(summary["equity"])
        assert float(last[1]) == pytest.approx(summary["cash"])
        assert float(last[2]) == pytest.approx(summary["market_value"])
        assert float(last[2]) == pytest.approx(8.0 * 0.49)
        assert float(last[3]) == pytest.approx(summary["unrealized_pnl"])
        assert float(last[4]) == pytest.approx(summary["realized_pnl"])
        # Cash + positions + fees + rewards are all in the one published row.
        assert float(last[5]) == pytest.approx(0.12, abs=1e-6)
        assert float(last[6]) == pytest.approx(0.03, abs=1e-6)
        assert summary["equity"] - summary["initial_equity"] == pytest.approx(
            summary["realized_pnl"] + summary["unrealized_pnl"], abs=0.01
        )
    finally:
        engine.close()


def test_periodic_flush_writes_one_snapshot_per_interval_when_idle(tmp_path):
    """An idle ledger still publishes one heartbeat row per flush interval.

    Run 2026-12-10 03:14-04:18 IST: 0 fills, 0 positions, 0 deskew and an
    equity that sat at $100,000.00 for the last 55 of 60 minutes left 6
    ``portfolio_snapshots`` rows behind, so the run's durable progress signal
    (AGENTS.md: one row per interval) vanished exactly when the run was quiet.
    Reads of an unchanged ledger stay free; each periodic flush is one row.
    """
    engine, _clob, _ctf = make_engine(tmp_path, cash=100.0)
    go_live(engine)
    try:
        engine.cash = 100.0
        engine.trading_enabled = True
        coord = _coordinator_for(tmp_path, engine)
        prime_yes_book(engine)

        def snapshots():
            return engine._conn.execute(
                "SELECT timestamp, equity, cash FROM portfolio_snapshots ORDER BY id"
            ).fetchall()

        # The dashboard/balance-sync/feed probes read the same ledger many
        # times per tick; the first read publishes the anchor row and the rest
        # are free.
        coord.get_portfolio_telemetry()
        assert len(snapshots()) == 1
        for _ in range(4):
            coord.get_portfolio_telemetry()
        assert len(snapshots()) == 1

        # A slot-level flush (fill, cancel, merge) of an unchanged ledger is
        # not a new row: 77 markets must not each add one per tick.
        coord.flush_portfolio_ledger()
        assert len(snapshots()) == 1

        # N supervisor ticks at a fixed interval, ledger never moving: one
        # heartbeat row each, exactly as ``render_tick`` asks for.
        flushes = 12
        for _ in range(flushes):
            coord.flush_portfolio_ledger(force=True)
        rows = snapshots()
        assert len(rows) == flushes + 1
        assert [row[1] for row in rows] == [pytest.approx(100.0)] * (flushes + 1)
        assert [row[2] for row in rows] == [pytest.approx(100.0)] * (flushes + 1)
        stamps = [float(row[0]) for row in rows]
        assert stamps == sorted(stamps)

        # A forced flush publishes exactly one row, not the telemetry read
        # plus the flush.
        coord.get_portfolio_telemetry()
        assert len(snapshots()) == flushes + 1
    finally:
        engine.close()
