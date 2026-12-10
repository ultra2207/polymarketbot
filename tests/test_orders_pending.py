"""Order-safety regressions: unconfirmed placements, venue floors, live RTT.

An order whose POST timed out may be resting at the venue. It must be tracked,
must not be duplicated by the next tick, and its fill must be booked. A maker
action must also pay a measured round trip, and the venue's 5-share / $1.00
floors must be enforced before signing.
"""

from __future__ import annotations

import time

from polymarketbot.fees import schedule_for_market
from polymarketbot.live.engine import RealMoneyTradingEngine
from polymarketbot.strategy.venue.clob import LiveClobClient, OrderPlacementResult

CONDITION_ID = "0xCOND"
TOKEN_YES = "1111"
TOKEN_NO = "2222"


class _FakeCredentials:
    is_configured = False
    has_signing_key = False
    address = "0xMAKER"


class _FakeClob:
    """Offline venue double that can answer, or not, like the real CLOB."""

    dry_run = False
    maker_address = "0xMAKER"
    self_trade_guard = None
    order_version = 2
    _order_version = 2
    credentials = _FakeCredentials()

    def __init__(self, *, rtt_ms: float | None = 50.0) -> None:
        self.last_clob_rtt_ms = rtt_ms
        self.available = 100.0
        self.open_orders: list[dict] = []
        self.order_by_id: dict[str, dict] = {}
        self.trades: list[dict] = []
        self.place_calls: list[dict] = []
        self.place_result: OrderPlacementResult | None = None

    def measure_clob_rtt_ms(self) -> float | None:
        return self.last_clob_rtt_ms

    def get_balance(self) -> dict:
        return {
            "available": self.available,
            "locked": 0.0,
            "allowance": 1_000_000.0,
            "raw": {},
        }

    def get_open_orders(self, market=None, *, order_id=None, max_pages=20) -> list[dict]:
        if order_id:
            if order_id in self.order_by_id:
                return [self.order_by_id[order_id]]
            return [o for o in self.open_orders if o.get("id") == order_id]
        return [o for o in self.open_orders if o.get("market") in (None, market)]

    def get_order(self, order_id: str):
        if order_id in self.order_by_id:
            return self.order_by_id[order_id]
        for order in self.open_orders:
            if order.get("id") == order_id:
                return order
        return None

    def cancel_order(self, order_id: str) -> bool:
        self.open_orders = [o for o in self.open_orders if o.get("id") != order_id]
        self.order_by_id.pop(order_id, None)
        return True

    def get_trades(self, market=None, limit=100) -> list[dict]:
        return list(self.trades)

    def place_order(self, token_id, side, price, size, **kwargs) -> OrderPlacementResult:
        self.place_calls.append(
            {"token_id": token_id, "side": side, "price": price, "size": size}
        )
        if self.place_result is not None:
            return self.place_result
        return OrderPlacementResult(
            success=True,
            order_id=f"ord_{len(self.place_calls)}",
            status="LIVE",
            side=side,
            price=price,
            size=size,
            is_dry_run=False,
        )


def _engine(tmp_path, clob: _FakeClob) -> RealMoneyTradingEngine:
    engine = RealMoneyTradingEngine(
        condition_id=CONDITION_ID,
        asset_id_yes=TOKEN_YES,
        asset_id_no=TOKEN_NO,
        clob_client=clob,
        ctf_client=None,
        initial_cash=100.0,
        db_path=tmp_path / "engine.db",
        ledger_path=tmp_path / "ledger.json",
        dry_run=True,
        auto_merge_threshold=1.0,
        spread_offset_cents=0.50,
        fee_schedule=schedule_for_market(
            {"conditionId": CONDITION_ID, "feesEnabled": False}
        ),
    )
    engine.resume_trading()
    engine.dry_run = False
    engine._locked_already_in_balance = False
    engine._cost_basis_unknown = False
    engine.cash = 100.0
    return engine


def _prime_yes_book(engine: RealMoneyTradingEngine, ts: float | None = None) -> None:
    stamp = time.time() if ts is None else float(ts)
    engine._book_ts["YES"] = stamp
    # The fixture quotes 0.49 explicitly; resting at the touch joins it with
    # queue_ahead > 0 instead of improving the bid.
    engine._best_bids["YES"] = 0.49
    engine._best_asks["YES"] = 0.50


def test_timed_out_placement_is_tracked_not_duplicated_and_fill_is_booked(tmp_path):
    clob = _FakeClob()
    engine = _engine(tmp_path, clob)
    now = time.time()
    _prime_yes_book(engine, now)
    clob.place_result = OrderPlacementResult(
        success=False,
        order_id="",
        status="NETWORK_ERROR",
        side="BUY",
        price=0.49,
        size=20.0,
        error_message="POST /order transport error: timed out",
        is_dry_run=False,
    )
    try:
        engine._set_quote("YES", "BUY", 0.49, 20.0, now)

        # The POST may have landed: it is tracked, not dropped.
        pending = engine._pending_orders()
        assert len(pending) == 1
        client_order_id, pending_order = next(iter(pending.items()))
        assert pending_order["order_id"] == ""
        assert pending_order["quote_id"] == "BUY_YES"
        assert "BUY_YES" not in engine.active_quotes
        # Its collateral is not free to spend again.
        assert engine.cash < 100.0

        # Before the measured flight elapses the same quote must not be placed
        # again: one unconfirmed POST may already be resting.
        engine._set_quote("YES", "BUY", 0.49, 20.0, now + 0.001)
        assert len(clob.place_calls) == 1
        assert len(engine._pending_orders()) == 1

        # The venue was holding the order all along: it is adopted as the quote.
        clob.open_orders = [
            {
                "id": "ord_orphan",
                "market": CONDITION_ID,
                "asset_id": TOKEN_YES,
                "side": "BUY",
                "price": "0.49",
                "original_size": "20",
                "size_matched": "0",
                "status": "LIVE",
            }
        ]
        clob.place_result = None
        assert engine.sync_live_orders_and_fills(now + 1.0) == []
        assert engine._pending_orders() == {}
        assert engine.active_quotes["BUY_YES"]["order_id"] == "ord_orphan"
        assert len(clob.place_calls) == 1

        # Its later fill is booked at the venue's own price, once.
        clob.open_orders = []
        clob.order_by_id["ord_orphan"] = {
            "id": "ord_orphan",
            "market": CONDITION_ID,
            "asset_id": TOKEN_YES,
            "side": "BUY",
            "price": "0.49",
            "original_size": "20",
            "size_matched": "20",
            "status": "MATCHED",
        }
        fills = engine.sync_live_orders_and_fills(now + 2.0)
        assert len(fills) == 1
        assert fills[0].fill_size == 20.0
        assert fills[0].fill_price == 0.49
        assert engine.shares_yes == 20.0
        assert "BUY_YES" not in engine.active_quotes
        # A second sync books nothing new.
        assert engine.sync_live_orders_and_fills(now + 3.0) == []
        assert engine.shares_yes == 20.0
        # The client order id is only bookkeeping; the tracked id is the venue's.
        assert client_order_id
    finally:
        engine.close()


def test_timed_out_placement_that_never_landed_is_released(tmp_path):
    clob = _FakeClob()
    engine = _engine(tmp_path, clob)
    now = time.time()
    _prime_yes_book(engine, now)
    clob.place_result = OrderPlacementResult(
        success=False,
        order_id="",
        status="NETWORK_ERROR",
        side="BUY",
        price=0.49,
        size=20.0,
        error_message="POST /order returned HTTP 503",
        is_dry_run=False,
    )
    try:
        engine._set_quote("YES", "BUY", 0.49, 20.0, now)
        assert len(engine._pending_orders()) == 1

        # After the measured flight, both the open list and the trade history
        # are readable and show nothing: the order never landed.
        clob.place_result = None
        assert engine.sync_live_orders_and_fills(now + 1.0) == []
        assert engine._pending_orders() == {}
        assert engine.cash == 100.0
        engine._set_quote("YES", "BUY", 0.49, 20.0, now + 2.0)
        assert len(clob.place_calls) == 2
        assert "BUY_YES" in engine.active_quotes
    finally:
        engine.close()


def test_timed_out_placement_filled_before_it_could_be_identified(tmp_path):
    clob = _FakeClob()
    engine = _engine(tmp_path, clob)
    now = time.time()
    _prime_yes_book(engine, now)
    clob.place_result = OrderPlacementResult(
        success=False,
        order_id="",
        status="NETWORK_ERROR",
        side="BUY",
        price=0.49,
        size=20.0,
        error_message="POST /order transport error: timed out",
        is_dry_run=False,
    )
    try:
        engine._set_quote("YES", "BUY", 0.49, 20.0, now)
        assert len(engine._pending_orders()) == 1

        # The order filled during the missing response and never rested: the
        # trade history is the only venue proof that it existed.
        clob.place_result = None
        clob.open_orders = []
        clob.trades = [
            {
                "market": CONDITION_ID,
                "asset_id": TOKEN_YES,
                "side": "SELL",
                "match_time": str(now + 0.1),
                "maker_orders": [
                    {"order_id": "ord_ghost", "price": "0.49", "matched_amount": "20"}
                ],
            }
        ]
        fills = engine.sync_live_orders_and_fills(now + 1.0)
        assert len(fills) == 1
        assert fills[0].fill_size == 20.0
        assert fills[0].fill_price == 0.49
        assert engine.shares_yes == 20.0
        assert engine._pending_orders() == {}
        # The trade is not booked twice by the next sync.
        assert engine.sync_live_orders_and_fills(now + 2.0) == []
        assert engine.shares_yes == 20.0
    finally:
        engine.close()


def test_unmeasured_round_trip_refuses_maker_place_and_cancel(tmp_path):
    clob = _FakeClob(rtt_ms=None)
    engine = _engine(tmp_path, clob)
    now = time.time()
    _prime_yes_book(engine, now)
    try:
        engine._set_quote("YES", "BUY", 0.49, 20.0, now)
        assert clob.place_calls == []
        assert "BUY_YES" not in engine.active_quotes

        # A quote that already rests cannot be cancelled on an unmeasured
        # flight either: it stays tracked and fillable.
        engine.active_quotes["BUY_YES"] = {
            "quote_id": "BUY_YES",
            "order_id": "ord_resting",
            "market": CONDITION_ID,
            "token_side": "YES",
            "side": "BUY",
            "price": 0.49,
            "size": 20.0,
            "size_matched": 0.0,
            "timestamp": now,
            "status": "LIVE",
        }
        engine._cancel_quote("BUY_YES")
        assert "BUY_YES" in engine.active_quotes

        # Once the venue can be timed, the same maker action goes through.
        clob.last_clob_rtt_ms = 50.0
        engine._cancel_quote("BUY_YES")
        assert "BUY_YES" not in engine.active_quotes
    finally:
        engine.close()


def test_place_order_rejects_orders_below_the_venue_floors():
    client = LiveClobClient(dry_run=True)

    four_shares = client.place_order("42", "BUY", 0.50, 4.0)
    assert four_shares.success is False
    assert four_shares.status == "ORDER_MIN_SIZE"
    assert client.get_open_orders() == []

    sub_dollar = client.place_order("42", "BUY", 0.10, 5.0)
    assert sub_dollar.success is False
    assert sub_dollar.status == "ORDER_MIN_NOTIONAL"
    assert client.get_open_orders() == []

    minimum = client.place_order("42", "BUY", 0.50, 5.0)
    assert minimum.success is True


def test_cancel_order_refuses_and_waits_the_measured_flight():
    client = LiveClobClient(dry_run=False, order_version=2)
    calls: list[dict] = []

    def _request(method, path, *, params=None, body=None, auth=True):
        calls.append({"method": method, "path": path, "body": body})
        return {"canceled": ["ord_1"], "not_canceled": {}}

    client._request = _request  # type: ignore[method-assign]
    client.measure_clob_rtt_ms = lambda: None  # type: ignore[method-assign]

    # Unmeasured: the cancel cannot be timed, so it is not sent at all.
    assert client.cancel_order("ord_1") is False
    assert calls == []

    # Measured: the cancel is sent and its landing is paid before it returns.
    client._last_clob_rtt_ms = 30.0
    started = time.perf_counter()
    assert client.cancel_order("ord_1") is True
    assert time.perf_counter() - started >= 0.020
    assert [c["method"] for c in calls] == ["DELETE"]
