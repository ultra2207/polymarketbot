"""Tests for the bounded live rolling tape writer."""

from __future__ import annotations

from datetime import UTC, datetime

import pyarrow.parquet as pq

from polymarketbot.live.rolling_tape import (
    EVENTS_SCHEMA,
    TRADES_SCHEMA,
    RollingTapeWriter,
    attach,
)
from polymarketbot.strategy.venue.feed.models import (
    MarketTrade,
    OrderBookLevel,
    OrderBookSnapshot,
)
from polymarketbot.tools.fit_risk_calibration import (
    _ofi_events,
    _tob_states,
    _window_rows,
)

ASSET = "1234567890"
CONDITION = "0xcondition"


class FakeClock:
    def __init__(self, ns: int) -> None:
        self.ns = ns

    def __call__(self) -> int:
        return self.ns

    def advance(self, seconds: float) -> None:
        self.ns += int(seconds * 1e9)


class FakeFeed:
    def __init__(self) -> None:
        self.books: list = []
        self.trades: list = []

    def add_book_listener(self, callback) -> None:
        self.books.append(callback)

    def remove_book_listener(self, callback) -> None:
        self.books.remove(callback)

    def add_trade_listener(self, callback) -> None:
        self.trades.append(callback)

    def remove_trade_listener(self, callback) -> None:
        self.trades.remove(callback)


def _ns(year=2026, month=12, day=9, hour=12, minute=0, second=0) -> int:
    stamp = datetime(year, month, day, hour, minute, second, tzinfo=UTC)
    return int(stamp.timestamp() * 1e9)


def _snapshot(
    bid: float = 0.40,
    ask: float = 0.42,
    qb: float = 100.0,
    qa: float = 120.0,
    *,
    asset: str = ASSET,
    ts: float = 0.0,
) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        asset_id=asset,
        bids=[OrderBookLevel(price=bid, size=qb)],
        asks=[OrderBookLevel(price=ask, size=qa)],
        best_bid=bid,
        best_ask=ask,
        timestamp=ts,
    )


def _parts(root, table: str) -> list:
    return sorted((root / table).glob("date=*/hour=*/*.parquet"))


def test_written_parquet_matches_fitter_schema(tmp_path) -> None:
    clock = FakeClock(_ns(minute=10, second=5))
    writer = RollingTapeWriter(tmp_path, max_queue=16, clock_ns=clock)
    writer.start()
    writer.on_book(_snapshot())
    writer.on_trade(
        MarketTrade(asset_id=ASSET, price=0.41, size=7.5, side="buy", timestamp=1.0),
        CONDITION,
    )
    writer.stop()

    events = _parts(tmp_path, "clob_events")
    trades = _parts(tmp_path, "clob_trades")
    assert len(events) == 1
    assert len(trades) == 1
    assert events[0].parent.name == "hour=12"
    assert events[0].name == "minute=10.parquet"

    event_table = pq.read_table(events[0])
    assert event_table.schema == EVENTS_SCHEMA
    assert event_table.column_names == [
        "recv_ts_ns",
        "asset_id",
        "event_type",
        "bids",
        "asks",
        "price_changes",
        "best_bid",
        "best_ask",
    ]
    row = event_table.to_pylist()[0]
    assert row["event_type"] == "price_change"
    assert row["asset_id"] == ASSET
    assert (row["best_bid"], row["best_ask"]) == (0.40, 0.42)
    changes = row["price_changes"]
    assert [(c["side"], c["price"], c["size"]) for c in changes] == [
        ("BUY", 0.40, 100.0),
        ("SELL", 0.42, 120.0),
    ]
    assert all((c["best_bid"], c["best_ask"]) == (0.40, 0.42) for c in changes)

    trade_table = pq.read_table(trades[0])
    assert trade_table.schema == TRADES_SCHEMA
    assert trade_table.column_names == [
        "recv_ts_ns",
        "condition_id",
        "asset_id",
        "side",
        "price",
        "size",
    ]
    trade = trade_table.to_pylist()[0]
    assert trade["condition_id"] == CONDITION
    assert trade["asset_id"] == ASSET
    assert trade["side"] == "BUY"
    assert (trade["price"], trade["size"]) == (0.41, 7.5)


def test_queue_bound_drops_without_blocking(tmp_path) -> None:
    clock = FakeClock(_ns(minute=10))
    writer = RollingTapeWriter(tmp_path, max_queue=1, clock_ns=clock)
    writer.on_book(_snapshot())
    writer.on_book(_snapshot(bid=0.39, ask=0.41))
    writer.on_book(_snapshot(bid=0.38, ask=0.40))

    assert writer.queued == 1
    assert writer.dropped_events == 2
    assert writer.dropped == 2

    writer.start()
    writer.stop()
    assert writer.written_events == 1
    assert len(_parts(tmp_path, "clob_events")) == 1


def test_rotation_by_hour_and_flush_on_stop(tmp_path) -> None:
    clock = FakeClock(_ns(hour=20, minute=59, second=58))
    writer = RollingTapeWriter(tmp_path, max_queue=8, clock_ns=clock)
    writer.start()
    writer.on_book(_snapshot())
    writer.on_trade(MarketTrade(ASSET, 0.4, 1.0, "BUY"), CONDITION)
    clock.advance(5)
    writer.on_book(_snapshot(bid=0.41, ask=0.43))
    writer.on_trade(MarketTrade(ASSET, 0.42, 2.0, "SELL"), CONDITION)
    writer.stop()

    event_parts = _parts(tmp_path, "clob_events")
    trade_parts = _parts(tmp_path, "clob_trades")
    assert [p.parent.name for p in event_parts] == ["hour=20", "hour=21"]
    assert [p.parent.name for p in trade_parts] == ["hour=20", "hour=21"]
    assert [pq.read_table(p).num_rows for p in event_parts] == [1, 1]
    assert [pq.read_table(p).num_rows for p in trade_parts] == [1, 1]
    assert not list(tmp_path.rglob("*.tmp"))


def test_explicit_flush_appends_same_minute(tmp_path) -> None:
    clock = FakeClock(_ns(minute=10))
    writer = RollingTapeWriter(tmp_path, max_queue=8, clock_ns=clock)
    writer.start()
    writer.on_book(_snapshot())
    assert writer.flush() == 1
    clock.advance(2)
    writer.on_book(_snapshot(bid=0.39, ask=0.41))
    writer.stop()

    parts = _parts(tmp_path, "clob_events")
    assert len(parts) == 1
    assert pq.read_table(parts[0]).num_rows == 2


def test_attach_registers_and_detach_removes_listeners(tmp_path) -> None:
    clock = FakeClock(_ns(minute=10))
    writer = RollingTapeWriter(tmp_path, max_queue=8, clock_ns=clock)
    feed = FakeFeed()
    writer.start()
    attachment = attach(feed, writer, condition_ids={ASSET: CONDITION})
    assert len(feed.books) == 1
    assert len(feed.trades) == 1

    feed.books[0](_snapshot())
    feed.trades[0](MarketTrade(ASSET, 0.41, 3.0, "BUY", timestamp=1.0))
    attachment.detach()
    assert feed.books == []
    assert feed.trades == []
    writer.stop()

    assert pq.read_table(_parts(tmp_path, "clob_events")[0]).num_rows == 1
    trades = pq.read_table(_parts(tmp_path, "clob_trades")[0]).to_pylist()
    assert trades[0]["condition_id"] == CONDITION


def test_written_events_round_trip_through_fitter(tmp_path) -> None:
    clock = FakeClock(_ns(minute=10))
    writer = RollingTapeWriter(tmp_path, max_queue=256, clock_ns=clock)
    writer.start()
    # Four seconds of a moving, size-changing touch: enough for several
    # non-overlapping one-second windows once the fitter reconstructs OFI.
    for step in range(40):
        bid = 0.40 + 0.001 * (step % 5)
        ask = 0.42 + 0.001 * (step % 5)
        writer.on_book(
            _snapshot(bid=bid, ask=ask, qb=100.0 + step, qa=120.0 + step)
        )
        clock.advance(0.1)
    writer.stop()

    parts = _parts(tmp_path, "clob_events")
    assert len(parts) == 1
    states = _ofi_events(_tob_states(parts[0]))
    assert states["ts"].size > 0
    assert states["qb"].size == states["ts"].size
    rows = _window_rows(states, horizon_s=1.0, stale_s=1.0)
    assert rows, "fitter produced no windows from the rolling tape"
    assert all(row["n_events"] >= 1.0 for row in rows)
    assert any(row["qb0"] > 0.0 and row["qa0"] > 0.0 for row in rows)
