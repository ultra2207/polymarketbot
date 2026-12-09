"""Bounded rolling tape attached to the live order-book feed.

The risk-gate fitter (``polymarketbot.tools.fit_risk_calibration``) reads
``data/tape/clob_events`` and ``data/tape/clob_trades``.  The live bot already
streams the same public book and trades, so it can keep that fitter fed without
a second collector.  This module is the writer half: it subscribes to the feed
and writes the fitter's exact columns under a configurable tape root.

Two properties matter more than throughput:

* The feed dispatch thread must never block.  Callbacks put a row on a bounded
  queue; a daemon thread does the parquet work.  A full queue drops the row and
  counts it instead of stalling the book.
* A monitor may read the directory at any time.  Every part is written beside
  its destination and ``os.replace``d into place, and temp names never end in
  ``.parquet``, so a reader's glob cannot pick up a half-written file.

Book snapshots become ``price_change`` rows carrying the current touch on both
sides.  ``fit_risk_calibration._tob_states`` only reads ``price_change`` rows
and reconstructs the touch from their ``best_bid``/``best_ask`` plus the level
size at that price, so the two synthetic level deltas are exactly what makes a
snapshot visible to the fitter.  The stale top-of-book fields on raw venue
``price_change`` frames are deliberately not written: the maintained snapshot
is the authority.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field as dataclass_field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from polymarketbot.logs import get_logger
from polymarketbot.strategy.venue.feed.models import MarketTrade, OrderBookSnapshot

log = get_logger("rolling_tape")

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = _REPO_ROOT / "data" / "tape"

#: Matches the existing ``clob_events`` parts; the fitter reads the nested
#: ``price_changes`` fields and ignores ``bids``/``asks``.
EVENTS_SCHEMA = pa.schema(
    [
        ("recv_ts_ns", pa.int64()),
        ("asset_id", pa.string()),
        ("event_type", pa.string()),
        ("bids", pa.list_(pa.struct([("price", pa.float64()), ("size", pa.float64())]))),
        ("asks", pa.list_(pa.struct([("price", pa.float64()), ("size", pa.float64())]))),
        (
            "price_changes",
            pa.list_(
                pa.struct(
                    [
                        ("asset_id", pa.string()),
                        ("price", pa.float64()),
                        ("size", pa.float64()),
                        ("side", pa.string()),
                        ("best_bid", pa.float64()),
                        ("best_ask", pa.float64()),
                    ]
                )
            ),
        ),
        ("best_bid", pa.float64()),
        ("best_ask", pa.float64()),
    ]
)

#: The fitter reads ``recv_ts_ns, asset_id, side, price, size``; ``condition_id``
#: is what the reward harvester joins on.  Types match the existing parts.
TRADES_SCHEMA = pa.schema(
    [
        ("recv_ts_ns", pa.int64()),
        ("condition_id", pa.large_string()),
        ("asset_id", pa.large_string()),
        ("side", pa.large_string()),
        ("price", pa.float64()),
        ("size", pa.float64()),
    ]
)


def _bucket(recv_ts_ns: int) -> tuple[str, str, str]:
    """``(date, hour, minute)`` partition labels for one receive timestamp."""
    stamp = datetime.fromtimestamp(recv_ts_ns / 1e9, UTC)
    return stamp.strftime("%Y-%m-%d"), stamp.strftime("%H"), stamp.strftime("%M")


def _part_path(root: Path, table: str, bucket: tuple[str, str, str]) -> Path:
    date, hour, minute = bucket
    return (
        root
        / table
        / f"date={date}"
        / f"hour={hour}"
        / f"minute={minute}.parquet"
    )


def _write_part(path: Path, rows: list[dict[str, Any]], schema: pa.Schema) -> None:
    """Append ``rows`` to ``path`` and atomically replace the part."""
    table = pa.Table.from_pylist(rows, schema=schema)
    if path.exists():
        try:
            previous = pq.read_table(path, schema=schema)
        except Exception as exc:  # noqa: BLE001 - a corrupt part must not kill the live tape
            log.warning(f"corrupt tape part {path} ({exc}); overwriting it")
        else:
            table = pa.concat_tables([previous, table])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    pq.write_table(table, temporary)
    os.replace(temporary, path)


@dataclass
class _Item:
    table: str
    recv_ts_ns: int
    row: dict[str, Any]


@dataclass
class _FlushRequest:
    """Ask the writer thread to flush everything queued before it."""

    done: threading.Event = dataclass_field(default_factory=threading.Event)
    rows: int = 0


class RollingTapeWriter:
    """Write live books/trades to the fitter's tape schema, bounded and atomic.

    ``root`` is the tape root that also holds ``clob_events`` and
    ``clob_trades``.  The queue bound is in rows; a full queue drops the newest
    row and increments the matching counter rather than blocking the feed.
    """

    def __init__(
        self,
        root: str | Path = DEFAULT_ROOT,
        *,
        max_queue: int = 8192,
        clock_ns: Callable[[], int] = time.time_ns,
        thread_name: str = "rolling-tape",
    ) -> None:
        if max_queue < 1:
            raise ValueError("max_queue must be positive")
        self.root = Path(root)
        self.max_queue = int(max_queue)
        self.clock_ns = clock_ns
        self.thread_name = thread_name

        self._queue: queue.Queue[_Item | _FlushRequest | None] = queue.Queue(
            maxsize=self.max_queue
        )
        self._thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self._started = False
        self._buffer_lock = threading.Lock()
        self._buffer: list[_Item] = []
        self._buffer_bucket: tuple[str, str, str] | None = None

        self.queued = 0
        self.dropped_events = 0
        self.dropped_trades = 0
        self.written_events = 0
        self.written_trades = 0
        self.flushes = 0

    # -- counters ---------------------------------------------------------
    @property
    def dropped(self) -> int:
        return self.dropped_events + self.dropped_trades

    @property
    def written(self) -> int:
        return self.written_events + self.written_trades

    # -- lifecycle --------------------------------------------------------
    def start(self) -> None:
        """Start the daemon writer thread (idempotent)."""
        if self._started and self._thread is not None and self._thread.is_alive():
            return
        self._stopping.clear()
        self._started = True
        self._thread = threading.Thread(
            target=self._run, name=self.thread_name, daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float | None = 10.0) -> None:
        """Stop after draining the queue, then flush the final buffer."""
        if not self._started:
            if self._queue.empty():
                self.flush()
                return
            # Rows were offered before ``start``; drain them through the same
            # path instead of dropping the buffer on the floor.
            self.start()
        self._stopping.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
            if thread.is_alive():
                log.warning(
                    f"{self.thread_name}: writer still draining after {timeout}s; "
                    "the process is exiting with queued rows"
                )
                return
        self._thread = None
        self.flush()

    def __enter__(self) -> RollingTapeWriter:
        self.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()

    # -- feed callbacks ---------------------------------------------------
    def on_book(self, snapshot: OrderBookSnapshot) -> None:
        """Enqueue one book snapshot as a touch ``price_change`` row."""
        recv_ts_ns = int(self.clock_ns())
        row = self._book_row(snapshot, recv_ts_ns)
        self._offer(_Item("clob_events", recv_ts_ns, row), is_event=True)

    def on_trade(self, trade: MarketTrade, condition_id: str | None) -> None:
        """Enqueue one public print with the market it belongs to."""
        recv_ts_ns = int(self.clock_ns())
        row = {
            "recv_ts_ns": recv_ts_ns,
            "condition_id": str(condition_id or ""),
            "asset_id": str(trade.asset_id),
            "side": str(trade.side).upper(),
            "price": float(trade.price),
            "size": float(trade.size),
        }
        self._offer(_Item("clob_trades", recv_ts_ns, row), is_event=False)

    @staticmethod
    def _book_row(snapshot: OrderBookSnapshot, recv_ts_ns: int) -> dict[str, Any]:
        asset = str(snapshot.asset_id)
        bid = float(snapshot.best_bid)
        ask = float(snapshot.best_ask)
        # Feed snapshots keep bids descending and asks ascending, so the first
        # level is the touch whose size the fitter's `_last_change_per_level`
        # looks up for the state.
        qb = float(snapshot.bids[0].size) if snapshot.bids else 0.0
        qa = float(snapshot.asks[0].size) if snapshot.asks else 0.0
        touch = {
            "asset_id": asset,
            "price": 0.0,
            "size": 0.0,
            "side": "",
            "best_bid": bid,
            "best_ask": ask,
        }
        changes = [
            {**touch, "price": bid, "size": qb, "side": "BUY"},
            {**touch, "price": ask, "size": qa, "side": "SELL"},
        ]
        return {
            "recv_ts_ns": recv_ts_ns,
            "asset_id": asset,
            "event_type": "price_change",
            "bids": [],
            "asks": [],
            "price_changes": changes,
            "best_bid": bid,
            "best_ask": ask,
        }

    def _offer(self, item: _Item, *, is_event: bool) -> None:
        if self._stopping.is_set():
            self._count_drop(is_event)
            return
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            self._count_drop(is_event)
        else:
            self.queued += 1

    def _count_drop(self, is_event: bool) -> None:
        if is_event:
            self.dropped_events += 1
            total = self.dropped_events
            kind = "book"
        else:
            self.dropped_trades += 1
            total = self.dropped_trades
            kind = "trade"
        # A bounded queue is expected to drop under a burst; one line per 1000
        # keeps the count visible without turning the event loop into a log.
        if total == 1 or total % 1000 == 0:
            log.warning(
                f"{self.thread_name}: queue full, dropped {kind} row "
                f"({total:,} {kind} drops, {self.dropped:,} total)"
            )

    # -- writer thread ----------------------------------------------------
    def _run(self) -> None:
        try:
            while True:
                if self._stopping.is_set() and self._queue.empty():
                    break
                try:
                    item = self._queue.get(timeout=0.2)
                except queue.Empty:
                    self._flush_if_minute_rolled()
                    continue
                if item is None:
                    break
                if isinstance(item, _FlushRequest):
                    with self._buffer_lock:
                        item.rows = self._flush_locked()
                    item.done.set()
                    continue
                self._append(item)
        finally:
            with self._buffer_lock:
                self._flush_locked()

    def _append(self, item: _Item) -> None:
        key = _bucket(item.recv_ts_ns)
        with self._buffer_lock:
            if self._buffer_bucket is not None and key != self._buffer_bucket:
                self._flush_locked()
            self._buffer_bucket = key
            self._buffer.append(item)

    def _flush_if_minute_rolled(self) -> None:
        with self._buffer_lock:
            if self._buffer_bucket is None:
                return
            if _bucket(int(self.clock_ns())) > self._buffer_bucket:
                self._flush_locked()

    def flush(self) -> int:
        """Write every row queued so far; returns the row count written.

        The writer thread owns ordering, so a running writer receives a flush
        marker after the rows already in the queue.  This keeps an explicit
        flush from racing ahead of rows still sitting behind it.
        """
        thread = self._thread
        if (
            thread is not None
            and thread.is_alive()
            and not self._stopping.is_set()
            and thread is not threading.current_thread()
        ):
            request = _FlushRequest()
            self._queue.put(request)
            if not request.done.wait(10.0):
                log.warning(f"{self.thread_name}: explicit flush timed out")
                return 0
            return request.rows
        with self._buffer_lock:
            return self._flush_locked()

    def _flush_locked(self) -> int:
        if not self._buffer:
            self._buffer_bucket = None
            return 0
        items = self._buffer
        bucket = self._buffer_bucket
        self._buffer = []
        self._buffer_bucket = None
        if bucket is None:
            bucket = _bucket(items[0].recv_ts_ns)
        by_table: dict[str, list[dict[str, Any]]] = {"clob_events": [], "clob_trades": []}
        for item in items:
            by_table[item.table].append(item.row)

        written_events = len(by_table["clob_events"])
        written_trades = len(by_table["clob_trades"])
        if written_events:
            _write_part(
                _part_path(self.root, "clob_events", bucket),
                by_table["clob_events"],
                EVENTS_SCHEMA,
            )
        if written_trades:
            _write_part(
                _part_path(self.root, "clob_trades", bucket),
                by_table["clob_trades"],
                TRADES_SCHEMA,
            )
        self.written_events += written_events
        self.written_trades += written_trades
        self.flushes += 1
        return len(items)


@dataclass
class TapeAttachment:
    """The listeners ``attach`` registered; ``detach`` removes both."""

    feed: Any
    writer: RollingTapeWriter
    on_book: Callable[[OrderBookSnapshot], None]
    on_trade: Callable[[MarketTrade], None]

    def detach(self) -> None:
        self.feed.remove_book_listener(self.on_book)
        self.feed.remove_trade_listener(self.on_trade)


def attach(
    feed: Any,
    writer: RollingTapeWriter,
    *,
    condition_ids: Mapping[str, str] | Callable[[str], str | None] | None = None,
) -> TapeAttachment:
    """Register ``writer`` on the feed's book and trade listeners.

    ``condition_ids`` maps an asset id to its market condition id, because the
    feed's ``MarketTrade`` carries only the token.  Without it trades are still
    written with an empty condition id; books and the risk fitter never need
    it, but the reward harvester does.
    """

    def resolve(asset_id: str) -> str | None:
        if condition_ids is None:
            return None
        if callable(condition_ids):
            return condition_ids(asset_id)
        return condition_ids.get(str(asset_id))

    def on_book(snapshot: OrderBookSnapshot) -> None:
        writer.on_book(snapshot)

    def on_trade(trade: MarketTrade) -> None:
        writer.on_trade(trade, resolve(str(trade.asset_id)))

    feed.add_book_listener(on_book)
    feed.add_trade_listener(on_trade)
    return TapeAttachment(feed=feed, writer=writer, on_book=on_book, on_trade=on_trade)
