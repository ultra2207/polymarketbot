"""One-writer discipline for the live engine's SQLite database.

Regression for the 2026-12-09 13:46:55 IST audit failures:
``database is locked`` (concurrent writers on separate connections to the same
file) and ``cannot commit transaction - SQL statements in progress`` (a commit
while another thread's statement was still active on the shared connection).
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

import pytest

from polymarketbot.live.store import StoreMixin, database_write_lock

_REWARD_EPOCH_SQL = """
INSERT INTO reward_epochs (
    epoch_index, timestamp, condition_id, user_score, competing_score,
    pool_share_pct, epoch_payout_usd, projected_daily_usd, floor_met,
    cumulative_rewards_usd
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


class _Store(StoreMixin):
    """Minimal host: the store only needs a path and a shared connection."""

    condition_id = "0xabc123"

    def __init__(self, path: Path) -> None:
        self.db_path = Path(path)
        self._conn = sqlite3.connect(
            str(self.db_path), timeout=0.05, check_same_thread=False
        )
        self._init_sqlite()

    def count(self, table: str) -> int:
        with self._read_cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {table}")  # noqa: S608 - fixed name
            return int(cur.fetchone()[0])

    def close(self) -> None:
        self._conn.close()


class _Depth:
    """Counts how many writers are inside their critical section at once."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self.active = 0
        self.max = 0

    def __enter__(self) -> "_Depth":
        with self._guard:
            self.active += 1
            self.max = max(self.max, self.active)
        return self

    def __exit__(self, *exc: object) -> None:
        with self._guard:
            self.active -= 1


def _epoch_write(store: _Store, index: int, depth: _Depth) -> None:
    """The reward-epoch commit shape: cursor, INSERT, close, COMMIT (base.py)."""
    with database_write_lock(store.db_path), depth:
        cur = store._conn.cursor()
        cur.execute(
            _REWARD_EPOCH_SQL,
            (index, time.time(), store.condition_id, 1.0, 1.0, 50.0, 0.0, 0.0, 0, 0.0),
        )
        cur.close()
        store._conn.commit()


def _snapshot_write(store: _Store, depth: _Depth | None = None) -> None:
    """The snapshot commit shape: the locked write transaction used by flush_ledger."""
    with store._write_transaction() as cur:
        if depth is not None:
            depth.__enter__()
        try:
            cur.execute(
                """
                INSERT INTO portfolio_snapshots (
                    timestamp, cash, market_value, equity, unrealized_pnl, realized_pnl,
                    total_pnl, total_rewards, fees_paid, total_merges, total_splits,
                    total_volume
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), 100.0, 0.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0),
            )
            cur.execute(
                """
                INSERT INTO positions (
                    timestamp, condition_id, shares_yes, shares_no, avg_cost_yes,
                    avg_cost_no, net_exposure, complete_sets, realized_pnl
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (time.time(), store.condition_id, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            )
        finally:
            if depth is not None:
                depth.__exit__()


@pytest.fixture()
def store(tmp_path: Path):
    db = _Store(tmp_path / "engine.db")
    try:
        yield db
    finally:
        db.close()


def test_second_writer_fails_without_lock(tmp_path: Path) -> None:
    """Reproduces the audit failure: two connections, one holds the write lock."""
    db = _Store(tmp_path / "engine.db")
    other = sqlite3.connect(str(db.db_path), timeout=0.05, check_same_thread=False)
    try:
        db._conn.execute("BEGIN IMMEDIATE")
        db._conn.execute(_REWARD_EPOCH_SQL, (1, 1.0, "0x1", 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0))
        with pytest.raises(sqlite3.OperationalError, match="database is locked"):
            other.execute(_REWARD_EPOCH_SQL, (2, 1.0, "0x2", 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0))
            other.commit()
        db._conn.rollback()
    finally:
        other.close()
        db.close()


def test_concurrent_writers_serialize_without_errors(store: _Store) -> None:
    """Epoch and snapshot writers on the shared connection never overlap or fail."""
    iterations = 150
    depth = _Depth()
    errors: list[BaseException] = []
    start = threading.Barrier(2)

    def run(fn) -> None:
        start.wait()
        try:
            for index in range(iterations):
                fn(index)
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assert
            errors.append(exc)

    workers = [
        threading.Thread(target=run, args=(lambda _i: _epoch_write(store, _i, depth),)),
        threading.Thread(target=run, args=(lambda _i: _snapshot_write(store, depth),)),
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=60)

    assert not errors, errors
    assert depth.max == 1
    assert store.count("reward_epochs") == iterations
    assert store.count("portfolio_snapshots") == iterations
    assert store.count("positions") == iterations


def test_write_transaction_commits_with_open_read_on_other_connection(
    store: _Store,
) -> None:
    """A reader mid-statement on its own WAL connection must not block the writer."""
    read_conn = sqlite3.connect(str(store.db_path), timeout=0.05, check_same_thread=False)
    try:
        read_cur = read_conn.cursor()
        read_cur.execute("SELECT * FROM portfolio_snapshots")
        assert read_cur.fetchone() is None  # statement is active but unfetched

        _snapshot_write(store)

        assert store.count("portfolio_snapshots") == 1
        read_cur.close()
    finally:
        read_conn.close()


def test_write_transaction_rolls_back_and_leaves_no_open_statement(
    store: _Store,
) -> None:
    with pytest.raises(RuntimeError):
        with store._write_transaction() as cur:
            cur.execute(
                _REWARD_EPOCH_SQL, (1, 1.0, "0x1", 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0)
            )
            raise RuntimeError("boom")

    assert store.count("reward_epochs") == 0
    # The connection is usable immediately: no statement or transaction is left open.
    _epoch_write(store, 2, _Depth())
    assert store.count("reward_epochs") == 1


def test_reads_use_their_own_connection(store: _Store) -> None:
    with store._read_cursor() as cur:
        assert cur.connection is not store._conn


def test_locked_epoch_writer_and_raw_writer_coexist(store: _Store) -> None:
    """A raw writer on its own connection and the locked epoch writer never deadlock.

    The raw writer deliberately takes no process lock: SQLite's own writer lock
    (WAL + busy_timeout) arbitrates it, while the epoch writer serialises against
    every other engine writer. Both must finish and every row must land.
    """
    iterations = 100
    errors: list[BaseException] = []
    start = threading.Barrier(2)
    raw_conn = sqlite3.connect(str(store.db_path), timeout=5.0, check_same_thread=False)
    raw_conn.execute("PRAGMA busy_timeout = 5000;")

    def epoch_writer() -> None:
        start.wait()
        try:
            for index in range(iterations):
                with store._write_transaction() as cur:
                    cur.execute(
                        _REWARD_EPOCH_SQL,
                        (index, time.time(), store.condition_id, 1.0, 1.0, 50.0, 0.0, 0.0, 0, 0.0),
                    )
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assert
            errors.append(exc)

    def raw_writer() -> None:
        start.wait()
        try:
            for index in range(iterations):
                raw_conn.execute(
                    _REWARD_EPOCH_SQL,
                    (1000 + index, time.time(), "0xraw", 1.0, 1.0, 50.0, 0.0, 0.0, 0, 0.0),
                )
                raw_conn.commit()
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assert
            errors.append(exc)

    workers = [
        threading.Thread(target=epoch_writer),
        threading.Thread(target=raw_writer),
    ]
    try:
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=30)
        assert not any(worker.is_alive() for worker in workers), "writers deadlocked"
        assert not errors, errors
        assert store.count("reward_epochs") == 2 * iterations
    finally:
        raw_conn.close()
