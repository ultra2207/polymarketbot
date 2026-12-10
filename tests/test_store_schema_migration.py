"""The additive ``fees_paid`` migration must survive concurrent engine starts."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from polymarketbot.live.store import _ensure_fees_paid_column

_OLD_SCHEMA = """
CREATE TABLE portfolio_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp REAL NOT NULL,
    cash REAL NOT NULL,
    market_value REAL NOT NULL,
    equity REAL NOT NULL,
    unrealized_pnl REAL NOT NULL,
    realized_pnl REAL NOT NULL,
    total_pnl REAL NOT NULL,
    total_rewards REAL NOT NULL,
    legacy_carry REAL NOT NULL,
    total_merges INTEGER NOT NULL,
    total_splits INTEGER NOT NULL,
    total_volume REAL NOT NULL
);
"""


def test_concurrent_fee_column_migration_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "engine.db"
    with sqlite3.connect(db) as conn:
        conn.executescript(_OLD_SCHEMA)

    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def migrate() -> None:
        conn = sqlite3.connect(db, timeout=10.0)
        try:
            conn.execute("PRAGMA busy_timeout = 10000;")
            barrier.wait()
            _ensure_fees_paid_column(conn.cursor())
            conn.commit()
        except BaseException as exc:  # noqa: BLE001 - collected for the assertion
            errors.append(exc)
        finally:
            conn.close()

    threads = [threading.Thread(target=migrate) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors, errors
    with sqlite3.connect(db) as conn:
        columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(portfolio_snapshots);")}
        rows = conn.execute("select count(*) from portfolio_snapshots").fetchone()[0]
    assert "fees_paid" in columns
    assert rows == 0


def test_external_flows_column_migration_is_idempotent(tmp_path: Path) -> None:
    """A pre-fix database gains the capital column the equity identity needs."""
    from polymarketbot.live.store import _ensure_external_flows_column

    db = tmp_path / "engine.db"
    with sqlite3.connect(db) as conn:
        conn.executescript(_OLD_SCHEMA)
        cur = conn.cursor()
        _ensure_external_flows_column(cur)
        _ensure_external_flows_column(cur)  # a sibling engine already ran it
        conn.commit()
        columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(portfolio_snapshots);")}
        conn.execute(
            "insert into portfolio_snapshots (timestamp, cash, market_value, equity, "
            "unrealized_pnl, realized_pnl, total_pnl, total_rewards, legacy_carry, "
            "total_merges, total_splits, total_volume) values (0,0,0,0,0,0,0,0,0,0,0,0)"
        )
        flows = conn.execute(
            "select external_flows_usd from portfolio_snapshots"
        ).fetchone()[0]
    assert "external_flows_usd" in columns
    # An old row reads 0.0, never NULL: equity arithmetic stays defined.
    assert flows == 0.0
