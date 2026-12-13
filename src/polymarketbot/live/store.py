"""SQLite schema and persistence helpers shared by the market-making engines.

Schema creation is additive (``IF NOT EXISTS`` plus ``ALTER TABLE``) and every
write is append-only and idempotent on its primary key, so an older database
keeps working. Mixed into ``BaseMarketMakingEngine``.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.storage import BUSY_TIMEOUT_MS
from polymarketbot.strategy.onchain.pending import (
    PENDING_SETTLEMENTS_DDL,
    PENDING_SETTLEMENTS_INDEX,
    PENDING_SETTLEMENTS_UNIQUE,
)

log = get_logger(__name__)

#: One write lock per database file, shared by every engine/thread in the process.
#: SQLite allows one writer at a time; without this, the reward-epoch writer, the
#: ledger/snapshot writer and the fill writer race each other into
#: ``database is locked`` (cross-connection) and, on a shared connection,
#: ``cannot commit transaction - SQL statements in progress``.
_WRITE_LOCKS: dict[str, threading.RLock] = {}
_WRITE_LOCKS_GUARD = threading.Lock()


def _write_lock_key(db_or_path: Any) -> str:
    """Canonical registry key for a database path (stable across relative forms)."""
    try:
        return str(Path(db_or_path).resolve())
    except (TypeError, OSError):
        return str(db_or_path)


def database_write_lock(db_or_path: Any) -> threading.RLock:
    """Return the process-wide re-entrant write lock for the database at ``db_or_path``.

    Every writer that commits on a connection to this database must hold it, so a
    ``COMMIT`` can never run while another thread's statement is in progress.
    Re-entrant so a writer already holding the lock (e.g. the reward-epoch path)
    can call helpers that take it again.
    """
    key = _write_lock_key(db_or_path)
    with _WRITE_LOCKS_GUARD:
        lock = _WRITE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _WRITE_LOCKS[key] = lock
        return lock


@contextmanager
def write_transaction(
    conn: sqlite3.Connection, lock: threading.RLock
) -> Iterator[sqlite3.Cursor]:
    """Yield a write cursor on ``conn`` with ``lock`` held, then COMMIT.

    The cursor is closed *before* ``COMMIT``: CPython/SQLite refuse to commit
    while a statement on the connection is still in progress. The caller's lock
    is the database's process-wide writer lock, so no other thread's statement
    can be active either.
    """
    with lock:
        cur = conn.cursor()
        try:
            yield cur
        except BaseException:
            cur.close()
            conn.rollback()
            raise
        cur.close()
        try:
            conn.commit()
        except BaseException:
            conn.rollback()
            raise


def _merge_interval_seconds(intervals: list[tuple[float, float]]) -> float:
    """Return total duration in seconds covered by the union of ``intervals``."""
    cleaned = sorted((float(a), float(b)) for a, b in intervals if b > a)
    if not cleaned:
        return 0.0
    total = 0.0
    cur_start, cur_end = cleaned[0]
    for start, end in cleaned[1:]:
        if start <= cur_end:
            cur_end = max(cur_end, end)
        else:
            total += cur_end - cur_start
            cur_start, cur_end = start, end
    return total + (cur_end - cur_start)


def _ensure_fees_paid_column(cur: sqlite3.Cursor) -> None:
    """Add ``portfolio_snapshots.fees_paid`` once, even under concurrent starts.

    Every slot engine opens the same database and runs this migration from its
    own connection. A check-then-ALTER races: several threads can all observe the
    old schema, then all but one fail with ``duplicate column name``. Treat that
    error as the migration having been won by a sibling, and only surface any
    other failure.
    """
    cur.execute("PRAGMA table_info(portfolio_snapshots);")
    columns = {str(row[1]) for row in cur.fetchall()}
    if "fees_paid" in columns:
        return
    try:
        cur.execute(
            "ALTER TABLE portfolio_snapshots ADD COLUMN fees_paid REAL NOT NULL DEFAULT 0;"
        )
    except sqlite3.OperationalError as exc:
        if "duplicate column name" not in str(exc).lower():
            raise


def _ensure_external_flows_column(cur: sqlite3.Cursor) -> None:
    """Add ``portfolio_snapshots.external_flows_usd`` once, safely under races.

    Capital that arrived without a fill (a deposit, or a settled reward payout)
    raises equity but is not trading PnL, so a snapshot that omits it cannot be
    reconciled: ``equity − capital`` reads as PnL it never earned. Run
    2026-12-10 04:29-05:33 published equity $100,000.00 against cash
    $100,043.14 for exactly this missing term.
    """
    cur.execute("PRAGMA table_info(portfolio_snapshots);")
    columns = {str(row[1]) for row in cur.fetchall()}
    if "external_flows_usd" in columns:
        return
    try:
        cur.execute(
            "ALTER TABLE portfolio_snapshots ADD COLUMN "
            "external_flows_usd REAL NOT NULL DEFAULT 0;"
        )
    except sqlite3.OperationalError as exc:
        if "duplicate column name" not in str(exc).lower():
            raise


def _drop_legacy_measurement_columns(cur: sqlite3.Cursor, table: str) -> None:
    """Drop columns of the removed on-chain measurement model once.

    Old databases still carry those columns. Writes no longer name them, so a
    NOT NULL column without a default would reject every insert; dropping them
    keeps the schema honest. SQLite refuses to drop an indexed or missing
    column, and a sibling process may win the race.
    """
    cur.execute(f"PRAGMA table_info({table});")
    columns = [str(row[1]) for row in cur.fetchall()]
    for column in columns:
        if "gas" not in column.lower():
            continue
        try:
            cur.execute(f"ALTER TABLE {table} DROP COLUMN {column};")
        except sqlite3.OperationalError as exc:
            message = str(exc).lower()
            if "no such column" not in message and "duplicate column" not in message:
                raise


class StoreMixin:
    """Schema creation and row inserts for the engine's SQLite database."""

    def _db_write_lock(self) -> threading.RLock:
        """This database's process-wide writer lock (created lazily if needed)."""
        lock = getattr(self, "_write_lock", None)
        if lock is None:
            lock = database_write_lock(getattr(self, "db_path", "default"))
            self._write_lock = lock
        return lock

    def _read_handle(self) -> Any:
        """Handle for a read on an independent connection (the shared one for ``:memory:``)."""
        if str(getattr(self, "db_path", "")) == ":memory:":
            return self._conn
        return str(self.db_path)

    @contextmanager
    def _write_transaction(self) -> Iterator[sqlite3.Cursor]:
        """Yield a write cursor with the database's writer lock held.

        The cursor is closed *before* ``COMMIT``: CPython/SQLite refuse to commit
        while a statement on the connection is still in progress, which is the
        ``SQL statements in progress`` half of the 2026-12-09 13:46:55 failure.
        Serialising every writer on the same lock removes the other half
        (``database is locked``) between the epoch, snapshot and fill writers.
        """
        conn = self._conn
        if conn is None:
            # Engine teardown closed the connection; late writers (feed/recorder
            # threads finishing a departing slot) must fail cleanly here, not
            # with an AttributeError on None deep inside write_transaction.
            raise sqlite3.ProgrammingError("engine connection is closed")
        with write_transaction(conn, self._db_write_lock()) as cur:
            yield cur

    @contextmanager
    def _read_cursor(self) -> Iterator[sqlite3.Cursor]:
        """Yield a read cursor on a connection of its own.

        Reads must not borrow the writer connection: a statement stepped by a
        dashboard read would make a concurrent writer's ``COMMIT`` fail. WAL
        keeps these read connections concurrent with writers.
        """
        if str(getattr(self, "db_path", "")) == ":memory:":
            cur = self._conn.cursor()
            try:
                yield cur
            finally:
                cur.close()
            return
        conn = sqlite3.connect(
            str(self.db_path), timeout=BUSY_TIMEOUT_MS / 1000.0, check_same_thread=False
        )
        try:
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
            cur = conn.cursor()
            try:
                yield cur
            finally:
                cur.close()
        finally:
            conn.close()

    def _init_sqlite(self) -> None:
        """Create the schema once, under the database's process-wide write lock."""
        self._write_lock = database_write_lock(self.db_path)
        with self._write_lock:
            self._create_sqlite_schema()

    def _create_sqlite_schema(self) -> None:
        """Create high-performance SQLite schema with WAL journal mode."""
        cur = self._conn.cursor()
        cur.execute("PRAGMA journal_mode = WAL;")
        cur.execute("PRAGMA synchronous = NORMAL;")
        # Matches the journal helper: a concurrent reader (dashboard) must not
        # turn a writer into an immediate "database is locked" failure.
        cur.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                cash REAL NOT NULL,
                market_value REAL NOT NULL,
                equity REAL NOT NULL,
                unrealized_pnl REAL NOT NULL,
                realized_pnl REAL NOT NULL,
                total_pnl REAL NOT NULL,
                total_rewards REAL NOT NULL,
                fees_paid REAL NOT NULL DEFAULT 0,
                external_flows_usd REAL NOT NULL DEFAULT 0,
                total_merges INTEGER NOT NULL,
                total_splits INTEGER NOT NULL,
                total_volume REAL NOT NULL
            );
        """)

        # Older databases predate the fee column: ``realized_pnl`` now carries
        # fees net, so the snapshots must also expose what was actually paid
        # instead of reporting zero.
        _ensure_fees_paid_column(cur)
        _ensure_external_flows_column(cur)
        _drop_legacy_measurement_columns(cur, "portfolio_snapshots")

        cur.execute("""
            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                condition_id TEXT NOT NULL,
                shares_yes REAL NOT NULL,
                shares_no REAL NOT NULL,
                avg_cost_yes REAL NOT NULL,
                avg_cost_no REAL NOT NULL,
                net_exposure REAL NOT NULL,
                complete_sets REAL NOT NULL,
                realized_pnl REAL NOT NULL
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS active_quotes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                quote_id TEXT NOT NULL,
                condition_id TEXT NOT NULL,
                token_side TEXT NOT NULL,
                side TEXT NOT NULL,
                price REAL NOT NULL,
                size REAL NOT NULL,
                queue_ahead REAL NOT NULL,
                score REAL NOT NULL,
                status TEXT NOT NULL
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS fills (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fill_id TEXT NOT NULL,
                timestamp REAL NOT NULL,
                condition_id TEXT NOT NULL,
                token_side TEXT NOT NULL,
                side TEXT NOT NULL,
                price REAL NOT NULL,
                size REAL NOT NULL,
                liquidity_type TEXT NOT NULL,
                slippage_cents REAL NOT NULL,
                queue_depleted REAL NOT NULL,
                post_fill_drift REAL NOT NULL,
                realized_pnl REAL NOT NULL,
                cash_after REAL NOT NULL,
                notes TEXT
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS deskew_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                condition_id TEXT NOT NULL,
                pathway TEXT NOT NULL,
                urgency TEXT NOT NULL,
                target_token TEXT NOT NULL,
                action_side TEXT NOT NULL,
                price REAL NOT NULL,
                size REAL NOT NULL,
                savings_cents REAL NOT NULL,
                reason TEXT
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS reward_epochs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                epoch_index INTEGER NOT NULL,
                timestamp REAL NOT NULL,
                condition_id TEXT NOT NULL,
                user_score REAL NOT NULL,
                competing_score REAL NOT NULL,
                pool_share_pct REAL NOT NULL,
                epoch_payout_usd REAL NOT NULL,
                projected_daily_usd REAL NOT NULL,
                floor_met INTEGER NOT NULL,
                cumulative_rewards_usd REAL NOT NULL
            );
        """)

        # Signed settlement transactions, written before broadcast. The hash is
        # the identity of a settlement, so a retried send can never become a
        # second merge. Additive: only the merge guard and the startup replay
        # read it, both through PendingSettlementStore.
        cur.execute(PENDING_SETTLEMENTS_DDL)
        cur.execute(PENDING_SETTLEMENTS_INDEX)
        cur.execute(PENDING_SETTLEMENTS_UNIQUE)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS ctf_merges (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                condition_id TEXT NOT NULL,
                complete_sets REAL NOT NULL,
                usdc_gross REAL NOT NULL,
                net_cash REAL NOT NULL,
                realized_gain REAL NOT NULL,
                cash_after REAL NOT NULL
            );
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS ctf_splits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                condition_id TEXT NOT NULL,
                amount_split REAL NOT NULL,
                cash_after REAL NOT NULL
            );
        """)

        # Measurement-only schema. Anchored here (after ctf_splits) so the
        # yield-measurement block is independent of settlement-table edits.
        self._init_yield_measurement_schema(cur)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS market_migrations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL NOT NULL,
                from_condition_id TEXT NOT NULL,
                to_condition_id TEXT NOT NULL,
                delta_yield_daily REAL NOT NULL,
                switching_cost REAL NOT NULL,
                net_alpha_holding REAL NOT NULL,
                unlocked_cash REAL NOT NULL,
                reason TEXT NOT NULL
            );
        """)

        # Performance indexes for high-frequency queries and monitoring
        cur.execute("CREATE INDEX IF NOT EXISTS idx_reward_epochs_ts ON reward_epochs(timestamp);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_positions_cond ON positions(condition_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_migrations_ts ON market_migrations(timestamp);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_deskew_ts ON deskew_events(timestamp);")
        cur.close()
        self._conn.commit()

    def _init_yield_measurement_schema(self, cur: sqlite3.Cursor) -> None:
        """Additive measurement tables: fills, rebalances, reward_payouts.

        Nothing here is read by the execution path; every write is append-only
        and idempotent on its primary key. An older database may already hold a
        legacy ``fills`` table (venue-agnostic, keyed by an autoincrement id):
        the yield columns are added with ``ALTER TABLE`` and the insert helper
        filters values down to the columns that actually exist, so a legacy
        database and a fresh one both receive the same rows.
        """
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS fills (
                fill_key TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                condition_id TEXT NOT NULL,
                token_side TEXT,
                side TEXT,
                price REAL,
                size REAL,
                is_maker INTEGER,
                order_id TEXT,
                fee_usd REAL,
                maker_rebate_usd REAL,
                mid_at_fill REAL,
                best_bid_at_fill REAL,
                best_ask_at_fill REAL,
                markout_30s REAL,
                markout_5m REAL,
                markout_30m REAL,
                realized_pnl REAL,
                mode TEXT NOT NULL,
                note TEXT
            );
        """)

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS rebalances (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                condition_id TEXT NOT NULL,
                pathway TEXT NOT NULL,
                crossed_cents REAL,
                taker_fee_usd REAL,
                reward_score_lost REAL,
                inventory_before REAL,
                inventory_after REAL,
                note TEXT
            );
        """)

        _drop_legacy_measurement_columns(cur, "ctf_merges")
        _drop_legacy_measurement_columns(cur, "rebalances")

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS reward_payouts (
                date TEXT NOT NULL,
                condition_id TEXT NOT NULL,
                usd REAL NOT NULL,
                source TEXT NOT NULL,
                observed_ts REAL NOT NULL,
                PRIMARY KEY (date, condition_id, source)
            );
        """)

        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS reward_market_sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                utc_day TEXT NOT NULL,
                ist_day TEXT NOT NULL,
                condition_id TEXT NOT NULL,
                question TEXT NOT NULL,
                selection_reason TEXT NOT NULL,
                daily_reward REAL,
                expected_payout_usd REAL,
                quote_size REAL,
                spread_offset_cents REAL,
                started_ts REAL NOT NULL,
                ended_ts REAL,
                duration_seconds REAL,
                end_reason TEXT,
                accrued_reward_usd REAL,
                native_daily_rate REAL,
                sponsored_daily_rate REAL,
                sponsored_share REAL,
                sponsors_count INTEGER,
                mode TEXT NOT NULL
            );
        """)

        _ensure_catalyst_table(self._conn)

        cur.execute("PRAGMA table_info(reward_market_sessions);")
        rms_columns = {str(row[1]) for row in cur.fetchall()}
        for col, sql_t in (
            ("accrued_reward_usd", "REAL"),
            ("native_daily_rate", "REAL"),
            ("sponsored_daily_rate", "REAL"),
            ("sponsored_share", "REAL"),
            ("sponsors_count", "INTEGER"),
        ):
            if col not in rms_columns:
                cur.execute(f"ALTER TABLE reward_market_sessions ADD COLUMN {col} {sql_t};")

        # Legacy ``fills`` upgrade: add any yield column the old table lacks.
        cur.execute("PRAGMA table_info(fills);")
        existing_columns = {str(row[1]) for row in cur.fetchall()}
        yield_columns = {
            "fill_key": "TEXT",
            "ts": "REAL",
            "token_side": "TEXT",
            "side": "TEXT",
            "price": "REAL",
            "size": "REAL",
            "is_maker": "INTEGER",
            "order_id": "TEXT",
            "fee_usd": "REAL",
            "maker_rebate_usd": "REAL",
            "mid_at_fill": "REAL",
            "best_bid_at_fill": "REAL",
            "best_ask_at_fill": "REAL",
            "markout_30s": "REAL",
            "markout_5m": "REAL",
            "markout_30m": "REAL",
            "realized_pnl": "REAL",
            "mode": "TEXT",
            "note": "TEXT",
        }
        for column, sql_type in yield_columns.items():
            if column not in existing_columns:
                cur.execute(f"ALTER TABLE fills ADD COLUMN {column} {sql_type};")
                existing_columns.add(column)
        # A legacy table's autoincrement id is its primary key, so idempotency
        # comes from a unique index on the deterministic fill key instead.
        cur.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_fills_fill_key ON fills(fill_key);"
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_fills_ts ON fills(ts);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_fills_cond_ts ON fills(condition_id, ts);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rebalances_ts ON rebalances(ts);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_rebalances_cond_ts ON rebalances(condition_id, ts);")

        self._fills_table_columns: set[str] = set(existing_columns)

    def _insert_yield_fill_row(self, values: dict[str, Any]) -> None:
        """Idempotently insert one measured fill, filtered to the live schema."""
        columns = getattr(self, "_fills_table_columns", None)
        payload = {
            key: val for key, val in values.items() if columns is None or key in columns
        }
        # A pre-existing (legacy) fills table carries NOT NULL columns that the
        # yield schema does not need; fill them so the row is not silently
        # ignored, then drop anything the live table does not have.
        if columns is not None and "fill_id" in columns:
            payload.setdefault("fill_id", payload.get("fill_key", ""))
            payload.setdefault("timestamp", payload.get("ts", time.time()))
            payload.setdefault(
                "liquidity_type", "maker" if payload.get("is_maker") else "taker"
            )
            payload.setdefault("slippage_cents", 0.0)
            payload.setdefault("queue_depleted", 0)
            payload.setdefault("post_fill_drift", 0.0)
            payload.setdefault("cash_after", 0.0)
            payload.setdefault("realized_pnl", 0.0)
            payload.setdefault("notes", payload.get("note"))
            payload = {key: val for key, val in payload.items() if key in columns}
        if not payload:
            return
        names = ", ".join(payload)
        placeholders = ", ".join("?" for _ in payload)
        with self._write_transaction() as cur:
            cur.execute(
                f"INSERT OR IGNORE INTO fills ({names}) VALUES ({placeholders})",
                tuple(payload.values()),
            )

    def _insert_rebalance_row(
        self,
        *,
        pathway: str,
        ts: float | None = None,
        crossed_cents: float = 0.0,
        taker_fee_usd: float = 0.0,
        reward_score_lost: float = 0.0,
        inventory_before: float | None = None,
        inventory_after: float | None = None,
        note: str = "",
        condition_id: str | None = None,
    ) -> None:
        """Record one inventory-rebalancing cost observation (append-only)."""
        with self._write_transaction() as cur:
            cur.execute(
                """
                INSERT INTO rebalances (
                    ts, condition_id, pathway, crossed_cents, taker_fee_usd,
                    reward_score_lost, inventory_before, inventory_after, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    float(ts if ts is not None else time.time()),
                    str(condition_id or self.condition_id),
                    str(pathway),
                    float(crossed_cents),
                    float(taker_fee_usd),
                    float(reward_score_lost),
                    None if inventory_before is None else float(inventory_before),
                    None if inventory_after is None else float(inventory_after),
                    note or None,
                ),
            )

    def _insert_reward_payout(
        self,
        *,
        date: str,
        condition_id: str,
        usd: float,
        source: str,
        observed_ts: float | None = None,
    ) -> None:
        """Idempotently upsert one venue-reported daily reward payout."""
        if not date or not condition_id or not source:
            return
        with self._write_transaction() as cur:
            cur.execute(
                """
                INSERT INTO reward_payouts (
                    date, condition_id, usd, source, observed_ts
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(date, condition_id, source) DO UPDATE SET
                    usd = excluded.usd,
                    observed_ts = excluded.observed_ts
                WHERE excluded.usd > reward_payouts.usd
                """,
                (
                    str(date),
                    str(condition_id),
                    float(usd),
                    str(source),
                    float(observed_ts if observed_ts is not None else time.time()),
                ),
            )

    def record_reward_market_session_start(
        self,
        *,
        condition_id: str,
        question: str,
        selection_reason: str,
        daily_reward: float | None = None,
        expected_payout_usd: float | None = None,
        quote_size: float | None = None,
        spread_offset_cents: float | None = None,
        native_daily_rate: float | None = None,
        sponsored_daily_rate: float | None = None,
        sponsored_share: float | None = None,
        sponsors_count: int | None = None,
        started_ts: float | None = None,
        mode: str = "live",
    ) -> int | None:
        """Record the start of a chosen reward-harvesting market session."""
        ts = float(started_ts if started_ts is not None else time.time())
        dt_utc = datetime.fromtimestamp(ts, tz=UTC)
        dt_ist = dt_utc + timedelta(hours=5, minutes=30)
        with self._write_transaction() as cur:
            cur.execute(
                """
                INSERT INTO reward_market_sessions (
                    utc_day, ist_day, condition_id, question, selection_reason,
                    daily_reward, expected_payout_usd, quote_size, spread_offset_cents,
                    native_daily_rate, sponsored_daily_rate, sponsored_share, sponsors_count,
                    started_ts, mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dt_utc.strftime("%Y-%m-%d"),
                    dt_ist.strftime("%Y-%m-%d"),
                    str(condition_id),
                    str(question),
                    str(selection_reason),
                    None if daily_reward is None else float(daily_reward),
                    None if expected_payout_usd is None else float(expected_payout_usd),
                    None if quote_size is None else float(quote_size),
                    None if spread_offset_cents is None else float(spread_offset_cents),
                    None if native_daily_rate is None else float(native_daily_rate),
                    None if sponsored_daily_rate is None else float(sponsored_daily_rate),
                    None if sponsored_share is None else float(sponsored_share),
                    None if sponsors_count is None else int(sponsors_count),
                    ts,
                    str(mode),
                ),
            )
            return cur.lastrowid

    def get_markout_by_sponsorship_cohort(self) -> dict[str, Any]:
        """Aggregate realized 5m/30m markout by sponsorship cohort and condition."""
        return query_sponsorship_cohort_markouts(self._read_handle())

    def save_catalyst_analysis(
        self,
        condition_id: str,
        *,
        question: str,
        regime: str,
        next_event_utc: str | None = None,
        intermediate_swing_risks: list[dict[str, Any]] | None = None,
        summary: dict[str, Any] | None = None,
        model_name: str | None = None,
        analyzed_ts: float | None = None,
        valid_until_ts: float | None = None,
    ) -> None:
        """Persist a completed market catalyst analysis in SQLite for reuse."""
        with self._db_write_lock():
            save_catalyst_analysis_to_db(
                self._conn,
                condition_id,
                question=question,
                regime=regime,
                next_event_utc=next_event_utc,
                intermediate_swing_risks=intermediate_swing_risks,
                summary=summary,
                model_name=model_name,
                analyzed_ts=analyzed_ts,
                valid_until_ts=valid_until_ts,
            )

    def get_catalyst_analysis(
        self,
        condition_id: str,
        *,
        now: float | None = None,
    ) -> dict[str, Any] | None:
        """Return a non-expired cached catalyst analysis for ``condition_id``, if any."""
        return get_cached_catalyst_analysis(self._read_handle(), condition_id, now=now)

    def update_reward_market_session_accrued(
        self,
        session_id: int | None,
        *,
        accrued_reward_usd: float,
    ) -> None:
        """Update live accrued reward USD on an open reward-harvesting session."""
        if session_id is None:
            return
        with self._write_transaction() as cur:
            cur.execute(
                """
                UPDATE reward_market_sessions
                   SET accrued_reward_usd = ?
                 WHERE id = ?
                """,
                (float(accrued_reward_usd), int(session_id)),
            )

    def close_reward_market_session(
        self,
        session_id: int | None,
        *,
        ended_ts: float | None = None,
        end_reason: str = "shutdown",
        accrued_reward_usd: float | None = None,
    ) -> None:
        """Close an open reward-harvesting market session and record its duration."""
        if session_id is None:
            return
        ts = float(ended_ts if ended_ts is not None else time.time())
        with self._write_transaction() as cur:
            cur.execute(
                """
                UPDATE reward_market_sessions
                   SET ended_ts = ?,
                       duration_seconds = MAX(0.0, ? - started_ts),
                       end_reason = ?,
                       accrued_reward_usd = COALESCE(?, accrued_reward_usd)
                 WHERE id = ? AND ended_ts IS NULL
                """,
                (
                    ts,
                    ts,
                    str(end_reason),
                    None if accrued_reward_usd is None else float(accrued_reward_usd),
                    int(session_id),
                ),
            )

    def get_utc_day_reward_summary(
        self,
        condition_id: str,
        *,
        condition_ids: Any = None,
        utc_day: str | None = None,
        mode: str | None = None,
        now_ts: float | None = None,
        session_start_ts: float | None = None,
    ) -> dict[str, Any]:
        """Summarise same-UTC-day active session durations and prior trading net."""
        with self._read_cursor() as cur:
            return self._utc_day_reward_summary_rows(
                cur,
                condition_id,
                condition_ids=condition_ids,
                utc_day=utc_day,
                mode=mode,
                now_ts=now_ts,
                session_start_ts=session_start_ts,
            )

    def _utc_day_reward_summary_rows(
        self,
        cur: sqlite3.Cursor,
        condition_id: str,
        *,
        condition_ids: Any = None,
        utc_day: str | None = None,
        mode: str | None = None,
        now_ts: float | None = None,
        session_start_ts: float | None = None,
    ) -> dict[str, Any]:
        target_cids = (
            {str(cid) for cid in condition_ids}
            if condition_ids
            else {str(condition_id)}
        )
        t_now = float(now_ts if now_ts is not None else time.time())
        dt_utc = datetime.fromtimestamp(t_now, tz=UTC)
        day_str = str(utc_day or dt_utc.strftime("%Y-%m-%d"))
        day_start_ts = datetime(
            dt_utc.year, dt_utc.month, dt_utc.day, 0, 0, tzinfo=UTC
        ).timestamp()
        day_end_ts = day_start_ts + 86_400.0
        sess_mode = None if mode is None else str(mode)
        fill_mode = None
        if sess_mode is not None:
            fill_mode = "DRY_RUN" if sess_mode == "dry_run" else "LIVE"

        mkt_intervals: list[tuple[float, float]] = []
        day_intervals: list[tuple[float, float]] = []
        session_count = 0
        expected_payout_usd: float | None = None
        prior_trading_net_usd = 0.0

        try:
            if sess_mode is not None:
                cur.execute(
                    """
                    SELECT condition_id, started_ts, ended_ts, expected_payout_usd
                      FROM reward_market_sessions
                     WHERE utc_day = ? AND mode = ?
                     ORDER BY started_ts ASC
                    """,
                    (day_str, sess_mode),
                )
            else:
                cur.execute(
                    """
                    SELECT condition_id, started_ts, ended_ts, expected_payout_usd
                      FROM reward_market_sessions
                     WHERE utc_day = ?
                     ORDER BY started_ts ASC
                    """,
                    (day_str,),
                )
            for row_cid, s_ts, e_ts, exp_usd in cur.fetchall():
                session_count += 1
                s_val = max(day_start_ts, float(s_ts or day_start_ts))
                e_val = min(day_end_ts, float(e_ts) if e_ts is not None else t_now)
                if e_val > s_val:
                    day_intervals.append((s_val, e_val))
                    if str(row_cid) in target_cids:
                        mkt_intervals.append((s_val, e_val))
                if str(row_cid) in target_cids and exp_usd is not None:
                    expected_payout_usd = float(exp_usd)
        except sqlite3.Error:
            pass

        cutoff_ts = float(session_start_ts) if session_start_ts is not None else t_now
        if cutoff_ts > day_start_ts:
            try:
                if fill_mode is not None:
                    cur.execute(
                        """
                        SELECT COALESCE(SUM(COALESCE(realized_pnl, 0.0)), 0.0)
                          FROM fills
                         WHERE ts >= ? AND ts < ? AND mode = ?
                        """,
                        (day_start_ts, cutoff_ts, fill_mode),
                    )
                else:
                    cur.execute(
                        """
                        SELECT COALESCE(SUM(COALESCE(realized_pnl, 0.0)), 0.0)
                          FROM fills
                         WHERE ts >= ? AND ts < ?
                        """,
                        (day_start_ts, cutoff_ts),
                    )
                row = cur.fetchone()
                if row and row[0] is not None:
                    prior_trading_net_usd += float(row[0])
            except sqlite3.Error:
                pass

            if fill_mode in (None, "LIVE"):
                try:
                    cur.execute(
                        """
                        SELECT COALESCE(SUM(COALESCE(realized_gain, 0.0)), 0.0)
                          FROM ctf_merges
                         WHERE timestamp >= ? AND timestamp < ?
                        """,
                        (day_start_ts, cutoff_ts),
                    )
                    row = cur.fetchone()
                    if row and row[0] is not None:
                        prior_trading_net_usd += float(row[0])
                except sqlite3.Error:
                    pass

        return {
            "utc_day": day_str,
            "mkt_elapsed_seconds": _merge_interval_seconds(mkt_intervals),
            "day_elapsed_seconds": _merge_interval_seconds(day_intervals),
            "session_count_today": session_count,
            "mkt_expected_payout_usd": expected_payout_usd,
            "prior_trading_net_usd": prior_trading_net_usd,
        }


def query_sponsorship_cohort_markouts(conn_or_path: Any) -> dict[str, Any]:
    """Summarize realized 5m and 30m post-fill markout split by native vs sponsored pools."""
    empty: dict[str, Any] = {
        "native": {"count": 0, "avg_markout_5m": None, "avg_markout_30m": None},
        "sponsored": {"count": 0, "avg_markout_5m": None, "avg_markout_30m": None},
        "by_condition": {},
    }
    owns_conn = False
    conn: sqlite3.Connection | None = None
    try:
        if isinstance(conn_or_path, sqlite3.Connection):
            conn = conn_or_path
        else:
            from pathlib import Path

            path = Path(conn_or_path)
            if not path.exists():
                return empty
            conn = sqlite3.connect(str(path), check_same_thread=False)
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
            owns_conn = True

        cur = conn.cursor()
        cur.execute("PRAGMA table_info(fills);")
        fill_cols = {str(r[1]) for r in cur.fetchall()}
        ts_expr = "COALESCE(f.ts, f.timestamp)" if ("ts" in fill_cols and "timestamp" in fill_cols) else ("f.ts" if "ts" in fill_cols else "f.timestamp")
        cur.execute(
            f"""
            SELECT CASE
                     WHEN COALESCE(s.sponsored_share, 0.0) > 0.0 THEN 'sponsored'
                     ELSE 'native'
                   END AS cohort,
                   COUNT(*),
                   AVG(f.markout_5m),
                   AVG(f.markout_30m)
              FROM fills f
              LEFT JOIN reward_market_sessions s
                ON s.id = (
                    SELECT MAX(s2.id)
                      FROM reward_market_sessions s2
                     WHERE s2.condition_id = f.condition_id
                       AND s2.started_ts <= {ts_expr}
                )
             WHERE f.markout_5m IS NOT NULL OR f.markout_30m IS NOT NULL
             GROUP BY cohort
            """
        )
        for cohort, cnt, m5, m30 in cur.fetchall():
            if cohort in ("native", "sponsored"):
                empty[cohort] = {
                    "count": int(cnt or 0),
                    "avg_markout_5m": None if m5 is None else float(m5),
                    "avg_markout_30m": None if m30 is None else float(m30),
                }

        cur.execute(
            """
            SELECT condition_id, COUNT(*), AVG(markout_5m), AVG(markout_30m)
              FROM fills
             WHERE condition_id IS NOT NULL
               AND (markout_5m IS NOT NULL OR markout_30m IS NOT NULL)
             GROUP BY condition_id
            """
        )
        by_cond: dict[str, dict[str, Any]] = {}
        for cid, cnt, m5, m30 in cur.fetchall():
            by_cond[str(cid)] = {
                "count": int(cnt or 0),
                "avg_markout_5m": None if m5 is None else float(m5),
                "avg_markout_30m": None if m30 is None else float(m30),
            }
        empty["by_condition"] = by_cond
    except sqlite3.Error:
        return empty
    finally:
        if owns_conn and conn is not None:
            conn.close()
    return empty


def _parse_iso_utc_ts(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()
    except ValueError:
        return None


def _ensure_catalyst_table(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS market_catalyst_analyses (
            condition_id TEXT PRIMARY KEY,
            question TEXT NOT NULL,
            regime TEXT NOT NULL,
            next_event_utc TEXT,
            next_event_ts REAL,
            intermediate_swing_risks_json TEXT NOT NULL,
            summary_json TEXT NOT NULL,
            model_name TEXT,
            analyzed_ts REAL NOT NULL,
            valid_until_ts REAL,
            prompt_version TEXT
        );
    """
    )
    cur.execute(
        "CREATE INDEX IF NOT EXISTS idx_catalyst_valid_until ON market_catalyst_analyses(valid_until_ts);"
    )
    # Cache key is (model_name, prompt_version): rows written before prompt versioning existed
    # carry NULL and are therefore treated as stale by versioned readers.
    existing = {row[1] for row in cur.execute("PRAGMA table_info(market_catalyst_analyses)")}
    migrated = "prompt_version" not in existing
    if migrated:
        cur.execute("ALTER TABLE market_catalyst_analyses ADD COLUMN prompt_version TEXT")
    cur.close()
    if migrated:
        conn.commit()


#: One analysis cache for every run mode: a market the paper trader has researched is
#: already warm for the live trader and vice versa.  The journal is trading state, so it
#: is deliberately not part of the cache's identity.
DEFAULT_CATALYST_CACHE_DB = "data/catalyst_analyses.db"
#: Operator override for the shared cache location.
_CATALYST_DB_ENV = "POLYMARKET_CATALYST_DB"


def default_catalyst_cache_path() -> str:
    """Shared catalyst-cache path: ``POLYMARKET_CATALYST_DB`` or ``data/catalyst_analyses.db``."""
    env_path = str(os.environ.get(_CATALYST_DB_ENV) or "").strip()
    return env_path or DEFAULT_CATALYST_CACHE_DB


def resolve_catalyst_db_path(explicit: str | Path | None = None) -> str:
    """Resolve the catalyst cache path: explicit argument, then env, then the shared default."""
    raw = str(explicit or "").strip()
    return raw or default_catalyst_cache_path()


def _merge_catalyst_table(conn: sqlite3.Connection, source: Path) -> int:
    """ATTACH ``source`` and ``INSERT OR IGNORE`` its analyses; return the rows added."""
    conn.execute("ATTACH DATABASE ? AS legacy", (str(source),))
    try:
        legacy_tables = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM legacy.sqlite_master WHERE type='table';"
            ).fetchall()
        }
        added = 0
        if "market_catalyst_analyses" in legacy_tables:
            columns = [
                str(row[1])
                for row in conn.execute(
                    "PRAGMA main.table_info(market_catalyst_analyses)"
                ).fetchall()
            ]
            legacy_columns = {
                str(row[1])
                for row in conn.execute(
                    "PRAGMA legacy.table_info(market_catalyst_analyses)"
                ).fetchall()
            }
            shared = [c for c in columns if c in legacy_columns]
            if shared:
                listed = ",".join(shared)
                before = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM main.market_catalyst_analyses"
                    ).fetchone()[0]
                )
                conn.execute(
                    f"INSERT OR IGNORE INTO main.market_catalyst_analyses ({listed}) "
                    f"SELECT {listed} FROM legacy.market_catalyst_analyses"
                )
                after = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM main.market_catalyst_analyses"
                    ).fetchone()[0]
                )
                added = after - before
        # DETACH refuses while the copy transaction is still open.
        conn.commit()
        return added
    finally:
        conn.execute("DETACH DATABASE legacy")


def seed_catalyst_cache(
    cache_path: str | Path,
    *,
    from_db: str | Path | None = None,
    legacy_dir: str | Path | None = None,
) -> int:
    """Merge legacy analysis rows into the shared cache, once.

    Runs only while the shared table is empty, so an existing shared cache is never
    rewritten.  Sources are ``from_db`` (a journal that still held analyses) and every
    ``*.catalyst.db`` in ``legacy_dir`` (default: the default cache's directory — the
    per-journal files the previous scheme wrote).  Legacy files are left in place.
    Returns the number of rows inserted, so a rerun reports 0.
    """
    target = Path(str(cache_path))
    target.parent.mkdir(parents=True, exist_ok=True)
    scan_dir = (
        Path(str(legacy_dir))
        if legacy_dir is not None
        else Path(DEFAULT_CATALYST_CACHE_DB).parent
    )
    candidates: list[Path] = []
    if from_db:
        candidates.append(Path(str(from_db)))
    if scan_dir.is_dir():
        candidates.extend(sorted(scan_dir.glob("*.catalyst.db")))
    conn = sqlite3.connect(str(target), check_same_thread=False)
    try:
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
        _ensure_catalyst_table(conn)
        if conn.execute("SELECT COUNT(*) FROM market_catalyst_analyses").fetchone()[0] > 0:
            return 0
        merged: dict[str, int] = {}
        seen: set[str] = set()
        for source in candidates:
            try:
                resolved = str(source.resolve())
            except OSError:
                continue
            if not source.exists() or resolved == str(target.resolve()) or resolved in seen:
                continue
            seen.add(resolved)
            added = _merge_catalyst_table(conn, source)
            if added > 0:
                merged[str(source)] = added
        total = sum(merged.values())
        if total > 0:
            log.info(
                f"[CATALYST] Merged {total} cached analysis row(s) into the shared cache "
                f"{target} from {merged}."
            )
        return total
    finally:
        conn.close()


def save_catalyst_analysis_to_db(
    conn_or_path: Any,
    condition_id: str,
    *,
    question: str,
    regime: str,
    next_event_utc: str | None = None,
    intermediate_swing_risks: list[dict[str, Any]] | None = None,
    summary: dict[str, Any] | None = None,
    model_name: str | None = None,
    analyzed_ts: float | None = None,
    valid_until_ts: float | None = None,
    prompt_version: str | None = None,
    ensure_schema: bool = True,
) -> None:
    """Persist a market catalyst analysis row to SQLite so repeat scans skip re-analysis.

    ``ensure_schema=False`` is for long-lived connections whose caller already ran
    :func:`ensure_catalyst_schema`; it removes one PRAGMA plus two DDL statements per row.
    """
    cid = str(condition_id or "").strip()
    if not cid:
        return
    owns_conn = False
    conn: sqlite3.Connection | None = None
    # A caller-supplied connection is already covered by its owner's writer lock
    # (``StoreMixin.save_catalyst_analysis``); a path we open ourselves is not.
    lock = (
        None
        if isinstance(conn_or_path, sqlite3.Connection)
        else database_write_lock(conn_or_path)
    )
    if lock is not None:
        lock.acquire()
    try:
        if isinstance(conn_or_path, sqlite3.Connection):
            conn = conn_or_path
        else:
            path = Path(conn_or_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), check_same_thread=False)
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
            owns_conn = True
        if ensure_schema:
            _ensure_catalyst_table(conn)
        ts = float(analyzed_ts if analyzed_ts is not None else time.time())
        next_ts = _parse_iso_utc_ts(next_event_utc)
        eff_valid_until = valid_until_ts
        if eff_valid_until is None and next_ts is not None:
            eff_valid_until = next_ts
        risks_list = list(intermediate_swing_risks or [])
        payload_dict = dict(summary or {
            "regime": str(regime),
            "next_event_utc": next_event_utc,
            "intermediate_swing_risks": risks_list,
        })
        cur = conn.cursor()
        cur.execute(
            """
            INSERT OR REPLACE INTO market_catalyst_analyses (
                condition_id, question, regime, next_event_utc, next_event_ts,
                intermediate_swing_risks_json, summary_json, model_name,
                analyzed_ts, valid_until_ts, prompt_version
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cid,
                str(question),
                str(regime),
                None if next_event_utc is None else str(next_event_utc),
                next_ts,
                json.dumps(risks_list, ensure_ascii=False),
                json.dumps(payload_dict, ensure_ascii=False),
                None if model_name is None else str(model_name),
                ts,
                None if eff_valid_until is None else float(eff_valid_until),
                None if prompt_version is None else str(prompt_version),
            ),
        )
        cur.close()
        conn.commit()
    finally:
        if owns_conn and conn is not None:
            conn.close()
        if lock is not None:
            lock.release()


def ensure_catalyst_schema(conn_or_path: Any) -> None:
    """Create/migrate the catalyst cache table up front (idempotent, safe to call repeatedly)."""
    if isinstance(conn_or_path, sqlite3.Connection):
        _ensure_catalyst_table(conn_or_path)
        conn_or_path.commit()
        return
    path = Path(conn_or_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
        _ensure_catalyst_table(conn)
        conn.commit()
    finally:
        conn.close()


def _decode_catalyst_row(
    cid: str,
    row: tuple[Any, ...],
    *,
    now_ts: float,
    model_name: str | None = None,
    prompt_version: str | None = None,
) -> dict[str, Any] | None:
    (
        question,
        regime,
        next_event_utc,
        next_event_ts,
        risks_json,
        summary_json,
        row_model_name,
        analyzed_ts,
        valid_until_ts,
        row_prompt_version,
    ) = row
    if valid_until_ts is not None and now_ts >= float(valid_until_ts):
        return None
    if next_event_ts is not None and now_ts >= float(next_event_ts):
        return None
    # Cache key: the analysing model and prompt/schema version must match the current researcher,
    # otherwise the row describes an experiment we can no longer reproduce.
    if model_name is not None and str(row_model_name or "") != str(model_name):
        return None
    if prompt_version is not None and str(row_prompt_version or "") != str(prompt_version):
        return None
    return {
        "condition_id": cid,
        "question": str(question),
        "regime": str(regime),
        "next_event_utc": next_event_utc,
        "next_event_ts": None if next_event_ts is None else float(next_event_ts),
        "intermediate_swing_risks": json.loads(risks_json or "[]"),
        "summary": json.loads(summary_json or "{}"),
        "model_name": row_model_name,
        "prompt_version": row_prompt_version,
        "analyzed_ts": float(analyzed_ts),
        "valid_until_ts": None if valid_until_ts is None else float(valid_until_ts),
    }


def get_cached_catalyst_analyses_bulk(
    conn_or_path: Any,
    condition_ids: list[str] | set[str] | tuple[str, ...],
    *,
    now: float | None = None,
    model_name: str | None = None,
    prompt_version: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Fetch valid cached catalyst analyses for many ``condition_ids`` in one SQLite round trip."""
    cids = sorted({str(c or "").strip() for c in condition_ids if str(c or "").strip()})
    if not cids:
        return {}
    now_ts = float(now if now is not None else time.time())
    owns_conn = False
    conn: sqlite3.Connection | None = None
    out: dict[str, dict[str, Any]] = {}
    try:
        if isinstance(conn_or_path, sqlite3.Connection):
            conn = conn_or_path
        else:
            path = Path(conn_or_path)
            if not path.exists():
                return out
            conn = sqlite3.connect(str(path), check_same_thread=False)
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
            owns_conn = True
        cur = conn.cursor()
        _ensure_catalyst_table(conn)
        placeholders = ",".join("?" for _ in cids)
        cur.execute(
            f"""
            SELECT condition_id, question, regime, next_event_utc, next_event_ts,
                   intermediate_swing_risks_json, summary_json, model_name,
                   analyzed_ts, valid_until_ts, prompt_version
              FROM market_catalyst_analyses
             WHERE condition_id IN ({placeholders})
            """,
            cids,
        )
        for row in cur.fetchall():
            cid = str(row[0])
            decoded = _decode_catalyst_row(
                cid,
                row[1:],
                now_ts=now_ts,
                model_name=model_name,
                prompt_version=prompt_version,
            )
            if decoded is not None:
                out[cid] = decoded
        return out
    except (sqlite3.Error, ValueError, TypeError):
        return {}
    finally:
        if owns_conn and conn is not None:
            conn.close()


def get_cached_catalyst_analysis(
    conn_or_path: Any,
    condition_id: str,
    *,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Load cached catalyst analysis if present and still valid at ``now``."""
    cid = str(condition_id or "").strip()
    if not cid:
        return None
    return get_cached_catalyst_analyses_bulk(conn_or_path, [cid], now=now).get(cid)


def catalyst_cache_stats(
    conn_or_path: Any,
    *,
    now: float | None = None,
    model_name: str | None = None,
    prompt_version: str | None = None,
) -> dict[str, Any]:
    """Summarise cross-run catalyst cache reuse (rows, still-valid rows, per-model split).

    ``model_name``/``prompt_version`` restrict the counts to rows the current
    researcher can actually reuse, which is what the pre-run hit metric reports.
    """
    now_ts = float(now if now is not None else time.time())
    out: dict[str, Any] = {
        "rows": 0,
        "valid": 0,
        # Unique condition ids behind ``valid`` so a caller can count a market once instead of
        # counting every lookup of it (a lookup counter can exceed 100%).
        "valid_ids": [],
        "by_model": {},
        "by_prompt_version": {},
    }
    conn: sqlite3.Connection | None = None
    owns_conn = False
    try:
        if isinstance(conn_or_path, sqlite3.Connection):
            conn = conn_or_path
        else:
            path = Path(conn_or_path)
            if not path.exists():
                return out
            conn = sqlite3.connect(str(path), check_same_thread=False)
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
            owns_conn = True
        _ensure_catalyst_table(conn)
        cur = conn.execute(
            "SELECT condition_id, model_name, prompt_version, next_event_ts, valid_until_ts "
            "FROM market_catalyst_analyses"
        )
        for (
            row_condition_id,
            row_model_name,
            row_prompt_version,
            next_event_ts,
            valid_until_ts,
        ) in cur.fetchall():
            if model_name is not None and str(row_model_name or "") != str(model_name):
                continue
            if prompt_version is not None and str(row_prompt_version or "") != str(prompt_version):
                continue
            out["rows"] += 1
            model_key = str(row_model_name or "<unknown>")
            prompt_key = str(row_prompt_version or "<unversioned>")
            out["by_model"][model_key] = out["by_model"].get(model_key, 0) + 1
            out["by_prompt_version"][prompt_key] = out["by_prompt_version"].get(prompt_key, 0) + 1
            expired = (valid_until_ts is not None and now_ts >= float(valid_until_ts)) or (
                next_event_ts is not None and now_ts >= float(next_event_ts)
            )
            if not expired:
                out["valid"] += 1
                cid = str(row_condition_id or "").strip()
                if cid:
                    out["valid_ids"].append(cid)
        return out
    except (sqlite3.Error, ValueError, TypeError):
        return out
    finally:
        if owns_conn and conn is not None:
            conn.close()


RUN_JOURNAL_TABLES: tuple[str, ...] = (
    "portfolio_snapshots",
    "positions",
    "active_quotes",
    "fills",
    "deskew_events",
    "reward_epochs",
    "ctf_merges",
    "ctf_splits",
    "market_migrations",
    "rebalances",
    "reward_payouts",
    "reward_market_sessions",
    "pending_settlements",
)


def reset_run_journal(
    db_path: str | Path,
    ledger_path: str | Path | None = None,
) -> int:
    """Clear per-run tables for ``--fresh`` while keeping cached LLM catalyst insights.

    Returns the total number of rows removed across existing run tables.
    """
    removed = 0
    raw_db = str(db_path or "").strip()
    if raw_db and raw_db != ":memory:":
        target = Path(raw_db)
        if target.exists():
            conn = sqlite3.connect(str(target), timeout=BUSY_TIMEOUT_MS / 1000.0)
            try:
                conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
                existing = {
                    str(row[0])
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table';"
                    ).fetchall()
                }
                with conn:
                    for table in RUN_JOURNAL_TABLES:
                        if table in existing:
                            cur = conn.execute(f"DELETE FROM {table};")  # noqa: S608 - fixed allowlist
                            if cur.rowcount and cur.rowcount > 0:
                                removed += int(cur.rowcount)
                    if "sqlite_sequence" in existing:
                        placeholders = ",".join("?" for _ in RUN_JOURNAL_TABLES)
                        conn.execute(
                            f"DELETE FROM sqlite_sequence WHERE name IN ({placeholders});",  # noqa: S608
                            RUN_JOURNAL_TABLES,
                        )
            finally:
                conn.close()
    if ledger_path is not None:
        ledger_file = Path(str(ledger_path))
        try:
            if ledger_file.exists():
                ledger_file.unlink()
        except OSError:
            pass
    return removed


def measured_switch_costs(
    conn_or_path: Any,
    *,
    window_s: float = 3600.0,
    now: float | None = None,
) -> dict[str, float]:
    """Return each condition's measured round-trip cost over the recent window, in USD.

    The cost is what the venue already charged to hold and rotate that market: taker/maker
    ``fee_usd`` plus adverse ``slippage_cents`` on every fill, and the de-skew spend recorded in
    ``rebalances`` (``crossed_cents`` per share times the inventory the rebalance moved, plus
    ``taker_fee_usd``). Nothing is assumed: a condition with no recorded event in the window is
    simply absent from the mapping and the caller decides how to treat an unmeasured cost.
    """
    ts_now = float(now if now is not None else time.time())
    since = ts_now - max(0.0, float(window_s))
    out: dict[str, float] = {}
    try:
        if isinstance(conn_or_path, sqlite3.Connection):
            conn = conn_or_path
            owns_conn = False
        else:
            path = Path(conn_or_path)
            if not path.exists():
                return {}
            conn = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_MS / 1000.0)
            owns_conn = True
        try:
            tables = {
                str(row[0])
                for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if "fills" in tables:
                cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(fills)")}
                fee = "COALESCE(fee_usd, 0.0)" if "fee_usd" in cols else "0.0"
                slip = (
                    "COALESCE(slippage_cents, 0.0) * COALESCE(size, 0.0) / 100.0"
                    if {"slippage_cents", "size"} <= cols
                    else "0.0"
                )
                for cid, cost in conn.execute(
                    f"SELECT condition_id, SUM({fee} + {slip}) FROM fills "
                    "WHERE timestamp >= ? GROUP BY condition_id",
                    (since,),
                ):
                    if cid:
                        out[str(cid)] = out.get(str(cid), 0.0) + max(0.0, float(cost or 0.0))
            if "rebalances" in tables:
                cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(rebalances)")}
                crossed = (
                    "COALESCE(crossed_cents, 0.0) * ABS(COALESCE(inventory_after, 0.0) "
                    "- COALESCE(inventory_before, 0.0)) / 100.0"
                    if {"crossed_cents", "inventory_after", "inventory_before"} <= cols
                    else "0.0"
                )
                fee = "COALESCE(taker_fee_usd, 0.0)" if "taker_fee_usd" in cols else "0.0"
                for cid, cost in conn.execute(
                    f"SELECT condition_id, SUM({crossed} + {fee}) FROM rebalances "
                    "WHERE ts >= ? GROUP BY condition_id",
                    (since,),
                ):
                    if cid:
                        out[str(cid)] = out.get(str(cid), 0.0) + max(0.0, float(cost or 0.0))
            if "deskew_events" in tables:
                cols = {str(row[1]) for row in conn.execute("PRAGMA table_info(deskew_events)")}
                saved = (
                    "ABS(COALESCE(savings_cents, 0.0)) * COALESCE(size, 0.0) / 100.0"
                    if {"savings_cents", "size"} <= cols
                    else "0.0"
                )
                for cid, cost in conn.execute(
                    f"SELECT condition_id, SUM({saved}) FROM deskew_events "
                    "WHERE timestamp >= ? GROUP BY condition_id",
                    (since,),
                ):
                    if cid:
                        out[str(cid)] = out.get(str(cid), 0.0) + max(0.0, float(cost or 0.0))
        finally:
            if owns_conn:
                conn.close()
    except Exception as exc:  # noqa: BLE001 - cost telemetry must never break a solve
        log.debug(f"[MILP] measured_switch_costs unavailable: {exc}")
        return out
    return out
