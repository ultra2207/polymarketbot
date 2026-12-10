"""Portfolio KKT integrity: writer lock, cap-recovery solve, queue-priced allocation."""

from __future__ import annotations

import sqlite3
import threading
from types import SimpleNamespace

import pytest

from polymarketbot.live.supervisor import portfolio as portfolio_mod
from polymarketbot.live.supervisor.portfolio import (
    MarketSlot,
    PortfolioCoordinator,
    plan_capital_under_caps,
    solve_portfolio_kkt,
)

SNAPSHOT_DDL = """
CREATE TABLE portfolio_snapshots (
    timestamp REAL, cash REAL, market_value REAL, equity REAL,
    unrealized_pnl REAL, realized_pnl REAL, total_pnl REAL,
    total_rewards REAL, fees_paid REAL, external_flows_usd REAL,
    total_merges REAL, total_splits REAL, total_volume REAL
)
"""


class _LockProbe:
    """Writer lock wrapper that records that the snapshot insert held it."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.entries = 0

    def __enter__(self) -> "_LockProbe":
        self._lock.acquire()
        self.entries += 1
        return self

    def __exit__(self, *exc: object) -> None:
        self._lock.release()


def test_snapshot_insert_holds_the_per_database_writer_lock(tmp_path) -> None:
    """The snapshot commit is serialised on the same lock every engine writer uses."""
    conn = sqlite3.connect(":memory:")
    conn.execute(SNAPSHOT_DDL)
    probe = _LockProbe()
    engine = SimpleNamespace(
        _conn=conn,
        db_path=str(tmp_path / "engine.db"),
        _db_write_lock=lambda: probe,
    )
    slot = MarketSlot(
        market={"condition_id": "0xs"},
        engine=engine,
        allocated_capital_usd=10.0,
        quote_sz=10.0,
        spread_off=1.0,
    )
    coord = PortfolioCoordinator(
        budget_cap_usd=100.0,
        total_wallet_usd=100.0,
        venue_free_cash=100.0,
        dry_run=True,
    )
    coord.slots = [slot]
    telemetry = {
        "cash": 90.0,
        "market_value": 10.0,
        "equity": 100.0,
        "unrealized_pnl": 0.0,
        "realized_pnl": 0.0,
        "total_pnl": 0.0,
        "total_rewards": 0.0,
        "fees_paid": 0.0,
        "external_flows_usd": 0.0,
        "total_merges": 0,
        "total_splits": 0,
        "total_volume_usd": 0.0,
    }
    try:
        coord._publish_ledger_snapshot(telemetry, force=True)
        assert probe.entries == 1
        rows = conn.execute("SELECT cash, equity FROM portfolio_snapshots").fetchall()
        assert rows == [(90.0, 100.0)]
    finally:
        conn.close()


def test_cap_refusal_funds_next_best_in_same_pass() -> None:
    """Capital a measured cap refuses is re-solved to the next candidate at once."""
    candidates = [{"condition_id": cid} for cid in ("A", "B", "C")]

    def solve(pool, budget):
        # Fund the highest-ranked untried candidate with the whole remaining pool.
        return [{"condition_id": pool[0]["condition_id"], "allocated_capital_usd": float(budget)}]

    def size(plan):
        if plan["condition_id"] == "A":
            return None  # measured reward/queue cap refuses this slice
        return 100.0

    accepted, rejected = plan_capital_under_caps(
        solve=solve,
        candidates=candidates,
        budget_usd=250.0,
        size=size,
        min_step_usd=1.0,
    )
    assert rejected == ["A"]
    assert [plan["condition_id"] for plan, _cap in accepted] == ["B", "C"]
    # C was funded from the same pass, out of A's freed capital.
    assert sum(cap for _plan, cap in accepted) == pytest.approx(200.0)


def _kkt_candidate(condition_id: str, *, queue_ratio: float, yes_token: str) -> dict:
    return {
        "condition_id": condition_id,
        "question": condition_id,
        "daily_pool": 2000.0,
        "competing_score": 100.0,
        "max_spread": 4.0,
        "tick_size": 0.01,
        "opt_k_ticks": 1,
        "min_size": 10.0,
        "order_min_usd": 5.0,
        "real_mid": 0.50,
        "yes_token": yes_token,
        "no_token": f"{yes_token}1",
        "p_fill": 0.3,
        "stay_fraction": 0.7,
        "fill_yield_usd_per_usd_per_day": 0.05,
        "fill_horizon_s": 60.0,
        # The cap path records the ladder triple at the size it actually quotes.
        "measured_queue_ratio": queue_ratio,
        "measured_queue_level_shares": 100.0,
        "measured_queue_quote_size_shares": 100.0,
        # This test isolates the queue term; the tail term is priced separately.
        "measured_tail_markout_cents": 0.0,
        "raw_market": {"neg_risk": False, "orderMinSize": 5.0},
    }


def test_queue_ratio_changes_the_allocation(monkeypatch) -> None:
    """Two markets identical but for their measured queue shield allocate differently."""
    def multiplier(queue_ratio, level_size=None, quote_size=None):
        # A front-of-queue bid fills far more often than one behind a deep queue.
        return 1.2 if float(queue_ratio) < 0.5 else 0.4

    monkeypatch.setattr(portfolio_mod, "queue_fill_multiplier", multiplier)
    plans = solve_portfolio_kkt(
        candidates=[
            _kkt_candidate("0xfront", queue_ratio=0.05, yes_token="11"),
            _kkt_candidate("0xdeep", queue_ratio=0.95, yes_token="21"),
        ],
        budget_usd=1000.0,
        skip_neg_risk=True,
    )
    by_cid = {plan["condition_id"]: plan["allocated_capital_usd"] for plan in plans}
    assert set(by_cid) == {"0xfront", "0xdeep"}
    assert by_cid["0xdeep"] > by_cid["0xfront"]
