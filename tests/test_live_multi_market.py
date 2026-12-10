"""Tests for LR Mkt, same-day net projection, sub-floor KKT allocation and multi-market live runner."""

from __future__ import annotations

import asyncio
import math
import sqlite3
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from polymarketbot.fees import FeeSchedule
from polymarketbot.live import runner
from polymarketbot.live.engine import RealMoneyTradingEngine
from polymarketbot.live.supervisor.loop import (
    _build_rich_status,
    _compute_net_daily_projection,
)
from polymarketbot.live.supervisor.portfolio import (
    MarketSlot,
    PortfolioCoordinator,
    solve_portfolio_kkt,
)

END_DATE = "2030-01-01T00:00:00Z"


def _make_engine(
    tmp_path,
    *,
    condition_id: str,
    yes_tok: str,
    no_tok: str,
    initial_cash: float,
    dry_run: bool = False,
) -> RealMoneyTradingEngine:
    return RealMoneyTradingEngine(
        condition_id=condition_id,
        asset_id_yes=yes_tok,
        asset_id_no=no_tok,
        initial_cash=initial_cash,
        quote_size=10.0,
        spread_offset_cents=2.0,
        daily_reward_rate=25.0,
        rewards_max_spread_cents=4.0,
        rewards_min_size=5.0,
        auto_merge_threshold=10.0,
        db_path=tmp_path / "live_multi.db",
        ledger_path=tmp_path / "live_multi.json",
        dry_run=dry_run,
        fee_schedule=FeeSchedule(rate=0.0, exponent=0.0, rebate_rate=0.0, source="test"),
    )


def test_utc_day_reward_summary_and_net_projection_across_restart(tmp_path):
    eng = _make_engine(
        tmp_path,
        condition_id="0xcond_a",
        yes_tok="1001",
        no_tok="1002",
        initial_cash=20.0,
        dry_run=True,
    )
    try:
        # 19:50 UTC (4h10m = 15,000s until 00:00 UTC / 05:30 IST reset)
        now_ts = datetime(2026, 12, 7, 19, 50, 0, tzinfo=UTC).timestamp()
        # Two overlapping sessions (one switched/restarted on 0xcond_a, one earlier market):
        # 0xcond_b: [t-3600, t-1800] -> 1800s
        # 0xcond_a: [t-2400, t-600]  -> 1800s (overlaps 600s with 0xcond_b, union = 3000s)
        eng.record_reward_market_session_start(
            condition_id="0xcond_b",
            question="Earlier Market B",
            selection_reason="startup_auto",
            daily_reward=50.0,
            expected_payout_usd=0.60,
            started_ts=now_ts - 3600.0,
            mode="live",
        )
        sid_b = eng._conn.execute("SELECT MAX(id) FROM reward_market_sessions").fetchone()[0]
        eng.close_reward_market_session(sid_b, ended_ts=now_ts - 1800.0, end_reason="switch")

        sid_a = eng.record_reward_market_session_start(
            condition_id="0xcond_a",
            question="Target Market A",
            selection_reason="opportunity_switch",
            daily_reward=40.0,
            expected_payout_usd=0.80,
            started_ts=now_ts - 2400.0,
            mode="live",
        )
        eng.close_reward_market_session(sid_a, ended_ts=now_ts - 600.0, end_reason="shutdown")

        # Earlier fill cost (-$0.05, booked net in realized_pnl) + merge gain
        # (+$0.15) before the restarted session started.
        eng._insert_yield_fill_row(
            {
                "fill_key": "f-prior",
                "ts": now_ts - 1200.0,
                "condition_id": "0xcond_a",
                "token_side": "YES",
                "side": "BUY",
                "price": 0.45,
                "size": 10.0,
                "is_maker": 1,
                "order_id": "o1",
                "fee_usd": 0.05,
                "maker_rebate_usd": 0.0,
                "realized_pnl": -0.05,
                "mode": "LIVE",
                "note": "test",
            }
        )
        eng._conn.execute(
            """
            INSERT INTO ctf_merges (
                timestamp, condition_id, complete_sets, usdc_gross,
                net_cash, realized_gain, cash_after
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (now_ts - 900.0, "0xcond_a", 10.0, 10.0, 9.99, 0.15, 30.0),
        )
        eng._conn.commit()

        summary = eng.get_utc_day_reward_summary(
            "0xcond_a",
            mode="live",
            now_ts=now_ts,
            session_start_ts=now_ts - 10.0,
        )
        assert summary["mkt_elapsed_seconds"] == pytest.approx(1800.0)
        assert summary["day_elapsed_seconds"] == pytest.approx(3000.0)
        assert summary["prior_trading_net_usd"] == pytest.approx(0.10)

        # Restarted 10s ago with $0.0424 already earned earlier today on 0xcond_a:
        # delta_rew == 0 in this process, so it uses observed same-market SQLite history (obs)!
        market: dict[str, Any] = {"expected_payout_usd": 0.80}
        proj = _compute_net_daily_projection(
            rew_mkt=0.0424,
            rew_day=0.3507,
            market=market,
            start_time=now_ts - 10.0,
            day_summary=summary,
            session_trading_net_usd=0.0,
            now_ts=now_ts,
        )
        assert proj is not None
        pace_day, est_mkt, est_net_day, src = proj
        assert src == "obs"
        expected_rew_rate = 0.0424 / 1800.0
        expected_trade_rate = 0.10 / 3000.0
        assert pace_day == pytest.approx((expected_rew_rate + expected_trade_rate) * 86_400.0, rel=1e-4)
        assert est_mkt == pytest.approx(0.0424 + expected_rew_rate * 15_000.0, rel=1e-4)
        assert est_net_day == pytest.approx(
            0.3507 + 0.10 + (expected_rew_rate + expected_trade_rate) * 15_000.0, rel=1e-4
        )

        # Brand-new market with zero accrued reward yet falls back to measured expected yield (est)
        proj_est = _compute_net_daily_projection(
            rew_mkt=0.0,
            rew_day=0.0,
            market={"expected_payout_usd": 0.90},
            start_time=now_ts,
            day_summary=None,
            session_trading_net_usd=-0.02,
            now_ts=now_ts,
        )
        assert proj_est is not None
        assert proj_est[0] == pytest.approx(0.90)
        assert proj_est[3] == "est"

        # Rich panel renames Rew Mkt -> LR Mkt
        panel = _build_rich_status(
            {
                "equity": 43.51,
                "cash": 6.88,
                "locked_cash": 36.63,
                "shares_yes": 0.0,
                "shares_no": 0.0,
                "active_quotes": [{"id": "1"}, {"id": "2"}],
                "actual_market_reward_usd": 0.0424,
                "actual_daily_rewards_usd": 0.3507,
                "total_pnl": 0.0,
                "mode": "REAL_MONEY",
                "deskew": {"pathway": "HOLD_STABLE"},
            },
            {"question": "UK Election", "_day_summary": summary, "expected_payout_usd": 0.80},
            now_ts - 10.0,
        )
        rendered = str(panel.renderable)
        assert "LR Mkt $0.0424" in rendered
        assert "Rew Mkt" not in rendered
    finally:
        eng.close()


def test_kkt_water_filling_splits_sub_floor_portfolio():
    # Neither market reaches $1.00/day alone on a $37 budget, yet together
    # KKT water-filling splits capital across both instead of dumping 100% into one.
    candidates = [
        {
            "condition_id": "0x_sub1",
            "question": "Calm Sub-Dollar Market 1",
            "daily_pool": 40.0,
            "competing_score": 1200.0,
            "max_spread": 4.0,
            "tick_size": 0.01,
            "opt_k_ticks": 1,
            "min_size": 10.0,
            "order_min_usd": 5.0,
            "real_mid": 0.50,
            "yes_token": "111",
            "no_token": "112",
            "p_fill": 0.0,
            "stay_fraction": 1.0,
            "fill_yield_usd_per_usd_per_day": 0.0,
            "net_yield_per_dollar": 0.04,
            "explicit_event_ts": 1_800_000_000.0 + 30.0 * 86_400.0,
            "explicit_event_source": "question_date",
            "raw_market": {"neg_risk": False, "orderMinSize": 5.0},
        },
        {
            "condition_id": "0x_sub2",
            "question": "Calm Sub-Dollar Market 2",
            "daily_pool": 38.0,
            "competing_score": 1150.0,
            "max_spread": 4.0,
            "tick_size": 0.01,
            "opt_k_ticks": 1,
            "min_size": 10.0,
            "order_min_usd": 5.0,
            "real_mid": 0.50,
            "yes_token": "211",
            "no_token": "212",
            "p_fill": 0.0,
            "stay_fraction": 1.0,
            "fill_yield_usd_per_usd_per_day": 0.0,
            "net_yield_per_dollar": 0.04,
            "explicit_event_ts": 1_800_000_000.0 + 30.0 * 86_400.0,
            "explicit_event_source": "question_date",
            "raw_market": {"neg_risk": False, "orderMinSize": 5.0},
        },
    ]

    plans = solve_portfolio_kkt(
        candidates=candidates,
        budget_usd=37.0,
        skip_neg_risk=True,
    )
    assert len(plans) == 2
    total_alloc = sum(p["allocated_capital_usd"] for p in plans)
    # The plan now carries the integer notional each slice rests (whole
    # shares x pair sum), which can be slightly under the dollar budget.
    assert total_alloc <= 37.0 + 1e-9
    assert total_alloc >= 30.0
    assert all(
        p["allocation"].quote_size
        == pytest.approx(math.floor(p["allocation"].quote_size * 100.0 + 1e-6) / 100.0)
        and p["allocation"].quote_size >= 5.0
        for p in plans
    )
    # Each market individually yields well under $1/day (~$0.35-$0.36/day)
    assert all(0.1 < p["expected_net_daily"] < 1.0 for p in plans)


def test_portfolio_coordinator_shares_collateral_strictly(tmp_path):
    eng1 = _make_engine(
        tmp_path,
        condition_id="0xm1",
        yes_tok="101",
        no_tok="102",
        initial_cash=18.5,
        dry_run=False,
    )
    eng2 = _make_engine(
        tmp_path,
        condition_id="0xm2",
        yes_tok="201",
        no_tok="202",
        initial_cash=18.5,
        dry_run=False,
    )
    try:
        coord = PortfolioCoordinator(
            budget_cap_usd=37.0,
            total_wallet_usd=43.51,
            venue_free_cash=43.51,
            dry_run=False,
        )
        coord.attach_slot(
            MarketSlot(
                market={"condition_id": "0xm1", "question": "M1"},
                engine=eng1,
                allocated_capital_usd=18.5,
                quote_sz=19.0,
                spread_off=1.0,
            )
        )
        coord.attach_slot(
            MarketSlot(
                market={"condition_id": "0xm2", "question": "M2"},
                engine=eng2,
                allocated_capital_usd=18.5,
                quote_sz=19.0,
                spread_off=1.0,
            )
        )

        # Before quotes: each slot only sees its $18.50 KKT slice, never the full $43.51 wallet!
        assert eng1.get_cash() == pytest.approx(18.5)
        assert eng2.get_cash() == pytest.approx(18.5)

        # Simulate resting a $18.00 BUY on eng1: eng1 drops to $0.50, venue free becomes $25.51,
        # eng2 still has full $18.50 available!
        eng1.active_quotes["BUY_YES"] = {
            "quote_id": "BUY_YES",
            "side": "BUY",
            "price": 0.45,
            "size": 40.0,
            "size_matched": 0.0,
        }
        eng1._reserve_cash_for_buy(40.0, 0.45)
        assert eng1.get_cash() == pytest.approx(0.5)
        assert eng2.get_cash() == pytest.approx(18.5)
        assert coord.venue_free_cash == pytest.approx(25.51)

        # Simulated unified portfolio telemetry adds locked cash cleanly once.
        tel = coord.get_portfolio_telemetry()
        assert tel["active_markets_count"] == 2
        assert tel["locked_cash"] == pytest.approx(18.0)
        assert tel["cash"] == pytest.approx(25.51)
        assert tel["equity"] == pytest.approx(43.51)

        # Flush writes unified portfolio snapshot row.
        coord.flush_portfolio_ledger()
        rows = sqlite3.connect(tmp_path / "live_multi.db").execute(
            "SELECT equity, cash FROM portfolio_snapshots"
        ).fetchall()
        assert rows[-1][0] == pytest.approx(43.51)
        assert rows[-1][1] == pytest.approx(25.51)
    finally:
        eng1.close()
        eng2.close()


class _FakeCreds:
    signature_type = 0
    private_key = ""
    address = "0xmaker"
    relayer_api_key = ""
    is_configured = True


class _MultiFakeClob:
    def __init__(self, *args, **kwargs) -> None:
        self.dry_run = bool(kwargs.get("dry_run", True))
        self.maker_address = "0xmaker"
        self.credentials = _FakeCreds()
        self.order_version = 2
        self._mock_balance_usd = 0.0
        self.open_order_queries: list[str | None] = []

    def get_balance(self):
        return {"available": 43.51, "locked": 0.0, "allowance": 43.51, "raw": {}}

    def get_open_orders(self, market=None):
        self.open_order_queries.append(market)
        return []

    def get_market(self, cid: str):
        return {
            "closed": False,
            "accepting_orders": True,
            "end_date_iso": END_DATE,
            "tick_size": 0.01,
            "neg_risk": False,
            "fee_rate_bps": 0,
            "order_min_size": 5.0,
            "raw": {"question": f"Market {cid}", "orderMinSize": 5.0},
        }

    def get_total_rewards(self):
        return {"reward_income_usd": 0.12, "maker_rebates_usd": 0.0, "source": "clob_api"}

    def get_daily_rewards(self):
        return {
            "daily_combined_usd": 0.12,
            "source": "clob_api",
            "market_breakdown": [
                {"condition_id": "0xmulti_1", "earnings_usd": 0.07},
                {"condition_id": "0xmulti_2", "earnings_usd": 0.05},
            ],
        }


class _MultiFakeCtf:
    is_settlement_enabled = True
    uses_relayer = False
    is_simulated = True

    def __init__(self, *args, **kwargs) -> None:
        self.dry_run = bool(kwargs.get("dry_run", True))

    def get_pol_balance(self, address: str) -> float:
        return 1.0

    def get_usdc_balance(self, address: str) -> float:
        return 43.51

    def get_position_balance(self, token_id: str, address: str) -> float:
        return 0.0


class _MultiFakeFeed:
    instances: ClassVar[list[_MultiFakeFeed]] = []

    def __init__(self, *args, **kwargs) -> None:
        self.subscribed: list[str] = []
        self._book_listeners: list[Any] = []
        self._trade_listeners: list[Any] = []
        self.started = False
        self.stopped = False
        _MultiFakeFeed.instances.append(self)

    def add_book_listener(self, cb) -> None:
        self._book_listeners.append(cb)

    def add_trade_listener(self, cb) -> None:
        self._trade_listeners.append(cb)

    def subscribe(self, token_id: str) -> None:
        if token_id not in self.subscribed:
            self.subscribed.append(token_id)

    def get_book_sync(self, token_id: str, *args, **kwargs):
        return SimpleNamespace(
            asset_id=token_id,
            bids=[SimpleNamespace(price=0.49, size=100.0)],
            asks=[SimpleNamespace(price=0.51, size=100.0)],
        )

    def is_stale(self, max_age: float = 30.0) -> bool:
        return False

    @property
    def is_ws_connected(self) -> bool:
        return True

    @property
    def last_message_age_seconds(self) -> float:
        return 0.2

    async def start(self) -> None:
        self.started = True

    async def stop(self) -> None:
        self.stopped = True


class _SlotRecordingEngine:
    instances: ClassVar[list[_SlotRecordingEngine]] = []

    def __init__(self, **kwargs) -> None:
        self.condition_id = kwargs["condition_id"]
        self.ctf_client = kwargs.get("ctf_client")
        self.asset_id_yes = kwargs["asset_id_yes"]
        self.asset_id_no = kwargs["asset_id_no"]
        self.initial_cash = float(kwargs["initial_cash"])
        self.cash = float(kwargs["initial_cash"])
        self.locked_cash = 0.0
        self.shares_yes = 0.0
        self.shares_no = 0.0
        self.avg_cost_yes = 0.0
        self.avg_cost_no = 0.0
        self.realized_pnl = 0.0
        self.fees_paid_usd = 0.0
        self.actual_market_reward_usd = 0.0
        self.trading_enabled = False
        self.market_closed = False
        self.book_updates: list[str] = []
        self.cancelled = False
        self.closed = False
        self._portfolio_coordinator = None
        self.micro_gate_active = True
        self.sessions_started: list[dict] = []
        self.sessions_closed: list[dict] = []
        self.ledger_path = kwargs.get("ledger_path")
        _SlotRecordingEngine.instances.append(self)

    def _compute_locked_cash(self) -> float:
        return self.locked_cash

    def reconcile_startup(self) -> dict:
        self.cash = 43.51
        return {"cash": self.cash}

    def preflight_check(self):
        return SimpleNamespace(ready_for_live=True, order_version=2, summary=lambda: "Preflight Check: READY")

    def settle_completed_reward_days(self) -> float:
        return 0.0

    def finalize_initial_baseline(self) -> bool:
        return True

    def refresh_book_liveness(self, now: float) -> None:
        pass

    def on_book_update(self, tok: str, bids, asks) -> None:
        self.book_updates.append(tok)

    def on_trade_update(self, *args, **kwargs) -> None:
        pass

    def evaluate_quotes(self, now: float) -> None:
        pass

    def sync_live_orders_and_fills(self, timestamp=None) -> list:
        return []

    def sync_live_balances(self, **kwargs) -> dict:
        return {"cash": self.cash, "locked": self.locked_cash}

    def sync_rewards(self, **kwargs) -> None:
        pass

    def process_reward_epoch(self, timestamp=None, competing_score=0.0) -> None:
        pass

    def get_position(self, cid=None):
        return SimpleNamespace(shares_yes=self.shares_yes, shares_no=self.shares_no)

    def get_telemetry(self) -> dict:
        return {
            "mode": "REAL_MONEY",
            "equity": self.initial_cash,
            "cash": self.cash,
            "locked_cash": self.locked_cash,
            "market_value": 0.0,
            "realized_pnl": 0.0,
            "unrealized_pnl": 0.0,
            "total_pnl": 0.0,
            "shares_yes": self.shares_yes,
            "shares_no": self.shares_no,
            "active_quotes": [],
            "actual_market_reward_usd": 0.07 if self.condition_id == "0xmulti_1" else 0.05,
            "actual_daily_rewards_usd": 0.12,
            "daily_yield_usd": 0.45,
            "fees_paid": 0.0,
            "total_merges": 0,
            "total_splits": 0,
            "total_volume_usd": 0.0,
            "modelled_rewards": 0.0,
        }

    def record_reward_market_session_start(self, **kwargs) -> int:
        self.sessions_started.append(kwargs)
        return len(self.sessions_started)

    def close_reward_market_session(self, sid, **kwargs) -> None:
        self.sessions_closed.append({"sid": sid, **kwargs})

    def halt_trading(self, reason: str, cancel: bool = False) -> None:
        self.trading_enabled = False

    def cancel_all_quotes(self) -> bool:
        self.cancelled = True
        return True

    def flush_ledger(self, *, write_snapshot: bool = True) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_run_live_runner_async_multi_market_end_to_end(monkeypatch, tmp_path):
    _SlotRecordingEngine.instances.clear()
    _MultiFakeFeed.instances.clear()

    cands = [
        {
            "condition_id": "0xmulti_1",
            "question": "Multi Market 1 by January 1, 2030",
            "daily_pool": 40.0,
            "competing_score": 1200.0,
            "max_spread": 4.0,
            "tick_size": 0.01,
            "opt_k_ticks": 1,
            "min_size": 10.0,
            "order_min_usd": 5.0,
            "real_mid": 0.50,
            "yes_token": "111",
            "no_token": "112",
            "p_fill": 0.0,
            "stay_fraction": 1.0,
            "fill_yield_usd_per_usd_per_day": 0.0,
            "raw_market": {"neg_risk": False, "orderMinSize": 5.0},
        },
        {
            "condition_id": "0xmulti_2",
            "question": "Multi Market 2 by January 1, 2030",
            "daily_pool": 38.0,
            "competing_score": 1150.0,
            "max_spread": 4.0,
            "tick_size": 0.01,
            "opt_k_ticks": 1,
            "min_size": 10.0,
            "order_min_usd": 5.0,
            "real_mid": 0.50,
            "yes_token": "211",
            "no_token": "212",
            "p_fill": 0.0,
            "stay_fraction": 1.0,
            "fill_yield_usd_per_usd_per_day": 0.0,
            "raw_market": {"neg_risk": False, "orderMinSize": 5.0},
        },
    ]

    def _fake_resolve(_feed, _clob, cid=None, *args, **kwargs):
        if cid == "0xmulti_1":
            return {
                "condition_id": "0xmulti_1",
                "question": "Multi Market 1 by January 1, 2030",
                "token_yes": "111",
                "token_no": "112",
                "auto_selected": True,
                "daily_reward": 40.0,
                "max_spread": 4.0,
                "min_size": 10.0,
                "mid_price": 0.50,
                "market_spread_cents": 1.0,
                "tick_size": 0.01,
                "tick_size_cents": 1.0,
                "neg_risk": False,
                "fee_rate_bps": 0,
                "order_min_usd": 5.0,
                "end_date_iso": END_DATE,
                "end_timestamp": 1893456000.0,
                "days_to_resolution": 30.0,
                "competing_score_override": 1200.0,
                "raw_market": {"neg_risk": False},
            }
        return {
            "condition_id": "0xmulti_2",
            "question": "Multi Market 2 by January 1, 2030",
            "token_yes": "211",
            "token_no": "212",
            "auto_selected": True,
            "daily_reward": 38.0,
            "max_spread": 4.0,
            "min_size": 10.0,
            "mid_price": 0.50,
            "market_spread_cents": 1.0,
            "tick_size": 0.01,
            "tick_size_cents": 1.0,
            "neg_risk": False,
            "fee_rate_bps": 0,
            "order_min_usd": 5.0,
            "end_date_iso": END_DATE,
            "end_timestamp": 1893456000.0,
            "days_to_resolution": 30.0,
            "competing_score_override": 1150.0,
            "raw_market": {"neg_risk": False},
        }

    monkeypatch.setattr(runner.ClobAuthCredentials, "from_env", staticmethod(lambda: _FakeCreds()))
    monkeypatch.setattr(runner, "LiveClobClient", _MultiFakeClob)
    monkeypatch.setattr(runner, "PolygonCtfClient", _MultiFakeCtf)
    monkeypatch.setattr(runner, "LivePolymarketFeed", _MultiFakeFeed)
    monkeypatch.setattr(runner, "RealMoneyTradingEngine", _SlotRecordingEngine)
    monkeypatch.setattr(runner, "find_optimal_lp_markets", lambda **kwargs: list(cands))
    monkeypatch.setattr(runner, "resolve_market_details", _fake_resolve)
    monkeypatch.setattr(
        runner,
        "_phase_deps",
        lambda: runner.Deps(
            credentials_cls=runner.ClobAuthCredentials,
            clob_cls=runner.LiveClobClient,
            ctf_cls=runner.PolygonCtfClient,
            feed_cls=runner.LivePolymarketFeed,
            engine_cls=runner.RealMoneyTradingEngine,
            resolve_market_details=runner.resolve_market_details,
            derive_quote_size=runner.derive_quote_size,
            optimize_spread_offset=lambda **kwargs: (1.0, {}),
            cancel_attempts=runner.CANCEL_RETRY_ATTEMPTS,
            cancel_backoff=runner.CANCEL_RETRY_BACKOFF_SECONDS,
            find_optimal_lp_markets=runner.find_optimal_lp_markets,
            allow_multi_market=True,
        ),
    )
    monkeypatch.setattr(
        "polymarketbot.live.supervisor.sizing.measure_spread_inputs",
        lambda **kwargs: {"competing_score": float(kwargs.get("competing_score") or 1200.0)},
    )

    args = runner.parse_args(
        [
            "--live",
            "--yes",
            "--duration",
            "0.25",
            "--refit-every",
            "0",
            "--no-record-live-data",
            "--db-path",
            str(tmp_path / "run.db"),
            "--ledger-path",
            str(tmp_path / "run.json"),
        ]
    )
    exit_code = asyncio.run(runner.run_live_runner_async(args))
    assert exit_code == 0
    assert len(_SlotRecordingEngine.instances) == 2
    feed = _MultiFakeFeed.instances[0]
    assert set(feed.subscribed) == {"111", "112", "211", "212"}

    # Route a book frame for market 2 YES token ("211") -> reaches only engine 2.
    # The rolling tape also listens, so the frame goes through every listener
    # the feed registered (the tape tolerates the fake snapshot's missing touch).
    eng1, eng2 = _SlotRecordingEngine.instances
    before_1, before_2 = len(eng1.book_updates), len(eng2.book_updates)
    frame = SimpleNamespace(asset_id="211", bids=[], asks=[])
    for listener in feed._book_listeners:
        listener(frame)
    assert len(eng1.book_updates) == before_1
    assert len(eng2.book_updates) == before_2 + 1

    # Both engines cancelled, recorded sessions and closed cleanly on exit
    assert all(e.cancelled and e.closed for e in _SlotRecordingEngine.instances)
    assert all(len(e.sessions_started) == 1 and len(e.sessions_closed) == 1 for e in _SlotRecordingEngine.instances)


def test_reprice_credits_replaceable_lock_and_enforces_budget_ceiling(tmp_path):
    from unittest.mock import MagicMock

    clob = MagicMock()
    clob.dry_run = False
    clob.maker_address = "0xmaker"
    clob.get_balance.return_value = {"available": 43.51, "locked": 0.0}
    placed: list[tuple[str, float, float]] = []

    def _place_order(**kwargs):
        placed.append((kwargs["token_id"], kwargs["price"], kwargs["size"]))
        return SimpleNamespace(
            success=True,
            order_id=f"ord-{len(placed)}",
            error_message="",
            is_dry_run=False,
        )

    clob.place_order.side_effect = _place_order
    clob.cancel_order.return_value = True
    clob.get_order.return_value = {"status": "CANCELED", "size_matched": "0"}
    clob.get_open_orders.return_value = []
    # A maker action now pays a measured round trip; the fixture states one.
    clob.last_clob_rtt_ms = 50.0

    eng = RealMoneyTradingEngine(
        condition_id="0xcap_test",
        asset_id_yes="111",
        asset_id_no="222",
        clob_client=clob,
        initial_cash=37.44,
        total_wallet_balance=43.51,
        budget_pct=0.85,
        quote_size=39.0,
        spread_offset_cents=2.0,
        daily_reward_rate=100.0,
        rewards_max_spread_cents=5.0,
        rewards_min_size=20.0,
        db_path=tmp_path / "cap.db",
        ledger_path=tmp_path / "cap.json",
        dry_run=False,
        fee_schedule=FeeSchedule(rate=0.0, exponent=0.0, rebate_rate=0.0, source="test"),
    )
    try:
        eng._locked_already_in_balance = True
        eng.cash = 43.51
        eng.micro_risk.reset()
        eng.on_book_update(
            "YES",
            [SimpleNamespace(price=0.73, size=100.0)],
            [SimpleNamespace(price=0.75, size=100.0)],
        )
        eng.on_book_update(
            "NO",
            [SimpleNamespace(price=0.25, size=100.0)],
            [SimpleNamespace(price=0.27, size=100.0)],
        )
        eng.trading_enabled = True

        # Place initial pair: YES 39 @ 0.72 ($28.08) + NO 39 @ 0.24 ($9.36) = $37.44
        eng._set_quote("YES", "BUY", 0.72, 39.0, 1000.0)
        eng._set_quote("NO", "BUY", 0.24, 39.0, 1000.0)
        assert eng.get_locked_cash() == pytest.approx(37.44)

        # Try repricing NO up 1c (0.24 -> 0.25): total lock MUST NOT exceed $37.44 cap!
        eng._set_quote("NO", "BUY", 0.25, 39.0, 1001.0)
        assert eng.get_locked_cash() <= 37.44 + 1e-6

        # Now try repricing YES (0.72 -> 0.71) while $37.44 is already locked:
        # Must NOT drop to $6.07 / 0.71 = 8.55 < 20 and cancel BUY_YES!
        eng._set_quote("YES", "BUY", 0.71, 39.0, 1002.0)
        assert "BUY_YES" in eng.active_quotes
        assert float(eng.active_quotes["BUY_YES"]["size"]) >= 20.0
        assert eng.get_locked_cash() <= 37.44 + 1e-6
    finally:
        eng.close()


def test_refresh_rewards_updates_engine_competing_score_override(monkeypatch, tmp_path):
    from polymarketbot.live.supervisor import loop as _loop
    from polymarketbot.live.supervisor.context import Deps, RunContext

    eng = _make_engine(
        tmp_path,
        condition_id="0xref",
        yes_tok="111",
        no_tok="222",
        initial_cash=40.0,
        dry_run=True,
    )
    try:
        eng.competing_score_override = 100.0
        eng.epoch_index = 0
        args = runner.parse_args(["--dry-run", "--reward-refresh-interval", "60"])
        ctx = RunContext(
            args=args,
            deps=Deps(
                credentials_cls=None,
                clob_cls=None,
                ctf_cls=None,
                feed_cls=None,
                engine_cls=None,
                resolve_market_details=lambda *a, **k: {},
                derive_quote_size=lambda **k: 10.0,
                optimize_spread_offset=lambda **k: (1.0, {}),
                cancel_attempts=1,
                cancel_backoff=0.0,
            ),
            dry_run=True,
            market={"condition_id": "0xref", "token_yes": "111", "token_no": "222", "max_spread": 4.0},
            engine=eng,
            max_spr=4.0,
            comp_score=100.0,
            competing_override=False,
        )
        ctx.last_reward_refresh = 0.0
        ctx.l2_session = None
        monkeypatch.setattr(_loop, "_compute_competing_score", lambda *a, **k: 750.0)
        asyncio.run(_loop.refresh_rewards(ctx, 1000.0))

        assert ctx.comp_score == pytest.approx(750.0)
        assert eng.competing_score_override == pytest.approx(750.0)
    finally:
        eng.close()


def test_rescan_merges_full_universe_soft_pool_beyond_top_50(monkeypatch):
    from polymarketbot.live.supervisor import switch as _switch
    from polymarketbot.live.supervisor.context import Deps, RunContext
    from polymarketbot.market import TokenConfig
    from polymarketbot.strategy.reward.scanner import (
        MarketOpportunity,
        OpportunityScanner,
    )
    from polymarketbot.strategy.reward.switching import (
        OpportunisticSwitchingEngine,
        SwitchingConfig,
    )

    class _Head50Scanner(OpportunityScanner):
        def scan_and_rank_markets(self, *, allocated_capital_usd: float, quote_horizon_s: float, **_kw):
            # Only top-50 headline pool returns weak yield ($2/d)
            return [
                MarketOpportunity(
                    condition_id="0x_head50",
                    question="Head 50 Crowded Pool",
                    rate_per_day=500.0,
                    rewards_min_size=50.0,
                    rewards_max_spread=3.0,
                    mid_price=0.5,
                    category="general",
                    tokens=[TokenConfig(token_id="1", outcome="YES", price=0.5)],
                    net_expected_yield=2.0,
                    passed_payout_floor=True,
                )
            ]

    soft_gem = {
        "condition_id": "0x_soft_gem",
        "question": "Soft Mid-Tier $90/d Gem",
        "yes_token": "333",
        "no_token": "334",
        "daily_pool": 90.0,
        "max_spread": 5.0,
        "min_size": 20.0,
        "real_mid": 0.50,
        "conservative_net_daily": 12.50,
        "p_fill": 0.5,
        "fill_horizon_s": 60.0,
        "raw_market": {"neg_risk": False, "category": "culture", "end_date_iso": END_DATE},
    }
    switcher = OpportunisticSwitchingEngine(
        scanner=_Head50Scanner(),
        config=SwitchingConfig(
            round_trip_latency_seconds=0.2,
            amortization_horizon_hours=24.0,
        ),
        bankroll_usd=40.0,
        concentration_pct=1.0,
    )
    switcher.set_active_market(
        MarketOpportunity(
            condition_id="0x_active",
            question="Crowded Current Market",
            rate_per_day=100.0,
            rewards_min_size=20.0,
            rewards_max_spread=6.5,
            mid_price=0.7,
            category="culture",
            tokens=[TokenConfig(token_id="111", outcome="YES", price=0.7)],
            net_expected_yield=3.50,
            passed_payout_floor=True,
        )
    )
    ctx = RunContext(
        args=runner.parse_args(["--dry-run"]),
        deps=Deps(
            credentials_cls=None,
            clob_cls=None,
            ctf_cls=None,
            feed_cls=None,
            engine_cls=None,
            resolve_market_details=lambda *a, **k: {},
            derive_quote_size=lambda **k: 10.0,
            optimize_spread_offset=lambda **k: (1.0, {}),
            cancel_attempts=1,
            cancel_backoff=0.0,
            find_optimal_lp_markets=lambda **k: [soft_gem],
        ),
        dry_run=True,
        market={"condition_id": "0x_active", "question": "Crowded Current Market"},
        switcher=switcher,
    )
    monkeypatch.setattr(_switch, "measure_crossing_friction_pct", lambda **_k: 0.001)

    decision = _switch._rescan_with_measured_friction(ctx, live_yield=3.20)
    assert decision is not None
    assert decision.should_switch is True
    assert decision.to_condition_id == "0x_soft_gem"
    assert decision.y_net_to == pytest.approx(12.50)


def test_rewards_rescan_switch_uses_ctf_client_and_resets_market_reward(monkeypatch):
    """Live single-market switch reads ``ctx.ctf_client`` (not ``ctx.ctf``) and resets LR Mkt."""
    import asyncio
    from types import SimpleNamespace

    from polymarketbot.live import runner
    from polymarketbot.live.runner_market import rebind_engine_to_market
    from polymarketbot.live.supervisor import switch as _switch
    from polymarketbot.live.supervisor.context import Deps, RunContext
    from polymarketbot.market import TokenConfig
    from polymarketbot.strategy.reward.scanner import MarketOpportunity
    from polymarketbot.strategy.reward.switching import (
        OpportunisticSwitchingEngine,
        SwitchDecision,
        SwitchingConfig,
    )

    old_cid = "0xold_uk"
    new_cid = "0xnew_bok"
    switcher = OpportunisticSwitchingEngine(
        scanner=SimpleNamespace(scan_and_rank_markets=lambda **_k: []),
        config=SwitchingConfig(round_trip_latency_seconds=0.3, crossing_spread_friction_pct=0.0),
        bankroll_usd=37.0,
        concentration_pct=1.0,
    )
    cand = MarketOpportunity(
        condition_id=new_cid,
        question="Bank of Korea decision",
        rate_per_day=100.0,
        rewards_min_size=20.0,
        rewards_max_spread=3.0,
        mid_price=0.5,
        tokens=[TokenConfig(token_id="999", outcome="YES", price=0.5)],
        net_expected_yield=26.87,
        passed_payout_floor=True,
    )
    decision = SwitchDecision(
        timestamp=1_000.0,
        from_condition_id=old_cid,
        from_question="Next UK general election",
        to_condition_id=new_cid,
        to_question="Bank of Korea decision",
        y_net_from=0.0,
        y_net_to=26.87,
        expected_gain_per_day=26.87,
        switching_cost_usd=0.87,
        amortized_cost_per_day=26.87,
        hurdle_threshold=26.87,
        should_switch=True,
        reason="clears hurdle",
        candidate=cand,
    )

    closed_sessions: list[dict[str, Any]] = []

    class FakeGovernor:
        def __init__(self) -> None:
            self.market_entry_times: dict[str, float] = {old_cid: 100.0}
            self.current_allocations: dict[str, float] = {}

    class FakeEngine:
        def __init__(self):
            self.condition_id = old_cid
            self.asset_id_yes = "111"
            self.asset_id_no = "222"
            self.daily_reward_rate = 100.0
            self.rewards_max_spread = 3.0
            self.rewards_min_size = 20.0
            self.quote_size = 37.0
            self.spread_offset_cents = 1.0
            self.tick_size = 0.01
            self.quote_tick_size = 0.01
            self.neg_risk = False
            self.event_id = None
            self.fee_rate_bps = 0
            self.min_order_usd = 5.0
            self.fee_schedule = None
            self._deskew_optimizer = object()
            self.days_to_resolution = 30.0
            self.competing_score_override = 100.0
            self.market_closed = False
            self.avg_cost_yes = 0.0
            self.avg_cost_no = 0.0
            self._best_bids = {"YES": 0.49}
            self._best_asks = {"YES": 0.51}
            self._book_ts = {"YES": 999.0, "NO": 999.0}
            self._rolling_price_ticks = [0.5]
            self._volatility_cooldown_until = 0.0
            self._trigger_instant_scan = False
            self._deskew_order = None
            self._last_deskew_attempt_ts = 0.0
            self.verified_scoring_orders: set[str] = set()
            self.micro_risk = SimpleNamespace(reset=lambda: None, tick_size=0.01)
            self.latest_switching_cost = None
            self.latest_hurdle_decision = None
            self.governor = FakeGovernor()
            self._conn = None
            self._lock = None
            self._fresh_mid = lambda: 0.5
            self._markout_tracker = None
            self.trading_enabled = True
            self.shares_yes = 0.0
            self.shares_no = 0.0
            self.actual_market_reward_usd = 0.7730
            self.actual_market_rewards_by_condition = {old_cid: 0.7730, new_cid: 0.0}
            self._last_settled_reward_daily_usd = 1.25
            self.risk_manager = SimpleNamespace(is_in_cooldown=lambda *_a: False)

        def get_current_daily_yield(self):
            return 0.0

        def get_position(self, _cid):
            return SimpleNamespace(shares_yes=0.0, shares_no=0.0)

        def halt_trading(self, reason, cancel=False):
            self.trading_enabled = False
            self.halt_reason = reason

        def cancel_all_quotes(self):
            return True

        def resume_trading(self):
            self.trading_enabled = True
            return True

        def trigger_ctf_merge(self):
            return None

        def close_reward_market_session(self, session_id, **kwargs):
            closed_sessions.append({"session_id": session_id, **kwargs})

        def record_reward_market_session_start(self, **_kwargs):
            return 2

    new_details = {
        "condition_id": new_cid,
        "question": "Bank of Korea decision",
        "token_yes": "999",
        "token_no": "998",
        "daily_reward": 100.0,
        "max_spread": 3.0,
        "min_size": 20.0,
        "mid_price": 0.50,
        "tick_size": 0.01,
        "tick_size_cents": 1.0,
        "neg_risk": True,
        "event_id": "evt1",
        "fee_rate_bps": 0,
        "order_min_usd": 5.0,
        "days_to_resolution": 30.0,
        "competing_score_override": 150.0,
        "raw_market": {"conditionId": new_cid, "feesEnabled": False},
    }

    fake_engine = FakeEngine()

    ctx = RunContext(
        args=runner.parse_args(["--live", "--yes"]),
        deps=Deps(
            credentials_cls=None,
            clob_cls=None,
            ctf_cls=None,
            feed_cls=None,
            engine_cls=None,
            resolve_market_details=lambda *_a, **_k: dict(new_details),
            derive_quote_size=lambda **_k: 37.0,
            optimize_spread_offset=lambda **_k: (1.0, {}),
            cancel_attempts=1,
            cancel_backoff=0.0,
        ),
        dry_run=False,
        clob_client=SimpleNamespace(credentials=SimpleNamespace(signature_type=2, relayer_api_key="relayer")),
        ctf_client=SimpleNamespace(uses_relayer=True),
        total_wallet=43.51,
        trading_bankroll=37.0,
        market={"condition_id": old_cid, "question": "Next UK general election", "token_yes": "111", "token_no": "222"},
        feed=SimpleNamespace(subscribe=lambda *_a: None, unsubscribe=lambda *_a: None, get_book_sync=lambda _t: None),
        engine=fake_engine,
        switcher=switcher,
        last_market_switch_scan=0.0,
    )
    ctx._market_session_id = 1

    monkeypatch.setattr(_switch, "_rescan_with_measured_friction", lambda *_a, **_k: decision)
    monkeypatch.setattr(_switch, "measure_spread_inputs", lambda **_k: {"tick": 0.01})
    monkeypatch.setattr(_switch, "rebind_engine_to_market", rebind_engine_to_market)

    asyncio.run(_switch.rewards_rescan(ctx, now=1_000.0, feed_stale=False))

    assert ctx.market["condition_id"] == new_cid
    assert fake_engine.condition_id == new_cid
    # LR Mkt resets cleanly to the new market's reward instead of carrying over $0.7730.
    assert fake_engine.actual_market_reward_usd == 0.0
    # Prior session closes with the old market's $0.7730 reward preserved.
    assert len(closed_sessions) == 1
    assert closed_sessions[0]["accrued_reward_usd"] == pytest.approx(0.7730)


def test_supervise_rewards_rescan_runs_in_background_without_blocking_ticks(monkeypatch):
    """``_supervise_rewards_rescan`` spawns an async task so loop/UI ticks stay unblocked."""
    from polymarketbot.live.supervisor import loop as _loop
    from polymarketbot.live.supervisor import switch as _switch
    from polymarketbot.live.supervisor.context import Deps, RunContext

    started = False
    completed = False

    async def slow_rescan(ctx, now, feed_stale):
        nonlocal started, completed
        started = True
        await asyncio.sleep(0.05)
        ctx.last_market_switch_scan = now + 0.05
        completed = True

    monkeypatch.setattr(_switch, "rewards_rescan", slow_rescan)

    ctx = RunContext(
        args=runner.parse_args(["--dry-run"]),
        deps=Deps(
            credentials_cls=None,
            clob_cls=None,
            ctf_cls=None,
            feed_cls=None,
            engine_cls=None,
            resolve_market_details=lambda *a, **k: {},
            derive_quote_size=lambda **k: 10.0,
            optimize_spread_offset=lambda **k: (1.0, {}),
            cancel_attempts=1,
            cancel_backoff=0.0,
        ),
        dry_run=True,
        switcher=object(),
        last_market_switch_scan=0.0,
        running=True,
    )

    async def drive():
        # First tick spawns the task and returns immediately without waiting 50 ms.
        await _loop._supervise_rewards_rescan(ctx, now=1_000.0, feed_stale=False)
        assert ctx.rescan_task is not None
        assert not ctx.rescan_task.done()
        # Tick again while still running: does not duplicate or block.
        await _loop._supervise_rewards_rescan(ctx, now=1_000.2, feed_stale=False)
        await asyncio.sleep(0.08)
        # Next tick reaps the completed task.
        await _loop._supervise_rewards_rescan(ctx, now=1_000.3, feed_stale=False)
        assert started is True
        assert completed is True
        assert ctx.rescan_task is None

    asyncio.run(drive())


def test_plain_opportunity_scanner_skips_redundant_50_market_scan(monkeypatch):
    """Plain OpportunityScanner skips its 50-market REST pass when full-universe scan succeeds."""
    from polymarketbot.live.supervisor import switch as _switch
    from polymarketbot.live.supervisor.context import Deps, RunContext
    from polymarketbot.market import TokenConfig
    from polymarketbot.strategy.reward.scanner import (
        MarketOpportunity,
        OpportunityScanner,
    )
    from polymarketbot.strategy.reward.switching import (
        OpportunisticSwitchingEngine,
        SwitchingConfig,
    )

    called_50 = 0

    def fail_if_called(self, **_kw):
        nonlocal called_50
        called_50 += 1
        return []

    monkeypatch.setattr(OpportunityScanner, "scan_and_rank_markets", fail_if_called)
    monkeypatch.setattr(_switch, "measure_crossing_friction_pct", lambda **_k: 0.001)

    gem = {
        "condition_id": "0xgem",
        "question": "Full Universe Gem",
        "yes_token": "333",
        "no_token": "334",
        "daily_pool": 100.0,
        "max_spread": 3.0,
        "min_size": 20.0,
        "real_mid": 0.50,
        "conservative_net_daily": 15.0,
        "p_fill": 0.5,
        "fill_horizon_s": 60.0,
        "raw_market": {"neg_risk": False, "category": "culture", "end_date_iso": END_DATE},
    }
    switcher = OpportunisticSwitchingEngine(
        scanner=OpportunityScanner(),
        config=SwitchingConfig(round_trip_latency_seconds=0.2),
        bankroll_usd=40.0,
        concentration_pct=1.0,
    )
    switcher.set_active_market(
        MarketOpportunity(
            condition_id="0xactive",
            question="Active",
            rate_per_day=50.0,
            rewards_min_size=20.0,
            rewards_max_spread=3.0,
            mid_price=0.5,
            tokens=[TokenConfig(token_id="111", outcome="YES", price=0.5)],
            net_expected_yield=2.0,
            passed_payout_floor=True,
        )
    )
    ctx = RunContext(
        args=runner.parse_args(["--dry-run"]),
        deps=Deps(
            credentials_cls=None,
            clob_cls=None,
            ctf_cls=None,
            feed_cls=None,
            engine_cls=None,
            resolve_market_details=lambda *a, **k: {},
            derive_quote_size=lambda **k: 10.0,
            optimize_spread_offset=lambda **k: (1.0, {}),
            cancel_attempts=1,
            cancel_backoff=0.0,
            find_optimal_lp_markets=lambda **_k: [gem],
        ),
        dry_run=True,
        market={"condition_id": "0xactive", "question": "Active"},
        switcher=switcher,
    )

    decision = _switch._rescan_with_measured_friction(ctx, live_yield=2.0)
    assert called_50 == 0
    assert decision is not None
    assert decision.to_condition_id == "0xgem"


def test_cooldown_eviction_passes_timestamp_and_does_not_overwrite_yield(monkeypatch):
    import polymarketbot.strategy.reward.scanner as _scanner_pkg
    from polymarketbot.live import runner
    from polymarketbot.live.supervisor import switch as _switch
    from polymarketbot.live.supervisor.context import Deps, RunContext
    from polymarketbot.live.supervisor.loop import (
        _build_rich_status,
        _compute_net_daily_projection,
    )
    from polymarketbot.market import TokenConfig
    from polymarketbot.strategy.reward.scanner import (
        MarketOpportunity,
        OpportunityScanner,
    )
    from polymarketbot.strategy.reward.switching import (
        OpportunisticSwitchingEngine,
        SwitchingConfig,
    )

    active_self_in_scan = {
        "condition_id": "0xactive",
        "question": "Active Ghost Market",
        "yes_token": "111",
        "no_token": "112",
        "daily_pool": 60.0,
        "max_spread": 4.0,
        "min_size": 20.0,
        "real_mid": 0.58,
        "conservative_net_daily": 42.99,
        "raw_market": {"neg_risk": False},
    }
    gem = {
        "condition_id": "0xgem2",
        "question": "Calm Liquid Replacement",
        "yes_token": "441",
        "no_token": "442",
        "daily_pool": 80.0,
        "max_spread": 3.0,
        "min_size": 20.0,
        "real_mid": 0.50,
        "conservative_net_daily": 12.50,
        "raw_market": {"neg_risk": False},
    }

    monkeypatch.setattr(_scanner_pkg, "find_optimal_lp_markets", lambda **_k: [gem])
    monkeypatch.setattr(_switch, "measure_crossing_friction_pct", lambda **_k: 0.001)

    switcher = OpportunisticSwitchingEngine(
        scanner=OpportunityScanner(),
        config=SwitchingConfig(round_trip_latency_seconds=0.2),
        bankroll_usd=40.0,
        concentration_pct=1.0,
    )
    switcher.set_active_market(
        MarketOpportunity(
            condition_id="0xactive",
            question="Active Ghost Market",
            rate_per_day=60.0,
            rewards_min_size=20.0,
            rewards_max_spread=4.0,
            mid_price=0.58,
            tokens=[TokenConfig(token_id="111", outcome="YES", price=0.58)],
            net_expected_yield=26.23,
            passed_payout_floor=True,
        )
    )
    ctx = RunContext(
        args=runner.parse_args(["--dry-run"]),
        deps=Deps(
            credentials_cls=None,
            clob_cls=None,
            ctf_cls=None,
            feed_cls=None,
            engine_cls=None,
            resolve_market_details=lambda *a, **k: {},
            derive_quote_size=lambda **k: 10.0,
            optimize_spread_offset=lambda **k: (1.0, {}),
            cancel_attempts=1,
            cancel_backoff=0.0,
            find_optimal_lp_markets=lambda **_k: [active_self_in_scan],
        ),
        dry_run=True,
        trading_bankroll=40.0,
        market={"condition_id": "0xactive", "question": "Active Ghost Market"},
        switcher=switcher,
    )

    evict_decision = _switch._cooldown_eviction_decision(
        ctx, old_cid="0xactive", old_question="Active Ghost Market", excluded={"0xactive"}
    )
    assert evict_decision is not None
    assert evict_decision.timestamp > 0.0
    assert evict_decision.to_condition_id == "0xgem2"
    assert evict_decision.reason == "volatility_cooldown_eviction"

    monkeypatch.setattr(_switch, "_cooldown_eviction_decision", lambda *_a, **_k: None)
    _switch._rescan_with_measured_friction(ctx, live_yield=0.0, force_cooldown_evict=True)
    assert switcher.active_opportunity.net_expected_yield == pytest.approx(0.0)

    assert (
        _compute_net_daily_projection(
            rew_mkt=0.0,
            rew_day=0.0720,
            market={"expected_payout_usd": 26.23},
            start_time=1_000.0,
            has_open_orders=False,
            now_ts=1_060.0,
        )
        is None
    )
    import time

    paused_panel = _build_rich_status(
        {
            "equity": 44.71,
            "cash": 44.71,
            "locked_cash": 0.0,
            "shares_yes": 0.0,
            "shares_no": 0.0,
            "active_quotes": [],
            "actual_market_reward_usd": 0.0,
            "actual_daily_rewards_usd": 0.0720,
            "daily_yield_usd": 26.23,
            "mode": "REAL_MONEY",
            "deskew": {"pathway": "HOLD_STABLE"},
        },
        {"question": "Valdas", "expected_payout_usd": 26.23},
        time.time() - 60.0,
    )
    assert "Pace $" not in str(paused_panel.renderable)


def test_external_mid_ignores_sub_min_size_dust_and_detects_hostile_bot_churn(tmp_path):
    import time

    from polymarketbot.live.supervisor.switch import _hostile_market_reason_for_engine

    eng = _make_engine(
        tmp_path,
        condition_id="0xhostile",
        yes_tok="101",
        no_tok="102",
        initial_cash=40.0,
        dry_run=True,
    )
    try:
        eng.rewards_min_size = 20.0
        now_ts = time.time()
        eng.on_book_update(
            "YES",
            [{"price": "0.62", "size": "6.24"}, {"price": "0.54", "size": "100.0"}],
            [{"price": "0.64", "size": "100.0"}],
            timestamp=now_ts,
        )
        # Ignores 6.24-share dust at 0.62 and anchors external mid to 0.54 / 0.64 -> 0.59
        ext_mid = eng._external_mid_excluding_own_quotes("YES")
        assert ext_mid == pytest.approx(0.59)

        # Pulling the 6.24-share dust order keeps ext_mid unchanged (0.59 -> 0.59, no cooldown)
        eng.on_book_update(
            "YES",
            [{"price": "0.54", "size": "100.0"}],
            [{"price": "0.64", "size": "100.0"}],
            timestamp=now_ts + 1.0,
        )
        assert eng._external_mid_excluding_own_quotes("YES") == pytest.approx(0.59)
        assert not eng.risk_manager.is_in_cooldown(eng.asset_id_yes, now_ts + 1.0)

        # When total side depth is cleanly < min_size, falls back to best remaining level
        eng.on_book_update(
            "YES",
            [{"price": "0.45", "size": "5.0"}],
            [{"price": "0.55", "size": "100.0"}],
            timestamp=now_ts + 400.0,
        )
        assert eng._external_mid_excluding_own_quotes("YES") == pytest.approx(0.50)

        mkt = {
            "condition_id": eng.condition_id,
            "token_yes": eng.asset_id_yes,
            "token_no": eng.asset_id_no,
            "auto_selected": True,
        }
        now = now_ts + 800.0
        eng._market_entry_ts = now - 30.0
        assert _hostile_market_reason_for_engine(eng, mkt, now) is None

        # After dwell >= 60s, sustained reprice churn exceeding 60s window evicts
        eng._market_entry_ts = now - 90.0
        eng.min_reprice_interval_s = 2.0
        for i in range(12):
            eng._market_reprice_timestamps.append(now - 50.0 + i * 2.0)
        assert _hostile_market_reason_for_engine(eng, mkt, now) == "hostile_bot_churn"

        # Never evicts while rewards have already accrued
        eng.actual_market_reward_usd = 0.05
        assert _hostile_market_reason_for_engine(eng, mkt, now) is None
    finally:
        eng.close()


def test_plan_live_portfolio_and_rescan_resolve_markets_beyond_top20_rewards_page(monkeypatch):
    """Scanned candidates outside top-20 get_rewards_markets_sync() resolve via prefetched raw_market / MarketOpportunity."""
    from polymarketbot.live import runner_market
    from polymarketbot.live.supervisor.portfolio import plan_live_portfolio
    from polymarketbot.market import TokenConfig
    from polymarketbot.strategy.reward.scanner import MarketOpportunity

    class _EmptyPage1Feed:
        def get_rewards_markets_sync(self) -> list[dict[str, Any]]:
            return []

    class _StubClob:
        dry_run = True
        credentials = None

        def get_market(self, cid: str) -> dict[str, Any]:
            if cid == "0xoffpage_1":
                return {
                    "condition_id": cid,
                    "tick_size": "0.01",
                    "order_min_size": 5.0,
                    "neg_risk": False,
                    "fee_rate_bps": 0,
                    "end_date_iso": END_DATE,
                    "tokens": [
                        {"outcome": "YES", "token_id": "9001", "price": 0.50},
                        {"outcome": "NO", "token_id": "9002", "price": 0.50},
                    ],
                }
            return {
                "condition_id": cid,
                "tick_size": "0.01",
                "order_min_size": 5.0,
                "neg_risk": False,
                "fee_rate_bps": 0,
                "end_date_iso": END_DATE,
                "tokens": [
                    {"outcome": "YES", "token_id": "9011", "price": 0.50},
                    {"outcome": "NO", "token_id": "9012", "price": 0.50},
                ],
            }

    def _raw_payload(cid: str, question: str, yes_tok: str, no_tok: str, rate: float) -> dict[str, Any]:
        return {
            "condition_id": cid,
            "question": question,
            "event_id": f"evt-{cid}",
            "tokens": [
                {"outcome": "YES", "token_id": yes_tok, "price": 0.50},
                {"outcome": "NO", "token_id": no_tok, "price": 0.50},
            ],
            "rewards_min_size": 10.0,
            "rewards_max_spread": 4.0,
            "rewards_daily_rate": rate,
            "rewards_config": [{"rate_per_day": rate}],
            "end_date_iso": END_DATE,
            "accepting_orders": True,
            "closed": False,
            "archived": False,
            "neg_risk": False,
            "tick_size": 0.01,
            "orderMinSize": 5.0,
            "fee_rate_bps": 0,
        }

    cands = [
        {
            "condition_id": "0xoffpage_1",
            "question": "Off-page Market 1",
            "daily_pool": 40.0,
            "max_spread": 4.0,
            "min_size": 10.0,
            "mid_yes": 0.50,
            "tick_size": 0.01,
            "competing_score": 1200.0,
            "conservative_competing_score": 1200.0,
            "range_1h_cents": 0.0,
            "range_24h_cents": 0.5,
            "days_left": 30.0,
            "p_fill": 0.5,
            "fill_horizon_s": 60.0,
            "conservative_net_daily": 10.0,
            "event_id": "evt-offpage-1",
            "yes_token": "9001",
            "no_token": "9002",
            "raw_market": _raw_payload("0xoffpage_1", "Off-page Market 1", "9001", "9002", 40.0),
        },
        {
            "condition_id": "0xoffpage_2",
            "question": "Off-page Market 2",
            "daily_pool": 38.0,
            "max_spread": 4.0,
            "min_size": 10.0,
            "mid_yes": 0.50,
            "tick_size": 0.01,
            "competing_score": 1150.0,
            "conservative_competing_score": 1150.0,
            "range_1h_cents": 0.0,
            "range_24h_cents": 0.5,
            "days_left": 30.0,
            "p_fill": 0.5,
            "fill_horizon_s": 60.0,
            "conservative_net_daily": 10.0,
            "event_id": "evt-offpage-2",
            "yes_token": "9011",
            "no_token": "9012",
            "raw_market": _raw_payload("0xoffpage_2", "Off-page Market 2", "9011", "9012", 38.0),
        },
    ]

    monkeypatch.setattr(
        "polymarketbot.live.supervisor.sizing.measure_spread_inputs",
        lambda **kwargs: {"competing_score": float(kwargs.get("competing_score") or 1200.0)},
    )
    monkeypatch.setattr(
        "polymarketbot.data.universe_metadata.load_rows",
        lambda: {},
    )

    feed = _EmptyPage1Feed()
    clob = _StubClob()
    ctx = SimpleNamespace(
        feed=feed,
        clob_client=clob,
        ctf_client=None,
        dry_run=True,
        trading_bankroll=600.0,
        total_wallet=600.0,
        switch_excluded_conditions=set(),
        _prefetched_scan_candidates=[],
        deps=SimpleNamespace(
            find_optimal_lp_markets=lambda **kwargs: list(cands),
            resolve_market_details=lambda *a, **kw: runner_market.resolve_market_details(
                *a, gamma=None, **kw
            ),
            derive_quote_size=runner.derive_quote_size,
            optimize_spread_offset=lambda **kwargs: (1.0, {}),
        ),
        args=SimpleNamespace(
            spread_offset=None,
            quote_size=None,
            min_size=None,
            max_spread=None,
            daily_reward=None,
            min_tick_distance=1,
            dry_run=True,
            live=False,
        ),
    )

    slots = plan_live_portfolio(ctx, find_markets=lambda **kwargs: list(cands))
    assert len(slots) == 2
    assert {s["market"]["condition_id"] for s in slots} == {"0xoffpage_1", "0xoffpage_2"}
    assert ctx.switch_excluded_conditions == set()

    # Single-market Opportunity objects without raw_market also resolve via candidate tokens
    opp = MarketOpportunity(
        condition_id="0xoffpage_2",
        question="Off-page Market 2",
        rate_per_day=38.0,
        rewards_min_size=10.0,
        rewards_max_spread=4.0,
        mid_price=0.50,
        competing_score=1150.0,
        tokens=[
            TokenConfig(token_id="9011", outcome="YES", price=0.50),
            TokenConfig(token_id="9012", outcome="NO", price=0.50),
        ],
    )
    resolved_opp = runner_market.resolve_candidate_market_details(
        ctx.deps.resolve_market_details,
        feed,
        clob,
        opp.condition_id,
        300.0,
        opp,
    )
    assert resolved_opp["condition_id"] == "0xoffpage_2"
    assert resolved_opp["token_yes"] == "9011"
    assert resolved_opp["token_no"] == "9012"
    assert resolved_opp["daily_reward"] == pytest.approx(38.0)


def test_portfolio_coordinator_reanchors_slot_peak_equity_away_from_shared_wallet(tmp_path):
    """Slots attached to PortfolioCoordinator must not inherit shared $3000 wallet balance as peak_equity_usd."""
    import time

    from polymarketbot.live.paper_venue import PaperClobClient, PaperCtfClient, PaperVenueState
    from polymarketbot.live.supervisor.portfolio import (
        PortfolioCoordinator,
        apply_slot_capital_allocation,
    )

    state = PaperVenueState(initial_cash=3000.0, _injected_rtt_ms=10.0, uses_relayer=True)
    clob = PaperClobClient(state)
    ctf = PaperCtfClient(state, uses_relayer=True)
    fee_sched = FeeSchedule(rate=0.0, exponent=0.0, rebate_rate=0.0, source="test")

    coord = PortfolioCoordinator(
        budget_cap_usd=2550.0,
        effective_portfolio_cap=2550.0,
        total_wallet_usd=3000.0,
        venue_free_cash=3000.0,
        dry_run=False,
    )

    slots: list[MarketSlot] = []
    for idx, (cid, tok_y, tok_n, alloc) in enumerate(
        [("0xslot_a", "8101", "8102", 272.64), ("0xslot_b", "8201", "8202", 147.56)]
    ):
        eng = RealMoneyTradingEngine(
            condition_id=cid,
            asset_id_yes=tok_y,
            asset_id_no=tok_n,
            clob_client=clob,
            ctf_client=ctf,
            initial_cash=alloc,
            total_wallet_balance=3000.0,
            quote_size=20.0,
            spread_offset_cents=2.0,
            daily_reward_rate=25.0,
            rewards_max_spread_cents=4.0,
            rewards_min_size=5.0,
            auto_merge_threshold=10.0,
            db_path=tmp_path / f"slot_{idx}.db",
            ledger_path=tmp_path / f"slot_{idx}.json",
            dry_run=False,
            fee_schedule=fee_sched,
        )
        # Before attach_slot(), reconcile_startup() inside __init__ saw shared $3000 wallet balance.
        assert eng.risk_manager.portfolio_state.peak_equity_usd == pytest.approx(3000.0)

        mkt = {
            "condition_id": cid,
            "question": f"Slot {idx}",
            "token_yes": tok_y,
            "token_no": tok_n,
            "daily_reward": 25.0,
            "max_spread": 4.0,
            "min_size": 5.0,
            "mid_price": 0.50,
            "tick_size": 0.01,
            "tick_size_cents": 1.0,
            "order_min_usd": 5.0,
        }
        slot = MarketSlot(
            market=mkt,
            engine=eng,
            allocated_capital_usd=alloc,
            quote_sz=20.0,
            spread_off=2.0,
            spread_policy={},
            comp_score=100.0,
        )
        coord.attach_slot(slot)
        slots.append(slot)

    try:
        now = time.time()
        for tok_y, tok_n in [("8101", "8102"), ("8201", "8202")]:
            state.on_book(tok_y, [{"price": "0.48", "size": "100"}], [{"price": "0.52", "size": "100"}])
            state.on_book(tok_n, [{"price": "0.48", "size": "100"}], [{"price": "0.52", "size": "100"}])

        for slot, alloc in zip(slots, (272.64, 147.56), strict=True):
            eng = slot.engine
            eng.reconcile_startup()
            eng.on_book_update("YES", [{"price": "0.48", "size": "100"}], [{"price": "0.52", "size": "100"}], timestamp=now)
            eng.on_book_update("NO", [{"price": "0.48", "size": "100"}], [{"price": "0.52", "size": "100"}], timestamp=now)
            assert eng.finalize_initial_baseline() is True
            assert eng.risk_manager.portfolio_state.peak_equity_usd == pytest.approx(alloc)
            assert eng.risk_manager.portfolio_state.day_start_equity_usd == pytest.approx(alloc)

            eng.trading_enabled = True
            eng.evaluate_quotes(timestamp=now + 0.05)
            assert not eng.risk_manager.portfolio_state.is_halted
            assert not eng.risk_manager.portfolio_state.kill_switch_active
            assert eng.risk_manager.portfolio_state.cumulative_drawdown_usd == pytest.approx(0.0)

        # Downsizing a slot's allocation must adjust baselines by cap_delta without tripping drawdown.
        fake_ctx = SimpleNamespace(
            total_wallet=3000.0,
            l2_session=None,
            deps=SimpleNamespace(
                derive_quote_size=lambda initial_cash, **_k: 15.0,
                optimize_spread_offset=lambda **_k: (2.0, {}),
            ),
            args=SimpleNamespace(spread_offset=2.0),
        )
        assert apply_slot_capital_allocation(fake_ctx, slots[0], 200.0, now=now + 1.0) is True
        slots[0].engine.evaluate_quotes(timestamp=now + 1.05)
        assert not slots[0].engine.risk_manager.portfolio_state.is_halted
        assert slots[0].engine.risk_manager.portfolio_state.cumulative_drawdown_usd == pytest.approx(0.0)

        # Upsizing a slot's allocation (even when venue free cash is tight) must not trip DAILY_LOSS_LIMIT.
        coord.venue_free_cash = 220.0
        assert apply_slot_capital_allocation(fake_ctx, slots[0], 280.0, now=now + 2.0) is True
        slots[0].engine.evaluate_quotes(timestamp=now + 2.05)
        assert not slots[0].engine.risk_manager.portfolio_state.is_halted
        assert slots[0].engine.risk_manager.portfolio_state.cumulative_drawdown_usd == pytest.approx(0.0)
    finally:
        for slot in slots:
            slot.engine.close()


def test_plan_live_portfolio_iteratively_reallocates_and_propagates_fill_side(monkeypatch):
    """Tick-0 KKT removes limit_output/catalyst truncation, re-solves dropped slices, and preserves full fill EV."""
    from polymarketbot.live.supervisor.portfolio import (
        _active_slot_candidate,
        plan_live_portfolio,
    )

    observed_scan_kwargs: dict[str, Any] = {}

    def _raw_cand(cid: str, question: str, order_min: float, rate: float) -> dict[str, Any]:
        return {
            "condition_id": cid,
            "question": question,
            "daily_pool": rate,
            "max_spread": 4.0,
            "min_size": 10.0,
            "mid_yes": 0.50,
            "tick_size": 0.01,
            "competing_score": 1000.0,
            "conservative_competing_score": 1000.0,
            "order_min_usd": order_min,
            "days_left": 5.0,
            "p_fill": 0.08,
            "stay_fraction": 0.92,
            "fill_yield_usd_per_usd_per_day": -0.002,
            "fill_horizon_s": 60.0,
            "range_1h_cents": 0.0,
            "range_24h_cents": 0.5,
            "raw_market": {"neg_risk": False, "end_date_iso": END_DATE},
        }

    cands = [
        _raw_cand("0xdropped_lot", "Drops In Sizing", order_min=5.0, rate=45.0),
        _raw_cand("0xviable_a", "Viable A", order_min=5.0, rate=40.0),
        _raw_cand("0xviable_b", "Viable B", order_min=5.0, rate=38.0),
    ]

    def _scanner(**kwargs):
        observed_scan_kwargs.update(kwargs)
        return list(cands)

    def _resolve(feed, clob, cid, *_args, **_kw):
        return {
            "condition_id": cid,
            "question": f"Q-{cid}",
            "token_yes": "101" if cid == "0xviable_a" else ("201" if cid == "0xviable_b" else "301"),
            "token_no": "102" if cid == "0xviable_a" else ("202" if cid == "0xviable_b" else "302"),
            "daily_reward": 40.0 if cid == "0xviable_a" else (38.0 if cid == "0xviable_b" else 45.0),
            "max_spread": 4.0,
            "min_size": 10.0,
            "mid_price": 0.50,
            "tick_size": 0.01,
            "tick_size_cents": 1.0,
            "neg_risk": False,
            "fee_rate_bps": 0,
            "order_min_usd": 500.0 if cid == "0xdropped_lot" else 5.0,
            "end_date_iso": END_DATE,
            "days_to_resolution": 5.0,
            "competing_score_override": 1000.0,
            "raw_market": {"neg_risk": False},
        }

    monkeypatch.setattr(
        "polymarketbot.live.supervisor.sizing.measure_spread_inputs",
        lambda **kwargs: {"competing_score": float(kwargs.get("competing_score") or 1000.0)},
    )

    ctx = SimpleNamespace(
        feed=SimpleNamespace(),
        clob_client=SimpleNamespace(dry_run=True, credentials=None),
        ctf_client=None,
        dry_run=True,
        trading_bankroll=600.0,
        total_wallet=600.0,
        switch_excluded_conditions=set(),
        condition_cooldowns={},
        catalyst_db_path=None,
        _prefetched_scan_candidates=[],
        deps=SimpleNamespace(
            resolve_market_details=_resolve,
            derive_quote_size=runner.derive_quote_size,
            optimize_spread_offset=lambda **kwargs: (1.0, {}),
        ),
        args=SimpleNamespace(
            spread_offset=None,
            quote_size=None,
            min_size=None,
            max_spread=None,
            daily_reward=None,
            min_tick_distance=1,
            dry_run=True,
            live=False,
            db_path=None,
        ),
    )

    slots = plan_live_portfolio(ctx, find_markets=_scanner)
    assert observed_scan_kwargs.get("limit_output") is None
    assert observed_scan_kwargs.get("exclude_catalysts") is False
    # The cluster scan no longer pre-filters the universe: expiry is floored by
    # the measured fill horizon inside the scanner, and the deprecated
    # candidate-count / touch-spread / net-yield gates are not passed at all.
    assert "min_days_to_expiry" not in observed_scan_kwargs
    assert "max_candidates" not in observed_scan_kwargs
    assert "max_touch_spread_ratio" not in observed_scan_kwargs
    assert "require_positive_net" not in observed_scan_kwargs

    # Because 0xdropped_lot is rejected by order_min_usd=$500 > slice, pass 2 reallocates the full $600 cleanly.
    assert {s["market"]["condition_id"] for s in slots} == {"0xviable_a", "0xviable_b"}
    assert sum(s["allocated_capital_usd"] for s in slots) == pytest.approx(600.0, abs=3.0)

    # Full fill-side EV propagates from scanner -> market -> active slot candidate.
    slot_a = MarketSlot(
        market=slots[0]["market"],
        engine=SimpleNamespace(min_order_usd=5.0),
        allocated_capital_usd=slots[0]["allocated_capital_usd"],
        quote_sz=slots[0]["quote_sz"],
        spread_off=slots[0]["spread_off"],
        spread_policy=slots[0]["spread_policy"],
        comp_score=slots[0]["comp_score"],
    )
    active_cand = _active_slot_candidate(slot_a)
    assert active_cand is not None
    assert active_cand["stay_fraction"] == pytest.approx(0.92)
    assert active_cand["fill_yield_usd_per_usd_per_day"] == pytest.approx(-0.002)


def test_volatility_cooldown_rotates_even_after_accrual_and_expires_by_timestamp(tmp_path):
    """Flat slots in volatility cooldown rotate immediately even with accrued rewards and re-enter after expiry."""
    from polymarketbot.live.supervisor.portfolio import (
        active_cooldown_cids,
        extract_engine_cooldown_window,
        record_condition_cooldown,
    )
    from polymarketbot.live.supervisor.switch import _hostile_market_reason_for_engine

    eng = _make_engine(
        tmp_path,
        condition_id="0xcd_accrued",
        yes_tok="501",
        no_tok="502",
        initial_cash=100.0,
        dry_run=True,
    )
    try:
        t0 = 1_796_000_000.0
        eng.actual_market_reward_usd = 0.25
        eng._volatility_cooldown_started_ts = t0
        eng._volatility_cooldown_until = t0 + 300.0
        eng.risk_manager.volatility_monitor.cooldown_started["501"] = t0
        eng.risk_manager.volatility_monitor.cooldowns["501"] = t0 + 300.0
        mkt = {
            "condition_id": "0xcd_accrued",
            "token_yes": "501",
            "token_no": "502",
            "auto_selected": True,
        }
        assert _hostile_market_reason_for_engine(eng, mkt, t0 + 10.0) == "volatility_cooldown"

        started, until = extract_engine_cooldown_window(eng, mkt, t0 + 10.0)
        assert started == pytest.approx(t0)
        assert until == pytest.approx(t0 + 300.0)

        ctx = SimpleNamespace(condition_cooldowns={})
        record_condition_cooldown(
            ctx,
            condition_id="0xcd_accrued",
            started_ts=started,
            until_ts=until,
            reason="volatility_cooldown",
        )
        assert "0xcd_accrued" in active_cooldown_cids(ctx, t0 + 120.0)
        assert "0xcd_accrued" not in active_cooldown_cids(ctx, t0 + 301.0)
    finally:
        eng.close()


def test_explicit_15m_and_catalyst_markets_enter_optimistically_until_ai_confirms(tmp_path):
    """Scanner skips deterministic catalyst/near-expiry blocks, seeds explicit timestamps, and enters optimistically."""
    from polymarketbot.live.supervisor.switch import filter_candidates_optimistic_catalyst
    from polymarketbot.strategy.reward.scanner.candidates import _screen_lp_candidate

    now_utc = datetime(2026, 12, 8, 21, 0, 0, tzinfo=UTC)  # 4:00 PM ET
    raw_15m = {
        "condition_id": "0xbtc15m",
        "question": "Bitcoin Up or Down - December 8, 4:15PM-4:30PM ET",
        "tokens": [
            {"outcome": "YES", "token_id": "7001", "price": 0.50},
            {"outcome": "NO", "token_id": "7002", "price": 0.50},
        ],
        "rewards_min_size": 10.0,
        "rewards_max_spread": 4.0,
        "rewards_daily_rate": 40.0,
        "end_date_iso": "2026-12-09T00:00:00Z",
        "accepting_orders": True,
        "closed": False,
        "archived": False,
        "tick_size": 0.01,
    }
    raw_speech = dict(raw_15m)
    raw_speech["condition_id"] = "0xspeech"
    raw_speech["question"] = "Will Fed Chair press conference say hawkish before Dec 20?"
    raw_speech["end_date_iso"] = "2026-12-12T00:00:00Z"

    cand_15m, err1 = _screen_lp_candidate(
        raw_15m,
        now_utc=now_utc,
        min_days_to_expiry=0.0,
        min_mid_price=0.12,
        max_mid_price=0.88,
        bankroll_usd=300.0,
        exclude_catalysts=False,
    )
    assert err1 == "" and cand_15m is not None
    assert cand_15m["explicit_event_source"] == "question_time_window"
    # 4:30 PM EST = 21:30 UTC
    assert cand_15m["explicit_event_utc"] == "2026-12-08T21:30:00Z"

    cand_speech, err2 = _screen_lp_candidate(
        raw_speech,
        now_utc=now_utc,
        min_days_to_expiry=0.0,
        min_mid_price=0.12,
        max_mid_price=0.88,
        bankroll_usd=300.0,
        exclude_catalysts=False,
    )
    assert err2 == "" and cand_speech is not None

    eng = _make_engine(
        tmp_path,
        condition_id="0xbase",
        yes_tok="11",
        no_tok="12",
        initial_cash=100.0,
        dry_run=True,
    )
    eng.close()
    now_ts = now_utc.timestamp()

    # Measured fill telemetry + yield let the deterministic gate price both markets.
    for cand in (cand_15m, cand_speech):
        cand["competing_score"] = 500.0
        cand["spread_offset_cents"] = 1.0
        cand["p_fill"] = 0.5
        cand["fill_horizon_s"] = 60.0
        cand["quote_size"] = 50.0
        cand["net_yield_per_dollar"] = 0.04
    now_ts = now_utc.timestamp()
    ctx = SimpleNamespace(
        catalyst_db_path=str(tmp_path / "cat.db"),
        engine=SimpleNamespace(db_path=str(tmp_path / "cat.db")),
        args=SimpleNamespace(db_path=str(tmp_path / "cat.db")),
        slots=[],
        switcher=None,
        catalyst_coordinator=None,
        switch_excluded_conditions=set(),
        condition_cooldowns={},
        marginal_opportunities=[],
        last_marginal_list_ts=0.0,
        _pending_catalyst_targets=[],
    )
    kept, missing = filter_candidates_optimistic_catalyst(ctx, [cand_15m, cand_speech], now=now_ts)
    # The explicit 15M window is inside the measured flatten lead: excluded.
    # The speech market resolves at the venue close (2026-12-12T00:00Z, ~75 h),
    # inside the deterministic gate's measured flatten lead, so it is correctly
    # drained too. No coordinator -> no backfill list.
    assert {c["condition_id"] for c in kept} == set()
    assert missing == []

def test_sub_dollar_pool_and_bricked_slot_fixes(tmp_path) -> None:
    """Verify sub-$1 pool acceptance, non-critical drain logs, and bricked-slot cleanup."""
    import time

    from polymarketbot.live.supervisor.portfolio import solve_portfolio_kkt
    from polymarketbot.live.supervisor.switch import _hostile_market_reason_for_engine
    from polymarketbot.strategy.reward.scanner.candidates import _screen_lp_candidate

    raw = {
        "condition_id": "0xsubpool",
        "question": "Will event X happen?",
        "rewards_config": [{"rate_per_day": "0.60"}],
        "rewards_max_spread": 3.0,
        "rewards_min_size": 20.0,
        "order_price_min_tick_size": 0.01,
        "end_date_iso": "2027-06-01T00:00:00Z",
        "tokens": [
            {"token_id": "100000000000000000000000000000000000000000000000000000000000011", "outcome": "YES", "price": "0.50"},
            {"token_id": "100000000000000000000000000000000000000000000000000000000000012", "outcome": "NO", "price": "0.50"},
        ],
    }
    screened, reason = _screen_lp_candidate(
        raw,
        min_mid_price=0.10,
        max_mid_price=0.90,
        min_days_to_expiry=1.0,
        bankroll_usd=40.0,
        now_utc=datetime(2026, 12, 8, tzinfo=UTC),
    )
    assert reason == "" and screened is not None

    plans = solve_portfolio_kkt(
        candidates=[
            {
                **screened,
                "tick_size": 0.01,
                "competing_score": 100.0,
                "real_mid": 0.50,
                "spread_offset_cents": 1.0,
                "p_fill": 0.3,
                "fill_horizon_s": 60.0,
                "net_yield_per_dollar": 0.04,
            }
        ],
        budget_usd=40.0,
        skip_neg_risk=False,
    )
    assert len(plans) == 1
    assert plans[0]["allocated_capital_usd"] > 0.0

    eng = _make_engine(
        tmp_path,
        condition_id="0xbricked",
        yes_tok="21",
        no_tok="22",
        initial_cash=19.16,
        dry_run=True,
    )
    try:
        eng._min_size_suppressed = True
        mkt = {"condition_id": "0xbricked", "auto_selected": True, "token_yes": "21", "token_no": "22"}
        assert _hostile_market_reason_for_engine(eng, mkt, time.time()) == "insufficient_lot_cash"
        eng.halt_trading("insufficient lot cash", cancel=False)
        assert eng.trading_enabled is False
        assert eng.halt_reason == "insufficient lot cash"
    finally:
        eng.close()


def test_continuous_kkt_cache_bonsai_cap_and_reset_projection() -> None:
    """Verify continuous KKT waitlist cache, Top-K Bonsai queue capping, and wallet reset display."""
    from unittest.mock import patch

    from polymarketbot.live.supervisor.kkt_cache import (
        ContinuousKktCache,
        build_prioritized_catalyst_targets,
        create_pooled_http_session,
        micro_validate_candidate,
    )
    from polymarketbot.live.supervisor.loop import _wallet_accrual_until_reset

    sess = create_pooled_http_session(64)
    try:
        assert sess.get_adapter("https://clob.polymarket.com")._pool_maxsize == 64
    finally:
        sess.close()

    cache = ContinuousKktCache()
    cands = [
        {
            "condition_id": f"0xwl_{i}",
            "question": f"Waitlist market {i}?",
            "daily_pool": 100.0 + i,
            "competing_score": 500.0,
            "real_mid": 0.50,
            "max_spread": 3.0,
            "min_size": 20.0,
            "spread_offset_cents": 1.0,
            "capital_per_share": 0.98,
            "score_per_usd": 1.0 / 0.98,
        }
        for i in range(150)
    ]
    active_plans = [
        {
            "condition_id": "0xactive_1",
            "allocated_capital_usd": 100.0,
            "expected_net_daily": 12.0,
            "candidate": cands[0],
            "allocation": None,
        }
    ]
    book = cache.update_from_solve(
        budget_usd=3000.0,
        plans=active_plans,
        enriched_candidates=cands,
        active_cids={"0xactive_1"},
        now=1000.0,
    )
    assert len(book.ranked_waitlist) == 150
    cache.invalidate_candidate("0xwl_149", ttl_s=60.0, now=1000.0)
    waitlist = cache.get_waitlist_candidates(active_conditions={"0xactive_1"}, now=1005.0)
    assert all(c["condition_id"] != "0xwl_149" for c in waitlist)
    assert waitlist[0]["_cached_marginal_yield"] >= waitlist[-1]["_cached_marginal_yield"]

    active_slots = [
        SimpleNamespace(
            condition_id="0xactive_1",
            market={"condition_id": "0xactive_1", "question": "Active slot?", "expected_payout_usd": 12.0},
        )
    ]
    targets = build_prioritized_catalyst_targets(active_slots, waitlist, waitlist_limit=60)
    assert len(targets) == 61  # 1 active + 60 waitlist cap (never 1500+ tail markets)
    assert targets[0][0] == "0xactive_1"
    assert targets[0][2] > targets[1][2]

    # Fast micro-validation passes when live L2 matches and rejects 2.5x+ competing spikes
    with patch("polymarketbot.strategy.reward.scanner.get_real_l2_score") as mock_l2:
        mock_l2.side_effect = [(300.0, 200.0, 0.50), (300.0, 200.0, 0.50)]
        ok = micro_validate_candidate(
            {
                "yes_token": "11",
                "no_token": "12",
                "max_spread": 3.0,
                "_cached_competing_score": 500.0,
            },
            http_session=sess,
        )
        assert ok is not None and ok["competing_score"] == 600.0
        mock_l2.assert_any_call(sess, "11", 3.0)
        mock_l2.assert_any_call(sess, "12", 3.0)

        mock_l2.side_effect = [(1200.0, 200.0, 0.50), (1200.0, 200.0, 0.50)]
        stale = micro_validate_candidate(
            {
                "yes_token": "11",
                "no_token": "12",
                "max_spread": 3.0,
                "_cached_competing_score": 500.0,
            },
            http_session=sess,
        )
        assert stale is None

    # Monotonic wallet accrual projection works even if active slots rotate
    mkt_state: dict[str, Any] = {}
    t0 = 1796755000.0
    assert _wallet_accrual_until_reset(rew_day=0.0, rew_settled=0.0, market=mkt_state, start_time=t0, now_ts=t0) is None
    proj = _wallet_accrual_until_reset(
        rew_day=9.0, rew_settled=1.5, market=mkt_state, start_time=t0, now_ts=t0 + 1800.0
    )
    assert proj is not None
    accrued_now, est_reset, day_pace = proj
    assert accrued_now == pytest.approx(10.5)
    assert est_reset >= 9.0
    assert day_pace == pytest.approx(9.0 * 48.0, rel=1e-4)


def test_run2_regressions_fresh_reset_real_l2_sig_pool_and_rpc_block_interval(tmp_path) -> None:
    """Verify --fresh DB reset, real get_real_l2_score call path, HTTP pool=64, and RPC block interval."""
    import sqlite3
    import time
    from unittest.mock import MagicMock, patch

    from polymarketbot.live.store import (
        get_cached_catalyst_analysis,
        reset_run_journal,
        save_catalyst_analysis_to_db,
    )
    from polymarketbot.live.supervisor.kkt_cache import (
        create_pooled_http_session,
        micro_validate_candidate,
    )
    from polymarketbot.strategy.onchain.ctf.measure import (
        _measure_block_interval_from_rpc,
        load_measured_block_interval_s,
    )

    # 1. HTTP pool adapter sized >= 64
    sess = create_pooled_http_session(pool_size=64)
    try:
        adapter = sess.get_adapter("https://clob.polymarket.com")
        assert adapter._pool_maxsize == 64
    finally:
        sess.close()

    # 2. micro_validate_candidate calls real get_real_l2_score signature without kwarg mismatch
    fake_book_resp = MagicMock()
    fake_book_resp.status_code = 200
    fake_book_resp.json.return_value = {
        "bids": [{"price": "0.49", "size": "200.0"}],
        "asks": [{"price": "0.51", "size": "200.0"}],
    }
    mock_sess = MagicMock()
    mock_sess.get.return_value = fake_book_resp
    validated = micro_validate_candidate(
        {
            "yes_token": "9001",
            "no_token": "9002",
            "max_spread": 3.0,
            "_cached_competing_score": 0.0,
        },
        http_session=mock_sess,
    )
    assert validated is not None
    assert validated["real_mid"] == pytest.approx(0.50)
    assert mock_sess.get.call_count == 2

    # 3. reset_run_journal wipes prior run tables & stale ledger while preserving catalyst cache
    db_file = tmp_path / "paper_engine.db"
    ledger_file = tmp_path / "paper_engine.ledger.json"
    ledger_file.write_text('{"cash": 999.0}', encoding="utf-8")
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE fills (id INTEGER PRIMARY KEY AUTOINCREMENT, fill_id TEXT);")
    conn.execute("INSERT INTO fills (fill_id) VALUES ('old_fill');")
    conn.execute("CREATE TABLE deskew_events (id INTEGER PRIMARY KEY AUTOINCREMENT, reason TEXT);")
    conn.execute("INSERT INTO deskew_events (reason) VALUES ('old_skew');")
    now_t = time.time()
    save_catalyst_analysis_to_db(
        conn,
        "0xcached_cid",
        question="Cached market?",
        regime="slow_burn",
        analyzed_ts=now_t,
        valid_until_ts=now_t + 3600.0,
    )
    conn.commit()
    conn.close()

    removed = reset_run_journal(db_file, ledger_file)
    assert removed == 2
    assert not ledger_file.exists()
    conn2 = sqlite3.connect(str(db_file))
    try:
        assert conn2.execute("SELECT COUNT(*) FROM fills").fetchone()[0] == 0
        assert conn2.execute("SELECT COUNT(*) FROM deskew_events").fetchone()[0] == 0
        assert get_cached_catalyst_analysis(conn2, "0xcached_cid") is not None
    finally:
        conn2.close()

    # 4. Explicit missing tape stays None; RPC header delta measurement computes alternating 1s/2s mean
    assert load_measured_block_interval_s(tape_dir=str(tmp_path / "absent")) is None

    head_resp = MagicMock()
    head_resp.json.return_value = {"result": hex(100)}
    blocks_resp = MagicMock()
    blocks_resp.json.return_value = [
        {"result": {"number": hex(97), "timestamp": hex(1000)}},
        {"result": {"number": hex(98), "timestamp": hex(1001)}},
        {"result": {"number": hex(99), "timestamp": hex(1003)}},
        {"result": {"number": hex(100), "timestamp": hex(1004)}},
    ]
    with patch("requests.Session") as mock_req_sess:
        mock_req_sess.return_value.post.side_effect = [head_resp, blocks_resp]
        measured_dt = _measure_block_interval_from_rpc(sample_blocks=4)
    assert measured_dt == pytest.approx(4.0 / 3.0)


def test_http_pools_gamma_batch_prefetch_and_preseeded_settlement_meta(tmp_path) -> None:
    """Verify pool_maxsize=64, single-batch Gamma prefetch cache, and pre-seeded settlement_meta."""
    from unittest.mock import patch

    from polymarketbot.dataapi import DataAPIClient
    from polymarketbot.fees import FeeSchedule
    from polymarketbot.gamma import GammaClient
    from polymarketbot.live.engine import RealMoneyTradingEngine
    from polymarketbot.live.paper_venue import PaperClobClient, PaperCtfClient, PaperVenueState

    gamma = GammaClient()
    da = DataAPIClient()
    try:
        assert gamma.session.get_adapter("https://gamma-api.polymarket.com")._pool_maxsize == 64
        assert da.session.get_adapter("https://data-api.polymarket.com")._pool_maxsize == 64

        cid1 = "0x" + "11" * 32
        cid2 = "0x" + "22" * 32
        with patch.object(
            gamma,
            "get",
            return_value={
                "markets": [
                    {"conditionId": cid1, "version": "v1", "negRisk": False},
                    {
                        "conditionId": cid2,
                        "version": "v1",
                        "negRisk": True,
                        "negRiskMarketID": "0x" + "aa" * 32,
                    },
                ]
            },
        ) as mock_get:
            gamma.prefetch_markets([cid1, cid2])
            assert mock_get.call_count == 1
            r1 = gamma.market(cid1)
            m2 = gamma.market_meta(cid2)
            assert mock_get.call_count == 1
            assert r1 is not None and r1["conditionId"] == cid1
            assert m2 is not None and m2["neg_risk"] is True
    finally:
        gamma.session.close()
        da.session.close()

    pstate = PaperVenueState(initial_cash=200.0, uses_relayer=True, _injected_rtt_ms=15.0)
    assert pstate.http_session.get_adapter("https://clob.polymarket.com")._pool_maxsize == 64
    pstate.register_market(
        "0x" + "33" * 32,
        "100001",
        "100002",
        tick_size=0.01,
        fee_schedule=FeeSchedule.zero(),
        daily_reward_rate=10.0,
        max_spread_cents=3.0,
        min_size=10.0,
    )
    meta = {
        "condition_id": "0x" + "33" * 32,
        "version": "v2",
        "neg_risk": False,
    }
    with patch("polymarketbot.live.engine.onchain.GammaClient") as mock_gamma_cls:
        eng = RealMoneyTradingEngine(
            condition_id="0x" + "33" * 32,
            asset_id_yes="100001",
            asset_id_no="100002",
            clob_client=PaperClobClient(pstate),
            ctf_client=PaperCtfClient(pstate, uses_relayer=True),
            initial_cash=100.0,
            quote_size=10.0,
            spread_offset_cents=1.0,
            daily_reward_rate=10.0,
            rewards_max_spread_cents=3.0,
            rewards_min_size=10.0,
            auto_merge_threshold=10.0,
            fee_schedule=FeeSchedule.zero(),
            db_path=str(tmp_path / "seeded.db"),
            ledger_path=str(tmp_path / "seeded.ledger.json"),
            dry_run=False,
            settlement_meta=meta,
        )
        try:
            mock_gamma_cls.assert_not_called()
            assert eng._settlement_route_cache is not None
        finally:
            eng.close()


def test_portfolio_net_exposure_is_the_aggregate_not_the_primary_slot(tmp_path):
    """Run 2026-12-09 09:58: "Positions: YES 93.00 / NO 0.00 | net exposure +73.00".

    The +73 was slots[0]'s own market (73 YES) while the 93 was the aggregate of
    that market plus 20 YES held in another. Net exposure and complete sets now
    come from the same aggregate as the share counts they are printed beside.
    """
    eng1 = _make_engine(
        tmp_path, condition_id="0xm1", yes_tok="101", no_tok="102", initial_cash=50.0
    )
    eng2 = _make_engine(
        tmp_path, condition_id="0xm2", yes_tok="201", no_tok="202", initial_cash=50.0
    )
    try:
        eng1.shares_yes = 73.0
        eng2.shares_yes = 20.0
        coord = PortfolioCoordinator(
            budget_cap_usd=100.0,
            total_wallet_usd=100.0,
            venue_free_cash=7.0,
            dry_run=False,
        )
        for index, eng in enumerate((eng1, eng2), start=1):
            coord.attach_slot(
                MarketSlot(
                    market={"condition_id": eng.condition_id, "question": f"M{index}"},
                    engine=eng,
                    allocated_capital_usd=50.0,
                    quote_sz=20.0,
                    spread_off=1.0,
                )
            )

        tel = coord.get_portfolio_telemetry()

        assert tel["shares_yes"] == 93.0
        assert tel["shares_no"] == 0.0
        assert tel["net_exposure"] == 93.0
        assert tel["complete_sets"] == 0.0
    finally:
        eng1.close()
        eng2.close()


def test_detached_slot_keeps_its_fees_and_pnl_in_the_published_account(tmp_path):
    """Run 2026-12-09 11:16: snapshot fees_paid $4.9555 != fills $6.7872, and an
    equity-identity breach of $1.3738 — both were the *detached* slot.

    0x010147a0 crossed its pair at 10:52:23 (taker fee $1.83168, rebate
    $0.45792), then left the slot list. The aggregate was built from ``slots``
    alone, so its fee, its rebate and its -$1.3738 result vanished from the
    published totals while equity (which banks ``carried_pnl_usd``) still held
    the loss.
    """
    eng1 = _make_engine(
        tmp_path, condition_id="0xdetached", yes_tok="301", no_tok="302", initial_cash=100.0
    )
    eng2 = _make_engine(
        tmp_path, condition_id="0xstays", yes_tok="401", no_tok="402", initial_cash=100.0
    )
    try:
        coord = PortfolioCoordinator(
            budget_cap_usd=200.0,
            total_wallet_usd=200.0,
            venue_free_cash=200.0,
            dry_run=False,
        )
        for eng in (eng1, eng2):
            coord.attach_slot(
                MarketSlot(
                    market={"condition_id": eng.condition_id, "question": eng.condition_id},
                    engine=eng,
                    allocated_capital_usd=100.0,
                    quote_sz=20.0,
                    spread_off=1.0,
                )
            )
        # Anchor the equity baseline before any fill.
        before = coord.get_portfolio_telemetry()

        # A taker fill with a fee and a rebate on the slot that then detaches.
        eng1._apply_fill("YES", "BUY", 20.0, 0.50, fee_usd=1.83168, is_taker=True)
        eng1._apply_fill("NO", "BUY", 20.0, 0.36, maker_rebate_usd=0.45792)
        fee_paid = 1.83168
        rebate = 0.45792

        coord.detach_slot("0xdetached")
        after = coord.get_portfolio_telemetry()

        # The fee survives the detach (the audit compares it with the fills).
        assert after["fees_paid"] == pytest.approx(fee_paid, abs=1e-4)
        assert after["rebates_credited_usd"] == pytest.approx(rebate, abs=1e-4)
        # The published PnL keeps the detached slot's result, split as published.
        assert after["realized_pnl"] == pytest.approx(
            before["realized_pnl"] + rebate - fee_paid, abs=1e-4
        )
        # equity − capital == realized + unrealized, as the audit asserts
        # (equity is published at 2 dp, so compare inside the audit tolerance).
        assert after["equity"] - after["initial_equity"] == pytest.approx(
            after["realized_pnl"] + after["unrealized_pnl"], abs=0.01
        )

        # The snapshot row the audit reads carries the same totals.
        coord.flush_portfolio_ledger()
        row = eng2._conn.execute(
            "SELECT fees_paid, total_rewards, realized_pnl, equity "
            "FROM portfolio_snapshots ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert float(row[0]) == pytest.approx(fee_paid, abs=1e-4)
        assert float(row[1]) == pytest.approx(rebate, abs=1e-4)
        assert float(row[2]) == pytest.approx(after["realized_pnl"], abs=1e-4)
    finally:
        eng1.close()
        eng2.close()
