"""Tests for CLOB sponsored reward metadata, cohort 5m/30m markouts, and optimizer toxicity pricing."""

from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from polymarketbot.live.store import (
    get_cached_catalyst_analysis,
    query_sponsorship_cohort_markouts,
    save_catalyst_analysis_to_db,
)
from polymarketbot.strategy.reward.scanner import lp_screen, state
from polymarketbot.strategy.sizing import live_microstructure_summary


def test_fetch_sponsored_metadata_extracts_native_and_external_splits(monkeypatch):
    """Handles live /rewards/markets/current?sponsored=true wrapped schema accurately."""
    state._SCANNER_CACHE.clear()
    payload = {
        "data": [
            {
                "condition_id": "0xspon_only",
                "native_daily_rate": None,
                "sponsored_daily_rate": 48.0,
                "total_daily_rate": 48.0,
                "sponsors_count": 1,
                "rewards_config": [{"start_date": "2026-12-07", "rate_per_day": 48.0}],
            },
            {
                "condition_id": "0xhybrid",
                "native_daily_rate": 150.0,
                "sponsored_daily_rate": 50.0,
                "total_daily_rate": 200.0,
                "sponsors_count": 2,
                "rewards_config": [{"start_date": "2026-12-06", "rate_per_day": 150.0}],
            },
        ],
        "next_cursor": "LTE=",
    }

    class _MockSess:
        def get(self, url, params=None, timeout=10.0):
            assert params.get("sponsored") == "true"
            return SimpleNamespace(status_code=200, json=lambda: payload)

    meta = lp_screen._fetch_sponsored_metadata(_MockSess())
    assert meta["0xspon_only"]["sponsorship_cohort"] == "sponsored_only"
    assert meta["0xspon_only"]["native_daily_rate"] == pytest.approx(0.0)
    assert meta["0xspon_only"]["sponsored_daily_rate"] == pytest.approx(48.0)
    assert meta["0xspon_only"]["sponsored_share"] == pytest.approx(1.0)
    assert meta["0xhybrid"]["sponsorship_cohort"] == "hybrid"
    assert meta["0xhybrid"]["sponsored_share"] == pytest.approx(0.25)
    assert meta["0xhybrid"]["sponsors_count"] == 2
    assert meta["0xhybrid"]["sponsored_start_date"] == "2026-12-06"


def test_microstructure_summary_penalizes_sponsored_sweep_vpin_and_negative_markout():
    """Externally sponsored pools with one-sided VPIN or negative realized markout pay higher fill risk."""
    book_bids = [(0.48, 200.0), (0.47, 300.0)]
    book_asks = [(0.52, 200.0), (0.53, 300.0)]
    opp_bids = [(0.48, 200.0), (0.47, 300.0)]
    opp_asks = [(0.52, 200.0), (0.53, 300.0)]
    # Heavy one-sided sweep (vpin_imbalance = 0.85)
    stats = {
        "trades_per_min": 0.4,
        "sell_y_prints_day": 100.0,
        "sell_y_vol_day": 2000.0,
        "sell_n_prints_day": 10.0,
        "sell_n_vol_day": 160.0,
        "med_trade_size": 20.0,
        "med_trade_step": 0.01,
        "mean_trade_step": 0.015,
        "rms_trade_step": 0.02,
        "vpin_imbalance": 0.85,
        "jumps_1h_moving_day": 0.0,
    }
    common = dict(
        yes_bids=book_bids,
        yes_asks=book_asks,
        no_bids=opp_bids,
        no_asks=opp_asks,
        trade_stats=stats,
        max_spread_cents=4.0,
        tick_size_cents=1.0,
        daily_reward_pool=100.0,
        quote_size=50.0,
        competing_score=500.0,
    )
    res_native = live_microstructure_summary(**common, sponsored_share=0.0, native_daily_rate=100.0)
    res_sponsored = live_microstructure_summary(**common, sponsored_share=1.0, native_daily_rate=0.0)
    res_toxic_hist = live_microstructure_summary(
        **common,
        sponsored_share=1.0,
        native_daily_rate=0.0,
        realized_markout_usd_per_share=-0.05,
    )
    assert res_native is not None and res_sponsored is not None and res_toxic_hist is not None
    assert float(res_sponsored["fill_risk_daily"]) > float(res_native["fill_risk_daily"])
    assert float(res_toxic_hist["fill_risk_daily"]) > float(res_sponsored["fill_risk_daily"])


def test_query_sponsorship_cohort_markouts_splits_native_and_sponsored(tmp_path):
    """5m and 30m post-fill markouts aggregate cleanly across native vs sponsored cohorts."""
    from polymarketbot.fees import FeeSchedule
    from polymarketbot.live.engine import RealMoneyTradingEngine

    db_path = tmp_path / "cohort_markout.db"
    eng = RealMoneyTradingEngine(
        condition_id="0xnat",
        asset_id_yes="101",
        asset_id_no="102",
        initial_cash=100.0,
        quote_size=10.0,
        spread_offset_cents=2.0,
        daily_reward_rate=100.0,
        rewards_max_spread_cents=4.0,
        rewards_min_size=5.0,
        gas_fee_merge=0.01,
        auto_merge_threshold=10.0,
        db_path=db_path,
        ledger_path=tmp_path / "cohort_markout.json",
        dry_run=True,
        fee_schedule=FeeSchedule(rate=0.0, exponent=0.0, rebate_rate=0.0, source="test"),
    )
    try:
        sid_nat = eng.record_reward_market_session_start(
            condition_id="0xnat",
            question="Native Market",
            selection_reason="test",
            daily_reward=100.0,
            native_daily_rate=100.0,
            sponsored_daily_rate=0.0,
            sponsored_share=0.0,
            sponsors_count=0,
            started_ts=1000.0,
        )
        sid_sp = eng.record_reward_market_session_start(
            condition_id="0xspon",
            question="Sponsored Bait",
            selection_reason="test",
            daily_reward=100.0,
            native_daily_rate=0.0,
            sponsored_daily_rate=100.0,
            sponsored_share=1.0,
            sponsors_count=1,
            started_ts=1000.0,
        )
        assert sid_nat is not None and sid_sp is not None

        eng._insert_yield_fill_row(
            {
                "fill_key": "k1",
                "ts": 1050.0,
                "condition_id": "0xnat",
                "token_side": "YES",
                "side": "BUY",
                "price": 0.50,
                "size": 20.0,
                "is_maker": 1,
                "markout_5m": 0.005,
                "markout_30m": 0.010,
                "mode": "DRY_RUN",
            }
        )
        eng._insert_yield_fill_row(
            {
                "fill_key": "k2",
                "ts": 1060.0,
                "condition_id": "0xspon",
                "token_side": "YES",
                "side": "BUY",
                "price": 0.50,
                "size": 20.0,
                "is_maker": 1,
                "markout_5m": -0.025,
                "markout_30m": -0.040,
                "mode": "DRY_RUN",
            }
        )

        summary = query_sponsorship_cohort_markouts(db_path)
        assert summary["native"]["count"] == 1
        assert summary["native"]["avg_markout_5m"] == pytest.approx(0.005)
        assert summary["sponsored"]["count"] == 1
        assert summary["sponsored"]["avg_markout_5m"] == pytest.approx(-0.025)
        assert summary["sponsored"]["avg_markout_30m"] == pytest.approx(-0.040)
        assert summary["by_condition"]["0xspon"]["avg_markout_5m"] == pytest.approx(-0.025)
        assert eng.get_markout_by_sponsorship_cohort()["sponsored"]["avg_markout_5m"] == pytest.approx(-0.025)
    finally:
        eng.close()


def test_catalyst_analysis_sqlite_cache_persists_and_expires(tmp_path):
    """Market catalyst analyses save to SQLite for reuse and expire cleanly past event/TTL."""
    db_path = tmp_path / "catalyst_cache.db"
    save_catalyst_analysis_to_db(
        db_path,
        "0xboe",
        question="Bank of England rate decision December?",
        regime="scheduled_event",
        next_event_utc="2026-12-17T12:00:00Z",
        intermediate_swing_risks=[
            {"date_or_window": "2026-12-16", "event": "UK CPI release", "impact": "high"}
        ],
        model_name="Ternary-Bonsai-2.5-27B",
        analyzed_ts=1796600000.0,
    )

    # Before 2026-12-17T12:00:00Z -> cache hit without re-analysis
    hit = get_cached_catalyst_analysis(db_path, "0xboe", now=1797400000.0)
    assert hit is not None
    assert hit["regime"] == "scheduled_event"
    assert hit["next_event_utc"] == "2026-12-17T12:00:00Z"
    assert hit["model_name"] == "Ternary-Bonsai-2.5-27B"
    assert hit["intermediate_swing_risks"][0]["event"] == "UK CPI release"

    # Past 2026-12-17T12:00:00Z (1797508800) -> expires automatically for fresh lookup
    assert get_cached_catalyst_analysis(db_path, "0xboe", now=1797508801.0) is None
    assert get_cached_catalyst_analysis(db_path, "0xmissing", now=1797400000.0) is None
