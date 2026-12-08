"""Tests for catalyst factuality, quote grounding, and bounded verification gates."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from polymarketbot.strategy.reward.catalyst_guard import (
    CATALYST_JSON_SCHEMA,
    collect_observed_evidence,
    collect_observed_urls,
    needs_swing_risk_followup,
    sanitize_catalyst_analysis,
)


def test_catalyst_guard_drops_unverified_urls_past_swings_and_fixes_est_timezone():
    now = datetime(2026, 12, 8, 17, 0, 0, tzinfo=UTC)
    trace = [
        {"tool": "web_search", "args": {"query": "FOMC Dec 2026"}},
        {"tool": "fetch_page", "args": {"url": "https://www.federalreserve.gov/newsevents/2026-december.htm"}},
    ]
    tool_outputs = [
        json.dumps([
            {
                "title": "Fed Dec 2026",
                "url": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
                "snippet": "FOMC decision on December 9, 2026 at 2:00 p.m. ET (press conference 2:30 p.m. ET).",
            }
        ])
    ]
    observed = collect_observed_urls(trace, tool_outputs)
    raw = {
        "regime": "scheduled_event",
        "next_event_utc": "2026-12-09T18:00:00Z",
        "intermediate_swing_risks": [
            {"date_or_window": "Dec 4, 2026", "event": "Past NFP release", "impact": "high"},
            {"date_or_window": "Oct 2026", "event": "Past midterm confusion", "impact": "medium"},
            {"date_or_window": "2026-12-09T19:30:00Z", "event": "Fed Chair press conference", "impact": "high"},
        ],
        "evidence_sources": [
            "https://www.federalreserve.gov/newsevents/2026-december.htm",
            "https://en.wikipedia.org/wiki/Fabricated_Page",
        ],
    }

    cleaned, report = sanitize_catalyst_analysis(
        raw, now_utc=now, observed_urls=observed, tool_outputs=tool_outputs
    )
    assert cleaned["next_event_utc"] == "2026-12-09T19:00:00Z"
    assert report["timezone_correction"] is not None
    assert cleaned["evidence_sources"] == ["https://www.federalreserve.gov/newsevents/2026-december.htm"]
    assert report["dropped_unverified_sources"] == ["https://en.wikipedia.org/wiki/Fabricated_Page"]
    assert len(cleaned["intermediate_swing_risks"]) == 1
    assert cleaned["intermediate_swing_risks"][0]["event"] == "Fed Chair press conference"
    assert len(report["dropped_past_swings"]) == 2


def test_catalyst_guard_rejects_stale_next_event_and_flags_empty_swings():
    now = datetime(2026, 12, 8, 17, 0, 0, tzinfo=UTC)
    cleaned, report = sanitize_catalyst_analysis(
        {
            "regime": "scheduled_event",
            "next_event_utc": "2026-10-15T00:00:00Z",
            "intermediate_swing_risks": [],
            "evidence_sources": [],
        },
        now_utc=now,
    )
    assert cleaned["next_event_utc"] is None
    assert report["stale_past_next_event"] is True
    assert needs_swing_risk_followup(cleaned) is True
    assert needs_swing_risk_followup({"regime": "unscheduled_hazard", "intermediate_swing_risks": []}) is False


def test_quote_grounding_gate_fails_closed_on_ungrounded_claims_and_accepts_verbatim():
    now = datetime(2026, 12, 8, 17, 0, 0, tzinfo=UTC)
    trace = [
        {"tool": "fetch_page", "args": {"url": "https://investors.generalmills.com/q2-2027"}},
    ]
    tool_outputs = [
        json.dumps({
            "engine": "scrapling_fast",
            "success": True,
            "content": "General Mills to Webcast Fiscal 2027 Second-Quarter Earnings Results on December 17, 2026 at 9:00 a.m. ET.",
        })
    ]
    obs_urls, _, _ = collect_observed_evidence(trace, tool_outputs)
    assert "regime" in CATALYST_JSON_SCHEMA["required"]

    # Fabricated quote / mismatched date fails closed cleanly
    bad_payload = {
        "regime": "scheduled_event",
        "event_status": "confirmed",
        "next_event_utc": "2026-12-17T14:00:00Z",
        "next_event_quote": "General Mills reports Q2 results on October 15, 2026.",
        "next_event_url": "https://investors.generalmills.com/q2-2027",
        "intermediate_swing_risks": [
            {
                "date_or_window": "2026-12-16",
                "event": "Invented hallucination swing",
                "impact": "high",
                "quote": "CoreWeave announces bankruptcy in September",
                "source_url": "https://investors.generalmills.com/q2-2027",
            }
        ],
        "recommended_pre_event_exit_minutes": 30,
        "confidence": 0.9,
        "evidence_sources": ["https://investors.generalmills.com/q2-2027"],
    }
    cleaned_bad, rep_bad = sanitize_catalyst_analysis(
        bad_payload,
        now_utc=now,
        observed_urls=obs_urls,
        tool_trace=trace,
        tool_outputs=tool_outputs,
        enforce_quote_grounding=True,
        fail_closed=True,
    )
    assert cleaned_bad["next_event_utc"] is None
    assert cleaned_bad["event_status"] == "ambiguous"
    assert rep_bad["ungrounded_next_event"] is True
    assert len(rep_bad["dropped_ungrounded_swings"]) == 1

    # Verbatim quote + matching URL + UTC math passes cleanly
    good_payload = {
        "regime": "scheduled_event",
        "event_status": "confirmed",
        "next_event_utc": "2026-12-17T13:00:00Z",
        "next_event_quote": "Fiscal 2027 Second-Quarter Earnings Results on December 17, 2026 at 9:00 a.m. ET.",
        "next_event_url": "https://investors.generalmills.com/q2-2027",
        "intermediate_swing_risks": [],
        "recommended_pre_event_exit_minutes": 30,
        "confidence": 0.95,
        "evidence_sources": ["https://investors.generalmills.com/q2-2027"],
    }
    cleaned_good, rep_good = sanitize_catalyst_analysis(
        good_payload,
        now_utc=now,
        observed_urls=obs_urls,
        tool_trace=trace,
        tool_outputs=tool_outputs,
        enforce_quote_grounding=True,
        fail_closed=True,
    )
    assert cleaned_good["next_event_utc"] == "2026-12-17T14:00:00Z"
    assert rep_good["ungrounded_next_event"] is False
    assert rep_good["repair_reasons"] == []


def test_timezone_check_ignores_unrelated_same_day_calendar_times():
    """Unrelated 12:00 ET item on economic calendar must not override confirmed 2:00 PM ET FOMC."""
    now = datetime(2026, 12, 8, 17, 0, 0, tzinfo=UTC)
    trace = [
        {"tool": "fetch_page", "args": {"url": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"}},
        {"tool": "fetch_page", "args": {"url": "https://fedratecalc.com/us-economic-calendar/"}},
    ]
    tool_outputs = [
        json.dumps({"content": "The Federal Reserve announces its decision on Wednesday, December 9, 2026 at 2:00 PM ET."}),
        json.dumps({"content": "December 9, 2026: 12:00 ET EIA Short-Term Energy Outlook."}),
    ]
    obs_urls, _, _ = collect_observed_evidence(trace, tool_outputs)
    payload = {
        "regime": "scheduled_event",
        "event_status": "confirmed",
        "next_event_utc": "2026-12-09T19:00:00Z",
        "next_event_quote": "The Federal Reserve announces its decision on Wednesday, December 9, 2026 at 2:00 PM ET.",
        "next_event_url": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
        "intermediate_swing_risks": [],
        "recommended_pre_event_exit_minutes": 30,
        "confidence": 0.95,
        "evidence_sources": ["https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"],
    }
    cleaned, rep = sanitize_catalyst_analysis(
        payload,
        now_utc=now,
        observed_urls=obs_urls,
        tool_trace=trace,
        tool_outputs=tool_outputs,
        enforce_quote_grounding=True,
        fail_closed=True,
    )
    assert cleaned["next_event_utc"] == "2026-12-09T19:00:00Z"
    assert rep["timezone_correction"] is None


def test_timezone_check_resolves_central_time_winter_cst():
    """Handles '8 a.m. CT' in December cleanly as 14:00:00Z (UTC-6)."""
    now = datetime(2026, 12, 8, 17, 0, 0, tzinfo=UTC)
    trace = [
        {"tool": "fetch_page", "args": {"url": "https://investors.generalmills.com/q2"}},
    ]
    tool_outputs = [
        json.dumps({"content": "Results on December 17, 2026 followed by a webcast at 8 a.m. CT."}),
    ]
    obs_urls, _, _ = collect_observed_evidence(trace, tool_outputs)
    payload = {
        "regime": "scheduled_event",
        "event_status": "confirmed",
        "next_event_utc": "2026-12-17T13:00:00Z",
        "next_event_quote": "Results on December 17, 2026 followed by a webcast at 8 a.m. CT.",
        "next_event_url": "https://investors.generalmills.com/q2",
        "intermediate_swing_risks": [],
        "recommended_pre_event_exit_minutes": 30,
        "confidence": 0.95,
        "evidence_sources": ["https://investors.generalmills.com/q2"],
    }
    cleaned, rep = sanitize_catalyst_analysis(
        payload,
        now_utc=now,
        observed_urls=obs_urls,
        tool_trace=trace,
        tool_outputs=tool_outputs,
        enforce_quote_grounding=True,
        fail_closed=True,
    )
    assert cleaned["next_event_utc"] == "2026-12-17T14:00:00Z"
    assert rep["timezone_correction"] is not None


def test_optimistic_entry_filters_imminent_cached_and_backfills_uncached_in_4_slots(tmp_path):
    """Cached pre-event candidates are excluded; uncached enter optimistically and backfill async."""
    import asyncio
    from types import SimpleNamespace

    from polymarketbot.live.store import get_cached_catalyst_analysis, save_catalyst_analysis_to_db
    from polymarketbot.live.supervisor.switch import (
        _active_catalyst_exit_reason,
        _enqueue_missing_catalysts,
        filter_candidates_optimistic_catalyst,
    )
    from polymarketbot.strategy.reward.catalyst_researcher import CatalystQueueCoordinator

    db_path = tmp_path / "live_catalyst.db"
    now = 1796750000.0  # reference epoch
    imminent_iso = datetime.fromtimestamp(now + 15 * 60, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    distant_iso = datetime.fromtimestamp(now + 48 * 3600, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Pre-seed SQLite: imminent event (exit_mins=30, 15m left -> EXCLUDE) and safe event (48h left -> KEEP)
    save_catalyst_analysis_to_db(
        db_path,
        "0ximminent",
        question="Fed decision in 15 minutes?",
        regime="scheduled_event",
        next_event_utc=imminent_iso,
        summary={"recommended_pre_event_exit_minutes": 30, "event_status": "confirmed"},
        analyzed_ts=now - 60,
    )
    save_catalyst_analysis_to_db(
        db_path,
        "0xsafe",
        question="Distant scheduled decision?",
        regime="scheduled_event",
        next_event_utc=distant_iso,
        summary={"recommended_pre_event_exit_minutes": 30, "event_status": "confirmed"},
        analyzed_ts=now - 60,
    )

    seen_slots: list[tuple[str, int]] = []

    async def _run():
        completed: list[str] = []

        async def _fake_analyzer(cid: str, q: str, slot_id: int):
            seen_slots.append((cid, slot_id))
            await asyncio.sleep(0.01)
            return {
                "regime": "scheduled_event",
                "event_status": "confirmed",
                "next_event_utc": imminent_iso if cid == "0xuncached_trap" else distant_iso,
                "recommended_pre_event_exit_minutes": 30,
                "confidence": 0.9,
            }

        ctx = SimpleNamespace(
            catalyst_db_path=str(db_path),
            catalyst_coordinator=None,
            budget_rebalance_needed=False,
        )
        coord = CatalystQueueCoordinator(
            db_path=db_path,
            max_slots=4,
            analyzer_fn=_fake_analyzer,
            on_complete=lambda cid, _a: completed.append(cid),
        )
        ctx.catalyst_coordinator = coord

        candidates = [
            {"condition_id": "0ximminent", "question": "Fed decision in 15 minutes?"},
            {"condition_id": "0xsafe", "question": "Distant scheduled decision?"},
            {"condition_id": "0xuncached_trap", "question": "Cold market actually inside 15m window?"},
            {"condition_id": "0xuncached_ok", "question": "Cold safe market?"},
        ]
        kept, missing = filter_candidates_optimistic_catalyst(ctx, candidates, now=now)
        # Imminent cached filtered out; safe cached + uncached (optimistic entry) kept
        kept_ids = [c["condition_id"] for c in kept]
        assert kept_ids == ["0xsafe", "0xuncached_trap", "0xuncached_ok"]
        assert dict(missing) == {
            "0xuncached_trap": "Cold market actually inside 15m window?",
            "0xuncached_ok": "Cold safe market?",
        }
        # Optimistic active check catches imminent active slot immediately
        assert _active_catalyst_exit_reason(ctx, "0ximminent", now) is not None
        assert _active_catalyst_exit_reason(ctx, "0xsafe", now) is None

        _enqueue_missing_catalysts(ctx, missing, now)
        await coord.wait_idle(timeout=3.0)
        await coord.shutdown()
        assert set(completed) == {"0xuncached_trap", "0xuncached_ok"}
        # Backfilled entries now live in SQLite cache and trigger active pre-event exit
        assert get_cached_catalyst_analysis(db_path, "0xuncached_trap", now=now) is not None
        assert _active_catalyst_exit_reason(ctx, "0xuncached_trap", now) is not None
        assert _active_catalyst_exit_reason(ctx, "0xuncached_ok", now) is None
        assert len({cid for cid, _sid in seen_slots}) == 2

    asyncio.run(_run())


def test_compact_evidence_prioritizes_current_and_next_year_and_imminent_swing_skip() -> None:
    from polymarketbot.strategy.reward.catalyst_guard import (
        compact_evidence_text,
        needs_swing_risk_followup,
    )

    lead = "Federal Reserve FOMC Calendar Overview. " * 25
    old_rows = "\n".join(
        f"2023 FOMC meeting historical archive statement month January {i} release details."
        for i in range(60)
    )
    current_row = "2026 FOMC meeting statement release on December 9, 2026 at 2:00 PM ET."
    compacted = compact_evidence_text(
        f"{lead}\n{old_rows}\n{current_row}",
        max_chars=1200,
        current_year=2026,
    )
    assert "December 9, 2026 at 2:00 PM ET" in compacted
    assert len(compacted) <= 1200

    now = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
    assert (
        needs_swing_risk_followup(
            {
                "regime": "scheduled_event",
                "event_status": "confirmed",
                "next_event_utc": "2026-12-09T19:00:00Z",
                "intermediate_swing_risks": [],
            },
            now_utc=now,
        )
        is False
    )
    assert (
        needs_swing_risk_followup(
            {
                "regime": "scheduled_event",
                "event_status": "confirmed",
                "next_event_utc": "2027-03-03T00:00:00Z",
                "intermediate_swing_risks": [],
            },
            now_utc=now,
        )
        is True
    )


def test_dynamic_marginal_opportunity_queue_orders_and_reprioritizes(tmp_path) -> None:
    import asyncio
    from types import SimpleNamespace
    from polymarketbot.live.supervisor.switch import (
        _enqueue_missing_catalysts,
        filter_candidates_optimistic_catalyst,
    )
    from polymarketbot.strategy.reward.catalyst_researcher import CatalystQueueCoordinator

    now = 1797400000.0
    processed_order: list[str] = []

    async def _run() -> None:
        db_path = tmp_path / "marg.db"
        # Option A already has $60 invested -> marginal yield at $60 < uninvested Option B at $0
        slot_a = SimpleNamespace(
            condition_id="0xoptA",
            allocated_capital_usd=60.0,
            draining=False,
            market_halt_done=False,
        )
        ctx = SimpleNamespace(
            catalyst_db_path=str(db_path),
            slots=[slot_a],
            switcher=None,
            switch_excluded_conditions=set(),
            marginal_opportunities=[],
            last_marginal_list_ts=0.0,
        )
        cand_a = {
            "condition_id": "0xoptA",
            "question": "Option A already funded?",
            "daily_pool": 100.0,
            "competing_score": 20.0,
            "max_spread": 4.0,
            "spread_offset_cents": 1.0,
        }
        cand_b = {
            "condition_id": "0xoptB",
            "question": "Option B zero invested?",
            "daily_pool": 100.0,
            "competing_score": 25.0,
            "max_spread": 4.0,
            "spread_offset_cents": 1.0,
        }
        cand_c = {
            "condition_id": "0xoptC",
            "question": "Option C lower pool?",
            "daily_pool": 20.0,
            "competing_score": 50.0,
            "max_spread": 4.0,
            "spread_offset_cents": 1.0,
        }
        kept, missing = filter_candidates_optimistic_catalyst(
            ctx, [cand_a, cand_b, cand_c], now=now
        )
        # Option B (uninvested) must outrank Option A ($60 invested) on marginal yield!
        assert [c["condition_id"] for c in kept] == ["0xoptB", "0xoptA", "0xoptC"]
        assert [row["condition_id"] for row in ctx.marginal_opportunities] == [
            "0xoptB",
            "0xoptA",
            "0xoptC",
        ]
        assert ctx.marginal_opportunities[1]["current_invested_usd"] == 60.0
        assert missing[0][0] == "0xoptB"

        async def _fake_analyzer(cid: str, _q: str, _slot: int) -> dict[str, Any]:
            processed_order.append(cid)
            await asyncio.sleep(0.01)
            return {
                "regime": "slow_burn",
                "event_status": "unscheduled",
                "next_event_utc": None,
                "next_event_quote": None,
                "next_event_url": None,
                "intermediate_swing_risks": [],
                "recommended_pre_event_exit_minutes": 0,
                "confidence": 0.9,
                "evidence_sources": [],
            }

        coord = CatalystQueueCoordinator(
            db_path=db_path,
            max_slots=1,
            analyzer_fn=_fake_analyzer,
        )
        ctx.catalyst_coordinator = coord
        _enqueue_missing_catalysts(ctx, missing, now, replace_pending=True)
        await coord.wait_idle(timeout=3.0)
        await coord.shutdown()
        assert processed_order == ["0xoptB", "0xoptA", "0xoptC"]

    asyncio.run(_run())


def test_gpu_auto_slot_selector_drops_to_2_slots_when_gpu_shared(tmp_path, monkeypatch) -> None:
    from polymarketbot.strategy.reward.catalyst_guard import select_slots_from_gpu_state
    from polymarketbot.strategy.reward.catalyst_researcher import CatalystQueueCoordinator

    assert select_slots_from_gpu_state(
        mem_used_mb=0, mem_free_mb=11995, gpu_util_pct=0, temp_c=46, compute_apps=[]
    ) == (4, 65536, "gpu_idle_clear")
    assert select_slots_from_gpu_state(
        mem_used_mb=9548, mem_free_mb=2400, gpu_util_pct=90, temp_c=70, compute_apps=["llama-server.exe"]
    ) == (4, 65536, "gpu_idle_clear")
    assert select_slots_from_gpu_state(
        mem_used_mb=1553, mem_free_mb=10443, gpu_util_pct=25, temp_c=86, compute_apps=["Melvor2.exe"]
    )[0] == 2
    assert select_slots_from_gpu_state(
        mem_used_mb=1100, mem_free_mb=10800, gpu_util_pct=5, temp_c=55, compute_apps=[]
    )[0] == 2
    assert select_slots_from_gpu_state(
        mem_used_mb=0, mem_free_mb=11995, gpu_util_pct=0, temp_c=79, compute_apps=[]
    )[0] == 2

    monkeypatch.delenv("POLYMARKET_CATALYST_SLOTS", raising=False)
    monkeypatch.setattr(
        "polymarketbot.strategy.reward.catalyst_researcher.detect_gpu_slot_budget",
        lambda: (4, 65536, "gpu_idle_clear"),
    )
    c4 = CatalystQueueCoordinator(db_path=tmp_path / "c4.db")
    assert c4.max_slots == 4

    monkeypatch.setattr(
        "polymarketbot.strategy.reward.catalyst_researcher.detect_gpu_slot_budget",
        lambda: (2, 49152, "competing_gpu_apps=Melvor2.exe"),
    )
    c2 = CatalystQueueCoordinator(db_path=tmp_path / "c2.db")
    assert c2.max_slots == 2


def test_paper_catalyst_bridge_lifecycle_and_pre_event_exclusion(tmp_path) -> None:
    import time as _time
    from datetime import UTC, datetime, timedelta

    from polymarketbot.fees import FeeSchedule
    from polymarketbot.live.store import get_cached_catalyst_analysis, save_catalyst_analysis_to_db
    from polymarketbot.paper.engine import PaperEngine
    from polymarketbot.paper.pillars.reward_runner import run_reward
    from polymarketbot.strategy.latency import RttProbe
    from polymarketbot.strategy.reward.catalyst_researcher import (
        CatalystQueueCoordinator,
        CatalystResearchThreadBridge,
    )
    from polymarketbot.strategy.venue.reads import Market

    db_path = tmp_path / "paper_cat.db"
    server_events: list[str] = []
    analyzed_cids: list[str] = []

    class _FakeServer:
        slots = 4

        def __init__(self, **_kw):
            pass

        def ensure_running(self) -> bool:
            server_events.append("started")
            return True

        def stop(self) -> None:
            server_events.append("stopped")

    async def _fake_analyzer(cid: str, question: str, _slot: int) -> dict:
        analyzed_cids.append(cid)
        return {
            "condition_id": cid,
            "question": question,
            "regime": "slow_burn",
            "event_status": "none",
            "next_event_utc": None,
            "recommended_pre_event_exit_minutes": 0,
            "intermediate_swing_risks": [],
            "confidence": 0.9,
            "sources": [],
            "rationale": "slow burn market",
        }

    bridge = CatalystResearchThreadBridge(
        db_path=db_path,
        start_server=True,
        server_factory=_FakeServer,
        coordinator_factory=lambda **kw: CatalystQueueCoordinator(analyzer_fn=_fake_analyzer, **kw),
    )

    class _StubProbe(RttProbe):
        def __init__(self):
            pass

        def p50(self):
            return 0.05

        def measure(self):
            return 0.05

    class _NoopFeed:
        last_ok_ts = _time.time()

        def books(self, _tokens):
            pass

        def snapshot(self, max_age=30.0):
            return {}

    now = _time.time()
    imminent_iso = (datetime.fromtimestamp(now, UTC) + timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
    save_catalyst_analysis_to_db(
        db_path,
        "0xexit_soon",
        question="Imminent decision?",
        regime="scheduled_event",
        next_event_utc=imminent_iso,
        intermediate_swing_risks=[],
        summary={"event_status": "confirmed", "recommended_pre_event_exit_minutes": 30},
        analyzed_ts=now,
    )

    eng = PaperEngine(
        {"RewardHarvester": 500.0},
        http=None,
        gamma=None,
        feed=_NoopFeed(),
        rtt=_StubProbe(),
        db_path=str(db_path),
        catalyst_bridge=bridge,
    )
    mkt_exit = Market(
        condition_id="0xexit_soon",
        question="Imminent decision?",
        outcomes=("Yes", "No"),
        token_ids=("y1", "n1"),
        tick=0.01,
        min_order=5.0,
        daily_reward=100.0,
        reward_max_spread_cents=5.0,
        reward_min_size=20.0,
        fee_schedule=FeeSchedule.zero(),
        neg_risk=False,
        closed=False,
        uma_status="open",
    )
    mkt_uncached = Market(
        condition_id="0xuncached_ok",
        question="Slow burn election?",
        outcomes=("Yes", "No"),
        token_ids=("y2", "n2"),
        tick=0.01,
        min_order=5.0,
        daily_reward=50.0,
        reward_max_spread_cents=5.0,
        reward_min_size=20.0,
        fee_schedule=FeeSchedule.zero(),
        neg_risk=False,
        closed=False,
        uma_status="open",
    )
    eng.markets = [mkt_exit, mkt_uncached]
    eng.by_condition = {m.condition_id: m for m in eng.markets}
    books = {
        "y1": {"bids": [{"price": "0.49", "size": "100"}], "asks": [{"price": "0.51", "size": "100"}]},
        "n1": {"bids": [{"price": "0.49", "size": "100"}], "asks": [{"price": "0.51", "size": "100"}]},
        "y2": {"bids": [{"price": "0.49", "size": "100"}], "asks": [{"price": "0.51", "size": "100"}]},
        "n2": {"bids": [{"price": "0.49", "size": "100"}], "asks": [{"price": "0.51", "size": "100"}]},
    }

    bridge.start()
    try:
        run_reward(eng, books, [])
        deadline = _time.monotonic() + 3.0
        while _time.monotonic() < deadline and "0xuncached_ok" not in analyzed_cids:
            _time.sleep(0.05)
        # Only uncached market could be queued for quotes (pre-event market excluded)
        assert not ({"reward_quote"} & {a.kind for a in eng.actions._pending if a.payload["token_id"] in ("y1", "n1")})
        assert "0xuncached_ok" in analyzed_cids
        assert "0xexit_soon" not in analyzed_cids
        cached_ok = get_cached_catalyst_analysis(db_path, "0xuncached_ok", now=now + 1.0)
        assert cached_ok is not None and cached_ok["regime"] == "slow_burn"
    finally:
        bridge.stop()
        eng.ledger.close()

    assert server_events == ["started", "stopped"]
