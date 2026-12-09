"""Deterministic capacity/queueing tests for the catalyst researcher (no model, no network).

The stub analyzer sleeps a fixed latency, so time-to-clear is a pure function of
``pending / slots * latency`` and the assertions stay deterministic on a busy CI box.
"""

from __future__ import annotations

import asyncio
import math
from itertools import pairwise
import sqlite3
import time
from typing import Any

import pytest

from polymarketbot.live.store import (
    DEFAULT_CATALYST_CACHE_DB,
    catalyst_cache_stats,
    default_catalyst_cache_path,
    get_cached_catalyst_analyses_bulk,
    reset_run_journal,
    resolve_catalyst_db_path,
    save_catalyst_analysis_to_db,
    seed_catalyst_cache,
)
from polymarketbot.strategy.reward.catalyst_researcher import (
    _MEASURED_MARKET_ANALYSIS_SECONDS,
    CatalystQueueCoordinator,
    build_bonsai_server_command,
    catalyst_prompt_version,
)


def _markets(n: int, *, prefix: str = "0xm") -> list[tuple[str, str, float]]:
    return [(f"{prefix}{i:04d}", f"Market question {i}?", float(n - i)) for i in range(n)]


def _analysis_payload() -> dict[str, Any]:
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


def _slow_analyzer(latency_s: float, seen: list[str] | None = None):
    async def _analyze(cid: str, _question: str, _slot: int) -> dict[str, Any]:
        if seen is not None:
            seen.append(cid)
        await asyncio.sleep(latency_s)
        return _analysis_payload()

    return _analyze


def _blocked_analyzer(release: asyncio.Event):
    async def _analyze(cid: str, _question: str, _slot: int) -> dict[str, Any]:
        await release.wait()
        return _analysis_payload()

    return _analyze


def test_time_to_clear_scales_with_pending_over_slots_and_quoting_never_awaits(tmp_path) -> None:
    """200 markets / 4 slots must clear in ~pending/slots*latency while quotes keep ticking."""
    # 50 ms/market mirrors the shape of the measured ~75 s analysis while keeping the test
    # instant; the per-market SQLite commit (~2 ms) stays below 5% of each sample.
    latency = 0.05
    pending_n = 200
    slots = 4
    expected_s = pending_n * latency / slots
    ticks: list[float] = []
    eta_samples: list[float] = []

    async def _run() -> float:
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "capacity.db",
            max_slots=slots,
            analyzer_fn=_slow_analyzer(latency),
            market_timeout_seconds=30.0,
        )
        targets = _markets(pending_n)

        started = time.monotonic()
        added = coord.enqueue(targets)
        enqueue_s = time.monotonic() - started
        assert added == pending_n
        # The enqueue path is bookkeeping only: it must return far faster than one analysis.
        assert enqueue_s < latency, f"enqueue blocked for {enqueue_s:.3f}s"

        while coord.stats_snapshot()["pending"] or coord.stats_snapshot()["in_flight"]:
            snap = coord.stats_snapshot()
            # Only once a live sample exists does the ETA claim to be measured; before that
            # it is projected from the pre-sample measured basis (a distinct quantity).
            if snap["mean_latency_s"] is not None:
                eta_samples.append(snap["eta_seconds"])
            # Emulate a quoting tick that re-triages the same universe mid-drain.
            tick_started = time.monotonic()
            coord.enqueue(targets)
            ticks.append(time.monotonic() - tick_started)
            await asyncio.sleep(0.005)
        await coord.wait_idle(timeout=30.0)
        elapsed = time.monotonic() - started
        snap = coord.stats_snapshot()
        assert snap["analysed"] == pending_n
        assert snap["timeouts"] == 0
        # Re-triage ticks during the drain find the completed rows in the versioned cache.
        assert snap["cache_hits"] > 0
        await coord.shutdown()
        return elapsed

    elapsed = asyncio.run(_run())
    assert ticks, "quoting ticks must have run while analyses were in flight"
    assert max(ticks) < latency, f"quoting tick blocked for {max(ticks):.3f}s"
    # Wall clock tracks pending/slots*latency with room for scheduler jitter.
    assert elapsed == pytest.approx(expected_s, rel=0.6), (
        f"time-to-clear {elapsed:.2f}s vs predicted {expected_s:.2f}s"
    )
    # The projected ETA is derived from measured latency and must track the same quantity.
    assert eta_samples
    assert min(eta_samples) <= expected_s
    assert max(eta_samples) <= expected_s * 2.5


def test_clear_time_ratio_matches_slot_ratio(tmp_path) -> None:
    """Doubling concurrency must halve time-to-clear for the same measured latency."""
    latency = 0.05
    pending_n = 16
    expected = pending_n * latency

    async def _measure(slots: int) -> float:
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / f"ratio_{slots}.db",
            max_slots=slots,
            analyzer_fn=_slow_analyzer(latency),
            market_timeout_seconds=30.0,
        )
        started = time.monotonic()
        coord.enqueue(_markets(pending_n))
        await coord.wait_idle(timeout=30.0)
        elapsed = time.monotonic() - started
        await coord.shutdown()
        return elapsed

    async def _run() -> tuple[float, float]:
        return await _measure(1), await _measure(4)

    serial, parallel = asyncio.run(_run())
    assert serial == pytest.approx(expected, rel=0.4)
    assert parallel == pytest.approx(expected / 4.0, rel=0.6)
    assert serial / parallel >= 2.5, f"slot scaling broken: {serial:.2f}s vs {parallel:.2f}s"


def test_pending_cap_keeps_highest_priority_and_counts_drops(tmp_path) -> None:
    """An unbounded backlog is trimmed to the cap, highest marginal opportunity first."""
    order: list[str] = []

    async def _run() -> None:
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "cap.db",
            max_slots=2,
            max_pending=10,
            analyzer_fn=_slow_analyzer(0.001, order),
            market_timeout_seconds=30.0,
        )
        added = coord.enqueue(_markets(25))
        snap = coord.stats_snapshot()
        assert added == 25
        assert snap["pending"] == 10
        assert snap["pending_cap"] == 10
        assert snap["dropped"] == 15
        await coord.wait_idle(timeout=10.0)
        await coord.shutdown()

    asyncio.run(_run())
    # Priorities are n-1..0, so the retained ten are the first ten markets.
    assert sorted(order) == [f"0xm{i:04d}" for i in range(10)]


def test_per_market_timeout_releases_the_slot(tmp_path) -> None:
    """A stuck analysis must be abandoned so it cannot pin a slot forever."""

    async def _stuck(_cid: str, _q: str, _slot: int) -> dict[str, Any] | None:
        await asyncio.sleep(30.0)
        return None

    async def _run() -> tuple[float, dict[str, Any]]:
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "timeout.db",
            max_slots=1,
            analyzer_fn=_stuck,
            market_timeout_seconds=0.05,
        )
        started = time.monotonic()
        coord.enqueue(_markets(1))
        await coord.wait_idle(timeout=5.0)
        elapsed = time.monotonic() - started
        snap = coord.stats_snapshot()
        await coord.shutdown()
        return elapsed, snap

    elapsed, snap = asyncio.run(_run())
    assert elapsed < 2.0
    assert snap["timeouts"] == 1
    assert snap["failed"] == 1
    assert snap["pending"] == 0 and snap["in_flight"] == 0


def test_cache_key_is_model_and_prompt_version(tmp_path) -> None:
    """Only rows written by the same model and prompt/schema version are reusable."""
    db_path = tmp_path / "key.db"
    now = 1_800_000_000.0
    save_catalyst_analysis_to_db(
        db_path,
        "0xcached",
        question="Cached market?",
        regime="slow_burn",
        model_name="bonsai-2.5-27b",
        prompt_version="v1",
        analyzed_ts=now - 10.0,
        valid_until_ts=now + 600.0,
    )
    same = get_cached_catalyst_analyses_bulk(
        db_path, ["0xcached"], now=now, model_name="bonsai-2.5-27b", prompt_version="v1"
    )
    assert set(same) == {"0xcached"}
    assert same["0xcached"]["prompt_version"] == "v1"
    # Prompt/schema edit or model swap invalidates cross-run reuse.
    assert (
        get_cached_catalyst_analyses_bulk(
            db_path, ["0xcached"], now=now, model_name="bonsai-2.5-27b", prompt_version="v2"
        )
        == {}
    )
    assert (
        get_cached_catalyst_analyses_bulk(
            db_path, ["0xcached"], now=now, model_name="other-model", prompt_version="v1"
        )
        == {}
    )
    # Unversioned readers (risk gating) still see the row.
    assert set(get_cached_catalyst_analyses_bulk(db_path, ["0xcached"], now=now)) == {"0xcached"}


def test_enqueue_reuses_same_version_cache_and_reanalyses_on_question_change(tmp_path) -> None:
    """A reworded/re-resolved question must not inherit the stale analysis."""
    analysed: list[str] = []

    async def _run() -> tuple[int, int, int]:
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "reuse.db",
            max_slots=1,
            analyzer_fn=_slow_analyzer(0.001, analysed),
            market_timeout_seconds=30.0,
        )
        # Start first so the warm-cache seed sees the empty cache, not the row saved below.
        coord.start()
        now = time.time()
        save_catalyst_analysis_to_db(
            coord.db_path,
            "0xreuse",
            question="Original question?",
            regime="slow_burn",
            model_name=coord.model_name,
            prompt_version=coord.prompt_version,
            analyzed_ts=now - 5.0,
            valid_until_ts=now + 3600.0,
        )
        # Same question -> cache hit, no work queued.
        hits_before = coord.stats_snapshot()["cache_hits"]
        added_same = coord.enqueue([("0xreuse", "Original question?", 1.0)])
        assert added_same == 0
        assert coord.stats_snapshot()["cache_hits"] == hits_before + 1
        # Reworded question -> invalidated and re-analysed.
        added_changed = coord.enqueue([("0xreuse", "Re-resolved question?", 1.0)])
        assert added_changed == 1
        await coord.wait_idle(timeout=10.0)
        snap = coord.stats_snapshot()
        await coord.shutdown()
        return added_same, added_changed, snap["analysed"]

    added_same, added_changed, analysed_count = asyncio.run(_run())
    assert (added_same, added_changed, analysed_count) == (0, 1, 1)
    assert analysed == ["0xreuse"]


def test_slot_budget_is_derived_from_server_measurements(monkeypatch) -> None:
    """The concurrency cap comes from the server's own /props + /metrics, not the GPU name."""
    import json

    import polymarketbot.strategy.reward.catalyst_guard as guard

    payloads = {
        "props": json.dumps(
            {"total_slots": 4, "default_generation_settings": {"n_ctx": 130000}}
        ),
        "metrics": (
            "# HELP llamacpp:kv_cache_usage_ratio usage\n"
            "llamacpp:kv_cache_usage_ratio 0.12\n"
            "llamacpp:predicted_tokens_seconds 41.5\n"
            "llamacpp:prompt_tokens_seconds 512.0\n"
        ),
    }
    monkeypatch.setattr(
        guard, "_http_get_text", lambda url, timeout_s: payloads[url.rsplit("/", 1)[-1]]
    )
    slots, ctx, reason = guard.probe_server_slot_budget("http://127.0.0.1:2207")
    # /props n_ctx is the shared -c pool under --kv-unified, never a per-slot figure.
    assert (slots, ctx) == (4, 130_000)
    assert "measured_slots=4" in reason and "ctx_total=130000" in reason
    assert "ctx_per_slot" not in reason and "gen_tps=41.5" in reason

    # KV cache nearly exhausted -> halve concurrency so each slot keeps usable context.
    payloads["metrics"] = "llamacpp:kv_cache_usage_ratio 0.99\nllamacpp:predicted_tokens_seconds 9.0\n"
    slots, ctx, reason = guard.probe_server_slot_budget("http://127.0.0.1:2207")
    assert (slots, ctx) == (2, 130_000)
    assert "kv_cache_saturated" in reason

    # Unreachable server -> None so the caller keeps the heuristic fallback.
    def _boom(_url: str, _timeout: float) -> str:
        raise OSError("connection refused")

    monkeypatch.setattr(guard, "_http_get_text", _boom)
    assert guard.probe_server_slot_budget("http://127.0.0.1:2207") is None


def test_second_run_reuses_cross_run_cache_without_model_work(tmp_path) -> None:
    """A fresh coordinator on the same DB must serve every market from the versioned cache."""
    db_path = tmp_path / "cross_run.db"
    n = 30

    async def _run_once(seen: list[str]) -> tuple[int, dict[str, Any]]:
        coord = CatalystQueueCoordinator(
            db_path=db_path,
            max_slots=4,
            analyzer_fn=_slow_analyzer(0.001, seen),
            market_timeout_seconds=30.0,
        )
        added = coord.enqueue(_markets(n))
        await coord.wait_idle(timeout=10.0)
        snap = coord.stats_snapshot()
        await coord.shutdown()
        return added, snap

    first_seen: list[str] = []
    asyncio.run(_run_once(first_seen))
    assert len(first_seen) == n

    second_seen: list[str] = []

    async def _run_second() -> tuple[int, dict[str, Any]]:
        return await _run_once(second_seen)

    added, snap = asyncio.run(_run_second())
    assert added == 0
    assert second_seen == []
    assert snap["analysed"] == 0
    assert snap["cache_hit_rate"] == 1.0


def test_t0_stats_report_basis_eta_and_pre_run_cache_hits(tmp_path) -> None:
    """Before any sample the ETA must come from the measured basis, and warm rows count as hits."""
    from loguru import logger

    db_path = tmp_path / "warm.db"
    model = "bonsai-2.5-27b"
    now = time.time()
    for i in range(3):
        save_catalyst_analysis_to_db(
            db_path,
            f"0xcached{i}",
            question=f"Cached {i}?",
            regime="slow_burn",
            model_name=model,
            prompt_version=catalyst_prompt_version(),
            analyzed_ts=now - 5.0,
            valid_until_ts=now + 3600.0,
        )

    async def _run() -> None:
        release = asyncio.Event()
        coord = CatalystQueueCoordinator(
            db_path=db_path,
            max_slots=4,
            analyzer_fn=_blocked_analyzer(release),
            market_timeout_seconds=30.0,
            stats_interval_seconds=1.0,
        )
        messages: list[str] = []
        sink = logger.add(lambda m: messages.append(str(m)), level="INFO")
        try:
            queued = coord.enqueue(_markets(8))
            assert queued == 8
            snap = coord.stats_snapshot()
        finally:
            logger.remove(sink)
        assert snap["mean_latency_s"] is None  # no analysis has completed yet
        assert snap["warm_cache_rows"] == 3
        assert snap["cache_hits"] >= 3
        assert snap["cache_hit_rate"] > 0.0, "pre-run cached rows must be counted as hits"
        # 8 queued on 4 slots at the measured basis: a finite projection, never n/a.
        assert snap["eta_seconds"] == pytest.approx(8 * _MEASURED_MARKET_ANALYSIS_SECONDS / 4.0)
        assert snap["eta_basis_s"] == pytest.approx(_MEASURED_MARKET_ANALYSIS_SECONDS)
        assert any("eta=" in m and "eta=n/a" not in m and "cache_hit=0%" not in m for m in messages), messages
        release.set()
        await coord.wait_idle(timeout=10.0)
        await coord.shutdown()

    asyncio.run(_run())


def test_backlog_is_capped_at_measured_capacity_with_finite_eta(tmp_path) -> None:
    """200 markets, 4 slots, measured 75 s: pending <= slots*horizon/75 and a finite ETA."""
    horizon_s = 3600.0
    latency_s = 75.0
    slots = 4
    pending_n = 200
    capacity = slots * round(horizon_s / latency_s)  # 192

    async def _run() -> None:
        release = asyncio.Event()
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "measured_capacity.db",
            max_slots=slots,
            analyzer_fn=_blocked_analyzer(release),
            market_timeout_seconds=30.0,
            queue_horizon_seconds=horizon_s,
        )
        coord.record_measured_latency(latency_s)
        coord.enqueue(_markets(pending_n))
        snap = coord.stats_snapshot()
        assert snap["pending_cap"] == capacity
        assert snap["pending"] <= capacity
        assert snap["pending"] == capacity
        assert snap["dropped"] == pending_n - capacity
        assert math.isfinite(snap["eta_seconds"])
        assert snap["eta_seconds"] == pytest.approx(capacity * latency_s / slots)
        assert snap["mean_latency_s"] == pytest.approx(latency_s)
        release.set()
        await coord.wait_idle(timeout=20.0)
        await coord.shutdown()

    asyncio.run(_run())


def test_fresh_run_reuses_the_shared_research_cache(tmp_path, monkeypatch) -> None:
    """``--fresh`` resets the trading journal only; the shared research cache is reused."""
    monkeypatch.setenv("POLYMARKET_CATALYST_DB", str(tmp_path / "catalyst_analyses.db"))
    journal = tmp_path / "paper_engine.db"
    cache = resolve_catalyst_db_path()
    assert cache == str(tmp_path / "catalyst_analyses.db")

    model = "bonsai-2.5-27b"
    now = time.time()
    for i in range(3):
        save_catalyst_analysis_to_db(
            journal,
            f"0xlegacy{i}",
            question=f"Legacy {i}?",
            regime="slow_burn",
            model_name=model,
            prompt_version=catalyst_prompt_version(),
            analyzed_ts=now - 5.0,
            valid_until_ts=now + 3600.0,
        )
    # One-time migration of rows that predate the shared cache, then a no-op.
    assert seed_catalyst_cache(cache, from_db=journal, legacy_dir=tmp_path) == 3
    assert seed_catalyst_cache(cache, from_db=journal, legacy_dir=tmp_path) == 0

    n = 20
    first_seen: list[str] = []

    async def _first() -> dict[str, Any]:
        coord = CatalystQueueCoordinator(
            db_path=cache,
            max_slots=4,
            analyzer_fn=_slow_analyzer(0.001, first_seen),
            market_timeout_seconds=30.0,
        )
        assert coord.enqueue(_markets(n)) == n
        await coord.wait_idle(timeout=10.0)
        snap = coord.stats_snapshot()
        await coord.shutdown()
        return snap

    snap1 = asyncio.run(_first())
    assert snap1["analysed"] == n
    assert len(first_seen) == n
    assert catalyst_cache_stats(cache)["rows"] == 3 + n

    # A fresh run: journal state (fills, ledger) is cleared.
    conn = sqlite3.connect(str(journal))
    conn.execute("CREATE TABLE IF NOT EXISTS fills (id INTEGER PRIMARY KEY AUTOINCREMENT, fill_id TEXT);")
    conn.execute("INSERT INTO fills (fill_id) VALUES ('old_fill');")
    conn.commit()
    conn.close()
    ledger = tmp_path / "paper_engine.ledger.json"
    ledger.write_text('{"cash": 3000.0}', encoding="utf-8")
    assert reset_run_journal(journal, ledger) == 1
    assert not ledger.exists()
    assert catalyst_cache_stats(cache)["rows"] == 3 + n

    second_seen: list[str] = []

    async def _second() -> tuple[int, dict[str, Any]]:
        coord = CatalystQueueCoordinator(
            db_path=cache,
            max_slots=4,
            analyzer_fn=_slow_analyzer(0.001, second_seen),
            market_timeout_seconds=30.0,
        )
        added = coord.enqueue(_markets(n))
        snap = coord.stats_snapshot()
        await coord.shutdown()
        return added, snap

    added2, snap2 = asyncio.run(_second())
    assert added2 == 0
    assert second_seen == []
    assert snap2["analysed"] == 0
    assert snap2["cache_hit_rate"] == 1.0


def test_server_spawn_uses_one_unified_kv_pool(tmp_path) -> None:
    """The spawn argv passes the 130k budget as one unified pool, never a per-slot slice."""
    cmd = build_bonsai_server_command(
        server_bin="llama-server.exe",
        model_path="bonsai.gguf",
        host="127.0.0.1",
        port="2207",
        ctx_total=130_000,
        slots=4,
        reasoning_budget=1024,
        slot_cache_dir=tmp_path / "slot_cache",
    )
    assert "--kv-unified" in cmd
    assert "--kv-unified-per-slot" not in cmd
    assert cmd[cmd.index("-c") + 1] == "130000"
    assert cmd[cmd.index("--parallel") + 1] == "4"
    # One slot may consume the whole pool, so no fixed per-slot context is passed.
    assert not any(str(arg).startswith("--ctx-size") for arg in cmd)


def test_one_shared_cache_path_for_every_journal(tmp_path, monkeypatch) -> None:
    """Paper and live journals resolve to the same shared cache; the env and ctx override win."""
    from types import SimpleNamespace

    from polymarketbot.live.supervisor.switch import _resolve_catalyst_db_path

    monkeypatch.delenv("POLYMARKET_CATALYST_DB", raising=False)
    paper_ctx = SimpleNamespace(
        catalyst_db_path=None, args=SimpleNamespace(db_path=str(tmp_path / "paper_engine.db"))
    )
    live_ctx = SimpleNamespace(
        catalyst_db_path=None,
        args=SimpleNamespace(db_path=str(tmp_path / "real_money_trading.db")),
    )
    assert default_catalyst_cache_path() == DEFAULT_CATALYST_CACHE_DB
    assert resolve_catalyst_db_path() == DEFAULT_CATALYST_CACHE_DB
    assert _resolve_catalyst_db_path(paper_ctx) == DEFAULT_CATALYST_CACHE_DB
    assert _resolve_catalyst_db_path(paper_ctx) == _resolve_catalyst_db_path(live_ctx)

    # POLYMARKET_CATALYST_DB moves the shared cache and applies whenever no explicit path is given.
    shared_env = tmp_path / "shared_override.db"
    monkeypatch.setenv("POLYMARKET_CATALYST_DB", str(shared_env))
    assert default_catalyst_cache_path() == str(shared_env)
    assert _resolve_catalyst_db_path(live_ctx) == str(shared_env)

    # An explicit catalyst_db_path still wins over the env.
    explicit_ctx = SimpleNamespace(
        catalyst_db_path=str(tmp_path / "explicit.db"),
        args=SimpleNamespace(db_path=str(tmp_path / "paper_engine.db")),
    )
    assert resolve_catalyst_db_path(str(tmp_path / "explicit.db")) == str(tmp_path / "explicit.db")
    assert _resolve_catalyst_db_path(explicit_ctx) == str(tmp_path / "explicit.db")


def test_shared_cache_merges_legacy_files_once(tmp_path) -> None:
    """Legacy per-journal caches are merged into the shared cache once and left in place."""
    shared = tmp_path / "catalyst_analyses.db"
    legacy_a = tmp_path / "paper_engine.catalyst.db"
    legacy_b = tmp_path / "real_money_trading.catalyst.db"
    model = "bonsai-2.5-27b"
    prompt = catalyst_prompt_version()
    now = time.time()
    for path, cid in ((legacy_a, "0xpaper"), (legacy_b, "0xlive")):
        save_catalyst_analysis_to_db(
            path,
            cid,
            question=f"{cid}?",
            regime="slow_burn",
            model_name=model,
            prompt_version=prompt,
            analyzed_ts=now - 5.0,
            valid_until_ts=now + 3600.0,
        )

    assert seed_catalyst_cache(shared, legacy_dir=tmp_path) == 2
    assert catalyst_cache_stats(shared)["rows"] == 2
    # Legacy files are evidence, not garbage: they are never deleted.
    assert legacy_a.exists() and legacy_b.exists()
    # Rerunning merges nothing.
    assert seed_catalyst_cache(shared, legacy_dir=tmp_path) == 0
    assert catalyst_cache_stats(shared)["rows"] == 2

    # Sharing keeps the (model, prompt_version, market) key: a prompt change still invalidates.
    same = get_cached_catalyst_analyses_bulk(
        shared, ["0xpaper", "0xlive"], now=now, model_name=model, prompt_version=prompt
    )
    assert set(same) == {"0xpaper", "0xlive"}
    assert (
        get_cached_catalyst_analyses_bulk(
            shared, ["0xpaper"], now=now, model_name=model, prompt_version="deadbeef"
        )
        == {}
    )


def test_existing_shared_cache_is_not_rewritten_by_migration(tmp_path) -> None:
    """A populated shared cache is authoritative: legacy rows are not merged into it."""
    shared = tmp_path / "catalyst_analyses.db"
    legacy = tmp_path / "paper_engine.catalyst.db"
    model = "bonsai-2.5-27b"
    prompt = catalyst_prompt_version()
    now = time.time()
    for path, cid in ((shared, "0xkeep"), (legacy, "0xlegacy")):
        save_catalyst_analysis_to_db(
            path,
            cid,
            question=f"{cid}?",
            regime="slow_burn",
            model_name=model,
            prompt_version=prompt,
            analyzed_ts=now - 5.0,
            valid_until_ts=now + 3600.0,
        )

    assert seed_catalyst_cache(shared, legacy_dir=tmp_path) == 0
    rows = get_cached_catalyst_analyses_bulk(
        shared, ["0xkeep", "0xlegacy"], now=now, model_name=model, prompt_version=prompt
    )
    assert set(rows) == {"0xkeep"}


def test_cache_hit_suppresses_reenqueue_and_counts_unique_markets(tmp_path) -> None:
    """A cached market never re-enters the queue, and the hit rate is per unique market."""
    n = 6
    seen: list[str] = []
    tick_hit_rates: list[float] = []

    async def _run() -> dict[str, Any]:
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "suppress.db",
            max_slots=2,
            analyzer_fn=_slow_analyzer(0.01, seen),
            market_timeout_seconds=30.0,
        )
        targets = _markets(n)
        assert coord.enqueue(targets) == n
        while True:
            snap = coord.stats_snapshot()
            if not snap["pending"] and not snap["in_flight"]:
                break
            # Every quoting tick re-triages the identical set.
            assert coord.enqueue(targets) == 0
            tick_hit_rates.append(float(snap["cache_hit_rate"]))
            await asyncio.sleep(0.002)
        # A final stable tick after the drain must queue nothing.
        assert coord.enqueue(targets) == 0
        snap = coord.stats_snapshot()
        assert coord.enqueue(targets) == 0
        await coord.shutdown()
        return snap

    snap = asyncio.run(_run())
    assert len(seen) == n, f"cached markets were re-analysed: {seen}"
    assert snap["pending"] == 0 and snap["analysed"] == n
    assert snap["cache_hits"] == n, "hits must be unique markets, not lookups"
    assert snap["cache_misses"] == 0
    assert snap["cache_hit_rate"] == 1.0
    assert all(rate <= 1.0 for rate in tick_hit_rates), tick_hit_rates


def test_queue_drains_monotonically_on_a_stable_selected_set(tmp_path) -> None:
    """With a fixed selected set the outstanding depth never grows and reaches zero."""
    n = 12
    outstanding: list[int] = []

    async def _run() -> dict[str, Any]:
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "drain.db",
            max_slots=4,
            analyzer_fn=_slow_analyzer(0.02),
            market_timeout_seconds=30.0,
        )
        targets = [
            (f"0xd{i:03d}", f"Drain {i}?", float(1000 - i), True) for i in range(n)
        ]
        assert coord.enqueue(targets) == n
        assert coord.stats_snapshot()["selected_pending"] == n
        while True:
            snap = coord.stats_snapshot()
            total = int(snap["pending"]) + int(snap["in_flight"])
            outstanding.append(total)
            if total == 0:
                break
            assert coord.enqueue(targets) == 0, "a stable set must not add work"
            await asyncio.sleep(0.002)
        snap = coord.stats_snapshot()
        await coord.shutdown()
        return snap

    snap = asyncio.run(_run())
    assert snap["analysed"] == n
    assert outstanding[0] == n
    assert outstanding[-1] == 0
    assert all(later <= earlier for earlier, later in pairwise(outstanding)), outstanding


def test_priority_orders_by_capital_and_compute_budget_defers_only_the_tail(tmp_path) -> None:
    """Service order is capital descending; an explicit budget defers the smallest capital."""
    processed: list[str] = []

    async def _run_order() -> None:
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "capital.db",
            max_slots=1,
            analyzer_fn=_slow_analyzer(0.001, processed),
            market_timeout_seconds=30.0,
        )
        targets = [
            ("0xs090", "Selected 90?", 90.0, True),
            ("0xs010", "Selected 10?", 10.0, True),
            ("0xs050", "Selected 50?", 50.0, True),
        ]
        assert coord.enqueue(targets) == 3
        await coord.wait_idle(timeout=10.0)
        await coord.shutdown()

    asyncio.run(_run_order())
    # Queue value at risk: the largest exposure is analysed first, never FIFO.
    assert processed == ["0xs090", "0xs050", "0xs010"]

    async def _run_budget() -> tuple[dict[str, Any], list[str]]:
        order: list[str] = []
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "budget.db",
            max_slots=1,
            max_pending=2,
            analyzer_fn=_slow_analyzer(0.001, order),
            market_timeout_seconds=30.0,
        )
        targets = [
            ("0xb090", "Budget 90?", 90.0, True),
            ("0xb070", "Budget 70?", 70.0, True),
            ("0xb050", "Budget 50?", 50.0, True),
            ("0xb010", "Budget 10?", 10.0, True),
        ]
        coord.enqueue(targets)
        snap = coord.stats_snapshot()
        await coord.wait_idle(timeout=10.0)
        await coord.shutdown()
        return snap, order

    snap, order = asyncio.run(_run_budget())
    # A hard compute budget truncates even the selected book, smallest capital first, and the
    # deferred value at risk + worst-case time bound are reported instead of silently dropped.
    assert set(order) == {"0xb090", "0xb070"}
    assert snap["deferred_markets"] == 2
    assert snap["deferred_selected"] == 2
    assert snap["deferred_capital_usd"] == pytest.approx(60.0)
    assert snap["deferred_eta_bound_s"] == pytest.approx(math.ceil(2 / 1) * 75.0)


def test_eta_uses_measured_latency_and_capital_weighting(tmp_path) -> None:
    """ETA is derived from the measured mean and covers the capital-weighted queue."""
    async def _run() -> tuple[dict[str, Any], dict[str, Any]]:
        release = asyncio.Event()
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "eta.db",
            max_slots=2,
            analyzer_fn=_blocked_analyzer(release),
            market_timeout_seconds=30.0,
            queue_horizon_seconds=3600.0,
        )
        coord.record_measured_latency(20.0)
        targets = [
            (f"0xe{i:03d}", f"Eta {i}?", float(1000 - 100 * i), True) for i in range(10)
        ]
        coord.enqueue(targets)
        first = coord.stats_snapshot()
        coord.record_measured_latency(40.0)  # mean becomes 30 s
        second = coord.stats_snapshot()
        release.set()
        await coord.wait_idle(timeout=10.0)
        await coord.shutdown()
        return first, second

    first, second = asyncio.run(_run())
    # capacity = usable slots x horizon / measured latency: no fixed market count.
    assert first["capacity_markets_per_horizon"] == pytest.approx(2 * 3600.0 / 20.0)
    assert first["pending_cap"] == math.ceil(2 * 3600.0 / 20.0)
    # ceil(10 / 2) waves x measured latency.
    assert first["eta_seconds"] == pytest.approx(math.ceil(10 / 2) * 20.0)
    assert first["eta_basis_s"] == pytest.approx(20.0)
    # The whole capital-weighted set is covered, and the top half arrives sooner.
    assert 0.0 < first["eta_capital_50_s"] <= first["eta_capital_90_s"]
    assert first["eta_capital_90_s"] <= first["eta_seconds"]
    # A slower measurement moves the ETA, proving it is not the 75 s pre-sample basis.
    assert second["eta_basis_s"] == pytest.approx(30.0)
    assert second["eta_seconds"] == pytest.approx(math.ceil(10 / 2) * 30.0)
    assert second["eta_capital_50_s"] == pytest.approx(math.ceil(4 / 2) * 30.0)


def test_selected_set_is_never_prefiltered_by_capacity(tmp_path) -> None:
    """All capital-selected markets are admitted even when they exceed the measured capacity."""
    async def _run() -> dict[str, Any]:
        release = asyncio.Event()
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "preselected.db",
            max_slots=1,
            analyzer_fn=_blocked_analyzer(release),
            market_timeout_seconds=30.0,
            queue_horizon_seconds=300.0,
        )
        coord.record_measured_latency(100.0)  # capacity = 1 x 300/100 = 3 markets
        targets = [(f"0xp{i}", f"Selected {i}?", float(100 - i), True) for i in range(8)]
        coord.enqueue(targets)
        snap = coord.stats_snapshot()
        release.set()
        await coord.wait_idle(timeout=5.0)
        await coord.shutdown()
        return snap

    snap = asyncio.run(_run())
    assert snap["pending_cap"] == 3
    assert snap["selected_pending"] == 8, "selected markets must not be dropped"
    assert snap["admission_cap"] >= 8
    # The horizon budget is exceeded by the selected set: that is reported, not hidden.
    assert snap["capacity_shortfall_s"] > 0.0
    assert snap["eta_seconds"] > 300.0


def test_probe_measures_pool_admissible_concurrency(monkeypatch) -> None:
    """The usable concurrency is n_ctx / observed per-request context, not the --parallel flag."""
    import json

    import polymarketbot.strategy.reward.catalyst_guard as guard

    payloads = {
        "props": json.dumps({"total_slots": 4, "default_generation_settings": {"n_ctx": 130_048}}),
        "metrics": "llamacpp:kv_cache_usage_ratio 0.10\n",
        "slots": json.dumps(
            [{"id": 0, "n_past": 1600, "is_processing": True}, {"id": 1, "n_past": 1400}]
        ),
    }
    monkeypatch.setattr(
        guard, "_http_get_text", lambda url, timeout_s: payloads[url.rsplit("/", 1)[-1]]
    )
    slots, ctx, reason = guard.probe_server_slot_budget("http://127.0.0.1:2207")
    assert (slots, ctx) == (4, 130_048)
    assert "pool_slots=81" in reason  # 130048 / 1600 observed tokens per request
    assert "pool_slot_ctx=32512" in reason  # 130048 / 4 usable slots

    # A request that actually needs 40k tokens shrinks the pool-admissible count below --parallel.
    payloads["slots"] = json.dumps([{"id": 0, "n_past": 40_000, "is_processing": True}])
    slots, ctx, reason = guard.probe_server_slot_budget("http://127.0.0.1:2207")
    assert (slots, ctx) == (3, 130_048)
    assert "pool_slots=3" in reason and "pool_limited" in reason


def test_launch_slot_plan_answers_six_and_eight_slot_feasibility() -> None:
    """6/8-slot feasibility comes from the 130k pool and the researcher's context footprint."""
    from polymarketbot.strategy.reward.catalyst_researcher import (
        plan_slot_concurrency,
        research_context_footprint_tokens,
    )

    footprint = research_context_footprint_tokens(reasoning_budget=1024, wrap_reasoning_budget=256)
    slots8, share8, footprint8, pool_cap = plan_slot_concurrency(
        130_048, hardware_slots=8, reasoning_budget=1024, wrap_reasoning_budget=256
    )
    assert footprint8 == footprint
    assert slots8 == 8, "8 slots must fit the 130k pool at the measured footprint"
    assert share8 == 130_048 // 8 == 16_256
    assert pool_cap == 130_048 // footprint

    slots6, share6, _fp, _cap = plan_slot_concurrency(
        130_048, hardware_slots=6, reasoning_budget=1024, wrap_reasoning_budget=256
    )
    assert (slots6, share6) == (6, 130_048 // 6)
    # The 4-slot configured budget is a GPU-state choice, not a hard pool limit.
    slots4, share4, _fp, _cap = plan_slot_concurrency(
        130_048, hardware_slots=4, reasoning_budget=1024, wrap_reasoning_budget=256
    )
    assert (slots4, share4) == (4, 130_048 // 4)


def test_waitlist_does_not_refill_the_selected_queue(tmp_path) -> None:
    """While selected work exists the queue carries only selected markets and drains."""
    n_selected, n_waitlist = 4, 20
    async def _run() -> tuple[dict[str, Any], int, dict[str, Any]]:
        release = asyncio.Event()
        coord = CatalystQueueCoordinator(
            db_path=tmp_path / "gate.db",
            max_slots=2,
            analyzer_fn=_blocked_analyzer(release),
            market_timeout_seconds=30.0,
        )
        targets = [
            (f"0xsel{i}", f"Selected {i}?", float(100 - i), True) for i in range(n_selected)
        ] + [
            (f"0xwl{i}", f"Waitlist {i}?", float(n_waitlist - i), False)
            for i in range(n_waitlist)
        ]
        added_selected = coord.enqueue(targets)
        during = coord.stats_snapshot()
        release.set()
        await coord.wait_idle(timeout=10.0)
        after = coord.stats_snapshot()
        # Only once nothing selected is queued/running may speculative work be admitted.
        added_waitlist = coord.enqueue(targets)
        admitted = coord.stats_snapshot()
        await coord.wait_idle(timeout=10.0)
        await coord.shutdown()
        return during, added_selected, after, added_waitlist, admitted

    during, added_selected, after, added_waitlist, admitted = asyncio.run(_run())
    assert added_selected == n_selected, "waitlist must not be admitted alongside the book"
    assert during["pending"] == n_selected
    assert during["pending"] <= during["pending_cap"]
    assert after["pending"] == 0 and after["selected_pending"] == 0
    assert added_waitlist == n_waitlist
    assert admitted["pending"] == n_waitlist
