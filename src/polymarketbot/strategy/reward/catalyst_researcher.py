"""Non-blocking background 4-slot catalyst researcher with SQLite caching and pre-event gating."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from polymarketbot.live.store import (
    catalyst_cache_stats,
    ensure_catalyst_schema,
    get_cached_catalyst_analyses_bulk,
    save_catalyst_analysis_to_db,
)
from polymarketbot.logs import get_logger
from polymarketbot.storage import BUSY_TIMEOUT_MS
from polymarketbot.strategy.reward.catalyst_guard import (
    CATALYST_JSON_SCHEMA,
    collect_observed_urls,
    compact_evidence_text,
    detect_gpu_slot_budget,
    needs_swing_risk_followup,
    probe_server_slot_budget,
    sanitize_catalyst_analysis,
)

log = get_logger(__name__)

_DEFAULT_LLM_URL = "http://127.0.0.1:2207"
_DEFAULT_UNSCHEDULED_TTL_SECONDS = 12 * 3600.0
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

# Measured on the 2026-12-09 G3k paper run: 19 analyses drained over 11 minutes on 4 slots, i.e.
# ~75 s wall-clock per Bonsai market.  It is the pre-sample basis for the backlog cap and the ETA
# until the first live sample lands.  The per-market timeout is only a stuck-request guard, so it
# is that measurement times a generous hang multiple; it is never a tuning knob for normal analyses.
_MEASURED_MARKET_ANALYSIS_SECONDS = 75.0
_HANG_GUARD_MULTIPLE = 10.0
_DEFAULT_MARKET_TIMEOUT_SECONDS = _MEASURED_MARKET_ANALYSIS_SECONDS * _HANG_GUARD_MULTIPLE
# Research backlog horizon: how far ahead of the next full KKT re-triage (MARKET_STATUS_INTERVAL)
# work is still worth queueing.  Used only to size the pending cap from measured latency.
_DEFAULT_QUEUE_HORIZON_SECONDS = 3600.0
_DEFAULT_STATS_INTERVAL_SECONDS = 60.0
_LATENCY_SAMPLE_WINDOW = 256

_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for official event dates, press releases, or macro schedules.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Concise search query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Fetch text from an authoritative HTTP(S) URL seen in search results.",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "HTTP(S) URL from search results"}},
                "required": ["url"],
            },
        },
    },
]

_SYSTEM_PROMPT = """You are a quantitative prediction-market risk researcher.

Your ONLY job is to schedule risk controls for passive two-sided limit orders on a Polymarket question:
1. Identify whether the market has a scheduled catalyst timestamp/window (e.g., MPC decision, FOMC announcement, earnings call, election date) AND upcoming intermediate swing-risk windows strictly >= the user-provided current UTC date.
2. You are NOT predicting whether YES or NO will win. Stay strictly on-task.
3. Review pre-fetched search/page evidence FIRST; if it already provides an exact verbatim quote & URL meeting Gates 2–4, emit ONLY the strict JSON immediately with ZERO tool calls. Otherwise make concise `fetch_page`/`web_search` calls only for missing timing or intermediate swings.

AUTOMATED VERIFICATION HARNESS (validated after your reply; ungrounded claims are rejected):
- Gate 1 (Schema): Exact keys only, valid enums, `confidence` in [0.0, 1.0], `recommended_pre_event_exit_minutes >= 0`.
- Gate 2 (Verbatim Quote Proof): Any non-null `next_event_utc` and every `intermediate_swing_risks` entry MUST include an EXACT verbatim substring (`next_event_quote`/`quote`) copied from tool text containing both calendar month/day and, when present, clock time + timezone (e.g. `2:00 PM ET`, `8 a.m. CT`, `12:00 PM London`).
- Gate 3 (URL Provenance): `next_event_url`, `source_url`, and `evidence_sources` MUST exactly match URLs seen in tool calls/results.
- Gate 4 (Temporal & UTC Math): Past dates before current UTC are stripped; clock times in `next_event_quote` are converted deterministically to UTC.
- Gate 5 (Abstention): Official schedule -> `event_status: "confirmed"`. Historical cycle estimate -> `"projected"`. Surprise hazard -> `"unscheduled"` + `next_event_utc: null`. Missing/unclear timing -> `"ambiguous"` + `next_event_utc: null`.

Reply ONLY with a valid JSON object matching these exact keys:
{
  "regime": "scheduled_event" | "slow_with_swing_risks" | "unscheduled_hazard" | "slow_burn",
  "event_status": "confirmed" | "projected" | "unscheduled" | "ambiguous",
  "next_event_utc": "YYYY-MM-DDTHH:MM:SSZ" or null,
  "next_event_quote": "exact verbatim substring from tool output" or null,
  "next_event_url": "exact URL from tool output" or null,
  "intermediate_swing_risks": [{"date_or_window": "...", "event": "...", "impact": "high|medium|low", "quote": "exact verbatim substring", "source_url": "exact URL"}],
  "recommended_pre_event_exit_minutes": integer >= 0,
  "confidence": float between 0.0 and 1.0,
  "evidence_sources": ["exact URL1", ...]
}"""


def catalyst_prompt_version() -> str:
    """Return a stable hash of the system prompt, tool schema and JSON schema.

    Cache rows are keyed on this instead of a hand-maintained version string, so editing any part
    of the researcher contract automatically invalidates cross-run reuse.
    """
    material = json.dumps(
        {
            "system_prompt": _SYSTEM_PROMPT,
            "tools": _TOOLS_SCHEMA,
            "schema": CATALYST_JSON_SCHEMA,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _compact_page_text(raw_text: str, max_chars: int = 2200) -> str:
    """Keep lead context and prioritize active-year date lines while trimming HTML noise."""
    cleaned = _WS_RE.sub(" ", _HTML_TAG_RE.sub("\n", raw_text or "")).strip()
    return compact_evidence_text(cleaned, max_chars=max_chars)


def _extract_json(text: str) -> dict[str, Any] | None:
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()
    if "```json" in cleaned:
        cleaned = cleaned.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in cleaned:
        cleaned = cleaned.split("```", 1)[1].split("```", 1)[0].strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return dict(json.loads(cleaned[start : end + 1]))
    except (ValueError, TypeError):
        return None


def _default_web_search(query: str) -> str:
    try:
        from ddgs import DDGS

        rows = list(DDGS().text(query, max_results=5))
        return json.dumps(
            [{"title": r.get("title"), "url": r.get("href"), "snippet": r.get("body")} for r in rows],
            ensure_ascii=False,
        )
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"error": str(exc)})


def _pick_prefetch_urls(search_jsons: list[str], limit: int = 2) -> list[str]:
    """Select top authoritative unique domains from DDGS JSON payloads."""
    candidates: list[tuple[int, int, str]] = []
    seen_urls: set[str] = set()
    seq = 0
    for raw in search_jsons:
        try:
            items = json.loads(raw)
        except Exception:
            continue
        if not isinstance(items, list):
            continue
        for item in items:
            url = str(item.get("url") or "").strip() if isinstance(item, dict) else ""
            if not url or url in seen_urls or not url.startswith("http"):
                continue
            host = urlparse(url).netloc.lower()
            if any(bad in host for bad in ("youtube.com", "x.com", "twitter.com", "reddit.com")):
                continue
            seen_urls.add(url)
            priority = 2
            if any(good in host for good in (".gov", "bankofengland", "investors.", "sec.gov", "lrt.lt")):
                priority = 0
            elif "polymarket.com" in host or "en.wikipedia.org" in host:
                priority = 1
            candidates.append((priority, seq, url))
            seq += 1
    candidates.sort(key=lambda t: (t[0], t[1]))
    seen_hosts: set[str] = set()
    chosen: list[str] = []
    for _prio, _seq, url in candidates:
        host = urlparse(url).netloc.lower()
        if host in seen_hosts:
            continue
        seen_hosts.add(host)
        chosen.append(url)
        if len(chosen) >= limit:
            break
    return chosen


async def _default_fetch_page(client: httpx.AsyncClient, url: str) -> str:
    try:
        r = await client.get(url, timeout=10.0, follow_redirects=True)
        return json.dumps(
            {
                "success": r.status_code == 200,
                "status": r.status_code,
                "content": _compact_page_text(r.text, max_chars=2800),
            },
            ensure_ascii=False,
        )
    except Exception as exc:  # noqa: BLE001
        return json.dumps({"success": False, "error": str(exc), "content": ""})


def evaluate_pre_event_exit(
    analysis: dict[str, Any] | None,
    *,
    now_ts: float | None = None,
) -> str | None:
    """Return an exit/exclusion reason when ``now_ts`` sits inside a scheduled pre-event exit window."""
    if not isinstance(analysis, dict):
        return None
    now = float(now_ts if now_ts is not None else time.time())
    summary = analysis.get("summary") if isinstance(analysis.get("summary"), dict) else analysis
    next_ts = analysis.get("next_event_ts")
    next_utc = analysis.get("next_event_utc") or summary.get("next_event_utc")
    if next_ts is None and next_utc:
        try:
            dt = datetime.fromisoformat(str(next_utc).replace("Z", "+00:00"))
            next_ts = (dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)).timestamp()
        except ValueError:
            next_ts = None
    try:
        exit_mins = max(0, int(summary.get("recommended_pre_event_exit_minutes") or 0))
    except (TypeError, ValueError):
        exit_mins = 0

    if next_ts is not None and exit_mins > 0:
        lead_s = float(exit_mins) * 60.0
        if (float(next_ts) - lead_s) <= now < float(next_ts):
            rem_min = max(0.0, (float(next_ts) - now) / 60.0)
            return (
                f"catalyst_pre_event_exit ({rem_min:.1f}m before {next_utc or 'scheduled event'}; "
                f"window={exit_mins}m)"
            )
    return None


class CatalystQueueCoordinator:
    """Async multi-slot background worker that researches uncached markets into SQLite.

    Quoting never awaits this class: ``enqueue`` only records ``(condition_id, question, priority)``
    tuples and returns, and all model work happens on the worker tasks.  Throughput is measured at
    runtime (per-market latency, slot utilisation, cache hit rate) so the pending backlog, the
    projected time-to-clear and the concurrency cap all come from observations rather than a
    GPU-name guess.  Batching is deliberately not used: a single local model's JSON/tool reliability
    under batched prompts is unverified, so one market is one request.
    """

    def __init__(
        self,
        *,
        db_path: str | Path,
        llm_url: str | None = None,
        model_name: str = "bonsai-2.5-27b",
        max_slots: int | None = None,
        reasoning_budget: int = 1024,
        wrap_reasoning_budget: int = 256,
        reasoning_effort: str = "medium",
        unscheduled_ttl_seconds: float = _DEFAULT_UNSCHEDULED_TTL_SECONDS,
        analyzer_fn: Callable[[str, str, int], Awaitable[dict[str, Any] | None]] | None = None,
        on_complete: Callable[[str, dict[str, Any]], Any] | None = None,
        market_timeout_seconds: float | None = None,
        queue_horizon_seconds: float | None = None,
        max_pending: int | None = None,
        stats_interval_seconds: float | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.llm_url = str(llm_url or os.environ.get("POLYMARKET_CATALYST_LLM_URL") or _DEFAULT_LLM_URL).rstrip("/")
        self.model_name = model_name
        self.prompt_version = catalyst_prompt_version()
        env_slots = os.environ.get("POLYMARKET_CATALYST_SLOTS")
        if max_slots is not None:
            resolved_slots = int(max_slots)
            self._auto_gpu_slots = False
            slot_reason = "explicit max_slots"
        elif env_slots:
            resolved_slots = int(env_slots)
            self._auto_gpu_slots = False
            slot_reason = "POLYMARKET_CATALYST_SLOTS"
        else:
            resolved_slots, _ctx, slot_reason = detect_gpu_slot_budget()
            self._auto_gpu_slots = True
        self.max_slots = max(1, resolved_slots)
        log.info(
            f"[CATALYST] Concurrency={self.max_slots} slot(s) ({slot_reason}); "
            f"model={self.model_name}, prompt_version={self.prompt_version}."
        )
        env_timeout = os.environ.get("POLYMARKET_CATALYST_MARKET_TIMEOUT_S")
        env_horizon = os.environ.get("POLYMARKET_CATALYST_QUEUE_HORIZON_S")
        env_pending = os.environ.get("POLYMARKET_CATALYST_MAX_PENDING")
        self.market_timeout_seconds = max(
            1.0,
            float(
                market_timeout_seconds
                if market_timeout_seconds is not None
                else (env_timeout or _DEFAULT_MARKET_TIMEOUT_SECONDS)
            ),
        )
        self.queue_horizon_seconds = max(
            1.0,
            float(
                queue_horizon_seconds
                if queue_horizon_seconds is not None
                else (env_horizon or _DEFAULT_QUEUE_HORIZON_SECONDS)
            ),
        )
        self.stats_interval_seconds = max(
            1.0,
            float(
                stats_interval_seconds
                if stats_interval_seconds is not None
                else _DEFAULT_STATS_INTERVAL_SECONDS
            ),
        )
        # Pending backlog cap: how many markets the measured capacity can clear inside the
        # re-triage horizon.  Sized from measured per-market latency (falling back to the
        # 2026-12-09 measurement of ~60 s/market until the first sample lands).
        self._latencies: deque[float] = deque(maxlen=_LATENCY_SAMPLE_WINDOW)
        self._pending_cap_override = int(max_pending) if max_pending is not None else (
            int(env_pending) if env_pending else None
        )
        self._pending_cap: int = self._derive_pending_cap()
        self.reasoning_budget = int(reasoning_budget)
        self.wrap_reasoning_budget = max(0, int(wrap_reasoning_budget))
        self.reasoning_effort = str(reasoning_effort or "medium")
        self.unscheduled_ttl_seconds = float(unscheduled_ttl_seconds)
        self._analyzer_fn = analyzer_fn
        self._on_complete = on_complete
        self._pending: dict[str, tuple[float, int, str]] = {}
        self._seq: int = 0
        self._work_avail: asyncio.Event = asyncio.Event()
        self._idle_event: asyncio.Event = asyncio.Event()
        self._idle_event.set()
        self._slot_queue: asyncio.Queue[int] = asyncio.Queue()
        for sid in range(self.max_slots):
            self._slot_queue.put_nowait(sid)
        self._in_flight: set[str] = set()
        self._workers: list[asyncio.Task[None]] = []
        self._started = False
        self._last_health_check_ts: float = 0.0
        self._last_health_ok: bool = False
        self._last_gpu_check_ts: float = 0.0
        self._active_slot_cap: int = self.max_slots
        self._last_slot_reason: str = ""
        # --- measurement (all derived from observed work, nothing guessed) ---
        self._cache_checked: int = 0
        self._cache_hits: int = 0
        self._warm_cache_rows: int = 0
        self._warm_cache_seeded: bool = False
        self._known_cached_until: dict[str, tuple[float, str]] = {}
        self._catalyst_conn: sqlite3.Connection | None = None
        self._analysed_total: int = 0
        self._failed_total: int = 0
        self._timeout_total: int = 0
        self._dropped_total: int = 0
        self._last_stats_log_ts: float = 0.0

    def _derive_pending_cap(self) -> int:
        """Size the pending backlog from the planning latency and the re-triage horizon."""
        if self._pending_cap_override is not None:
            return max(1, int(self._pending_cap_override))
        per_slot = max(1, round(self.queue_horizon_seconds / self.basis_latency_seconds))
        return max(1, self.max_slots * per_slot)

    @property
    def mean_latency_seconds(self) -> float | None:
        if not self._latencies:
            return None
        return sum(self._latencies) / len(self._latencies)

    @property
    def basis_latency_seconds(self) -> float:
        """Per-market seconds to plan with: the live mean once sampled, else the measured basis."""
        mean = self.mean_latency_seconds
        return float(mean) if mean is not None and mean > 0.0 else float(_MEASURED_MARKET_ANALYSIS_SECONDS)

    @property
    def latency_basis_source(self) -> str:
        """Provenance of :attr:`basis_latency_seconds`, logged with every derived capacity."""
        mean = self.mean_latency_seconds
        return "measured mean" if mean is not None and mean > 0.0 else "2026-12-09 G3k basis"

    @property
    def pending_capacity(self) -> int:
        """How many markets the slots can research inside one re-triage horizon."""
        return self._pending_cap

    def record_measured_latency(self, seconds: float) -> None:
        """Feed one observed per-market analysis duration and re-derive the capacity.

        The backlog is trimmed to the new capacity immediately, so a run that turns out
        slower than the pre-sample basis never keeps queueing work it cannot clear.
        """
        value = float(seconds)
        if value <= 0.0:
            return
        self._latencies.append(value)
        self._pending_cap = self._derive_pending_cap()
        dropped = self._trim_pending_to_cap()
        if dropped:
            log.info(
                f"[CATALYST] Backlog trimmed to the measured capacity: {dropped} market(s) "
                f"dropped (cap={self._pending_cap} = {self.max_slots} slot(s) x "
                f"round({self.queue_horizon_seconds:.0f}s horizon / "
                f"{self.basis_latency_seconds:.1f}s per market, {self.latency_basis_source}))."
            )
        self._maybe_log_stats()

    def _percentile_latency(self, pct: float) -> float | None:
        if not self._latencies:
            return None
        ordered = sorted(self._latencies)
        idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
        return ordered[idx]

    def eta_seconds(self) -> float:
        """Projected wall-clock time to clear every queued and in-flight market.

        Uses the live measured mean once a sample exists and the measured pre-sample
        basis before that, so the ETA is finite from the first tick instead of ``n/a``.
        """
        outstanding = len(self._pending) + len(self._in_flight)
        if outstanding == 0:
            return 0.0
        return outstanding * self.basis_latency_seconds / max(1, self._active_slot_cap)

    def stats_snapshot(self) -> dict[str, Any]:
        """Return the queue instrumentation shared with the dashboard and the periodic log line."""
        latency = self.mean_latency_seconds
        checked = max(1, self._cache_checked)
        return {
            "model": self.model_name,
            "prompt_version": self.prompt_version,
            "pending": len(self._pending),
            "in_flight": len(self._in_flight),
            "pending_cap": self._pending_cap,
            "slots": self.max_slots,
            "active_slot_cap": self._active_slot_cap,
            "slot_utilisation": (
                min(1.0, len(self._in_flight) / max(1, self._active_slot_cap))
            ),
            "mean_latency_s": latency,
            "p95_latency_s": self._percentile_latency(95.0),
            "eta_seconds": self.eta_seconds(),
            "eta_basis_s": self.basis_latency_seconds,
            "eta_basis": self.latency_basis_source,
            "warm_cache_rows": self._warm_cache_rows,
            "cache_hit_rate": self._cache_hits / checked,
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_checked - self._cache_hits,
            "analysed": self._analysed_total,
            "failed": self._failed_total,
            "timeouts": self._timeout_total,
            "dropped": self._dropped_total,
            "market_timeout_s": self.market_timeout_seconds,
        }

    def _maybe_log_stats(self, *, force: bool = False) -> None:
        """Emit one rate-limited instrumentation line so capacity is observable while scaling."""
        now = time.monotonic()
        if not force and (now - self._last_stats_log_ts) < self.stats_interval_seconds:
            return
        self._last_stats_log_ts = now
        snap = self.stats_snapshot()
        p95 = snap["p95_latency_s"]
        p95_str = "n/a" if p95 is None else f"{p95:.1f}s"
        log.info(
            f"[CATALYST] queue depth={snap['pending']}/{snap['pending_cap']} "
            f"in_flight={snap['in_flight']}/{snap['active_slot_cap']} "
            f"slot_util={snap['slot_utilisation']:.0%} "
            f"latency mean={self.mean_latency_seconds or 0.0:.1f}s p95={p95_str} "
            f"eta={snap['eta_seconds']:.0f}s (basis {snap['eta_basis_s']:.0f}s "
            f"{snap['eta_basis']}) cache_hit={snap['cache_hit_rate']:.0%} "
            f"({snap['cache_hits']}/{snap['cache_hits'] + snap['cache_misses']}) "
            f"warm={snap['warm_cache_rows']} "
            f"analysed={snap['analysed']} failed={snap['failed']} "
            f"timeouts={snap['timeouts']} dropped={snap['dropped']} "
            f"model={snap['model']} prompt={snap['prompt_version']}"
        )

    def start(self) -> None:
        if self._started:
            return
        self._seed_warm_cache()
        self._started = True
        for idx in range(self.max_slots):
            self._workers.append(
                asyncio.create_task(self._worker_loop(), name=f"catalyst-worker-{idx}")
            )

    def _seed_warm_cache(self, *, now_ts: float | None = None) -> int:
        """Count rows already researched for this (model, prompt) before the run starts.

        Without this the first stats line reads ``cache_hit=0%`` even when the whole
        pre-run research cache is reusable, which is exactly the signal an operator
        uses to decide whether a fresh run is paying for the same markets twice.
        """
        if self._warm_cache_seeded:
            return self._warm_cache_rows
        self._warm_cache_seeded = True
        stats = catalyst_cache_stats(
            self.db_path,
            now=now_ts,
            model_name=self.model_name,
            prompt_version=self.prompt_version,
        )
        valid = int(stats.get("valid") or 0)
        rows = int(stats.get("rows") or 0)
        if valid > 0:
            self._warm_cache_rows = valid
            self._cache_hits += valid
            self._cache_checked += valid
        if rows:
            log.info(
                f"[CATALYST] Pre-run cache: {valid}/{rows} row(s) reusable for "
                f"model={self.model_name} prompt={self.prompt_version}; "
                "counted in the cache-hit metric."
            )
        return valid

    async def shutdown(self) -> None:
        for task in self._workers:
            if not task.done():
                task.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._started = False
        self._in_flight.clear()
        self._close_db_conn()

    def enqueue(
        self,
        markets: Sequence[tuple[str, str] | tuple[str, str, float]],
        *,
        replace_pending: bool = False,
        now_ts: float | None = None,
    ) -> int:
        """Queue/re-prioritize uncached markets in descending marginal-opportunity order.

        Never awaits analysis: this is a bookkeeping update that returns immediately, so a quoting
        tick that calls it can never be delayed by the model.  Markets whose cache row is valid for
        the current (model, prompt version) are dropped here; the rest are admitted highest
        priority first until the measured pending cap is full.
        """
        if not self._started:
            self.start()
        now = float(now_ts if now_ts is not None else time.time())
        parsed: list[tuple[str, str, float]] = []
        n_items = len(markets)
        for idx, entry in enumerate(markets):
            raw_cid = entry[0]
            raw_q = entry[1]
            prio = float(entry[2]) if len(entry) >= 3 and entry[2] is not None else float(n_items - idx)
            cid = str(raw_cid or "").strip()
            question = str(raw_q or "").strip()
            if cid and question:
                parsed.append((cid, question, prio))

        if replace_pending:
            fresh_cids = {cid for cid, _q, _p in parsed}
            for stale_cid in [k for k in self._pending if k not in fresh_cids]:
                self._pending.pop(stale_cid, None)

        # Fast path: rows already confirmed cached this run (unexpired) and markets already
        # queued or running are known-uncached, so a periodic re-triage tick performs no SQLite
        # round trip at all.  Only genuinely unseen markets hit the database.
        to_check: list[tuple[str, str, float]] = []
        for cid, question, prio in parsed:
            if cid in self._in_flight:
                continue
            memo = self._known_cached_until.get(cid)
            if memo is not None:
                cached_until, cached_question = memo
                if cached_question == question and now < cached_until:
                    self._cache_hits += 1
                    self._pending.pop(cid, None)
                    continue
                # Expired, or the question was reworded/re-resolved: re-check the database.
                self._known_cached_until.pop(cid, None)
            if cid in self._pending:
                self._seq += 1
                self._pending[cid] = (prio, self._seq, question)
                continue
            to_check.append((cid, question, prio))

        cached_map = (
            get_cached_catalyst_analyses_bulk(
                self.db_path,
                [cid for cid, _q, _p in to_check],
                now=now,
                model_name=self.model_name,
                prompt_version=self.prompt_version,
            )
            if to_check
            else {}
        )
        self._cache_checked += len(to_check)
        added = 0
        for cid, question, prio in to_check:
            cached = cached_map.get(cid)
            # A reworded/re-resolved question invalidates the analysis even when unexpired.
            if cached is not None and str(cached.get("question") or "").strip() == question:
                self._cache_hits += 1
                self._pending.pop(cid, None)
                self._remember_cached(cid, cached, now=now, question=question)
                continue
            is_new = cid not in self._pending
            self._seq += 1
            self._pending[cid] = (prio, self._seq, question)
            if is_new:
                added += 1

        dropped = self._trim_pending_to_cap()
        if self._pending:
            self._idle_event.clear()
            self._work_avail.set()
        elif not self._in_flight:
            self._idle_event.set()
        if added > 0 or dropped > 0:
            hit_rate = self._cache_hits / max(1, self._cache_checked)
            log.info(
                f"[CATALYST] Queued {added} uncached market(s) "
                f"(pending={len(self._pending)}/{self._pending_cap}, replaced={replace_pending}, "
                f"dropped={dropped}, cache_hit={hit_rate:.0%} "
                f"({self._cache_hits}/{self._cache_checked}))."
            )
        self._maybe_log_stats()
        return added

    def _db_conn(self) -> sqlite3.Connection:
        """Open (once) the run-scoped catalyst write connection."""
        conn = self._catalyst_conn
        if conn is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS};")
            ensure_catalyst_schema(conn)
            self._catalyst_conn = conn
        return conn

    def _close_db_conn(self) -> None:
        conn = self._catalyst_conn
        self._catalyst_conn = None
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    def _remember_cached(
        self,
        cid: str,
        cached: dict[str, Any],
        *,
        now: float,
        question: str,
    ) -> None:
        """Memoise a cache row's expiry so re-triage ticks skip SQLite entirely."""
        expiries: list[float] = []
        valid_until = cached.get("valid_until_ts")
        if valid_until is not None:
            expiries.append(float(valid_until))
        next_ts = cached.get("next_event_ts")
        if next_ts is None and cached.get("next_event_utc"):
            try:
                dt = datetime.fromisoformat(str(cached["next_event_utc"]).replace("Z", "+00:00"))
                next_ts = (dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)).timestamp()
            except ValueError:
                next_ts = None
        if next_ts is not None:
            expiries.append(float(next_ts))
        self._known_cached_until[cid] = (
            min(expiries) if expiries else now + max(0.0, self.unscheduled_ttl_seconds),
            str(question),
        )

    def _trim_pending_to_cap(self) -> int:
        """Keep only the highest-opportunity markets so the backlog stays bounded."""
        overflow = len(self._pending) - max(1, self._pending_cap)
        if overflow <= 0:
            return 0
        ordered = sorted(
            self._pending.items(),
            key=lambda kv: (kv[1][0], -kv[1][1]),
        )
        dropped = 0
        for cid, _entry in ordered[:overflow]:
            self._pending.pop(cid, None)
            dropped += 1
        self._dropped_total += dropped
        return dropped

    async def wait_idle(self, timeout: float = 10.0) -> None:
        """Wait until queued items finish (useful in tests)."""
        if not self._pending and not self._in_flight:
            return
        await asyncio.wait_for(self._idle_event.wait(), timeout=timeout)

    async def _is_llm_available(self, client: httpx.AsyncClient) -> bool:
        if self._analyzer_fn is not None:
            return True
        now = time.monotonic()
        if now - self._last_gpu_check_ts >= 30.0 and self._auto_gpu_slots:
            self._last_gpu_check_ts = now
            # Prefer the server's own measurements (total_slots, ctx, KV-cache pressure) over a
            # GPU-name heuristic; fall back to nvidia-smi only when /props cannot be probed.
            measured = await asyncio.to_thread(probe_server_slot_budget, self.llm_url)
            if measured is not None:
                measured_slots, _measured_ctx, why = measured
                self._active_slot_cap = min(self.max_slots, max(1, int(measured_slots)))
                if why != self._last_slot_reason:
                    self._last_slot_reason = why
                    log.info(
                        f"[CATALYST] Slot budget re-measured: cap={self._active_slot_cap} "
                        f"of {self.max_slots} ({why})."
                    )
            else:
                rec_slots, _rec_ctx, why = await asyncio.to_thread(detect_gpu_slot_budget)
                self._active_slot_cap = min(self.max_slots, max(1, int(rec_slots)))
                if why != self._last_slot_reason:
                    self._last_slot_reason = why
                    log.info(
                        f"[CATALYST] Slot budget from GPU heuristic: cap={self._active_slot_cap} "
                        f"of {self.max_slots} ({why})."
                    )
        if now - self._last_health_check_ts < 30.0:
            return self._last_health_ok
        self._last_health_check_ts = now
        try:
            r = await client.get(f"{self.llm_url}/health", timeout=1.5)
            self._last_health_ok = r.status_code == 200
        except Exception:
            self._last_health_ok = False
        return self._last_health_ok

    async def _erase_slot(self, client: httpx.AsyncClient, slot_id: int) -> None:
        if self.max_slots <= 1 or self._analyzer_fn is not None:
            return
        try:
            await client.post(f"{self.llm_url}/slots/{int(slot_id)}?action=erase", timeout=3.0)
        except Exception:
            pass

    async def _worker_loop(self) -> None:
        async with httpx.AsyncClient() as client:
            while True:
                while not self._pending:
                    self._work_avail.clear()
                    await self._work_avail.wait()
                cid = max(
                    self._pending,
                    key=lambda k: (self._pending[k][0], -self._pending[k][1]),
                )
                _prio, _seq, question = self._pending.pop(cid)
                if not self._pending:
                    self._work_avail.clear()
                self._in_flight.add(cid)
                slot_id = await self._slot_queue.get()
                # Only real analyses feed the latency/ETA measurement; gated retries do not.
                attempt_started: float | None = None
                try:
                    if not await self._is_llm_available(client):
                        self._pending.setdefault(cid, (_prio, _seq, question))
                        self._work_avail.set()
                        await asyncio.sleep(30.0)
                        continue
                    if self._auto_gpu_slots and slot_id >= self._active_slot_cap:
                        self._pending.setdefault(cid, (_prio, _seq, question))
                        self._work_avail.set()
                        await asyncio.sleep(10.0)
                        continue
                    attempt_started = time.monotonic()
                    coro = (
                        self._analyzer_fn(cid, question, slot_id)
                        if self._analyzer_fn is not None
                        else self._analyze_one_via_llm(client, cid, question, slot_id)
                    )
                    # One stuck request must never pin a slot: bound the whole per-market analysis.
                    analyzed = await asyncio.wait_for(coro, timeout=self.market_timeout_seconds)
                    if analyzed is not None:
                        now_ts = time.time()
                        valid_until = None
                        if analyzed.get("next_event_utc") is None and self.unscheduled_ttl_seconds > 0.0:
                            valid_until = now_ts + self.unscheduled_ttl_seconds
                        # One long-lived connection for the run: a per-row connect()/DDL/commit on
                        # Windows costs several milliseconds of the shared event loop.  The write
                        # itself is still synchronous and bounded by one row commit.
                        save_catalyst_analysis_to_db(
                            self._db_conn(),
                            cid,
                            question=question,
                            regime=str(analyzed.get("regime") or "slow_burn"),
                            next_event_utc=analyzed.get("next_event_utc"),
                            intermediate_swing_risks=analyzed.get("intermediate_swing_risks") or [],
                            summary=analyzed,
                            model_name=self.model_name,
                            analyzed_ts=now_ts,
                            valid_until_ts=valid_until,
                            prompt_version=self.prompt_version,
                            ensure_schema=False,
                        )
                        # Rebuild the row locally instead of re-reading SQLite (one fewer
                        # round-trip on the analysis critical path).
                        saved = {
                            "condition_id": cid,
                            "question": question,
                            "regime": str(analyzed.get("regime") or "slow_burn"),
                            "next_event_utc": analyzed.get("next_event_utc"),
                            "intermediate_swing_risks": analyzed.get("intermediate_swing_risks") or [],
                            "summary": analyzed,
                            "model_name": self.model_name,
                            "prompt_version": self.prompt_version,
                            "analyzed_ts": now_ts,
                            "valid_until_ts": valid_until,
                        }
                        self._remember_cached(cid, saved, now=now_ts, question=question)
                        self._analysed_total += 1
                        log.info(
                            f"[CATALYST] Cached {cid[:12]} | regime={analyzed.get('regime')} "
                            f"status={analyzed.get('event_status')} next={analyzed.get('next_event_utc')} "
                            f"in {time.monotonic() - attempt_started:.1f}s"
                        )
                        if self._on_complete is not None:
                            cb_res = self._on_complete(cid, saved)
                            if asyncio.iscoroutine(cb_res):
                                await cb_res
                    else:
                        self._failed_total += 1
                except TimeoutError:
                    self._timeout_total += 1
                    self._failed_total += 1
                    log.warning(
                        f"[CATALYST] Analysis for {cid[:12]} exceeded "
                        f"{self.market_timeout_seconds:.0f}s per-market timeout; slot released."
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - background worker must stay alive
                    self._failed_total += 1
                    log.warning(f"[CATALYST] Background analysis failed for {cid[:12]}: {exc}")
                finally:
                    if attempt_started is not None:
                        self.record_measured_latency(time.monotonic() - attempt_started)
                    await self._erase_slot(client, slot_id)
                    self._slot_queue.put_nowait(slot_id)
                    self._in_flight.discard(cid)
                    if not self._pending and not self._in_flight:
                        self._idle_event.set()
                    self._maybe_log_stats()

    async def _analyze_one_via_llm(
        self,
        client: httpx.AsyncClient,
        condition_id: str,
        question: str,
        slot_id: int,
    ) -> dict[str, Any] | None:
        q1 = question
        q2 = f"{question} official date schedule calendar 2026 2027"
        obs1, obs2 = await asyncio.gather(
            asyncio.to_thread(_default_web_search, q1),
            asyncio.to_thread(_default_web_search, q2),
        )
        tool_trace: list[dict[str, Any]] = [
            {"tool": "web_search", "args": {"query": q1}},
            {"tool": "web_search", "args": {"query": q2}},
        ]
        tool_outputs: list[str] = [obs1, obs2]
        prefetch_urls = _pick_prefetch_urls([obs1, obs2], limit=2)
        fetched_blocks: list[str] = []
        if prefetch_urls:
            pages = await asyncio.gather(*[_default_fetch_page(client, u) for u in prefetch_urls])
            for url_str, page_obs in zip(prefetch_urls, pages):
                tool_trace.append({"tool": "fetch_page", "args": {"url": url_str}})
                tool_outputs.append(page_obs)
                fetched_blocks.append(f"Page ({url_str}): {page_obs}")
        now_dt = datetime.now(UTC)
        now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        from polymarketbot.strategy.reward.scanner.candidates import (
            extract_explicit_market_event,
        )

        exp_dt, exp_src = extract_explicit_market_event(question, now_dt)
        exp_line = (
            f"Deterministically parsed question date/time hint ({exp_src}): {exp_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}\n"
            if exp_dt is not None
            else ""
        )
        user_content = (
            f"Current date/time UTC: {now_iso}\n"
            f"Condition ID: {condition_id}\n"
            f"{exp_line}"
            f"Research this Polymarket market and confirm/adjust event timing, intermediate swing risks, and exit lead time in JSON:\n"
            f"Question: {question}\n\n"
            f"Pre-fetched search evidence:\nSearch 1 ({q1}): {obs1}\nSearch 2 ({q2}): {obs2}"
        )
        if fetched_blocks:
            user_content += "\n\nPre-fetched primary pages:\n" + "\n".join(fetched_blocks)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        max_tool_turns = 1 if fetched_blocks else 2
        repair_attempts = 0
        followup_done = False
        fallback_parsed: dict[str, Any] | None = None
        for step in range(max_tool_turns + 4):
            is_final_wrap = (step >= max_tool_turns) or followup_done or (repair_attempts > 0)
            req_messages = list(messages)
            if step == max_tool_turns and not followup_done and repair_attempts == 0:
                req_messages.append(
                    {
                        "role": "user",
                        "content": "Tools disabled. Output ONLY strict JSON backed by verbatim quotes & URLs from evidence above.",
                    }
                )
            payload: dict[str, Any] = {
                "model": self.model_name,
                "messages": req_messages,
                "tools": _TOOLS_SCHEMA,
                "chat_template_kwargs": {"reasoning_effort": self.reasoning_effort},
                "temperature": 1.0,
                "top_p": 0.95,
                "top_k": 20,
                "min_p": 0.0,
            }
            if self.max_slots > 1:
                payload["id_slot"] = int(slot_id)
            if self.reasoning_budget >= 0:
                payload["reasoning_budget_tokens"] = int(self.reasoning_budget)
            if not is_final_wrap:
                payload["tool_choice"] = "auto"
                if self.reasoning_budget >= 0:
                    payload["reasoning_budget_tokens"] = int(self.reasoning_budget)
            else:
                # Keep `tools` + thinking template intact so KV cache stays warm; cap wrap reasoning
                # at wrap_reasoning_budget (0 on repeat repairs) to read new tool outputs without loops.
                payload["tool_choice"] = "none"
                if self.reasoning_budget >= 0:
                    payload["reasoning_budget_tokens"] = (
                        0 if repair_attempts > 0 else int(self.wrap_reasoning_budget)
                    )
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "catalyst_analysis", "strict": True, "schema": CATALYST_JSON_SCHEMA},
                }
            r = await client.post(f"{self.llm_url}/v1/chat/completions", json=payload, timeout=240.0)
            if r.status_code == 400 and "response_format" in payload:
                payload.pop("response_format", None)
                r = await client.post(f"{self.llm_url}/v1/chat/completions", json=payload, timeout=240.0)
            if r.status_code != 200:
                return fallback_parsed
            msg = r.json()["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            messages.append(msg)
            if not tcalls:
                raw_parsed = _extract_json(str(msg.get("content") or ""))
                if raw_parsed is None and repair_attempts < 2:
                    repair_attempts += 1
                    messages.append({"role": "user", "content": "Output valid JSON matching the exact schema."})
                    continue
                if raw_parsed is not None and not followup_done and needs_swing_risk_followup(raw_parsed, now_utc=datetime.now(UTC)):
                    followup_done = True
                    fallback_parsed = raw_parsed
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Tools disabled. Populate any upcoming pre-resolution intermediate_swing_risks "
                                "with verbatim quotes & source_urls from tool text above, or keep [] if none."
                            ),
                        }
                    )
                    continue
                cand = raw_parsed if raw_parsed is not None else fallback_parsed
                if cand is None:
                    return None
                obs_urls = collect_observed_urls(tool_trace, tool_outputs)
                _, rep = sanitize_catalyst_analysis(
                    cand,
                    now_utc=datetime.now(UTC),
                    observed_urls=obs_urls,
                    tool_trace=tool_trace,
                    tool_outputs=tool_outputs,
                    enforce_quote_grounding=True,
                    fail_closed=False,
                )
                hard_repairs = [item for item in (rep.get("repair_reasons") or []) if not item.startswith("past swing")]
                if hard_repairs and repair_attempts < 2:
                    repair_attempts += 1
                    fallback_parsed = cand
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Verification failed: "
                                + "; ".join(hard_repairs[:4])
                                + ". Fix using ONLY exact verbatim substrings and tool URLs above, or abstain with null."
                            ),
                        }
                    )
                    continue
                cleaned, _ = sanitize_catalyst_analysis(
                    cand,
                    now_utc=datetime.now(UTC),
                    observed_urls=obs_urls,
                    tool_trace=tool_trace,
                    tool_outputs=tool_outputs,
                    enforce_quote_grounding=True,
                    fail_closed=True,
                )
                return cleaned

            batch_tcs = tcalls[:4]
            async def _exec_tc(tc: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
                fn = tc["function"]["name"]
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except Exception:
                    args = {}
                if fn == "web_search":
                    out = await asyncio.to_thread(_default_web_search, str(args.get("query") or question))
                elif fn == "fetch_page":
                    out = await _default_fetch_page(client, str(args.get("url") or ""))
                else:
                    out = json.dumps({"error": f"unknown tool {fn}"})
                return fn, {"tool": fn, "args": args}, out

            done_tcs = await asyncio.gather(*[_exec_tc(tc) for tc in batch_tcs])
            for tc, (_fn, tr_entry, out_str) in zip(batch_tcs, done_tcs):
                tool_trace.append(tr_entry)
                tool_outputs.append(out_str)
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out_str})
        return fallback_parsed


def _default_llama_server_bin() -> Path | None:
    """Resolve local CUDA llama-server binary if available on disk."""
    candidates: list[Path] = []
    env_bin = os.environ.get("POLYMARKET_LLAMA_SERVER_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    repo_root = Path(__file__).resolve().parents[4]
    candidates.extend(
        [
            Path(r"C:\Users\Sivasai\Documents\GitHub\qwen\llama.cpp\build-cuda\bin\llama-server.exe"),
            repo_root / "infra" / "browser_bench" / "bin" / "llama_cpp" / "llama-server.exe",
        ]
    )
    which_bin = shutil.which("llama-server")
    if which_bin:
        candidates.append(Path(which_bin))
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def _default_bonsai_model_path() -> Path | None:
    """Resolve Ternary-Bonsai-2.5-27B GGUF weights if present locally."""
    candidates: list[Path] = []
    env_model = os.environ.get("POLYMARKET_BONSAI_MODEL_PATH")
    if env_model:
        candidates.append(Path(env_model))
    repo_root = Path(__file__).resolve().parents[4]
    candidates.extend(
        [
            repo_root / "infra" / "browser_bench" / "models" / "Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf",
            Path(r"C:\Users\Sivasai\Documents\GitHub\qwen\model\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf"),
        ]
    )
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def build_bonsai_server_command(
    *,
    server_bin: str | Path,
    model_path: str | Path,
    host: str,
    port: str,
    ctx_total: int,
    slots: int,
    reasoning_budget: int,
    slot_cache_dir: str | Path,
) -> list[str]:
    """Build the llama-server argv for one unified KV pool shared by ``slots`` agents.

    ``-c`` is the total pool, not a per-slot context: ``--kv-unified`` lets a slot that is
    actually generating take context the idle slots are not using.  ``--kv-unified-per-slot``
    is deliberately never passed: a fixed per-slot slice would cap a busy slot at 1/``slots``
    of a pool that is otherwise free.
    """
    cmd = [
        str(server_bin),
        "-m",
        str(model_path),
        "--host",
        host,
        "--port",
        port,
        "-ngl",
        "99",
        "-c",
        str(int(ctx_total)),
        "--parallel",
        str(int(slots)),
        "--jinja",
        "-fa",
        "on",
        "-ctk",
        "kvarn4",
        "-ctv",
        "kvarn4",
        "--kv-tail-tokens",
        "1024",
        "--no-kv-flagrot",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "2",
        "--no-warmup",
        "--kv-unified",
        "--reasoning-budget",
        str(int(reasoning_budget)),
    ]
    if int(slots) > 1:
        cmd.extend(["--slot-save-path", str(slot_cache_dir)])
    return cmd


class LocalBonsaiServer:
    """Manage or attach to the local Bonsai llama-server instance cleanly."""

    def __init__(
        self,
        *,
        llm_url: str = _DEFAULT_LLM_URL,
        reasoning_budget: int = 1024,
        startup_timeout_s: float = 90.0,
    ) -> None:
        self.llm_url = str(llm_url).rstrip("/")
        self.reasoning_budget = int(reasoning_budget)
        self.startup_timeout_s = float(startup_timeout_s)
        self._proc: subprocess.Popen[str] | None = None
        self._log_fh: Any | None = None
        self.slots: int | None = None
        self.ctx_size: int | None = None
        self.slot_reason: str = ""

    def _is_healthy(self) -> bool:
        try:
            r = httpx.get(f"{self.llm_url}/health", timeout=1.5)
            return r.status_code == 200
        except Exception:
            return False

    def ensure_running(self) -> bool:
        """Attach to an existing server or spawn llama-server with GPU auto-slots."""
        if self._is_healthy():
            measured = probe_server_slot_budget(self.llm_url)
            if measured is not None:
                self.slots, self.ctx_size, self.slot_reason = measured
            else:
                self.slots, self.ctx_size, self.slot_reason = detect_gpu_slot_budget()
            log.info(
                f"[CATALYST] Attached to existing Bonsai server at {self.llm_url} "
                f"(slot cap={self.slots}, "
                f"-c {int(self.ctx_size or 0)} (unified total, dynamic per slot), "
                f"{self.slot_reason})."
            )
            return True
        if self._proc is not None and self._proc.poll() is None:
            return False

        server_bin = _default_llama_server_bin()
        model_path = _default_bonsai_model_path()
        if server_bin is None or model_path is None:
            log.info(
                "[CATALYST] Local Bonsai binary/model not found; "
                "optimistic catalyst researcher will wait for external /health."
            )
            return False

        slots, ctx_size, reason = detect_gpu_slot_budget()
        self.slots, self.ctx_size, self.slot_reason = slots, ctx_size, reason
        parsed = urlparse(self.llm_url)
        host = parsed.hostname or "127.0.0.1"
        port = str(parsed.port or 2207)
        slot_cache_dir = Path("data/catalyst_slot_cache")
        if int(slots) > 1:
            slot_cache_dir.mkdir(parents=True, exist_ok=True)

        cmd = build_bonsai_server_command(
            server_bin=server_bin,
            model_path=model_path,
            host=host,
            port=port,
            ctx_total=int(ctx_size),
            slots=int(slots),
            reasoning_budget=int(self.reasoning_budget),
            slot_cache_dir=slot_cache_dir,
        )
        env = os.environ.copy()
        env["GGML_CUDA_GRAPH_OPT"] = "1"
        log_path = Path("data/logs/llama_server_bonsai.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_fh = open(log_path, "w", encoding="utf-8")
        popen_kwargs: dict[str, Any] = {
            "stdout": self._log_fh,
            "stderr": subprocess.STDOUT,
            "env": env,
            "text": True,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        log.info(
            f"[CATALYST] Launching Bonsai llama-server on {self.llm_url} "
            f"(slots={slots}, -c {int(ctx_size)} (unified total, dynamic per slot), "
            f"reason={reason})."
        )
        self._proc = subprocess.Popen(cmd, **popen_kwargs)
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                code = self._proc.returncode
                self.stop()
                log.warning(f"[CATALYST] Bonsai llama-server exited early ({code}); check {log_path}.")
                return False
            if self._is_healthy():
                log.info(f"[CATALYST] Bonsai llama-server healthy on {self.llm_url}.")
                return True
            time.sleep(0.5)
        log.warning(f"[CATALYST] Bonsai llama-server timed out after {self.startup_timeout_s:.0f}s.")
        self.stop()
        return False

    def stop(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None


class CatalystResearchThreadBridge:
    """Host async ``CatalystQueueCoordinator`` cleanly inside a synchronous engine."""

    def __init__(
        self,
        *,
        db_path: str | Path,
        start_server: bool = False,
        llm_url: str | None = None,
        max_slots: int | None = None,
        server_factory: Callable[..., Any] | None = None,
        coordinator_factory: Callable[..., CatalystQueueCoordinator] | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.start_server = bool(start_server)
        self.llm_url = str(llm_url or os.environ.get("POLYMARKET_CATALYST_LLM_URL") or _DEFAULT_LLM_URL).rstrip("/")
        self.max_slots = max_slots
        self._server_factory = server_factory or LocalBonsaiServer
        self._coordinator_factory = coordinator_factory or CatalystQueueCoordinator
        self._server: Any | None = None
        self._coordinator: CatalystQueueCoordinator | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop_req = threading.Event()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_req.clear()
        self._ready.clear()
        self._thread = threading.Thread(
            target=self._run_thread,
            name="catalyst-research-loop",
            daemon=True,
        )
        self._thread.start()
        self._ready.wait(timeout=5.0)

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._async_main())
        finally:
            loop.close()
            self._loop = None

    async def _async_main(self) -> None:
        slots = self.max_slots
        if self.start_server:
            srv = self._server_factory(llm_url=self.llm_url)
            self._server = srv
            # Load Bonsai off the main trading tick so quoting starts immediately.
            ok = await asyncio.to_thread(srv.ensure_running)
            if ok and slots is None and getattr(srv, "slots", None) is not None:
                slots = int(srv.slots)
        if self._stop_req.is_set():
            self._ready.set()
            return
        coord = self._coordinator_factory(
            db_path=self.db_path,
            llm_url=self.llm_url,
            max_slots=slots,
        )
        coord.start()
        self._coordinator = coord
        self._ready.set()
        while not self._stop_req.is_set():
            await asyncio.sleep(0.25)
        await coord.shutdown()
        self._coordinator = None

    def enqueue(
        self,
        markets: Sequence[tuple[str, str] | tuple[str, str, float]],
        *,
        replace_pending: bool = True,
        now_ts: float | None = None,
    ) -> None:
        loop = self._loop
        coord = self._coordinator
        if loop is None or coord is None or self._stop_req.is_set() or not markets:
            return
        items = list(markets)
        try:
            loop.call_soon_threadsafe(
                coord.enqueue,
                items,
            ) if (not replace_pending and now_ts is None) else loop.call_soon_threadsafe(
                lambda: coord.enqueue(items, replace_pending=replace_pending, now_ts=now_ts)
            )
        except RuntimeError:
            pass

    def stop(self) -> None:
        self._stop_req.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=8.0)
        self._thread = None
        if self._server is not None:
            try:
                self._server.stop()
            finally:
                self._server = None
