"""Non-blocking background 4-slot catalyst researcher with SQLite caching and pre-event gating."""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from polymarketbot.live.store import (
    get_cached_catalyst_analyses_bulk,
    get_cached_catalyst_analysis,
    save_catalyst_analysis_to_db,
)
from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.catalyst_guard import (
    CATALYST_JSON_SCHEMA,
    collect_observed_urls,
    compact_evidence_text,
    detect_gpu_slot_budget,
    needs_swing_risk_followup,
    sanitize_catalyst_analysis,
)

log = get_logger(__name__)

_DEFAULT_LLM_URL = "http://127.0.0.1:2207"
_DEFAULT_UNSCHEDULED_TTL_SECONDS = 12 * 3600.0
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")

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
    """Async multi-slot background worker that researches uncached markets into SQLite."""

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
    ) -> None:
        self.db_path = Path(db_path)
        self.llm_url = str(llm_url or os.environ.get("POLYMARKET_CATALYST_LLM_URL") or _DEFAULT_LLM_URL).rstrip("/")
        self.model_name = model_name
        env_slots = os.environ.get("POLYMARKET_CATALYST_SLOTS")
        if max_slots is not None:
            resolved_slots = int(max_slots)
            self._auto_gpu_slots = False
        elif env_slots:
            resolved_slots = int(env_slots)
            self._auto_gpu_slots = False
        else:
            resolved_slots, _ctx, slot_reason = detect_gpu_slot_budget()
            self._auto_gpu_slots = True
            log.info(f"[CATALYST] GPU auto-slot selection: {resolved_slots} slot(s) ({slot_reason}).")
        self.max_slots = max(1, resolved_slots)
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

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        for idx in range(self.max_slots):
            self._workers.append(
                asyncio.create_task(self._worker_loop(), name=f"catalyst-worker-{idx}")
            )

    async def shutdown(self) -> None:
        for task in self._workers:
            if not task.done():
                task.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._started = False
        self._in_flight.clear()

    def enqueue(
        self,
        markets: Sequence[tuple[str, str] | tuple[str, str, float]],
        *,
        replace_pending: bool = False,
        now_ts: float | None = None,
    ) -> int:
        """Queue/re-prioritize uncached markets in descending marginal-opportunity order."""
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

        to_check = [
            (cid, question, prio)
            for cid, question, prio in parsed
            if cid not in self._in_flight
        ]
        cached_map = (
            get_cached_catalyst_analyses_bulk(
                self.db_path, [cid for cid, _q, _p in to_check], now=now
            )
            if to_check
            else {}
        )
        added = 0
        for cid, question, prio in to_check:
            if cid in cached_map:
                self._pending.pop(cid, None)
                continue
            is_new = cid not in self._pending
            self._seq += 1
            self._pending[cid] = (prio, self._seq, question)
            if is_new:
                added += 1

        if self._pending:
            self._idle_event.clear()
            self._work_avail.set()
        elif not self._in_flight:
            self._idle_event.set()
        if added > 0:
            log.info(
                f"[CATALYST] Queued {added} uncached market(s) "
                f"(pending={len(self._pending)}, replace={replace_pending})."
            )
        return added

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
            rec_slots, _rec_ctx, _why = await asyncio.to_thread(detect_gpu_slot_budget)
            self._active_slot_cap = min(self.max_slots, rec_slots)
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
                    analyzed = await (
                        self._analyzer_fn(cid, question, slot_id)
                        if self._analyzer_fn is not None
                        else self._analyze_one_via_llm(client, cid, question, slot_id)
                    )
                    if analyzed is not None:
                        now_ts = time.time()
                        valid_until = None
                        if analyzed.get("next_event_utc") is None and self.unscheduled_ttl_seconds > 0.0:
                            valid_until = now_ts + self.unscheduled_ttl_seconds
                        save_catalyst_analysis_to_db(
                            self.db_path,
                            cid,
                            question=question,
                            regime=str(analyzed.get("regime") or "slow_burn"),
                            next_event_utc=analyzed.get("next_event_utc"),
                            intermediate_swing_risks=analyzed.get("intermediate_swing_risks") or [],
                            summary=analyzed,
                            model_name=self.model_name,
                            analyzed_ts=now_ts,
                            valid_until_ts=valid_until,
                        )
                        saved = get_cached_catalyst_analysis(self.db_path, cid, now=now_ts) or analyzed
                        log.info(
                            f"[CATALYST] Cached {cid[:12]} | regime={analyzed.get('regime')} "
                            f"status={analyzed.get('event_status')} next={analyzed.get('next_event_utc')}"
                        )
                        if self._on_complete is not None:
                            cb_res = self._on_complete(cid, saved)
                            if asyncio.iscoroutine(cb_res):
                                await cb_res
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001 - background worker must stay alive
                    log.warning(f"[CATALYST] Background analysis failed for {cid[:12]}: {exc}")
                finally:
                    await self._erase_slot(client, slot_id)
                    self._slot_queue.put_nowait(slot_id)
                    self._in_flight.discard(cid)
                    if not self._pending and not self._in_flight:
                        self._idle_event.set()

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
        from polymarketbot.strategy.reward.scanner.candidates import extract_explicit_market_event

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
            self.slots, self.ctx_size, self.slot_reason = detect_gpu_slot_budget()
            log.info(
                f"[CATALYST] Attached to existing Bonsai server at {self.llm_url} "
                f"(auto-slot cap={self.slots}, {self.slot_reason})."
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
            str(int(ctx_size)),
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
            str(self.reasoning_budget),
        ]
        if int(slots) > 1:
            slot_cache_dir = Path("data/catalyst_slot_cache")
            slot_cache_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--slot-save-path", str(slot_cache_dir)])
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
            f"(slots={slots}, ctx={ctx_size}, reason={reason})."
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
