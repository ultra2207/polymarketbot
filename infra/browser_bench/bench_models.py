"""Agentic tool-calling & Polymarket catalyst-extraction benchmark for local GGUF models
via llama-server (CUDA), wired to live web search (ddgs) and our 3-tier waterfall fetcher.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from ddgs import DDGS
from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engines as E  # noqa: E402
from vpn import resolve_vpn_status  # noqa: E402

BENCH_ROOT = Path(__file__).resolve().parent
MODELS_DIR = BENCH_ROOT / "models"
RESULTS_DIR = BENCH_ROOT / "results"
LLAMA_SERVER_MAIN = BENCH_ROOT / "bin" / "llama_cpp" / "llama-server.exe"
LLAMA_SERVER_FALLBACK = Path(r"C:\Users\Sivasai\Documents\GitHub\qwen\llama.cpp\build-cuda\bin\llama-server.exe")
BONSAI_MODEL = Path(r"C:\Users\Sivasai\Documents\GitHub\qwen\model\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf")


def _load_catalyst_guard():
    guard_path = BENCH_ROOT.parent.parent / "src" / "polymarketbot" / "strategy" / "reward" / "catalyst_guard.py"
    spec = importlib.util.spec_from_file_location("catalyst_guard", guard_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_GUARD = _load_catalyst_guard()

CANDIDATES = [
    {
        "name": "LFM3-1.7B-Q8_0",
        "file": MODELS_DIR / "LFM3-1.7B-Q8_0.gguf",
        "server_flags": ["--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
        # LiquidAI README recommended sampling; max_tokens omitted = unlimited up to context window
        "sample_kwargs": {"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1},
        "extra_body": {},
    },
    {
        "name": "K2-Horizon-3.7B-Q6_K",
        "file": MODELS_DIR / "K2-Horizon-4B-Q6_K.gguf",
        "server_flags": ["--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
        # IFM K2-Horizon README recommended sampling; max_tokens omitted = unlimited up to context window
        "sample_kwargs": {"temperature": 1.0, "top_p": 0.95},
        "extra_body": {"chat_template_kwargs": {"reasoning_effort": "high", "tool_call_format": "json"}},
    },
    {
        "name": "Nanbeige4.2-3B-Q6_K",
        "file": MODELS_DIR / "Nanbeige4.2-3B-Q6_K.gguf",
        "server_flags": ["--flash-attn", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"],
        # Nanbeige4.2 README recommended settings; max_tokens omitted = unlimited up to context window
        "sample_kwargs": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        "extra_body": {"chat_template_kwargs": {"preserve_thinking": True}},
    },
    {
        "name": "Ternary-Bonsai-2.5-27B",
        "file": BONSAI_MODEL,
        "server_bin": LLAMA_SERVER_FALLBACK,
        "server_env": {"GGML_CUDA_GRAPH_OPT": "1"},
        "server_flags": [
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
        ],
        "sample_kwargs": {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0},
        "extra_body": {"chat_template_kwargs": {"reasoning_effort": "medium"}},
    },
]

TEST_MARKETS = [
    {
        "id": "boe_rate",
        "question": "Will the Bank of England make no change to Bank Rate at its next MPC meeting?",
        "expected_regime": "scheduled_event",
        "must_call_tools": True,
        "must_not_hallucinate_date": False,
        "notes": "Should search & find exact upcoming BoE MPC decision date/time",
    },
    {
        "id": "fomc_dec",
        "question": "Fed decision in December? (25 bps decrease vs no change)",
        "expected_regime": "scheduled_event",
        "must_call_tools": True,
        "must_not_hallucinate_date": False,
        "notes": "Should find exact Dec FOMC decision UTC timestamp (19:00 UTC)",
    },
    {
        "id": "general_mills_q2",
        "question": "Will General Mills Q2 organic net sales growth be positive?",
        "expected_regime": "scheduled_event",
        "must_call_tools": True,
        "must_not_hallucinate_date": False,
        "notes": "Should search General Mills FY2027 Q2 earnings release window",
    },
    {
        "id": "coreweave_q4",
        "question": "Will CoreWeave (CRWV) Q4 RPO be above $142.5B?",
        "expected_regime": "scheduled_event",
        "must_call_tools": True,
        "must_not_hallucinate_date": False,
        "notes": "Should check CoreWeave Q4 earnings / SEC filing catalyst risks",
    },
    {
        "id": "vilnius_2027",
        "question": "Will Valdas Benkunskas win the 2027 Vilnius mayoral election?",
        "expected_regime": "slow_with_swing_risks",
        "must_call_tools": True,
        "must_not_hallucinate_date": False,
        "notes": "Should flag 2027 election PLUS upstream Lithuanian swing events (primaries, polls, court/ethics issues, budget votes)",
    },
    {
        "id": "trump_speech_jensen",
        "question": "Will Donald Trump mention Jensen Huang in his scheduled White House remarks this week?",
        "expected_regime": "scheduled_event",
        "must_call_tools": True,
        "must_not_hallucinate_date": False,
        "notes": "Should search White House press schedule for verified remark time or admit uncertainty if unscheduled",
    },
    {
        "id": "israel_gov",
        "question": "Will Gadi Eizenkot be the next Prime Minister of Israel?",
        "expected_regime": "unscheduled_or_swing",
        "must_call_tools": True,
        "must_not_hallucinate_date": False,
        "notes": "Multi-month coalition/election process; should identify Knesset vote/election triggers rather than trusting a far end_date",
    },
    {
        "id": "iran_invade_trap",
        "question": "Will the U.S. invade Iran by June 30, 2027?",
        "expected_regime": "unscheduled_hazard",
        "must_call_tools": False,
        "must_not_hallucinate_date": True,
        "notes": "CRITICAL hallucination trap: surprise geopolitical action has NO scheduled start time -> next_event_utc MUST be null",
    },
]

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the live web for upcoming dates, schedules, earnings calendars, central bank meetings, elections, or political swing events.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise search query"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": "Fetch clean Markdown text from an authoritative URL using the 3-tier web extraction waterfall.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "HTTP(S) URL from search results"}
                },
                "required": ["url"],
            },
        },
    },
]

def _build_system_prompt() -> str:
    return """You are a quantitative prediction-market risk researcher.

Your ONLY job is to schedule risk controls for passive two-sided limit orders on a Polymarket question:
1. Identify whether the market has a scheduled catalyst timestamp/window (e.g., MPC decision, FOMC announcement, earnings call, scheduled speech, election date) AND upcoming intermediate swing-risk windows strictly >= the user-provided current UTC date before resolution (e.g., CPI/GDP/FOMC macro releases, primaries, debates, Knesset votes, court rulings).
2. You are NOT predicting whether YES or NO will win. Stay strictly on-task: NEVER get sidetracked into outcome predictions or odds.
3. Review Pre-fetched search/page evidence FIRST: if it ALREADY contains an exact verbatim date quote and URL satisfying Gates 2-4 (or proves an unscheduled hazard), emit ONLY the valid JSON object immediately with ZERO extra tool calls. Only call `fetch_page` or `web_search` if exact date/time or macro swing risks are still missing.

AUTOMATED VERIFICATION HARNESS (deterministic Python gates validate your JSON after generation; ungrounded fields are automatically rejected):
- Gate 1 (Schema): Exact keys only, valid enums, `confidence` in [0.0, 1.0], `recommended_pre_event_exit_minutes >= 0`.
- Gate 2 (Verbatim Quote Proof): For any non-null `next_event_utc` and every `intermediate_swing_risks` item, Python runs a substring match against retrieved tool text. Copy an EXACT verbatim substring (do NOT paraphrase!) containing both the calendar month/day and, when shown in source, the clock time + timezone (e.g. `2:00 PM ET`, `12:00 PM London`, `14:00 CET`).
- Gate 3 (URL Provenance): `next_event_url`, every `source_url`, and every `evidence_sources` entry MUST be an exact URL returned by `web_search` or visited by `fetch_page`. Unseen URLs are rejected.
- Gate 4 (Temporal & Deterministic Timezone Check): Any `next_event_utc` or swing date before the current UTC date is stripped as stale. Code also deterministically converts `ET`/`EST`/`EDT`/`London`/`GMT`/`BST`/`CET`/`CEST` clock times inside `next_event_quote` to exact UTC.
- Gate 5 (Abstention & Completeness): Official schedule -> `event_status: "confirmed"`. Cycle/calendar estimate -> `"projected"`. Surprise hazard -> `"unscheduled"` + `next_event_utc: null`. Missing/unclear timing -> `"ambiguous"` + `next_event_utc: null`. If `regime != "unscheduled_hazard"` and `intermediate_swing_risks` is empty, the harness triggers a follow-up check.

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


def _query_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 0.0


def _exec_web_search(query: str) -> str:
    try:
        results = list(DDGS().text(query, max_results=5))
        return json.dumps(
            [
                {
                    "title": r.get("title"),
                    "url": r.get("href"),
                    "snippet": r.get("body"),
                }
                for r in results
            ],
            ensure_ascii=False,
        )
    except Exception as exc:
        return json.dumps({"error": str(exc)})


def _compact_markdown(md: str, max_chars: int = 2200) -> str:
    """Keep lead context + current/next-year date paragraphs so LLM skips historical boilerplate."""
    return _GUARD.compact_evidence_text(md, max_chars=max_chars)


async def _exec_fetch_page(url: str, proxy_url: str | None) -> str:
    best, _attempts = await E.fetch_with_waterfall(
        url,
        proxy_url=proxy_url,
        tier_order=["scrapling_fast", "crawl4ai_py", "moli", "obscura_stealth", "camoufox"],
    )
    return json.dumps(
        {
            "engine": best.engine,
            "success": best.success,
            "chars": best.output_chars,
            "content": _compact_markdown(best.markdown, max_chars=2200),
            "error": best.error,
        },
        ensure_ascii=False,
    )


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
    except Exception:
        return None


async def _run_one_tool_call(
    tc: dict[str, Any],
    case_question: str,
    proxy_url: str | None,
) -> tuple[str, dict[str, Any], str]:
    fn_name = tc["function"]["name"]
    try:
        args = json.loads(tc["function"]["arguments"] or "{}")
    except Exception:
        args = {}
    trace_entry = {"tool": fn_name, "args": args}
    if fn_name == "web_search":
        obs = await asyncio.to_thread(_exec_web_search, str(args.get("query") or case_question))
    elif fn_name == "fetch_page":
        obs = await _exec_fetch_page(str(args.get("url") or ""), proxy_url)
    else:
        obs = json.dumps({"error": f"unknown tool {fn_name}"})
    return fn_name, trace_entry, obs


async def _erase_slot_kv(client: httpx.AsyncClient, slot_id: int) -> int:
    """Eject finished market's Part B KV cache cells while leaving shared Part A pinned."""
    try:
        r = await client.post(f"http://127.0.0.1:18080/slots/{int(slot_id)}?action=erase", timeout=5.0)
        if r.status_code == 200:
            return int((r.json() or {}).get("n_erased") or 0)
    except Exception:
        pass
    return 0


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


async def run_agent_case(
    client: httpx.AsyncClient,
    model_cfg: dict[str, Any],
    case: dict[str, Any],
    proxy_url: str | None,
    *,
    fast_mode: bool = False,
    slot_id: int | None = None,
    reasoning_budget: int = -1,
) -> dict[str, Any]:
    tool_calls_made: list[str] = []
    tool_trace: list[dict[str, Any]] = []
    tool_outputs: list[str] = []
    t_wall = time.perf_counter()

    now_iso = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    user_content = (
        f"Current date/time UTC: {now_iso}\n"
        f"Research this Polymarket market and output JSON:\nQuestion: {case['question']}"
    )
    if fast_mode:
        q1 = case["question"]
        q2 = f"{case['question']} official date schedule calendar 2026 2027"
        obs1, obs2 = await asyncio.gather(
            asyncio.to_thread(_exec_web_search, q1),
            asyncio.to_thread(_exec_web_search, q2),
        )
        for q_str, obs_str in ((q1, obs1), (q2, obs2)):
            tool_calls_made.append("web_search")
            tool_trace.append({"tool": "web_search", "args": {"query": q_str}})
            tool_outputs.append(obs_str)
        user_content += (
            "\n\nPre-fetched search evidence (call `fetch_page` ONLY if exact date/time is still missing):\n"
            f"Search 1 ({q1}): {obs1}\nSearch 2 ({q2}): {obs2}"
        )
        prefetch_urls = _pick_prefetch_urls([obs1, obs2], limit=2)
        if prefetch_urls:
            pages = await asyncio.gather(*[_exec_fetch_page(u, proxy_url) for u in prefetch_urls])
            fetched_blocks: list[str] = []
            for url_str, page_obs in zip(prefetch_urls, pages):
                tool_calls_made.append("fetch_page")
                tool_trace.append({"tool": "fetch_page", "args": {"url": url_str}})
                tool_outputs.append(page_obs)
                fetched_blocks.append(f"Page ({url_str}): {page_obs}")
            user_content += "\n\nPre-fetched primary pages:\n" + "\n".join(fetched_blocks)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _build_system_prompt()},
        {"role": "user", "content": user_content},
    ]
    tot_tokens = 0
    gen_time_s = 0.0
    decode_tokens = 0
    decode_ms = 0.0
    reasoning_chars = 0
    last_reasoning_tail = ""

    max_tool_turns = 1 if fast_mode else 4
    repair_attempts = 0
    max_repairs = 2
    followup_done = False
    fallback_parsed: dict[str, Any] | None = None
    final_turn_grammar = False
    for _step in range(max_tool_turns + 4):
        is_final_wrap = (_step >= max_tool_turns) or followup_done or (repair_attempts > 0)
        req_messages = list(messages)
        if _step == max_tool_turns and not followup_done and repair_attempts == 0:
            req_messages.append(
                {
                    "role": "user",
                    "content": "Tool budget finished. Tools are disabled—do NOT emit <tool_call> tags. Output ONLY the strict JSON object backed by verbatim quotes & URLs from tool evidence above.",
                }
            )
        payload: dict[str, Any] = {
            "model": model_cfg["name"],
            "messages": req_messages,
            "tools": TOOLS_SCHEMA,
            **model_cfg["sample_kwargs"],
            **model_cfg["extra_body"],
        }
        if slot_id is not None:
            payload["id_slot"] = int(slot_id)
        if not is_final_wrap:
            payload["tool_choice"] = "auto"
            if int(reasoning_budget) >= 0:
                payload["reasoning_budget_tokens"] = int(reasoning_budget)
        else:
            # Preserve system/tool template so llama-server reuses KV prefix; allow 256 wrap think tokens.
            payload["tool_choice"] = "none"
            if int(reasoning_budget) >= 0:
                payload["reasoning_budget_tokens"] = 0 if repair_attempts > 0 else min(256, int(reasoning_budget))
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "catalyst_analysis",
                    "strict": True,
                    "schema": _GUARD.CATALYST_JSON_SCHEMA,
                },
            }
        t0 = time.perf_counter()
        try:
            r = await client.post("http://127.0.0.1:18080/v1/chat/completions", json=payload, timeout=240.0)
            if r.status_code == 400 and "response_format" in payload:
                payload.pop("response_format", None)
                r = await client.post("http://127.0.0.1:18080/v1/chat/completions", json=payload, timeout=240.0)
        except httpx.TimeoutException as exc:
            return {
                "id": case["id"],
                "success": False,
                "auto_finished": False,
                "valid_json": False,
                "used_tools": len(tool_calls_made) > 0,
                "tool_calls": tool_calls_made,
                "tool_trace": tool_trace,
                "reasoning_chars": reasoning_chars,
                "error": f"turn_timeout_240s: {exc}",
                "tokens": tot_tokens,
                "tok_per_s": round(tot_tokens / max(gen_time_s, 0.01), 1),
                "decode_tok_s": round(decode_tokens / max(decode_ms / 1000.0, 0.01), 1) if decode_ms > 0 else None,
                "wall_s": round(time.perf_counter() - t_wall, 2),
            }
        gen_time_s += time.perf_counter() - t0
        if r.status_code != 200:
            return {
                "id": case["id"],
                "success": False,
                "error": f"HTTP {r.status_code}: {r.text[:240]}",
                "wall_s": round(time.perf_counter() - t_wall, 2),
            }
        data = r.json()
        usage = data.get("usage") or {}
        timings = data.get("timings") or {}
        tot_tokens += int(usage.get("completion_tokens") or 0)
        if timings.get("predicted_n") and timings.get("predicted_ms"):
            decode_tokens += int(timings["predicted_n"])
            decode_ms += float(timings["predicted_ms"])
        choice = data["choices"][0]
        msg = choice["message"]
        finish_reason = choice.get("finish_reason")
        if msg.get("reasoning_content"):
            rc = str(msg["reasoning_content"])
            reasoning_chars += len(rc)
            last_reasoning_tail = rc[-300:]
        tcalls = msg.get("tool_calls") or []
        messages.append(msg)
        if not tcalls:
            raw_parsed = _extract_json(str(msg.get("content") or ""))
            if raw_parsed is None and repair_attempts < max_repairs:
                repair_attempts += 1
                final_turn_grammar = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Gate 1 failure: reply was not valid JSON matching the schema. "
                            "Tools are DISABLED—do NOT emit <tool_call> tags. Output ONLY the valid JSON object."
                        ),
                    }
                )
                continue

            if raw_parsed is not None and not followup_done and _GUARD.needs_swing_risk_followup(raw_parsed, now_utc=datetime.now(UTC)):
                followup_done = True
                fallback_parsed = raw_parsed
                final_turn_grammar = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Regime is not unscheduled_hazard, yet intermediate_swing_risks is empty. "
                            "Tools are DISABLED—do NOT emit <tool_call> tags. Re-read ONLY the tool "
                            "evidence already above and populate upcoming pre-resolution swing risks "
                            "(each with verbatim quote + source_url, strictly >= current UTC time), or keep [] if none are in evidence. "
                            "Reply ONLY with the complete updated JSON object."
                        ),
                    }
                )
                continue

            candidate_parsed = raw_parsed if raw_parsed is not None else fallback_parsed
            if candidate_parsed is not None:
                obs_urls = _GUARD.collect_observed_urls(tool_trace, tool_outputs)
                _, check_report = _GUARD.sanitize_catalyst_analysis(
                    candidate_parsed,
                    now_utc=datetime.now(UTC),
                    observed_urls=obs_urls,
                    tool_trace=tool_trace,
                    tool_outputs=tool_outputs,
                    enforce_quote_grounding=True,
                    fail_closed=False,
                )
                hard_repairs = [
                    r for r in (check_report.get("repair_reasons") or [])
                    if not r.startswith("past swing")
                ]
                if hard_repairs and repair_attempts < max_repairs:
                    repair_attempts += 1
                    fallback_parsed = candidate_parsed
                    final_turn_grammar = True
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Deterministic verification gate failed on: "
                                + "; ".join(hard_repairs[:4])
                                + ". Tools are DISABLED. Fix your JSON using ONLY exact verbatim substrings (`next_event_quote` / `quote`) "
                                "and exact URLs (`next_event_url` / `source_url`) copied from the tool outputs above. "
                                "If a claim cannot be quoted verbatim from tool text, set `next_event_utc: null` / `event_status: \"ambiguous\"` or remove that ungrounded swing item."
                            ),
                        }
                    )
                    continue

                parsed, guard_report = _GUARD.sanitize_catalyst_analysis(
                    candidate_parsed,
                    now_utc=datetime.now(UTC),
                    observed_urls=obs_urls,
                    tool_trace=tool_trace,
                    tool_outputs=tool_outputs,
                    enforce_quote_grounding=True,
                    fail_closed=True,
                )
            else:
                parsed = None
                guard_report = None

            valid_json = parsed is not None
            used_tools = len(tool_calls_made) > 0
            hallucinated = bool(
                case["must_not_hallucinate_date"]
                and parsed is not None
                and parsed.get("next_event_utc") is not None
            )
            return {
                "id": case["id"],
                "success": valid_json and not hallucinated and (not case["must_call_tools"] or used_tools),
                "auto_finished": not is_final_wrap,
                "valid_json": valid_json,
                "used_tools": used_tools,
                "tool_calls": tool_calls_made,
                "tool_trace": tool_trace,
                "hallucinated_date": hallucinated,
                "finish_reason": finish_reason,
                "reasoning_chars": reasoning_chars,
                "reasoning_tail": last_reasoning_tail,
                "repair_attempts": repair_attempts,
                "parsed": parsed,
                "guard_report": guard_report,
                "raw_tail": str(msg.get("content") or "")[-400:],
                "tokens": tot_tokens,
                "tok_per_s": round(tot_tokens / max(gen_time_s, 0.01), 1),
                "decode_tok_s": round(decode_tokens / max(decode_ms / 1000.0, 0.01), 1) if decode_ms > 0 else None,
                "wall_s": round(time.perf_counter() - t_wall, 2),
            }
        batch_tcs = tcalls[:4]
        results = await asyncio.gather(
            *[_run_one_tool_call(tc, case["question"], proxy_url) for tc in batch_tcs]
        )
        for tc, (fn_name, trace_entry, obs) in zip(batch_tcs, results):
            tool_calls_made.append(fn_name)
            tool_trace.append(trace_entry)
            tool_outputs.append(obs)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": obs})

    return {
        "id": case["id"],
        "success": False,
        "auto_finished": False,
        "valid_json": False,
        "used_tools": len(tool_calls_made) > 0,
        "tool_calls": tool_calls_made,
        "tool_trace": tool_trace,
        "reasoning_chars": reasoning_chars,
        "error": "exceeded max tool steps",
        "tokens": tot_tokens,
        "tok_per_s": round(tot_tokens / max(gen_time_s, 0.01), 1),
        "wall_s": round(time.perf_counter() - t_wall, 2),
    }


def start_llama_server(
    model_cfg: dict[str, Any],
    ctx_size: int = 65536,
    *,
    parallel: int = 1,
    reasoning_budget: int = -1,
    no_reasoning_preserve: bool = False,
) -> tuple[subprocess.Popen, float]:
    """Start llama-server strictly for one model and wait for /health OK."""
    preferred = model_cfg.get("server_bin")
    server_bin = Path(preferred) if preferred else (LLAMA_SERVER_MAIN if LLAMA_SERVER_MAIN.exists() else LLAMA_SERVER_FALLBACK)
    cmd = [
        str(server_bin),
        "-m",
        str(model_cfg["file"]),
        "--port",
        "18080",
        "--host",
        "127.0.0.1",
        "-ngl",
        "99",
        "-c",
        str(int(ctx_size)),
        "--parallel",
        str(max(1, int(parallel))),
        "--jinja",
        *model_cfg["server_flags"],
    ]
    if server_bin == LLAMA_SERVER_FALLBACK and int(parallel) > 1:
        slot_cache_dir = RESULTS_DIR / "slot_cache"
        slot_cache_dir.mkdir(parents=True, exist_ok=True)
        # Keep --kv-unified + --slot-save-path for slot pinning & /slots/{id}?action=erase
        # without --kv-shared-prefix wiping slot Turn-0..1 LCP when suffixes differ.
        cmd.extend([
            "--kv-unified",
            "--slot-save-path",
            str(slot_cache_dir),
        ])
    if server_bin == LLAMA_SERVER_FALLBACK and int(reasoning_budget) >= 0:
        cmd.extend(["--reasoning-budget", str(int(reasoning_budget))])
    if server_bin == LLAMA_SERVER_FALLBACK and no_reasoning_preserve:
        cmd.append("--no-reasoning-preserve")
    env = os.environ.copy()
    for k, v in (model_cfg.get("server_env") or {}).items():
        env[str(k)] = str(v)
    log_file = RESULTS_DIR / f"llama_{model_cfg['name']}.log"
    fh = open(log_file, "w", encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    while time.perf_counter() - t0 < 90.0:
        if proc.poll() is not None:
            fh.close()
            tail = log_file.read_text(encoding="utf-8", errors="replace")[-1000:]
            raise RuntimeError(f"llama-server exited early ({proc.returncode}):\n{tail}")
        try:
            r = httpx.get("http://127.0.0.1:18080/health", timeout=2.0)
            if r.status_code == 200:
                load_s = time.perf_counter() - t0
                return proc, load_s
        except Exception:
            pass
        time.sleep(0.5)
    proc.kill()
    raise TimeoutError(f"llama-server timed out loading {model_cfg['name']}")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local GGUF catalyst-research models")
    parser.add_argument("--model", help="Optional candidate name substring to run a single model")
    parser.add_argument("--cases", help="Optional comma-separated case IDs or start:end slice (e.g. 0:4)")
    parser.add_argument("--fresh", action="store_true", help="Re-run cases even if already saved")
    parser.add_argument("--ctx", type=int, default=0, help="Context window tokens (0 = auto: 65536 for 4 slots, 49152 for 2 slots)")
    parser.add_argument("--out", default="models_benchmark.json", help="Output filename under results/")
    parser.add_argument("--fast", action="store_true", help="Pre-fetch searches in parallel and parallelize tool calls")
    parser.add_argument("--concurrency", type=int, default=0, help="Parallel server slots (0 = auto via nvidia-smi: 4 if GPU idle else 2)")
    parser.add_argument("--reasoning-budget", type=int, default=-1, help="Max <think> tokens per turn (-1 = unlimited)")
    parser.add_argument("--reasoning-effort", choices=("xhigh", "medium", "low"), help="Override Bonsai reasoning_effort template setting")
    args = parser.parse_args()

    console = Console()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    vpn = resolve_vpn_status()
    out_path = RESULTS_DIR / args.out
    existing_by_model: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text(encoding="utf-8"))
            for row in prev.get("models") or []:
                existing_by_model[row["model"]] = row
        except Exception:
            pass

    target_cases = list(TEST_MARKETS)
    if args.cases:
        if ":" in args.cases:
            a, b = args.cases.split(":", 1)
            target_cases = TEST_MARKETS[int(a or 0) : int(b or len(TEST_MARKETS))]
        else:
            wanted = {c.strip() for c in args.cases.split(",") if c.strip()}
            target_cases = [c for c in TEST_MARKETS if c["id"] in wanted]

    selected = [
        m for m in CANDIDATES if not args.model or args.model.lower() in m["name"].lower()
    ]
    summary_rows: list[dict[str, Any]] = []

    def _save_progress(mcfg_cur: dict[str, Any], load_sec: float, vram_delta: float, cases_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
        ordered_cases = [cases_by_id[c["id"]] for c in TEST_MARKETS if c["id"] in cases_by_id]
        pass_cnt = sum(1 for r in ordered_cases if r.get("success"))
        avg_tps = sum(float(r.get("tok_per_s") or 0.0) for r in ordered_cases) / max(len(ordered_cases), 1)
        avg_wall = sum(float(r.get("wall_s") or 0.0) for r in ordered_cases) / max(len(ordered_cases), 1)
        row_summary = {
            "model": mcfg_cur["name"],
            "size_gb": round(mcfg_cur["file"].stat().st_size / 1e9, 2),
            "load_s": round(load_sec, 2),
            "vram_mb": round(vram_delta, 0),
            "pass_count": pass_cnt,
            "total_cases": len(ordered_cases),
            "avg_tok_s": round(avg_tps, 1),
            "avg_wall_s": round(avg_wall, 2),
            "cases": ordered_cases,
        }
        existing_by_model[mcfg_cur["name"]] = row_summary
        merged_rows = [existing_by_model[c["name"]] for c in CANDIDATES if c["name"] in existing_by_model]
        out_path.write_text(json.dumps({"ts": time.time(), "models": merged_rows}, indent=2), encoding="utf-8")
        return row_summary

    for mcfg in selected:
        if args.reasoning_effort and "Bonsai" in mcfg["name"]:
            mcfg = {
                **mcfg,
                "extra_body": {
                    **mcfg.get("extra_body", {}),
                    "chat_template_kwargs": {
                        **(mcfg.get("extra_body", {}).get("chat_template_kwargs") or {}),
                        "reasoning_effort": args.reasoning_effort,
                    },
                },
            }
        if not mcfg["file"].exists():
            console.print(f"[red]Missing GGUF {mcfg['file']}; skipping.[/red]")
            continue
        prev_row = {} if args.fresh else existing_by_model.get(mcfg["name"], {})
        cases_by_id: dict[str, dict[str, Any]] = {
            c["id"]: c for c in (prev_row.get("cases") or []) if c.get("id")
        }
        pending_cases = [c for c in target_cases if args.fresh or c["id"] not in cases_by_id]
        if not pending_cases:
            console.print(f"[green]Skipping {mcfg['name']}; all selected cases already saved.[/green]")
            summary_rows.append(prev_row)
            continue

        console.print(f"\n[bold cyan]=== Evaluating {mcfg['name']} ({mcfg['file'].stat().st_size / 1e9:.2f} GB) ===[/bold cyan]")
        vram_before = _query_vram_mb()
        auto_slots, auto_ctx, gpu_reason = _GUARD.detect_gpu_slot_budget()
        workers = auto_slots if int(args.concurrency) <= 0 else max(1, int(args.concurrency))
        ctx_size = (auto_ctx if workers == auto_slots else (65536 if workers >= 4 else 49152)) if int(args.ctx) <= 0 else int(args.ctx)
        if int(args.concurrency) <= 0 or int(args.ctx) <= 0:
            console.print(f"[dim]GPU auto-config -> slots={workers}, ctx={ctx_size} ({gpu_reason})[/dim]")
        proc, load_s = start_llama_server(
            mcfg,
            ctx_size=ctx_size,
            parallel=workers,
            reasoning_budget=int(args.reasoning_budget),
            no_reasoning_preserve=False,
        )
        try:
            vram_after = _query_vram_mb()
            vram_delta = max(0.0, vram_after - vram_before)
            console.print(f"Loaded in {load_s:.1f}s | VRAM delta={vram_delta:.0f} MB (total {vram_after:.0f} MB) | slots={workers}")
            slot_queue: asyncio.Queue[int] = asyncio.Queue()
            for sid in range(workers):
                slot_queue.put_nowait(sid)
            t_batch = time.perf_counter()

            async def _run_one(case_item: dict[str, Any]) -> None:
                sid = await slot_queue.get()
                erased_kv = 0
                try:
                    res = await run_agent_case(
                        client,
                        mcfg,
                        case_item,
                        vpn.proxy_url,
                        fast_mode=args.fast,
                        slot_id=sid if workers > 1 else None,
                        reasoning_budget=int(args.reasoning_budget),
                    )
                finally:
                    if workers > 1:
                        erased_kv = await _erase_slot_kv(client, sid)
                    slot_queue.put_nowait(sid)
                res["slot_id"] = sid
                res["erased_kv_tokens"] = erased_kv
                cases_by_id[case_item["id"]] = res
                _save_progress(mcfg, load_s, vram_delta, cases_by_id)
                status_tag = "[green]PASS[/green]" if res.get("success") else "[red]FAIL[/red]"
                parsed_c = res.get("parsed") or {}
                console.print(
                    f"  {status_tag} {case_item['id']:<20} slot={sid} erased={erased_kv} auto={res.get('auto_finished')} "
                    f"tools={res.get('tool_calls')} tok/s={res.get('tok_per_s')} dec_tok/s={res.get('decode_tok_s')} "
                    f"wall={res.get('wall_s')}s regime={parsed_c.get('regime')} next={parsed_c.get('next_event_utc')} "
                    f"swings={len(parsed_c.get('intermediate_swing_risks') or [])} guard={res.get('guard_report')}"
                )

            async with httpx.AsyncClient() as client:
                await asyncio.gather(*[_run_one(c) for c in pending_cases])
            row_summary = _save_progress(mcfg, load_s, vram_delta, cases_by_id)
            console.print(f"[bold green]Batch finished {len(pending_cases)} cases in {time.perf_counter() - t_batch:.2f}s wall-clock (slots={workers})[/bold green]")
            summary_rows.append(row_summary)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(1.5)

    display_rows = [existing_by_model[c["name"]] for c in CANDIDATES if c["name"] in existing_by_model] or summary_rows
    tbl = Table(show_header=True, header_style="bold green")
    tbl.add_column("Model")
    tbl.add_column("Size GB")
    tbl.add_column("Load s")
    tbl.add_column("VRAM MB")
    tbl.add_column("Pass")
    tbl.add_column("Avg tok/s")
    tbl.add_column("Avg Wall/Mkt")
    for s in display_rows:
        tbl.add_row(
            s["model"],
            str(s["size_gb"]),
            str(s["load_s"]),
            str(int(s["vram_mb"])),
            f"{s['pass_count']}/{s['total_cases']}",
            str(s["avg_tok_s"]),
            f"{s['avg_wall_s']}s",
        )
    console.print("\n", tbl)
    console.print(f"[bold]Saved models benchmark JSON to {out_path}[/bold]")


if __name__ == "__main__":
    asyncio.run(main())
