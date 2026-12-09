"""Deterministic verification harness for local LLM market catalyst extraction.

Implements layered post-generation verification gates:
1. Structural JSON schema & enum validation.
2. Source URL provenance & verbatim substring quote grounding against tool outputs.
3. Temporal validity (no stale past catalysts/swings) + deterministic UTC timezone math.
4. Explicit confirmed-vs-projected provenance and fail-closed abstention on ungrounded claims.
"""

from __future__ import annotations

import calendar
import json
import os
import re
import subprocess
import urllib.request
from datetime import UTC, date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:
    from polymarketbot.logs import get_logger

    log = get_logger(__name__)
except ImportError:  # pragma: no cover - standalone browser_bench venv fallback
    import logging

    log = logging.getLogger(__name__)

VALID_REGIMES = frozenset(
    {"scheduled_event", "slow_with_swing_risks", "unscheduled_hazard", "slow_burn"}
)
VALID_EVENT_STATUSES = frozenset({"confirmed", "projected", "unscheduled", "ambiguous"})
VALID_IMPACTS = frozenset({"high", "medium", "low"})

_URL_RE = re.compile(r"https?://[^\s\"'<>)\]]+")
_WS_RE = re.compile(r"\s+")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s:/.-]+")
_ISO_DT_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2})?)Z?)?\b")
_MONTH_NAMES = {
    name.lower(): idx
    for idx, name in enumerate(calendar.month_name)
    if name
} | {
    abbr.lower(): idx
    for idx, abbr in enumerate(calendar.month_abbr)
    if abbr
}
_MONTH_ALT = "|".join(sorted(_MONTH_NAMES.keys(), key=len, reverse=True))
_MDY_RE = re.compile(rf"\b({_MONTH_ALT})\.?\s+(\d{{1,2}})(?:\s*[-–]\s*\d{{1,2}})?,?\s*(\d{{4}})\b", re.IGNORECASE)
_MY_RE = re.compile(rf"\b({_MONTH_ALT})\.?\s+(\d{{4}})\b", re.IGNORECASE)
_TZ_TIME_RE = re.compile(
    r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)?\s*"
    r"(ET|EST|EDT|Eastern(?:\s+Time)?|CT|CST|CDT|Central(?:\s+Time)?|GMT|BST|UTC|CET|CEST|London(?:\s+time)?)\b",
    re.IGNORECASE,
)
_DATE_HINT_RE = re.compile(
    r"\b(?:202[5-9]|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|utc|gmt|bst|est|edt|cet|cst|cdt|et\b|"
    r"election|meeting|decision|fomc|mpc|earnings|webcast|results|parliament|knesset|runoff)\b",
    re.IGNORECASE,
)
# Near-full band of llama-server's own ``llamacpp:kv_cache_usage_ratio`` gauge (1.0 = exhausted);
# the venue starts evicting KV pages at 1.0, so concurrency is halved at the 95% band instead.
_KV_CACHE_SATURATION_RATIO = 0.95


def compact_evidence_text(
    raw_text: str,
    *,
    max_chars: int = 2200,
    current_year: int | None = None,
) -> str:
    """Keep lead context and prioritize current/next-year date lines over older history."""
    text = str(raw_text or "").strip()
    if len(text) <= max_chars:
        return text
    lead = text[:700].rstrip()
    yr = int(current_year or datetime.now(UTC).year)
    active_re = re.compile(rf"\b(?:{yr}|{yr + 1}|next due|upcoming)\b", re.IGNORECASE)

    tier1: list[str] = []
    tier2: list[str] = []
    seen: set[str] = set()
    for seg in re.split(r"\n{2,}|\n|(?<=[.!?])\s+", text[700:]):
        line = _WS_RE.sub(" ", seg).strip()
        if len(line) < 25 or line in seen:
            continue
        seen.add(line)
        if active_re.search(line):
            tier1.append(line)
        elif _DATE_HINT_RE.search(line):
            tier2.append(line)

    kept = [lead]
    used = len(lead)
    for line in tier1 + tier2:
        if used + len(line) + 1 > max_chars:
            if line in tier1 and used < max_chars:
                continue
            break
        kept.append(line)
        used += len(line) + 1
    return "\n".join(kept)

CATALYST_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "regime",
        "event_status",
        "next_event_utc",
        "next_event_quote",
        "next_event_url",
        "intermediate_swing_risks",
        "recommended_pre_event_exit_minutes",
        "confidence",
        "evidence_sources",
    ],
    "additionalProperties": False,
    "properties": {
        "regime": {"type": "string", "enum": sorted(VALID_REGIMES)},
        "event_status": {"type": "string", "enum": sorted(VALID_EVENT_STATUSES)},
        "next_event_utc": {"type": ["string", "null"]},
        "next_event_quote": {"type": ["string", "null"]},
        "next_event_url": {"type": ["string", "null"]},
        "intermediate_swing_risks": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["date_or_window", "event", "impact", "quote", "source_url"],
                "additionalProperties": False,
                "properties": {
                    "date_or_window": {"type": "string"},
                    "event": {"type": "string"},
                    "impact": {"type": "string", "enum": sorted(VALID_IMPACTS)},
                    "quote": {"type": "string"},
                    "source_url": {"type": "string"},
                },
            },
        },
        "recommended_pre_event_exit_minutes": {"type": "integer", "minimum": 0},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        "evidence_sources": {"type": "array", "items": {"type": "string"}},
    },
}


def _normalize_url(url: str) -> str:
    cleaned = str(url or "").strip().rstrip(".,;:)]}>\"'")
    parsed = urlparse(cleaned)
    if not parsed.scheme or not parsed.netloc:
        return cleaned
    path = parsed.path.rstrip("/") or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}{path}{query}"


def _norm_text(text: str) -> str:
    lowered = str(text or "").lower()
    lowered = lowered.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    lowered = _PUNCT_STRIP_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", lowered).strip()


def collect_observed_evidence(
    tool_trace: list[dict[str, Any]] | None = None,
    tool_outputs: list[str] | None = None,
) -> tuple[set[str], dict[str, str], str]:
    """Collect observed URLs, per-URL evidence text blobs, and combined retrieved text."""
    urls: set[str] = set()
    by_url: dict[str, list[str]] = {}
    all_chunks: list[str] = []

    traces = tool_trace or []
    outputs = tool_outputs or []
    for idx, text in enumerate(outputs):
        raw = str(text or "")
        if not raw:
            continue
        all_chunks.append(raw)
        step = traces[idx] if idx < len(traces) else {}
        args = step.get("args") if isinstance(step, dict) else {}
        step_url = _normalize_url(str(args.get("url") or "")) if isinstance(args, dict) and args.get("url") else ""
        if step_url:
            urls.add(step_url)
            by_url.setdefault(step_url, []).append(raw)
        try:
            obj = json.loads(raw)
            if isinstance(obj, list):
                for item in obj:
                    if not isinstance(item, dict):
                        continue
                    item_url = _normalize_url(str(item.get("url") or ""))
                    if item_url:
                        urls.add(item_url)
                        text_piece = f"{item.get('title', '')} {item.get('snippet', '')}".strip()
                        by_url.setdefault(item_url, []).append(text_piece or raw)
            elif isinstance(obj, dict) and obj.get("content") and step_url:
                by_url[step_url].append(str(obj.get("content")))
                all_chunks.append(str(obj.get("content")))
        except Exception:
            pass
        for match in _URL_RE.findall(raw):
            urls.add(_normalize_url(match))

    for step in traces:
        args = step.get("args") if isinstance(step, dict) else {}
        if isinstance(args, dict) and args.get("url"):
            urls.add(_normalize_url(str(args["url"])))

    joined_by_url = {u: " ".join(parts) for u, parts in by_url.items()}
    return urls, joined_by_url, " ".join(all_chunks)


def collect_observed_urls(
    tool_trace: list[dict[str, Any]] | None = None,
    tool_outputs: list[str] | None = None,
) -> set[str]:
    """Return the normalized set of URLs seen in tool calls and tool results."""
    urls, _by_url, _all_text = collect_observed_evidence(tool_trace, tool_outputs)
    return urls


def quote_in_evidence(
    quote: str | None,
    *,
    source_url: str | None = None,
    by_url: dict[str, str] | None = None,
    combined_text: str = "",
    norm_by_url: dict[str, str] | None = None,
    norm_combined: str | None = None,
) -> bool:
    """Return True if ``quote`` (min 8 chars) matches tool evidence after whitespace normalization."""
    nq = _norm_text(quote or "")
    if len(nq) < 8:
        return False
    if source_url and (norm_by_url or by_url):
        nu = _normalize_url(source_url)
        if norm_by_url is not None and nu in norm_by_url:
            if nq in norm_by_url[nu]:
                return True
        elif by_url is not None and nu in by_url and nq in _norm_text(by_url[nu]):
            return True
    haystack = norm_combined if norm_combined is not None else _norm_text(combined_text)
    return bool(haystack and nq in haystack)


def verify_evidence_sources(
    evidence_sources: list[str] | None,
    observed_urls: set[str],
) -> tuple[list[str], list[str]]:
    """Split model-cited evidence URLs into tool-verified vs ungrounded URLs."""
    verified: list[str] = []
    unverified: list[str] = []
    seen: set[str] = set()
    for raw in evidence_sources or []:
        s = str(raw or "").strip()
        if not s:
            continue
        norm = _normalize_url(s)
        if norm in seen:
            continue
        seen.add(norm)
        if norm in observed_urls:
            verified.append(s)
        else:
            unverified.append(s)
    return verified, unverified


def _parse_iso_utc(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except ValueError:
        return None


def _extract_latest_end_date(text: str) -> date | None:
    """Return the latest end date referenced in a date/window string, if parseable."""
    candidates: list[date] = []
    for ymd, _t in _ISO_DT_RE.findall(text):
        try:
            candidates.append(date.fromisoformat(ymd))
        except ValueError:
            pass
    for mon, day_s, yr_s in _MDY_RE.findall(text):
        m_num = _MONTH_NAMES.get(mon.lower().rstrip("."))
        if m_num:
            try:
                candidates.append(date(int(yr_s), m_num, int(day_s)))
            except ValueError:
                pass
    if not candidates:
        for mon, yr_s in _MY_RE.findall(text):
            m_num = _MONTH_NAMES.get(mon.lower().rstrip("."))
            if m_num:
                try:
                    yr = int(yr_s)
                    last_day = calendar.monthrange(yr, m_num)[1]
                    candidates.append(date(yr, m_num, last_day))
                except ValueError:
                    pass
    return max(candidates) if candidates else None


def _last_sunday(year: int, month: int) -> date:
    last_day = calendar.monthrange(year, month)[1]
    d = date(year, month, last_day)
    return d - timedelta(days=(d.weekday() + 1) % 7)


def _resolve_tz_for_date(tz_token: str, target_date: date) -> tzinfo:
    """Resolve ET/EST/EDT, London/GMT/BST, or CET/CEST with pure-stdlib DST fallback."""
    tz_low = tz_token.lower().strip()
    if tz_low == "est":
        return timezone(timedelta(hours=-5))
    if tz_low == "edt":
        return timezone(timedelta(hours=-4))
    if tz_low == "bst":
        return timezone(timedelta(hours=1))
    if tz_low == "cet":
        return timezone(timedelta(hours=1))
    if tz_low == "cest":
        return timezone(timedelta(hours=2))
    if tz_low == "cst":
        return timezone(timedelta(hours=-6))
    if tz_low == "cdt":
        return timezone(timedelta(hours=-5))
    if tz_low in ("ct", "central", "central time") or "central" in tz_low:
        try:
            return ZoneInfo("America/Chicago")
        except ZoneInfoNotFoundError:
            mar_1 = date(target_date.year, 3, 1)
            mar_2nd_sun = mar_1 + timedelta(days=(6 - mar_1.weekday()) % 7 + 7)
            nov_1 = date(target_date.year, 11, 1)
            nov_1st_sun = nov_1 + timedelta(days=(6 - nov_1.weekday()) % 7)
            in_dst = mar_2nd_sun <= target_date < nov_1st_sun
            return timezone(timedelta(hours=-5 if in_dst else -6))
    if tz_low in ("et", "eastern", "eastern time") or "eastern" in tz_low:
        try:
            return ZoneInfo("America/New_York")
        except ZoneInfoNotFoundError:
            mar_1 = date(target_date.year, 3, 1)
            mar_2nd_sun = mar_1 + timedelta(days=(6 - mar_1.weekday()) % 7 + 7)
            nov_1 = date(target_date.year, 11, 1)
            nov_1st_sun = nov_1 + timedelta(days=(6 - nov_1.weekday()) % 7)
            in_dst = mar_2nd_sun <= target_date < nov_1st_sun
            return timezone(timedelta(hours=-4 if in_dst else -5))
    if "london" in tz_low:
        try:
            return ZoneInfo("Europe/London")
        except ZoneInfoNotFoundError:
            in_bst = _last_sunday(target_date.year, 3) <= target_date < _last_sunday(target_date.year, 10)
            return timezone(timedelta(hours=1 if in_bst else 0))
    return UTC


def _correct_timezone_if_needed(
    next_dt: datetime,
    evidence_texts: list[str],
) -> tuple[datetime, str | None]:
    """Validate UTC offset when evidence explicitly mentions a local clock time + zone."""
    date_strs = {
        next_dt.strftime("%Y-%m-%d"),
        f"{next_dt.strftime('%B')} {next_dt.day}",
        f"{next_dt.strftime('%b')} {next_dt.day}",
    }
    for txt in evidence_texts:
        if not txt:
            continue
        for chunk in re.split(r"\n+|(?<![ap]\.m)(?<!\b[ap])(?<!\.\w)\.\s+", txt, flags=re.IGNORECASE):
            if not any(ds.lower() in chunk.lower() for ds in date_strs):
                continue
            for h_s, m_s, ampm_s, tz_s in _TZ_TIME_RE.findall(chunk):
                if not ampm_s and len(h_s) == 4:
                    continue
                hour = int(h_s)
                minute = int(m_s or 0)
                if not (0 <= hour <= 23 and 0 <= minute <= 59):
                    continue
                ampm = (ampm_s or "").lower().replace(".", "")
                if ampm == "pm" and hour < 12:
                    hour += 12
                elif ampm == "am" and hour == 12:
                    hour = 0
                tz = _resolve_tz_for_date(tz_s, next_dt.date())
                local_dt = datetime(
                    next_dt.year, next_dt.month, next_dt.day, hour, minute, 0, tzinfo=tz
                )
                expected_utc = local_dt.astimezone(UTC)
                diff_s = abs((expected_utc - next_dt).total_seconds())
                if diff_s < 60:
                    return next_dt, None
                if 3540 <= diff_s <= 3660 and expected_utc.date() == next_dt.date():
                    return expected_utc, (
                        f"adjusted {next_dt.strftime('%Y-%m-%dT%H:%M:%SZ')} -> "
                        f"{expected_utc.strftime('%Y-%m-%dT%H:%M:%SZ')} from '{hour:02d}:{minute:02d} {tz_s}'"
                    )
    return next_dt, None


def _quote_contains_event_date(quote: str, dt: datetime) -> bool:
    """Confirm the supporting quote actually references the claimed month/day."""
    q_low = _norm_text(quote)
    day_s = str(dt.day)
    mon_full = dt.strftime("%B").lower()
    mon_abbr = dt.strftime("%b").lower()
    ymd = dt.strftime("%Y-%m-%d")
    if ymd in q_low:
        return True
    has_day = bool(re.search(rf"\b0?{re.escape(day_s)}\b", q_low))
    has_mon = bool(re.search(rf"\b({re.escape(mon_full)}|{re.escape(mon_abbr)})\b", q_low))
    return has_day and has_mon


def validate_schema_gate(parsed: Any) -> list[str]:
    """Gate 1: Strict schema, required fields, enums, and value bounds."""
    if not isinstance(parsed, dict):
        return ["output is not a JSON object"]
    errors: list[str] = []
    if str(parsed.get("regime") or "") not in VALID_REGIMES:
        errors.append(f"invalid regime={parsed.get('regime')!r}")
    if "event_status" in parsed and str(parsed.get("event_status") or "") not in VALID_EVENT_STATUSES:
        errors.append(f"invalid event_status={parsed.get('event_status')!r}")
    if "confidence" in parsed:
        try:
            conf = float(parsed["confidence"])
            if not 0.0 <= conf <= 1.0:
                errors.append("confidence must be within [0, 1]")
        except (TypeError, ValueError):
            errors.append("confidence must be numeric")
    if parsed.get("next_event_utc") is not None and _parse_iso_utc(parsed.get("next_event_utc")) is None:
        errors.append(f"next_event_utc must be ISO-8601 UTC or null, got {parsed.get('next_event_utc')!r}")
    return errors


def sanitize_catalyst_analysis(
    parsed: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    observed_urls: set[str] | None = None,
    tool_outputs: list[str] | None = None,
    tool_trace: list[dict[str, Any]] | None = None,
    enforce_quote_grounding: bool = False,
    fail_closed: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Gates 1-4 sequentially and return ``(cleaned_payload, verification_report)``.

    When ``enforce_quote_grounding=True`` (full harness mode) and ``fail_closed=True``,
    any claimed ``next_event_utc`` or swing risk without a verbatim quote present in
    retrieved tool text or without an observed URL is rejected cleanly rather than passed on.
    """
    ref_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
    cleaned = dict(parsed)
    obs_urls = observed_urls
    by_url: dict[str, str] = {}
    combined_text = ""
    if tool_trace is not None or tool_outputs is not None:
        collected_urls, by_url, combined_text = collect_observed_evidence(tool_trace, tool_outputs)
        if obs_urls is None:
            obs_urls = collected_urls
    norm_by_url = {u: _norm_text(txt) for u, txt in by_url.items()} if enforce_quote_grounding and by_url else {}
    norm_combined = _norm_text(combined_text) if enforce_quote_grounding and combined_text else ""

    report: dict[str, Any] = {
        "schema_errors": validate_schema_gate(cleaned),
        "dropped_unverified_sources": [],
        "dropped_past_swings": [],
        "dropped_ungrounded_swings": [],
        "stale_past_next_event": False,
        "ungrounded_next_event": False,
        "timezone_correction": None,
        "repair_reasons": [],
    }
    report["repair_reasons"].extend(report["schema_errors"])

    if obs_urls is not None:
        verified, unverified = verify_evidence_sources(
            cleaned.get("evidence_sources") or [], obs_urls
        )
        cleaned["evidence_sources"] = verified
        report["dropped_unverified_sources"] = unverified
        if unverified:
            report["repair_reasons"].append(f"unverified evidence_sources: {unverified}")
            log.warning(f"[CATALYST GUARD] Dropped unverified evidence_sources: {unverified}")

    next_raw = cleaned.get("next_event_utc")
    next_dt = _parse_iso_utc(next_raw)
    if next_raw is not None and next_dt is None:
        cleaned["next_event_utc"] = None
        report["repair_reasons"].append(f"invalid next_event_utc format: {next_raw!r}")
    elif next_dt is not None:
        if next_dt < ref_now - timedelta(minutes=5):
            report["stale_past_next_event"] = True
            report["repair_reasons"].append(f"stale past next_event_utc={next_raw}")
            cleaned["next_event_utc"] = None
            log.warning(f"[CATALYST GUARD] Rejected stale past next_event_utc={next_raw}")
        else:
            if enforce_quote_grounding:
                q_str = str(cleaned.get("next_event_quote") or "")
                q_url = str(cleaned.get("next_event_url") or "")
                url_ok = (obs_urls is None) or (bool(q_url) and _normalize_url(q_url) in obs_urls)
                quote_ok = quote_in_evidence(
                    q_str,
                    source_url=q_url,
                    by_url=by_url,
                    combined_text=combined_text,
                    norm_by_url=norm_by_url,
                    norm_combined=norm_combined,
                ) and _quote_contains_event_date(q_str, next_dt)
                if not (url_ok and quote_ok):
                    report["ungrounded_next_event"] = True
                    reason = (
                        f"next_event_url {q_url!r} not in observed URLs"
                        if not url_ok
                        else f"next_event_quote not found verbatim with date {next_dt.date()} in tool evidence"
                    )
                    report["repair_reasons"].append(reason)
                    if fail_closed:
                        cleaned["next_event_utc"] = None
                        cleaned["event_status"] = "ambiguous"
                        log.warning(f"[CATALYST GUARD] Abstained next_event_utc ({reason})")

            if cleaned.get("next_event_utc") is not None:
                # Prefer exact anchored next_event_quote for TZ check so unrelated calendar events
                # in full-page HTML do not override the confirmed catalyst clock time.
                if cleaned.get("next_event_quote"):
                    evidence_texts = [str(cleaned["next_event_quote"])]
                else:
                    evidence_texts = list(tool_outputs or [])
                corrected_dt, note = _correct_timezone_if_needed(next_dt, evidence_texts)
                if note is not None:
                    report["timezone_correction"] = note
                    cleaned["next_event_utc"] = corrected_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    log.info(f"[CATALYST GUARD] Timezone fix: {note}")

    kept_swings: list[dict[str, Any]] = []
    for sw in cleaned.get("intermediate_swing_risks") or []:
        if not isinstance(sw, dict):
            continue
        end_d = _extract_latest_end_date(str(sw.get("date_or_window") or ""))
        if end_d is not None and end_d < ref_now.date():
            report["dropped_past_swings"].append(sw)
            report["repair_reasons"].append(f"past swing date {sw.get('date_or_window')!r}")
            continue
        if enforce_quote_grounding:
            sw_url = str(sw.get("source_url") or "")
            sw_quote = str(sw.get("quote") or "")
            url_ok = (obs_urls is None) or (bool(sw_url) and _normalize_url(sw_url) in obs_urls)
            quote_ok = quote_in_evidence(
                sw_quote,
                source_url=sw_url,
                by_url=by_url,
                combined_text=combined_text,
                norm_by_url=norm_by_url,
                norm_combined=norm_combined,
            )
            if not (url_ok and quote_ok):
                report["dropped_ungrounded_swings"].append(sw)
                report["repair_reasons"].append(
                    f"ungrounded swing {sw.get('event', '')[:40]!r}"
                )
                if fail_closed:
                    continue
        kept_swings.append(sw)
    cleaned["intermediate_swing_risks"] = kept_swings
    return cleaned, report


def needs_swing_risk_followup(
    parsed: dict[str, Any] | None,
    *,
    now_utc: datetime | None = None,
    imminent_days: float = 10.0,
) -> bool:
    """Return True when a non-hazard long-horizon market omitted upcoming swing risks."""
    if not isinstance(parsed, dict):
        return False
    regime = str(parsed.get("regime") or "").strip().lower()
    if regime == "unscheduled_hazard":
        return False
    if len(parsed.get("intermediate_swing_risks") or []) > 0:
        return False
    # Confirmed imminent events (e.g. tomorrow's FOMC or MPC next week) need no redundant second pass.
    if str(parsed.get("event_status") or "").strip().lower() == "confirmed":
        next_dt = _parse_iso_utc(parsed.get("next_event_utc"))
        if next_dt is not None:
            ref_now = (now_utc or datetime.now(UTC)).astimezone(UTC)
            if (next_dt - ref_now).total_seconds() <= float(imminent_days) * 86400.0:
                return False
    return True


def select_pool_from_gpu_state(
    *,
    mem_used_mb: float,
    mem_free_mb: float,
    gpu_util_pct: float = 0.0,
    temp_c: float = 0.0,
    compute_apps: list[str] | None = None,
) -> tuple[int, int | None, str]:
    """Return the shared KV pool and any GPU-state concurrency constraint.

    The pool is the ``-c`` total under ``--kv-unified`` (130K when the laptop GPU is clear,
    49K when it is shared/thermal-throttled). ``constrained`` is the measured GPU-state cap
    (``None`` when the GPU is clear, i.e. the concurrency is decided by throughput instead
    of by a hardware-state class).
    """
    apps = [str(a).strip() for a in (compute_apps or []) if str(a).strip()]
    llama_active = any("llama-server" in a.lower() for a in apps)
    other_apps = [a for a in apps if "llama-server" not in a.lower()]
    if other_apps:
        return 49152, 2, f"competing_gpu_apps={','.join(other_apps[:2])}"
    if float(temp_c) >= 78.0:
        return 49152, 2, f"gpu_warm={float(temp_c):.0f}C"
    if not llama_active:
        if float(mem_used_mb) >= 768.0 or float(mem_free_mb) < 10500.0:
            return 49152, 2, f"vram_tight(used={mem_used_mb:.0f}MB,free={mem_free_mb:.0f}MB)"
        if float(gpu_util_pct) >= 20.0:
            return 49152, 2, f"gpu_busy(util={gpu_util_pct:.0f}%)"
    return 130_000, None, "gpu_idle_clear"


#: Operator override for the persisted concurrency benchmark (JSON produced by
#: ``.tmp/bench_catalyst_slots.py`` / the ``tools`` benchmark; see ``measured_throughput_slots``).
_SLOT_BENCH_ENV = "POLYMARKET_CATALYST_SLOT_BENCH"
_DEFAULT_SLOT_BENCH_PATH = "data/logs/catalyst_slot_bench.json"
#: Measured fallback when no benchmark file is present.  2026-12-09 benchmark on
#: ``Ternary-Bonsai-2.5-27B``, 130K unified pool, 12GB laptop GPU, researcher prompt footprint
#: (~3.5K prompt + 512 output tokens, unique prompts): 4 slots sustained 36.5 s/request and
#: 6.29 analyses/min at 11.14GB used; 6 slots already sat at 11.97GB (18MB free), collapsed
#: prompt processing from 973 to 18.6 tok/s and dropped below 3 analyses/min; 8 slots timed out.
#: The VRAM/latency knee, not the KV-token count, is the binding constraint.  A fresh benchmark
#: file replaces this automatically; it is never a slot-count assumption.
_MEASURED_OPTIMAL_SLOTS = 4
_MEASURED_OPTIMAL_BASIS = (
    "measured 2026-12-09 Bonsai benchmark (4 slots: 36.5s/req, 6.29 analyses/min, 11.14GB; "
    "6/8 slots collapse on 12GB VRAM)"
)


def _benchmark_configs(path: Path) -> list[dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if isinstance(raw, dict):
        raw = raw.get("configs") or []
    return [row for row in raw if isinstance(row, dict)] if isinstance(raw, list) else []


def measured_throughput_slots(
    path: str | Path | None = None,
    *,
    n_ctx_total: int | None = None,
) -> tuple[int, str] | None:
    """Throughput-optimal concurrency from the persisted benchmark, never a hardcoded count.

    Each benchmark config records ``--parallel``, the pool it ran with, and per-batch
    ``ok``/``wall_s``/latency/KV figures. The optimum is the config that maximises aggregate
    analyses per minute among configs that actually started (so VRAM/OOM is a measured bound)
    and whose measured pool matches ``n_ctx_total`` when given. Configs within 10% of the best
    throughput are treated as tied and the lower mean latency wins, then the smaller count, so
    the answer is the throughput knee rather than the largest number the pool could address.
    Returns ``(slots, basis)`` or ``None`` when no benchmark has been recorded.
    """
    bench_path = Path(
        str(path or "").strip()
        or str(os.environ.get(_SLOT_BENCH_ENV) or "").strip()
        or _DEFAULT_SLOT_BENCH_PATH
    )
    measured = _benchmark_configs(bench_path)
    if not measured:
        return None
    scored: list[dict[str, Any]] = []
    for row in measured:
        if not row.get("started"):
            continue
        batches = [b for b in (row.get("batches") or []) if isinstance(b, dict)]
        wall = sum(float(b.get("wall_s") or 0.0) for b in batches)
        ok = sum(int(b.get("ok") or 0) for b in batches)
        failed = sum(int(b.get("failed") or 0) for b in batches)
        if wall <= 0.0:
            continue
        row_ctx = row.get("props_n_ctx")
        # The launcher passes -c 130000 while the server reports the rounded 130048; a 10%
        # band matches the same pool class without matching the 49K fallback.
        if (
            n_ctx_total is not None
            and row_ctx is not None
            and abs(int(row_ctx) - int(n_ctx_total)) > max(4096, int(n_ctx_total) // 10)
        ):
            continue
        lat_mean = [
            float(b["lat_mean_s"]) for b in batches if b.get("lat_mean_s") is not None
        ]
        kvs = [float(b["kv_usage"]) for b in batches if b.get("kv_usage") is not None]
        attempted = sum(int(b.get("n") or 0) for b in batches)
        scored.append(
            {
                "slots": int(row.get("slots") or 0),
                "analyses_per_min": ok * 60.0 / wall,
                "mean_latency_s": (sum(lat_mean) / len(lat_mean)) if lat_mean else float("inf"),
                "kv_peak": max(kvs) if kvs else None,
                "vram": str(row.get("vram_after_batch") or "").split(",")[0].strip(),
                "attempted": attempted,
                "failed": failed,
            }
        )
    table_rows = list(scored)
    # A config that dropped every request is not a candidate: at the VRAM edge the server
    # times out instead of running slowly, so its throughput is recorded as zero.
    scored = [item for item in scored if item["analyses_per_min"] > 0.0]
    if not scored:
        return None
    # A config that dropped requests is not a throughput winner: reliability is part of the
    # measurement (VRAM edge, timeouts), so failure-free configs outrank faster-but-lossy ones.
    reliable = [item for item in scored if item["failed"] == 0]
    if reliable:
        scored = reliable
    best = max(item["analyses_per_min"] for item in scored)
    tied = [item for item in scored if item["analyses_per_min"] >= best * 0.90]
    chosen = min(tied, key=lambda item: (item["mean_latency_s"], item["slots"]))
    def _cell(item: dict[str, Any]) -> str:
        parts = [f"{item['slots']}s={item['analyses_per_min']:.2f}/min"]
        if item["analyses_per_min"] > 0.0:
            parts.append(f"lat={item['mean_latency_s']:.0f}s")
        if item["kv_peak"] is not None:
            parts.append(f"kv={item['kv_peak']:.2f}")
        if item["vram"]:
            parts.append(f"vram={item['vram']}MB")
        if item["failed"]:
            parts.append(f"fail={item['failed']}/{item['attempted']}")
        return ",".join(parts)

    table = ", ".join(_cell(item) for item in sorted(table_rows, key=lambda item: item["slots"]))
    return int(chosen["slots"]), f"bench {bench_path} [{table}] -> {chosen['slots']} slot(s)"


def select_slots_from_gpu_state(
    *,
    mem_used_mb: float,
    mem_free_mb: float,
    gpu_util_pct: float = 0.0,
    temp_c: float = 0.0,
    compute_apps: list[str] | None = None,
) -> tuple[int, int, str]:
    """Return the throughput-optimal concurrency and the shared KV pool for it.

    The context value is the **shared** KV pool passed as ``-c`` to a ``--kv-unified``
    server, not a per-slot allocation: the pool is split dynamically, so an idle slot's
    context is available to the slots that are actually generating. For a clear GPU the
    slot count is the measured throughput optimum (:func:`measured_throughput_slots`); the
    GPU-state class only *constrains* it when the hardware is shared/thermal-throttled. The
    launch path then bounds it by the pool in
    :func:`polymarketbot.strategy.reward.catalyst_researcher.plan_slot_concurrency`.
    """
    ctx_total, constrained, reason = select_pool_from_gpu_state(
        mem_used_mb=mem_used_mb,
        mem_free_mb=mem_free_mb,
        gpu_util_pct=gpu_util_pct,
        temp_c=temp_c,
        compute_apps=compute_apps,
    )
    measured = measured_throughput_slots(n_ctx_total=ctx_total)
    if measured is not None:
        slots, bench_basis = measured
    else:
        slots, bench_basis = _MEASURED_OPTIMAL_SLOTS, _MEASURED_OPTIMAL_BASIS
    if constrained is not None:
        slots = min(slots, max(1, int(constrained)))
    return max(1, int(slots)), ctx_total, f"{reason};{bench_basis}"


def _http_get_text(url: str, timeout_s: float) -> str:
    req = urllib.request.Request(url, headers={"Accept": "application/json, text/plain"})
    with urllib.request.urlopen(req, timeout=float(timeout_s)) as resp:
        return resp.read().decode("utf-8", "replace")


def probe_server_slot_budget(
    llm_url: str,
    *,
    timeout_s: float = 1.5,
) -> tuple[int, int, str] | None:
    """Derive the usable concurrency budget from the running llama-server's own measurements.

    ``/props`` reports ``total_slots`` (the actual ``--parallel`` value the server is running
    with) and ``n_ctx`` — the **unified total** KV pool under ``--kv-unified``, i.e. the value
    the server was launched with as ``-c``; the pool is shared dynamically across the slots
    rather than divided per slot. ``/slots`` reports each slot's live ``n_past`` sequence length,
    so the per-request context actually observed is measured, and the pool-admissible count is
    ``n_ctx / observed_context`` (reported as ``pool_slots`` and ``pool_slot_ctx``). ``/metrics``
    (when enabled) reports the live KV-cache occupancy and observed token rates. The budget is
    therefore measured from the venue instead of guessed from the GPU name or a slot constant.
    Returns ``None`` when the server cannot be probed so callers keep the heuristic fallback.
    """
    base = str(llm_url or "").strip().rstrip("/")
    if not base:
        return None
    try:
        props = json.loads(_http_get_text(f"{base}/props", timeout_s))
    except Exception:  # noqa: BLE001 - an unreachable probe just keeps the heuristic fallback
        return None
    if not isinstance(props, dict):
        return None
    try:
        total_slots = int(props.get("total_slots") or 0)
    except (TypeError, ValueError):
        total_slots = 0
    if total_slots <= 0:
        return None
    gen = props.get("default_generation_settings")
    gen = gen if isinstance(gen, dict) else {}
    try:
        n_ctx = int(gen.get("n_ctx") or props.get("n_ctx") or 0)
    except (TypeError, ValueError):
        n_ctx = 0

    metrics: dict[str, float] = {}
    try:
        for line in _http_get_text(f"{base}/metrics", timeout_s).splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, _, value = line.rpartition(" ")
            try:
                metrics[name] = float(value)
            except ValueError:
                continue
    except Exception:  # noqa: BLE001 - metrics are optional observability
        metrics = {}

    # ``/slots`` reports each slot's live sequence length (``n_past``). Under ``--kv-unified``
    # every slot may address the whole pool, so the per-request context actually observed is the
    # only honest basis for how many analyses the pool can host concurrently. Nothing about the
    # concurrency budget is hardcoded: it is n_ctx / observed per-request context.
    pool_slots: int | None = None
    try:
        slot_rows = json.loads(_http_get_text(f"{base}/slots", timeout_s))
    except Exception:  # noqa: BLE001 - /slots is optional observability
        slot_rows = None
    if isinstance(slot_rows, list):
        observed = [
            int(row.get("n_past") or 0)
            for row in slot_rows
            if isinstance(row, dict)
        ]
        max_ctx = max(observed, default=0)
        if max_ctx > 0 and n_ctx > 0:
            pool_slots = max(1, n_ctx // max_ctx)

    slots = total_slots
    reasons = [f"measured_slots={total_slots}"]
    if n_ctx > 0:
        reasons.append(f"ctx_total={n_ctx}")
    if pool_slots is not None:
        # Report the pool's own admissible concurrency and the equal-share context at the
        # usable count, so 6/8-slot feasibility is a measurement, not a server flag.
        usable = min(total_slots, pool_slots)
        reasons.append(f"pool_slots={pool_slots}")
        reasons.append(f"pool_slot_ctx={max(1, n_ctx // usable)}")
        if pool_slots < slots:
            slots = max(1, pool_slots)
            reasons.append("pool_limited")
    pred_tps = metrics.get("llamacpp:predicted_tokens_seconds")
    if pred_tps is not None:
        reasons.append(f"gen_tps={pred_tps:.1f}")
    prompt_tps = metrics.get("llamacpp:prompt_tokens_seconds")
    if prompt_tps is not None:
        reasons.append(f"prompt_tps={prompt_tps:.1f}")
    kv_ratio = metrics.get("llamacpp:kv_cache_usage_ratio")
    if kv_ratio is not None:
        reasons.append(f"kv_usage={kv_ratio:.2f}")
        if kv_ratio >= _KV_CACHE_SATURATION_RATIO and slots > 1:
            # The unified KV pool is exhausted: halving concurrency gives the remaining
            # slots more of the same shared pool, so each keeps usable context.
            slots = max(1, slots // 2)
            reasons.append("kv_cache_saturated")
    return slots, n_ctx, ",".join(reasons)


def detect_gpu_slot_budget(*, timeout_s: float = 3.0) -> tuple[int, int, str]:
    """Inspect local NVIDIA GPU state via nvidia-smi and return (slots, ctx_size, reason)."""
    kwargs: dict[str, Any] = {"text": True, "timeout": float(timeout_s)}
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        gpu_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            **kwargs,
        ).strip()
        first = gpu_out.splitlines()[0]
        parts = [float(x.strip()) for x in first.split(",")[:4]]
        mem_used_mb, mem_free_mb, gpu_util_pct, temp_c = parts
    except Exception:
        return 2, 49152, "nvidia_smi_unavailable"

    apps: list[str] = []
    try:
        apps_out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=process_name",
                "--format=csv,noheader",
            ],
            **kwargs,
        ).strip()
        apps = [ln.strip() for ln in apps_out.splitlines() if ln.strip()]
    except Exception:
        pass
    return select_slots_from_gpu_state(
        mem_used_mb=mem_used_mb,
        mem_free_mb=mem_free_mb,
        gpu_util_pct=gpu_util_pct,
        temp_c=temp_c,
        compute_apps=apps,
    )
