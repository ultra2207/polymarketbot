"""Deterministic resolution-boundary estimation for reward markets.

The reward harvester needs the moment a market can stop being farmed: the
resolution boundary, not the venue's administrative ``endDate`` (which adds
settlement buffers, sometimes days).  This module derives that boundary from
the two deterministic sources available before trading:

1. the question text (explicit calendar dates, month/quarter/year references), and
2. Gamma's ``endDate`` / ``endDateIso`` as an outer bound.

No model, no I/O, no network.  ``resolve_market_end`` is pure: given the same
question, Gamma row and ``now`` it returns the same estimate.

Semantics
---------
* A question-stated deadline that is still in the future is preferred when it
  is *earlier* than Gamma's ``endDate`` (Gamma's date is a buffer, so the
  earlier date is the true boundary).
* Gamma's ``endDate`` is used when the question states nothing usable, when the
  stated date is stale (already passed), or when it is *later* than Gamma.
* Material disagreement is surfaced in ``source`` (``*_conflict`` /
  ``*_question_later``) and lowers ``confidence``.  We never fabricate an
  estimate: no usable source yields ``ts=None`` and ``source="none"``.
"""

from __future__ import annotations

import calendar
import json
import math
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

__all__ = ["EndEstimate", "resolve_market_end"]

# Sources, kept stable for downstream telemetry and tests.
SRC_QUESTION_DATE = "question_date"
SRC_QUESTION_MONTH = "question_month"
SRC_QUESTION_QUARTER = "question_quarter"
SRC_QUESTION_YEAR = "question_year"
SRC_QUESTION_RELATIVE = "question_relative"
#: An intraday clock window parsed by the scanner (e.g. "4:15PM-4:30PM ET").
#: It is a question-derived deadline, not a venue date, so it enters through
#: ``question_hint_ts`` and is capped by Gamma like every other question date.
SRC_QUESTION_EXPLICIT = "question_explicit_window"
SRC_GAMMA = "gamma_end_date"
#: Gamma date corrected by the measured resolution lag of the question class
#: (the venue closes nomination markets at the convention, not at its padded
#: election-day ``endDate``). Applied only when the class cohort is large enough.
SRC_GAMMA_MEASURED_LAG = "gamma_end_date_measured_lag"
#: Gamma date for a question whose resolution anchor is a class we cannot
#: measure yet. The boundary is not invented; callers refuse the market.
SRC_GAMMA_UNANCHORED = "gamma_end_date_unanchored"
SRC_GAMMA_QUESTION_LATER = "gamma_end_date_question_later"
SRC_GAMMA_QUESTION_STALE = "gamma_end_date_question_stale"
SRC_NONE = "none"

# A question date is treated as stale when it is this far behind ``now``.  The
# small grace keeps "on December 9" usable during December 9 while rejecting
# genuinely past references ("in November" on December 9).  The distinction
# does not change the chosen timestamp when Gamma exists: stale question dates
# are only ever used as evidence that Gamma must win.
_STALE_GRACE = timedelta(days=3)
# Year inference needs a wider window than staleness: a month reference nine
# days past still belongs to the current year ("in November" asked on Dec 9),
# while "January" asked in December belongs to the next year.
_YEAR_INFERENCE_GRACE = timedelta(days=90)
# Gamma endDate is deliberately padded (usually the next 04:59 UTC).  Treat
# within a day as agreement; beyond this the two sources disagree materially.
_MATERIAL_DISAGREEMENT = timedelta(days=2)
_HOUR_S = 3600.0
_DAY_S = 86400.0
_MONTHS = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}
_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
# Day + month, optional ordinal and year: "December 10, 2026", "Jan 31".
_DAY_MONTH_RE = re.compile(
    rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?!\d)(?:st|nd|rd|th)?(?:,?\s*(\d{{4}}))?",
    re.IGNORECASE,
)
# Month without a day, capitalised to avoid the verb "may": "November",
# "February 2027", "December Press Conference".
_MONTH_ONLY_RE = re.compile(
    rf"(?<![A-Za-z])({'|'.join(sorted({m.capitalize() for m in _MONTHS}, key=len, reverse=True))})(?![a-z])",
)
_QUARTER_RE = re.compile(r"\bQ([1-4])(?:\s*(\d{4}))?\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<!\d)(20\d{2})(?!\d)")
_SEASON_RE = re.compile(r"\b(20\d{2})[-–](\d{2})\b")
_START_PHRASE_RE = re.compile(
    r"\b(?:on\s+or\s+after|(?:starting|beginning)(?:\s+(?:on|at|from))?|after|since|from)\b\s*$",
    re.IGNORECASE,
)
_WEEK_OF_RE = re.compile(r"\bweek\s+of\s*$", re.IGNORECASE)
_BEFORE_RE = re.compile(r"\bbefore\s*$", re.IGNORECASE)
_IN_MONTH_RE = re.compile(
    rf"\b(?:in|during|at\s+the|for)\s+({_MONTH_RE})(?![a-z])", re.IGNORECASE
)
_THIS_YEAR_RE = re.compile(r"\bthis\s+year\b", re.IGNORECASE)
_NEXT_YEAR_RE = re.compile(r"\bnext\s+year\b", re.IGNORECASE)
_THIS_MONTH_RE = re.compile(r"\bthis\s+month\b", re.IGNORECASE)
_NEXT_MONTH_RE = re.compile(r"\bnext\s+month\b", re.IGNORECASE)


@dataclass(frozen=True)
class EndEstimate:
    """Resolved end-of-market estimate.

    ``ts`` is a POSIX timestamp in UTC (or ``None`` when nothing is usable).
    ``source`` names the winning source; ``confidence`` is in [0, 1].
    """

    ts: float | None
    source: str
    confidence: float


@dataclass(frozen=True)
class _QuestionDeadline:
    ts: float
    source: str
    confidence: float


def resolve_market_end(
    question: str | None,
    gamma_market: dict[str, Any] | None,
    now: datetime | float | int,
    *,
    question_hint_ts: float | None = None,
) -> EndEstimate:
    """Resolve the market's true resolution boundary from question + Gamma.

    This is the single authority for a market's boundary.  Every other parser
    (the scanner's candidate date, the exit gate's resolution timestamp) feeds
    its answer in as ``question_hint_ts`` and is capped here: a hint is a
    question-derived date, so it can refine the question deadline but never
    extend past Gamma's ``endDate``.

    Parameters
    ----------
    question:
        Market question text (may be empty).
    gamma_market:
        Raw Gamma market row; only the date fields are read.
    now:
        Reference time as an aware ``datetime`` or POSIX timestamp.
    question_hint_ts:
        Optional question-derived epoch seconds (an intraday clock window the
        day+month parser cannot express, or a scanner candidate date).  Used
        when it refines the same day's deadline (an intraday clock can land up
        to one UTC offset later than the date-only base); a value a day or
        more beyond that contradicts the question text and is ignored.
    """
    now_dt = _as_utc(now)
    now_ts = now_dt.timestamp()
    q = _question_deadline(question or "", now_dt)
    if question_hint_ts is not None:
        try:
            hint_ts = float(question_hint_ts)
        except (TypeError, ValueError):
            hint_ts = float("nan")
        if math.isfinite(hint_ts) and hint_ts > 0.0:
            # A question-stated clock time ("by 9:59 PM ET") is later in UTC
            # than the date-only parser's 23:59:59 UTC base for the same day,
            # so a bare ``<= q.ts`` test silently dropped the only exact
            # instant the question carried.  A clock window can shift the
            # boundary by at most one UTC offset (< 24h); anything beyond
            # that is a different day and contradicts the text.
            if q is None or hint_ts < q.ts + _DAY_S:
                # The hint refines the same question (usually the intraday
                # clock window inside a date-only deadline); it does not add a
                # competing source, so it keeps the question's confidence tier.
                q = _QuestionDeadline(hint_ts, SRC_QUESTION_EXPLICIT, 0.95)
    g_ts = _gamma_end_ts(gamma_market)

    q_ok = q is not None and q.ts > now_ts - _STALE_GRACE.total_seconds()
    if q_ok:
        assert q is not None
        if g_ts is None:
            return EndEstimate(q.ts, q.source, q.confidence)
        if q.ts > g_ts + _HOUR_S:
            # Gamma is the outer bound; when it is earlier, trust it even by a
            # day ("at the April meeting" parses to month-end). A nomination
            # is the exception: its question date is the election (or year
            # end), while the venue closes it at the convention, which the
            # measured class lag captures when the cohort is large enough.
            if _resolution_class(question or "") == "nomination":
                anchored = _anchor_gamma(question or "", g_ts, now_ts, "nomination")
                if anchored is not None:
                    return anchored
            material = q.ts - g_ts > _MATERIAL_DISAGREEMENT.total_seconds()
            return EndEstimate(
                g_ts,
                SRC_GAMMA_QUESTION_LATER,
                min(q.confidence, 0.70 if material else 0.75),
            )
        if q.ts < g_ts - _MATERIAL_DISAGREEMENT.total_seconds():
            # Question is materially earlier than the padded Gamma deadline.
            return EndEstimate(
                q.ts,
                f"{q.source}_conflict",
                min(q.confidence, 0.80),
            )
        return EndEstimate(q.ts, q.source, min(1.0, q.confidence + 0.03))

    if g_ts is not None:
        if _resolution_class(question or "") == "nomination":
            anchored = _anchor_gamma(question or "", g_ts, now_ts, "nomination")
            if anchored is not None:
                return anchored
        return EndEstimate(
            g_ts,
            SRC_GAMMA_QUESTION_STALE if q is not None else SRC_GAMMA,
            0.55 if q is not None else 0.62,
        )
    if q is not None:
        # Only a stale question date exists; it is evidence of a boundary but
        # not a usable future estimate.
        return EndEstimate(q.ts, f"{q.source}_stale", min(q.confidence, 0.30))
    return EndEstimate(None, SRC_NONE, 0.0)


# ------------------------------------------------- measured resolution anchor
_RESOLUTION_CLASSES = (
    ("nomination", re.compile(r"\b(nomination|nominee|nominate|primary|caucus|convention)\b", re.IGNORECASE)),
    ("election", re.compile(r"\b(election|electoral|runoff|ballot)\b", re.IGNORECASE)),
    ("meeting", re.compile(r"\b(meeting|fomc|decision|announcement|press conference)\b", re.IGNORECASE)),
    ("earnings", re.compile(r"\b(earnings|revenue|quarterly results|eps)\b", re.IGNORECASE)),
)
_RESOLUTION_LAG_PATH = Path(__file__).resolve().parents[3] / "data" / "derived" / "resolution_lag.json"
_RESOLUTION_LAG_CACHE: dict[str, Any] | None = None


def _resolution_class(question: str) -> str | None:
    for name, pattern in _RESOLUTION_CLASSES:
        if pattern.search(question or ""):
            return name
    return None


def _anchor_gamma(
    question: str, g_ts: float, now_ts: float, cls: str
) -> EndEstimate | None:
    """Gamma date corrected by the measured class lag, else marked unanchored.

    Returns ``None`` only when the class carries no measurement and the market
    is not the measured-lag kind (callers then keep the plain Gamma answer).
    """
    lag = _measured_lag(cls)
    if lag is not None and lag.get("applied") and lag.get("p50_days"):
        corrected = g_ts - float(lag["p50_days"]) * _DAY_S
        if corrected > now_ts:
            return EndEstimate(corrected, f"{SRC_GAMMA_MEASURED_LAG}_{cls}", 0.75)
    # The class's resolution event is known to precede the venue's padded date
    # but the cohort is too small to apply a number. Do not invent the date.
    return EndEstimate(ts=g_ts, source=SRC_GAMMA_UNANCHORED, confidence=0.40)


def _measured_lag(cls: str) -> dict[str, Any] | None:
    """Measured lag record for ``cls``, or ``None`` when the artifact is absent."""
    global _RESOLUTION_LAG_CACHE
    if _RESOLUTION_LAG_CACHE is None:
        try:
            _RESOLUTION_LAG_CACHE = json.loads(
                _RESOLUTION_LAG_PATH.read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            _RESOLUTION_LAG_CACHE = {}
    row = (_RESOLUTION_LAG_CACHE.get("categories") or {}).get(cls)
    return row if isinstance(row, dict) else None


# --------------------------------------------------------------------- Gamma
def _gamma_end_ts(gamma_market: dict[str, Any] | None) -> float | None:
    if not isinstance(gamma_market, dict):
        return None
    for key in ("endDate", "end_date", "endDateIso", "end_date_iso"):
        raw = gamma_market.get(key)
        ts = _parse_gamma_ts(raw, end_of_day=_is_date_only(raw))
        if ts is not None:
            return ts
    return None


def _is_date_only(raw: Any) -> bool:
    return isinstance(raw, str) and bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw.strip()))


def _parse_gamma_ts(raw: Any, *, end_of_day: bool) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        # Gamma's reusable ``umaEndDate`` occasionally carries a doubled
        # offset (``...+00:00:00``); trim the trailing segment once.
        trimmed = re.sub(r"([+-]\d{2}:\d{2}):\d{2}$", r"\1", text)
        try:
            parsed = datetime.fromisoformat(trimmed)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    if end_of_day:
        parsed = parsed.replace(hour=23, minute=59, second=59, microsecond=0)
    return parsed.astimezone(UTC).timestamp()


# ------------------------------------------------------------------ question
def _question_deadline(question: str, now: datetime) -> _QuestionDeadline | None:
    candidates: list[_QuestionDeadline] = []
    day_month_spans: list[tuple[int, int]] = []
    has_start_phrase_date = False
    for m in _DAY_MONTH_RE.finditer(question):
        month = _MONTHS.get(m.group(1).lower())
        day = int(m.group(2))
        if month is None or not 1 <= day <= 31:
            continue
        year = int(m.group(3)) if m.group(3) else None
        prefix = question[max(0, m.start() - 28):m.start()]
        if _START_PHRASE_RE.search(prefix):
            # "on or after December 10" is a start date, not a deadline.
            has_start_phrase_date = True
            day_month_spans.append(m.span())
            continue
        base = _safe_date(year if year else now.year, month, day)
        if base is None:
            continue
        if year is None:
            base = _infer_year(base, now)
        end = _end_of_day(base)
        if _WEEK_OF_RE.search(prefix):
            end += timedelta(days=6)
        if _BEFORE_RE.search(prefix):
            end -= timedelta(days=1)
        candidates.append(_QuestionDeadline(end.timestamp(), SRC_QUESTION_DATE, 0.92))
        day_month_spans.append(m.span())

    if not candidates and has_start_phrase_date:
        # The only calendar reference opens a window; its year is not a
        # deadline.  Gamma's endDate is the best remaining source.
        return None
    if not candidates:
        month_candidate = _month_deadline(question, now, day_month_spans)
        if month_candidate is not None:
            candidates.append(month_candidate)
    if not candidates:
        quarter_candidate = _quarter_deadline(question, now)
        if quarter_candidate is not None:
            candidates.append(quarter_candidate)
    if not candidates:
        relative_candidate = _relative_deadline(question, now)
        if relative_candidate is not None:
            candidates.append(relative_candidate)
    if not candidates:
        year_candidate = _year_deadline(question, now)
        if year_candidate is not None:
            candidates.append(year_candidate)

    if not candidates:
        return None
    # Ranges ("from December 4 to December 11") end at the latest date.
    return max(candidates, key=lambda c: c.ts)


def _month_deadline(
    question: str, now: datetime, day_month_spans: list[tuple[int, int]]
) -> _QuestionDeadline | None:
    best: _QuestionDeadline | None = None
    for m in _MONTH_ONLY_RE.finditer(question):
        if any(start <= m.start() < end for start, end in day_month_spans):
            continue
        month = _MONTHS.get(m.group(1).lower())
        if month is None:
            continue
        tail = question[m.end():m.end() + 40]
        context = question[max(0, m.start() - 32):m.start()]
        # A month name followed by a year is an explicit month reference.
        year_match = re.match(r"\.?\s*,?\s*(20\d{2})\b", tail)
        explicit_year = int(year_match.group(1)) if year_match else None
        if explicit_year is None:
            # Only accept a bare month in a date-like context; this rejects
            # title text such as "May be the best" and "December 2026" handled
            # above, while accepting "in November", "during December" and
            # "at the January meeting".
            if not (
                _IN_MONTH_RE.search(context + m.group(0))
                or re.match(r"\s*(?:press\s+conference|meeting|report|data)\b", tail, re.I)
            ):
                continue
        year = explicit_year if explicit_year else now.year
        if explicit_year is None:
            anchor = _end_of_month(year, month)
            if anchor < now - _YEAR_INFERENCE_GRACE:
                anchor = _end_of_month(year + 1, month)
        else:
            anchor = _end_of_month(year, month)
        cand = _QuestionDeadline(anchor.timestamp(), SRC_QUESTION_MONTH, 0.74)
        if best is None or cand.ts > best.ts:
            best = cand
    return best


def _quarter_deadline(question: str, now: datetime) -> _QuestionDeadline | None:
    best: _QuestionDeadline | None = None
    for m in _QUARTER_RE.finditer(question):
        quarter = int(m.group(1))
        year = int(m.group(2)) if m.group(2) else now.year
        month = quarter * 3
        anchor = _end_of_month(year, month)
        if m.group(2) is None and anchor < now - _YEAR_INFERENCE_GRACE:
            anchor = _end_of_month(year + 1, month)
        cand = _QuestionDeadline(anchor.timestamp(), SRC_QUESTION_QUARTER, 0.70)
        if best is None or cand.ts > best.ts:
            best = cand
    return best


def _relative_deadline(question: str, now: datetime) -> _QuestionDeadline | None:
    if _THIS_MONTH_RE.search(question):
        return _QuestionDeadline(
            _end_of_month(now.year, now.month).timestamp(), SRC_QUESTION_RELATIVE, 0.68
        )
    if _NEXT_MONTH_RE.search(question):
        nxt = now.replace(day=1) + timedelta(days=32)
        return _QuestionDeadline(
            _end_of_month(nxt.year, nxt.month).timestamp(), SRC_QUESTION_RELATIVE, 0.68
        )
    if _THIS_YEAR_RE.search(question):
        return _QuestionDeadline(
            _end_of_year(now.year).timestamp(), SRC_QUESTION_RELATIVE, 0.80
        )
    if _NEXT_YEAR_RE.search(question):
        return _QuestionDeadline(
            _end_of_year(now.year + 1).timestamp(), SRC_QUESTION_RELATIVE, 0.80
        )
    return None


def _year_deadline(question: str, now: datetime) -> _QuestionDeadline | None:
    years = [int(y) for y in _YEAR_RE.findall(question)]
    if not years:
        return None
    season = _SEASON_RE.search(question)
    if season:
        end_year = 2000 + int(season.group(2))
        return _QuestionDeadline(
            _end_of_year(max(end_year, now.year)).timestamp(),
            SRC_QUESTION_YEAR,
            0.80,
        )
    before = re.search(r"\bbefore\s+(20\d{2})\b", question, re.IGNORECASE)
    if before:
        return _QuestionDeadline(
            _end_of_year(int(before.group(1)) - 1).timestamp(),
            SRC_QUESTION_YEAR,
            0.78,
        )
    # Multiple years ("from 2026 to 2028") end at the latest one.
    year = max(years)
    if year < now.year:
        year = now.year
    return _QuestionDeadline(_end_of_year(year).timestamp(), SRC_QUESTION_YEAR, 0.80)


def _infer_year(candidate: date, now: datetime) -> date:
    """Pick the year that puts an unqualified month/day nearest ``now``.

    Dates more than ``_YEAR_INFERENCE_GRACE`` behind ``now`` are assumed to be
    next year's instance ("by January 31" asked in December means next
    January), while a recent month reference ("in November" asked on Dec 9)
    stays in the current year and is then rejected as stale by the caller.
    """
    if candidate < (now - _YEAR_INFERENCE_GRACE).date():
        try:
            return candidate.replace(year=candidate.year + 1)
        except ValueError:  # Feb 29
            return candidate.replace(year=candidate.year + 1, day=28)
    return candidate


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _end_of_day(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=UTC)


def _end_of_month(year: int, month: int) -> datetime:
    last = calendar.monthrange(year, month)[1]
    return _end_of_day(date(year, month, last))


def _end_of_year(year: int) -> datetime:
    return _end_of_day(date(year, 12, 31))


def _as_utc(now: datetime | float | int) -> datetime:
    if isinstance(now, datetime):
        return now.astimezone(UTC) if now.tzinfo else now.replace(tzinfo=UTC)
    if isinstance(now, (int, float)):
        return datetime.fromtimestamp(float(now), tz=UTC)
    raise TypeError(f"now must be a datetime or POSIX timestamp, got {type(now)!r}")
