"""Build the empirical pre-resolution toxicity term structure (bucket B).

The exit gate's scheduled-catalyst model needs the hours before resolution at
which adverse-selection cost overtakes liquidity-reward yield.  This script
measures that crossing from public market history:

1. **discover** - Gamma's closed-market list, filtered to markets that ended
   inside the sampling window, classified into the six catalyst categories.
   The earnings/macro tag pages and a bounded keyword search supplement the
   relevance-ordered listing, which otherwise misses scheduled catalysts.
2. **pull** - for each sampled market: the resolution timestamp and outcome
   tokens (Data API), the 7-day price series at 300 s plus the final 4 h at
   60 s, and the taker prints over the same window.  One raw JSON per market;
   reruns skip a file that already exists.
3. **analyze** - bucket the prints and returns into 7d/48h/24h/12h/4h/1h
   before resolution, measure realized variance and the adverse markout per
   dollar of resting capital per hour, and write one partial per category.
   Reruns skip a category whose partial is newer than every raw file.
4. **build** - merge the category partials into
   ``data/derived/exit_calibration.json`` (cutoff per category plus the pooled
   curve the loader evaluates) and emit one labelled row per condition_id in
   the reward census (``data/derived/reward_market_measurements.json``).

The reward census is open markets, so the fitter also pulls each measurable
census unit's 7-day price/trade history against its parsed event boundary
(``census`` phase).  Only markets whose boundary is close enough for that
window to reach the earliest bucket are fetched; the rest are covered by the
measured cohort rows.  A census run is bounded by ``--seconds`` and skips raw
files that already exist, so repeated runs cover the census without redoing a
unit.  Per-market rows carry ``basis`` (``measured`` for the market's own
category/bucket/price-band cell, ``pooled:<level>`` for the next wider measured
cohort, ``refused:<reason>`` when no measured term exists) and the cell's
sample ``n``.

No bucket is filled with a guess.  A category whose measured loss never
crosses the reward yield is persisted with ``cutoff_hours: null`` and
``insufficient_data: true``; a bucket the API cannot resolve at the needed
granularity is marked in ``granularity`` and its rows are omitted.

Usage::

    uv run python -m polymarketbot.tools.exit_calibration census --seconds 240
    uv run python -m polymarketbot.tools.exit_calibration build
    uv run python -m polymarketbot.tools.exit_calibration all --pages 12 --per-category 12 --days 45
    uv run python -m polymarketbot.tools.exit_calibration pull --categories earnings,other --limit 24
    uv run python -m polymarketbot.tools.exit_calibration analyze
"""

# ruff: noqa: PLE1205 (loguru formats with {} braces, not stdlib %-style)

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[3]
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from polymarketbot.dataapi import DataAPIClient
from polymarketbot.gamma import GammaClient
from polymarketbot.logs import get_logger

log = get_logger("exit_calibration")

RAW_DIR = _ROOT / "data" / "raw" / "polymarket_history"
PARTIAL_DIR = RAW_DIR / "_analysis"
CANDIDATES = RAW_DIR / "_candidates.json"
ARTIFACT = _ROOT / "data" / "derived" / "exit_calibration.json"
QUEUE_FIT = _ROOT / "data" / "derived" / "queue_fit.json"
#: The reward census the refit must cover (5,985 rows today).
CENSUS = _ROOT / "data" / "derived" / "reward_market_measurements.json"
#: Census units are open markets: the boundary is the parsed question/venue
#: event timestamp, so their raws and partials never mix with the resolved
#: discovery cache in ``RAW_DIR``.
CENSUS_RAW_DIR = RAW_DIR / "census"
CENSUS_PARTIAL_DIR = PARTIAL_DIR / "census"

# Buckets are (label, tau_high_hours, tau_low_hours): a bucket covers
# (tau_low, tau_high].  The far edge is the quoted time-to-resolution.
BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("7d", 168.0, 48.0),
    ("48h", 48.0, 24.0),
    ("24h", 24.0, 12.0),
    ("12h", 12.0, 4.0),
    ("4h", 4.0, 1.0),
    ("1h", 1.0, 0.0),
)

# Data API price-history bucket: 300 s is the finest grain that returns the
# whole 7-day window without hitting the ~2500-row response cap (measured on
# the CASY earnings market: 300 s -> 2017 rows over 6.99 d; 60 s -> capped at
# 2500 rows after ~2 d).  The final 4 h is pulled separately at 60 s, where the
# row count is 240 and no cap applies.
PRICE_BUCKET_S = 300
FINAL_PRICE_BUCKET_S = 60
FINAL_WINDOW_H = 4.0
MARKOUT_HORIZON_S = 300.0
MARKOUT_TOLERANCE_S = 180.0
# The Data API serves 60 s price buckets only for recently resolved markets;
# older history bottoms out at 300 s.  Markets resolved before this horizon are
# still measured at 300 s, never with a fabricated fine grain.
FINE_GRAIN_DAYS = 3
MAX_HISTORY_DAYS = 120
# Reward harvester venues live inside the tradable probability band.  Prices
# at the tails are distressed claims whose markout per dollar is dominated by
# the 1c tick (a 0.001 market loses 100% of capital on one tick) and are not
# representative of a rewarded quote; they are excluded from the term
# structure and counted in ``n_excluded_price``.
PRICE_FLOOR = 0.05
PRICE_CEIL = 0.95
# A bucket's rate is a cohort median; with fewer than three measured markets it
# is one market's print, not a cohort property, so it cannot set a cutoff.
# The same minimum gates every per-market cohort level: the (category, bucket,
# price band) cell first, then the category bucket, then the pooled bucket.
MIN_RATES_PER_BUCKET = 3
#: Price bands of the per-cell fit, ``[low, high)`` (the last band includes the
#: ceiling).  The Bernoulli variance ``4 P (1 - P)`` changes by ~4x across
#: these bands, so a category's toxicity is fitted per band rather than
#: assuming one price shape for every market.
PRICE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("0.05-0.15", PRICE_FLOOR, 0.15),
    ("0.15-0.35", 0.15, 0.35),
    ("0.35-0.65", 0.35, 0.65),
    ("0.65-0.85", 0.65, 0.85),
    ("0.85-0.95", 0.85, PRICE_CEIL),
)
#: Census price pull: the 7-day window the resolved pipeline already uses.
#: A census market can only be measured when its boundary is close enough for
#: that window to reach the earliest measured bucket ``(48h, 168h]``; farther
#: markets are covered by the cohort rows, never by a fetch that cannot see a
#: bucket.
CENSUS_PRICE_WINDOW_H = 168.0
MAX_BUCKET_HOURS = max(high for _, high, _ in BUCKETS)
CENSUS_MEASURE_MAX_HOURS = CENSUS_PRICE_WINDOW_H + MAX_BUCKET_HOURS
CENSUS_PRICE_MAX_PAGES = 6
#: Data API prices-history response cap (measured: 300 s x 7 d -> 2013 rows in
#: one page when the limit is set to the cap, instead of five 500-row pages).
CENSUS_PRICE_PAGE_SIZE = 2500
CENSUS_TRADES_MAX_PAGES = 2
CENSUS_PULL_WORKERS = 4
#: Documented Data API limit for /v2/prices-history (200 req / 10 s).  Each
#: worker is throttled to ``workers / rate`` so the pool stays inside it.
DATA_API_MAX_REQ_PER_S = 20.0
#: Default pull budget leaves room for the census analysis and artifact build
#: inside a 300 s bounded run.
CENSUS_PULL_DEFAULT_SECONDS = 240.0
# Bumped whenever the classifier or measurement changes; a cached partial from
# an older build would otherwise keep a market in the wrong category.  v3 added
# the per-bucket ``thin`` marker; v4 caps each market's hourly loss at the
# economic bound ``1 / tau_high`` because a binary position cannot lose more
# than its notional over the bucket window; v5 adds the single-fill p95
# markout rate and the conservative p95 cohort rate; v6 adds the price-band
# cells and the reward-census raw units.
ANALYSIS_VERSION = 6

CATEGORIES = ("earnings", "macro", "politics", "sports", "crypto", "other")

# Gamma tags that name a scheduled catalyst.  The closed-market listing is
# relevance-ordered and a 45-day window is dominated by sports/politics, so
# earnings and macro markets are also pulled through their own tag pages.
# Measured 2026-12-09: tag 102451 returned 22 closed earnings events inside a
# 45-day end-date window that the generic listing did not surface.
DISCOVERY_TAGS: dict[str, tuple[str, ...]] = {
    "earnings": ("102451",),  # earnings calls
    "macro": (
        "100478",  # fomc
        "101701",  # cpi
        "102965",  # nonfarm payroll
        "370",  # gdp
        "102000",  # macro indicators
        "101249",  # macro inflation
        "101800",  # economic policy
        "100196",  # fed rates
    ),
}
# Keyword search ("/public-search") for events the tags miss (an issuer's
# revenue/guidance market is not always filed under earnings-calls).
DISCOVERY_QUERIES: dict[str, tuple[str, ...]] = {
    "earnings": (
        "earnings",
        "EPS",
        "quarterly earnings",
        "beat earnings",
        "revenue",
        "guidance",
    ),
    "macro": ("CPI", "FOMC", "GDP", "payrolls", "inflation", "nonfarm payroll"),
}
# Each tag/search page is one request; two pages of 100 events is enough to
# cover a 45-day catalyst calendar without turning discovery into a scan.
TAG_EVENT_PAGES = 2

_CATEGORY_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "earnings",
        (
            "earnings",
            "earnings call",
            "eps",
            "quarterly earnings",
            "quarterly results",
            "guidance",
            "revenue",
            "beat estimates",
            "beat quarterly",
            "fiscal quarter",
        ),
    ),
    (
        "macro",
        (
            "fomc",
            "fed",
            "federal reserve",
            "rate decision",
            "rate hike",
            "rate cut",
            "cpi",
            "inflation",
            "nonfarm",
            "non-farm",
            "nonfarm payroll",
            "payroll",
            "payrolls",
            "unemployment",
            "gdp",
            "pce",
            "retail sales",
            "jobless",
            "interest rate",
            "ecb",
        ),
    ),
    (
        "politics",
        (
            "election",
            "elections",
            "senate",
            "house",
            "president",
            "presidential",
            "congress",
            "governor",
            "governors",
            "mayor",
            "mayors",
            "primary",
            "primaries",
            "referendum",
            "parliament",
            "parliamentary",
            "prime minister",
            "government",
            "midterm",
            "midterms",
        ),
    ),
    (
        "sports",
        (
            "nba",
            "nfl",
            "mlb",
            "nhl",
            "ufc",
            "f1",
            "premier league",
            "champions league",
            "championship",
            "super bowl",
            "world cup",
            "playoff",
            "playoffs",
            " game",
            "games",
            " match",
            "matches",
            " vs",
            "win the",
        ),
    ),
    (
        "crypto",
        (
            "bitcoin",
            "btc",
            "ethereum",
            " eth ",
            "solana price",
            "solana reach",
            " xrp",
            "doge",
            "crypto",
        ),
    ),
)


_CRYPTO_RE = (
    "bitcoin",
    "btc",
    "ethereum",
    "eth",
    "solana",
    "xrp",
    "doge",
    "crypto",
)
_PRICE_CONTEXT_RE = ("reach", "above", "below", "price", "up or down", "etf", "$")


def _matches(text: str, needles: tuple[str, ...]) -> bool:
    """Token/phrase match, not a substring match.

    ``"eps" in "DeepSeek"`` is true and used to file AI-release markets under
    earnings; the same class of bug matched "eth" inside unrelated words.
    Every needle is anchored on non-alphanumeric edges so only the word or the
    phrase counts.
    """
    return any(
        ("$" in text)
        if needle == "$"
        else re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", text)
        for needle in needles
    )


def classify_category(question: str) -> str:
    text = " " + str(question or "").lower() + " "
    # A crypto strike must carry a price level; "Solana Sierra" is a tennis
    # player, not a token, so the bare name is not enough.
    if _matches(text, _CRYPTO_RE) and _matches(text, _PRICE_CONTEXT_RE):
        return "crypto"
    for category, needles in _CATEGORY_PATTERNS:
        if _matches(text, needles):
            return category
    return "other"


def price_band(price: float) -> str | None:
    """Measured price band label for ``price``; ``None`` outside the band."""
    value = float(price)
    last = len(PRICE_BANDS) - 1
    for index, (label, low, high) in enumerate(PRICE_BANDS):
        if low <= value < high or (index == last and low <= value <= high):
            return label
    return None


def tau_bucket(tau_hours: float | None) -> str | None:
    """Bucket label containing ``tau_hours``; ``None`` beyond the far edge."""
    if tau_hours is None or not math.isfinite(float(tau_hours)):
        return None
    value = float(tau_hours)
    if value <= 0.0:
        return None
    for label, high, low in BUCKETS:
        if low < value <= high:
            return label
    return None


def _now_ts() -> float:
    return time.time()


def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return datetime.fromtimestamp(float(ts), UTC).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    tmp.replace(path)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --------------------------------------------------------------------- discover
def _event_markets(
    event: dict[str, Any],
    seen: dict[str, dict[str, Any]],
    *,
    source: str,
    category_hint: str | None = None,
) -> int:
    """Files an event's child markets into ``seen``; returns newly added count."""
    added = 0
    for row in event.get("markets") or []:
        cid = str(row.get("conditionId") or "").lower()
        if not cid or cid in seen:
            continue
        question = row.get("question") or ""
        category = classify_category(question)
        if category == "other" and category_hint:
            # A curated tag (earnings-calls, nonfarm-payroll) is authoritative
            # for the event family; the question alone can miss the keyword
            # ("How many jobs added in October?").
            category = category_hint
        seen[cid] = {
            "condition_id": cid,
            "question": question,
            "end_date": row.get("endDate") or event.get("endDate"),
            "closed_time": row.get("closedTime"),
            "category": category,
            "volume": row.get("volume"),
            "source": source,
        }
        added += 1
    return added


def _discover_tagged(
    gamma: GammaClient,
    seen: dict[str, dict[str, Any]],
    *,
    now: float,
    days: int,
) -> None:
    window = {
        "end_date_min": datetime.fromtimestamp(now - days * 86_400, UTC).date().isoformat(),
        "end_date_max": datetime.fromtimestamp(now, UTC).date().isoformat(),
    }
    for category, tag_ids in DISCOVERY_TAGS.items():
        for tag_id in tag_ids:
            added = 0
            for page in range(TAG_EVENT_PAGES):
                params = {
                    "closed": "true",
                    "tag_id": tag_id,
                    "limit": "100",
                    "offset": str(page * 100),
                    **window,
                }
                rows = gamma.get("/events", params)
                if not isinstance(rows, list) or not rows:
                    break
                for event in rows:
                    added += _event_markets(
                        event,
                        seen,
                        source=f"gamma_tag:{tag_id}",
                        category_hint=category,
                    )
            print(
                f"discover: tag {tag_id} ({category}) added={added} total={len(seen)}"
            )


def _discover_search(
    gamma: GammaClient,
    seen: dict[str, dict[str, Any]],
    *,
    now: float,
    days: int,
) -> None:
    for category, queries in DISCOVERY_QUERIES.items():
        for query in queries:
            payload = gamma.get(
                "/public-search", {"q": query, "limit_per_type": "100"}
            )
            events = payload.get("events") if isinstance(payload, dict) else None
            added = 0
            for event in events or []:
                if not event.get("closed"):
                    continue
                end_ts = _parse_ts(event.get("endDate"))
                if end_ts is None or not (now - days * 86_400 < end_ts <= now):
                    continue
                # The search index is relevance-ordered and can return an
                # event whose title matches but whose markets do not; the
                # question classifier, not the query string, assigns them.
                added += _event_markets(event, seen, source=f"search:{query}")
            print(
                f"discover: search {query!r} ({category}) added={added} total={len(seen)}"
            )


def _end_ts(value: Any) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def discover(*, pages: int, per_category: int, days: int) -> list[dict[str, Any]]:
    """Closed markets inside the window, sampled evenly across categories.

    Gamma's closed listing is ordered by its own relevance, not chronology, and
    a single 90-day window is dominated by politics and sports.  Five narrow
    end-date windows are scanned instead, the earnings/macro tag pages and
    keyword search add the scheduled-catalyst families the listing misses, and
    the census snapshot (113k open markets) supplies crypto strikes whose end
    date has passed.  Unresolved candidates are dropped later by
    :func:`pull_market` (no resolution time).
    """
    if CANDIDATES.exists():
        cached = _load_json(CANDIDATES)
        if (
            cached.get("version") == 2
            and cached.get("per_category") == per_category
            and cached.get("days") == days
            and cached.get("pages") == pages
        ):
            print(f"discover: reuse {len(cached['markets'])} candidates")
            return cached["markets"]
    gamma = GammaClient()
    now = _now_ts()
    seen: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    windows = (
        (now - 9 * 86_400, now),
        (now - 30 * 86_400, now - 9 * 86_400),
        (now - 60 * 86_400, now - 30 * 86_400),
        (now - 90 * 86_400, now - 60 * 86_400),
        (now - max(days, 120) * 86_400, now - 90 * 86_400),
    )
    for window_index, (start_ts, end_ts) in enumerate(windows):
        for page in range(max(1, pages)):
            rows = gamma.get(
                "/markets",
                {
                    "closed": "true",
                    "limit": "100",
                    "offset": str(page * 100),
                    "end_date_min": datetime.fromtimestamp(start_ts, UTC).date().isoformat(),
                    "end_date_max": datetime.fromtimestamp(end_ts, UTC).date().isoformat(),
                },
            )
            if not isinstance(rows, list) or not rows:
                break
            for row in rows:
                cid = str(row.get("conditionId") or "").lower()
                if not cid or cid in seen:
                    continue
                seen[cid] = {
                    "condition_id": cid,
                    "question": row.get("question") or "",
                    "end_date": row.get("endDate"),
                    "closed_time": row.get("closedTime"),
                    "category": classify_category(row.get("question") or ""),
                    "volume": row.get("volume"),
                    "source": "gamma_closed",
                }
        print(
            f"discover: window {window_index + 1}/{len(windows)} total={len(seen)} "
            f"t={time.time() - t0:.1f}s"
        )

    _discover_tagged(gamma, seen, now=now, days=days)
    _discover_search(gamma, seen, now=now, days=days)

    census = _ROOT / "data" / "derived" / "ctf_census" / "universe.jsonl"
    if census.exists():
        added = 0
        for line in census.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            question = row.get("question") or ""
            if "up or down" in question.lower():
                continue
            if classify_category(question) != "crypto":
                continue
            end_date = row.get("endDate")
            if not end_date:
                continue
            try:
                end_ts = datetime.fromisoformat(end_date.replace("Z", "+00:00")).timestamp()
            except ValueError:
                continue
            if not (now - 60 * 86_400 < end_ts <= now):
                continue
            cid = str(row.get("conditionId") or "").lower()
            if not cid or cid in seen:
                continue
            seen[cid] = {
                "condition_id": cid,
                "question": question,
                "end_date": end_date,
                "closed_time": None,
                "category": "crypto",
                "volume": row.get("volume"),
                "source": "ctf_census",
            }
            added += 1
        print(f"discover: census crypto candidates added={added} total={len(seen)}")

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in seen.values():
        by_category[row["category"]].append(row)
    chosen: list[dict[str, Any]] = []
    for category in CATEGORIES:
        pool = by_category.get(category, [])
        # Only candidates whose end date is inside the requested window and
        # already in the past: the Data API serves the 7-day price history only
        # for recently resolved markets, and an unresolved market cannot be
        # measured.  Volume still orders the pool (a random closed-list draw is
        # dominated by 0.001 long shots that never trade inside the band).
        recent = [
            row
            for row in pool
            if (ts := _end_ts(row.get("end_date"))) is not None
            and now - days * 86_400 < ts <= now
        ]
        pool = recent or pool
        pool = sorted(
            pool,
            key=lambda row: (-float(row.get("volume") or 0.0), row["condition_id"]),
        )
        chosen.extend(pool[:per_category])
    _write_json(
        CANDIDATES,
        {
            "version": 2,
            "generated_ts": _iso(now),
            "days": days,
            "pages": pages,
            "per_category": per_category,
            "scanned": len(seen),
            "counts": {category: len(by_category.get(category, [])) for category in CATEGORIES},
            "markets": chosen,
        },
    )
    print(
        f"discover: scanned={len(seen)} selected={len(chosen)} "
        f"counts={ {c: len(by_category.get(c, [])) for c in CATEGORIES} }"
    )
    return chosen


# ------------------------------------------------------------------------- pull
def _parse_ts(value: Any) -> float | None:
    """Epoch seconds from an int/float/ISO-8601 string; ``None`` when absent."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _resolution_ts(client: DataAPIClient, condition_id: str) -> tuple[float | None, dict]:
    rows = client.resolutions(condition_id)
    if not rows:
        return None, {}
    row = max(rows, key=lambda item: _parse_ts(item.get("last_update_timestamp")) or 0.0)
    ts = _parse_ts(row.get("last_update_timestamp"))
    if ts is None:
        return None, row
    return ts, row


def _yes_token(tokens: list[dict]) -> dict | None:
    for token in tokens:
        if int(token.get("outcome_index", -1)) == 0:
            return token
    return tokens[0] if tokens else None


def pull_market(
    client: DataAPIClient,
    market: dict[str, Any],
    *,
    force: bool = False,
) -> dict[str, Any] | None:
    """Fetch and persist one market's history.  Skips an existing raw file."""
    cid = market["condition_id"]
    if "up or down" in str(market.get("question") or "").lower():
        print(f"pull: skip {cid[:12]} (5-minute up/down, not a scheduled catalyst)")
        return None
    target = RAW_DIR / f"{cid}.json"
    if target.exists() and not force:
        print(f"pull: skip {cid[:12]} (cached)")
        return _load_json(target)

    t0 = time.time()
    resolution_ts, resolution_row = _resolution_ts(client, cid)
    if resolution_ts is None or resolution_row.get("status") != "resolved":
        print(f"pull: skip {cid[:12]} (no resolved timestamp)")
        return None
    if resolution_ts < _now_ts() - MAX_HISTORY_DAYS * 86_400:
        print(f"pull: skip {cid[:12]} (resolved {MAX_HISTORY_DAYS}d+ ago)")
        return None
    tokens = client.tokens(cid)
    yes = _yes_token(tokens)
    if yes is None or not yes.get("token_id"):
        print(f"pull: skip {cid[:12]} (no tokens)")
        return None
    token_id = yes["token_id"]
    counterpart = yes.get("opposite_token_id")

    start = int(resolution_ts - 7 * 86_400)
    end = int(resolution_ts)
    prices = client.prices_history(
        token_id,
        start=start,
        end=end,
        bucket_seconds=PRICE_BUCKET_S,
        max_pages=5,
    )
    # 60 s buckets are only served inside the API's fine-grain window
    # (measured: a market resolved the previous day returned 240 rows; one
    # resolved three weeks earlier returned 0).  Outside it the 300 s series is
    # the finest available and is used for every bucket.
    final_prices: list[dict] = []
    if resolution_ts >= _now_ts() - FINE_GRAIN_DAYS * 86_400:
        final_start = int(resolution_ts - FINAL_WINDOW_H * 3600)
        final_prices = client.prices_history(
            token_id,
            start=final_start,
            end=end,
            bucket_seconds=FINAL_PRICE_BUCKET_S,
            max_pages=5,
        )
    trades = client.trades(condition=cid, start=start, end=end, max_pages=4)
    # Keep one print per (timestamp, token, size, price) when the condition
    # filter returned both legs for the same fill.
    dedup: dict[tuple, dict] = {}
    for row in trades:
        key = (
            row.get("timestamp"),
            row.get("token_id"),
            row.get("size"),
            row.get("price"),
            row.get("side"),
        )
        dedup[key] = row
    trades = sorted(dedup.values(), key=lambda row: int(row.get("timestamp") or 0))

    payload = {
        "fetched_at": _iso(_now_ts()),
        "fetched_ts": _now_ts(),
        "condition_id": cid,
        "question": market.get("question") or yes.get("title"),
        "category": market.get("category"),
        "source": market.get("source"),
        "end_date": market.get("end_date"),
        "resolution_ts": resolution_ts,
        "resolution_row": resolution_row,
        "token_id": token_id,
        "opposite_token_id": counterpart,
        "tokens": tokens,
        "params": {
            "price_bucket_s": PRICE_BUCKET_S,
            "final_price_bucket_s": FINAL_PRICE_BUCKET_S,
            "window_s": 7 * 86_400,
            "final_window_s": int(FINAL_WINDOW_H * 3600),
            "trades_max_pages": 4,
        },
        "counts": {
            "prices": len(prices),
            "final_prices": len(final_prices),
            "trades": len(trades),
        },
        "prices": prices,
        "final_prices": final_prices,
        "trades": trades,
    }
    _write_json(target, payload)
    print(
        f"pull: {cid[:12]} {market.get('category')} prices={len(prices)} "
        f"final={len(final_prices)} trades={len(trades)} t={time.time() - t0:.1f}s"
    )
    return payload


def pull_all(
    *, limit: int | None, categories: set[str] | None = None
) -> list[dict[str, Any]]:
    if not CANDIDATES.exists():
        raise SystemExit("no candidates: run discover first")
    candidates = _load_json(CANDIDATES)["markets"]
    if categories:
        candidates = [row for row in candidates if row.get("category") in categories]
    client = DataAPIClient()
    pulled: list[dict[str, Any]] = []
    t0 = time.time()
    for market in candidates:
        if limit is not None and len(pulled) >= limit:
            break
        payload = pull_market(client, market)
        if payload is not None:
            pulled.append(payload)
        print(f"pull: progress {len(pulled)}/{len(candidates)} t={time.time() - t0:.1f}s")
    print(f"pull: {len(pulled)} markets in {time.time() - t0:.1f}s")
    return pulled


# ----------------------------------------------------------------- census pull
def _census_rows() -> list[dict[str, Any]]:
    if not CENSUS.exists():
        raise SystemExit(f"no reward census at {CENSUS}")
    payload = _load_json(CENSUS)
    rows = payload.get("candidates") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise SystemExit(f"reward census {CENSUS} has no candidates list")
    return rows


def _census_raw_path(condition_id: str) -> Path:
    return CENSUS_RAW_DIR / f"{condition_id}.json"


def _census_measurable(row: dict[str, Any]) -> bool:
    """Whether a 7-day price pull can reach any measured bucket.

    The boundary must sit inside ``CENSUS_PRICE_WINDOW_H + MAX_BUCKET_HOURS``
    and the market inside the rewarded probability band; otherwise no price
    point or print lands in ``(0, 168h]`` and the unit contributes nothing.
    """
    if "up or down" in str(row.get("question") or "").lower():
        return False
    token = str(row.get("yes_token") or "")
    boundary = row.get("explicit_event_ts")
    price = row.get("mid_yes")
    if not token or boundary is None or price is None:
        return False
    try:
        boundary = float(boundary)
        price = float(price)
    except (TypeError, ValueError):
        return False
    if not (PRICE_FLOOR <= price <= PRICE_CEIL):
        return False
    hours = (boundary - _now_ts()) / 3600.0
    return 0.0 < hours <= CENSUS_MEASURE_MAX_HOURS


def _census_unit(
    client: DataAPIClient, row: dict[str, Any]
) -> dict[str, Any] | None:
    """Fetch and persist one census market's history; skips an existing raw."""
    cid = str(row.get("condition_id") or "").lower()
    if not cid:
        return None
    target = _census_raw_path(cid)
    if target.exists():
        return _load_json(target)
    boundary = float(row["explicit_event_ts"])
    now = int(_now_ts())
    end = int(min(boundary, now))
    start = int(end - CENSUS_PRICE_WINDOW_H * 3600)
    params = [
        ("token_id", str(row["yes_token"])),
        ("bucket_seconds", str(PRICE_BUCKET_S)),
        ("start", str(start)),
        ("end", str(end)),
    ]
    prices = list(
        client.paginate(
            "/v2/prices-history",
            params,
            max_pages=CENSUS_PRICE_MAX_PAGES,
            page_size=CENSUS_PRICE_PAGE_SIZE,
        )
    )
    trades = client.trades(
        condition=cid, start=start, end=end, max_pages=CENSUS_TRADES_MAX_PAGES
    )
    # One print per (timestamp, token, size, price, side) when the condition
    # filter returned both legs for the same fill.
    dedup: dict[tuple, dict] = {}
    for trade in trades:
        key = (
            trade.get("timestamp"),
            trade.get("token_id"),
            trade.get("size"),
            trade.get("price"),
            trade.get("side"),
        )
        dedup[key] = trade
    trades = sorted(dedup.values(), key=lambda item: int(item.get("timestamp") or 0))
    payload = {
        "fetched_at": _iso(_now_ts()),
        "fetched_ts": _now_ts(),
        "condition_id": cid,
        "question": row.get("question") or "",
        "category": classify_category(row.get("question") or ""),
        "source": "census_reward",
        "boundary_source": row.get("explicit_event_source"),
        "explicit_event_ts": boundary,
        "resolution_ts": boundary,
        "token_id": str(row["yes_token"]),
        "no_token": row.get("no_token"),
        "mid_yes": row.get("mid_yes"),
        "days_left": row.get("days_left"),
        "params": {
            "price_bucket_s": PRICE_BUCKET_S,
            "window_s": int(CENSUS_PRICE_WINDOW_H * 3600),
            "trades_max_pages": CENSUS_TRADES_MAX_PAGES,
        },
        "counts": {
            "prices": len(prices),
            "final_prices": 0,
            "trades": len(trades),
        },
        "prices": prices,
        "final_prices": [],
        "trades": trades,
    }
    _write_json(target, payload)
    return payload


def pull_census(
    *,
    seconds: float = CENSUS_PULL_DEFAULT_SECONDS,
    workers: int = CENSUS_PULL_WORKERS,
    limit: int | None = None,
) -> dict[str, int]:
    """Pull the measurable census units inside a bounded, resumable run.

    A unit is complete when its raw file exists; the next run skips it.  The
    pool is throttled so the aggregate request rate stays under the venue's
    documented prices-history limit, and no unit is submitted after the time
    budget is spent.
    """
    CENSUS_RAW_DIR.mkdir(parents=True, exist_ok=True)
    census = _census_rows()
    measurable = [row for row in census if _census_measurable(row)]
    todo = [
        row
        for row in measurable
        if not _census_raw_path(str(row.get("condition_id") or "").lower()).exists()
    ]
    if limit is not None:
        todo = todo[:limit]
    log.info(
        "census: markets={} measurable={} already_done={} todo={} seconds={} workers={}",
        len(census),
        len(measurable),
        len(measurable) - len(todo),
        len(todo),
        seconds,
        workers,
    )
    if not todo:
        return {"done": 0, "failed": 0, "remaining": 0}
    workers = max(1, int(workers))
    interval = workers / DATA_API_MAX_REQ_PER_S
    local = threading.local()
    lock = threading.Lock()
    done = 0
    failed = 0
    remaining = len(todo)
    deadline = time.monotonic() + max(0.0, float(seconds))
    run_start = time.monotonic()

    def _client() -> DataAPIClient:
        client = getattr(local, "client", None)
        if client is None:
            client = DataAPIClient(min_interval_s=interval)
            local.client = client
        return client

    def _work(row: dict[str, Any]) -> None:
        nonlocal done, failed, remaining
        if time.monotonic() > deadline:
            return
        cid = str(row.get("condition_id") or "").lower()
        try:
            _census_unit(_client(), row)
        except Exception as exc:  # noqa: BLE001 - one unit must not end the run
            with lock:
                failed += 1
                remaining -= 1
                log.warning("census: {} failed: {}", cid[:12], exc)
            return
        with lock:
            done += 1
            remaining -= 1
            log.info(
                "census: {} done={} failed={} remaining={} elapsed={:.1f}s",
                cid[:12],
                done,
                failed,
                remaining,
                time.monotonic() - run_start,
            )

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for offset in range(0, len(todo), workers):
            if time.monotonic() > deadline:
                break
            chunk = todo[offset : offset + workers]
            futures = [pool.submit(_work, row) for row in chunk]
            for future in as_completed(futures):
                future.result()
    log.info(
        "census: run done={} failed={} skipped_by_budget={} in {:.1f}s",
        done,
        failed,
        remaining,
        time.time() - t0,
    )
    return {"done": done, "failed": failed, "remaining": remaining}


# ---------------------------------------------------------------------- analyze
def _series(raw: dict[str, Any]) -> list[tuple[float, float]]:
    """Merged (timestamp_s, price) series: 300 s window plus 60 s final window."""
    points: dict[int, float] = {}
    for row in raw.get("prices") or []:
        try:
            points[int(row["timestamp"])] = float(row["price"])
        except (KeyError, TypeError, ValueError):
            continue
    for row in raw.get("final_prices") or []:
        try:
            points[int(row["timestamp"])] = float(row["price"])
        except (KeyError, TypeError, ValueError):
            continue
    return sorted(points.items())


def _forward_price(
    series: list[tuple[float, float]], target_ts: float
) -> float | None:
    """Price at ``target_ts``: nearest point inside the tolerance, else None."""
    if not series:
        return None
    lo, hi = 0, len(series) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if series[mid][0] < target_ts:
            lo = mid + 1
        else:
            hi = mid - 1
    candidates = []
    if lo < len(series):
        candidates.append(series[lo])
    if lo > 0:
        candidates.append(series[lo - 1])
    best = min(candidates, key=lambda point: abs(point[0] - target_ts))
    if abs(best[0] - target_ts) > MARKOUT_TOLERANCE_S:
        return None
    return best[1]


def _yes_equivalent(trade: dict[str, Any], yes_token: str) -> tuple[float, int] | None:
    """(yes-equivalent price, yes-equivalent taker sign) for one print."""
    token = str(trade.get("token_id") or "")
    try:
        price = float(trade["price"])
    except (KeyError, TypeError, ValueError):
        return None
    side = str(trade.get("side") or "").upper()
    if side not in ("BUY", "SELL"):
        return None
    sign = 1.0 if side == "BUY" else -1.0
    if token == yes_token:
        return price, int(sign)
    # The opposite leg is the complementary claim: its price is 1 - p and its
    # taker side is the mirror of the YES side.
    return 1.0 - price, int(-sign)


def _nearest_rank(values: list[float], quantile: float) -> float | None:
    """Nearest-rank quantile with the ``ceil(q * n)``-th order statistic.

    A single observation is returned unchanged: there is no sample to rank, and
    a thin bucket must keep its measured value rather than snap to an extreme.
    """
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[min(rank, len(ordered)) - 1]


def measure_market(raw: dict[str, Any], *, markout_s: float = MARKOUT_HORIZON_S) -> dict[str, Any]:
    """Per-market bucket statistics: variance rate and toxic markout cost."""
    resolution_ts = float(raw["resolution_ts"])
    series = _series(raw)
    yes_token = str(raw["token_id"])
    trades = raw.get("trades") or []
    out: dict[str, Any] = {"condition_id": raw["condition_id"], "buckets": {}, "trades_used": 0}
    if not series:
        return out
    prices_in_window: list[float] = []
    for label, high, low in BUCKETS:
        window_start = resolution_ts - high * 3600.0
        window_end = resolution_ts - low * 3600.0
        points = [
            (ts, price)
            for ts, price in series
            if window_start < ts <= window_end and PRICE_FLOOR <= price <= PRICE_CEIL
        ]
        if len(points) < 2:
            continue
        # Realised variance rate: sum of squared price changes per hour.
        sum_sq = 0.0
        sum_dt_h = 0.0
        for (ts0, p0), (ts1, p1) in zip(points, points[1:]):
            dt_h = (ts1 - ts0) / 3600.0
            if dt_h <= 0.0:
                continue
            sum_sq += (p1 - p0) ** 2
            sum_dt_h += dt_h
        if sum_dt_h <= 0.0:
            continue
        var_per_hour = sum_sq / sum_dt_h
        mean_price = statistics.fmean(price for _, price in points)
        bucket_trades: list[float] = []
        for trade in trades:
            try:
                ts = float(trade["timestamp"])
            except (KeyError, TypeError, ValueError):
                continue
            if not (window_start < ts <= window_end):
                continue
            implied = _yes_equivalent(trade, yes_token)
            if implied is None:
                continue
            price, sign = implied
            if not (PRICE_FLOOR <= price <= PRICE_CEIL):
                out["n_excluded_price"] = out.get("n_excluded_price", 0) + 1
                continue
            forward = _forward_price(series, ts + markout_s)
            if forward is None:
                continue
            markout = sign * (forward - price)
            bucket_trades.append(max(0.0, markout))
        n_trades = len(bucket_trades)
        active_hours = (points[-1][0] - points[0][0]) / 3600.0
        active_hours = min(high - low, max(active_hours, 1.0 / 60.0))
        prints_per_hour = (n_trades / active_hours) if active_hours > 0 else None
        mean_adverse = statistics.fmean(bucket_trades) if bucket_trades else None
        loss_rate = None
        if mean_adverse is not None and 0.0 < mean_price < 1.0 and prints_per_hour is not None:
            loss_rate = prints_per_hour * mean_adverse / mean_price
        # Economic bound: a binary position held from ``tau_high`` cannot lose
        # more than its whole notional before resolution, so the hourly rate is
        # at most ``1 / tau_high`` ($ per $ notional per hour).  The measured
        # product above can exceed it because successive fills' 5-minute
        # markouts overlap the same price move; the rate is winsorized, not
        # rejected, and the clip is flagged for audit.
        rate_cap = 1.0 / high
        winsorized = loss_rate is not None and loss_rate > rate_cap
        if winsorized:
            loss_rate = rate_cap
        # The median-rate gate prices a typical fill; a single fill's tail is
        # what actually bleeds a resting quote, so the 95th percentile of the
        # per-print adverse markout is priced with the same print rate.
        p95_adverse = _nearest_rank(bucket_trades, 0.95)
        p95_loss_rate = None
        if p95_adverse is not None and 0.0 < mean_price < 1.0 and prints_per_hour is not None:
            p95_loss_rate = prints_per_hour * p95_adverse / mean_price
        p95_winsorized = p95_loss_rate is not None and p95_loss_rate > rate_cap
        if p95_winsorized:
            p95_loss_rate = rate_cap
        out["buckets"][label] = {
            "tau_high_hours": high,
            "n_trades": n_trades,
            "active_hours": active_hours,
            "mean_price": mean_price,
            "price_band": price_band(mean_price),
            "mean_adverse_usd_per_share": mean_adverse,
            "p95_adverse_usd_per_share": p95_adverse,
            "prints_per_hour": prints_per_hour,
            "loss_rate_per_usd_hour": loss_rate,
            "loss_rate_p95_markout_per_usd_hour": p95_loss_rate,
            "loss_rate_cap_per_usd_hour": rate_cap,
            "winsorized": winsorized,
            "p95_winsorized": p95_winsorized,
            "realized_var_per_hour": var_per_hour,
            "n_price_points": len(points),
        }
        out["trades_used"] += n_trades
        prices_in_window.append(mean_price)
    if prices_in_window:
        out["mean_price"] = statistics.fmean(prices_in_window)
    return out


def _bucket_stats(rows: list[dict[str, Any]], high: float) -> dict[str, Any]:
    """Representative statistics over one cohort's per-market bucket rows.

    The representative loss rate is the **median across markets** of each
    market's rate, not a dollar-weighted sum: one long-shot market with a
    0.05 price can carry a rate an order of magnitude above the cohort and
    would set the cutoff for every market in the category.  The mean and the
    exposure-weighted rate are stored beside it for audit.
    """
    rates: list[float] = []
    rates_p95_markout: list[float] = []
    var_rates: list[float] = []
    prices: list[float] = []
    n_trades = 0
    n_winsorized = 0
    n_p95_winsorized = 0
    exposure = 0.0
    for row in rows:
        n_trades += int(row.get("n_trades") or 0)
        n_winsorized += int(bool(row.get("winsorized")))
        n_p95_winsorized += int(bool(row.get("p95_winsorized")))
        exposure += float(row.get("active_hours") or 0.0)
        rate = row.get("loss_rate_per_usd_hour")
        if rate is not None:
            rates.append(float(rate))
            if row.get("price") is not None:
                prices.append(float(row["price"]))
        rate_p95 = row.get("loss_rate_p95_markout_per_usd_hour")
        if rate_p95 is not None:
            rates_p95_markout.append(float(rate_p95))
        variance = row.get("realized_var_per_hour")
        if variance is not None:
            var_rates.append(float(variance))
    # Conservative cohort rate: the 95th percentile across markets of both the
    # single-fill tail rate and the median rate.  Nearest-rank, so a thin
    # cohort keeps its one measured print instead of extrapolating.
    p95_markout = _nearest_rank(rates_p95_markout, 0.95)
    p95_market = _nearest_rank(rates, 0.95)
    p95_candidates = [
        value for value in (p95_markout, p95_market) if value is not None
    ]
    p95_rate = max(p95_candidates) if p95_candidates else None
    rate_cap = 1.0 / high
    p95_winsorized = p95_rate is not None and p95_rate > rate_cap
    if p95_winsorized:
        p95_rate = rate_cap
    return {
        "n_markets": len(rows),
        "n_rates": len(rates),
        "n_trades": n_trades,
        "n_winsorized": n_winsorized,
        "n_p95_winsorized": n_p95_winsorized,
        "exposure_hours": exposure,
        "loss_rate_per_usd_hour": statistics.median(rates) if rates else None,
        "mean_loss_rate_per_usd_hour": (
            statistics.fmean(rates) if rates else None
        ),
        "loss_rate_p95_markout_per_usd_hour": p95_markout,
        "loss_rate_p95_market_per_usd_hour": p95_market,
        "loss_rate_p95_per_usd_hour": p95_rate,
        "p95_winsorized": p95_winsorized,
        "realized_var_per_hour": (
            statistics.median(var_rates) if var_rates else None
        ),
        "mean_price": statistics.fmean(prices) if prices else None,
    }


def _bucket_rows(
    per_market: list[dict[str, Any]], *, source: str
) -> dict[str, list[dict[str, Any]]]:
    """Compact per-market rows for every measured bucket, kept in partials.

    ``build`` re-aggregates these across the resolved and census measurement
    sets, so a category's cohort can grow by a bounded census run without
    re-reading every raw file.
    """
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for market in per_market:
        for label, bucket in (market.get("buckets") or {}).items():
            if bucket.get("loss_rate_per_usd_hour") is None:
                continue
            rows[label].append(
                {
                    "condition_id": market["condition_id"],
                    "price": bucket.get("mean_price"),
                    "price_band": bucket.get("price_band"),
                    "loss_rate_per_usd_hour": bucket["loss_rate_per_usd_hour"],
                    "loss_rate_p95_markout_per_usd_hour": bucket.get(
                        "loss_rate_p95_markout_per_usd_hour"
                    ),
                    "n_trades": bucket.get("n_trades"),
                    "active_hours": bucket.get("active_hours"),
                    "realized_var_per_hour": bucket.get("realized_var_per_hour"),
                    "winsorized": bucket.get("winsorized"),
                    "p95_winsorized": bucket.get("p95_winsorized"),
                    "source": source,
                }
            )
    return dict(rows)


def _aggregate_rows(
    rows_by_bucket: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Per-bucket representative statistics for one merged cohort."""
    out: list[dict[str, Any]] = []
    for label, high, low in BUCKETS:
        rows = rows_by_bucket.get(label) or []
        stats = _bucket_stats(rows, high)
        # A thin bucket is measured but its median is one or two markets'
        # prints, not a cohort property.  It is kept for the term structure
        # (and marked) but cannot set a category cutoff.
        thin = stats["n_rates"] < MIN_RATES_PER_BUCKET
        out.append(
            {
                "label": label,
                "tau_high_hours": high,
                "tau_low_hours": low,
                **stats,
                "thin": thin,
            }
        )
    return out


def _band_cells(
    rows_by_bucket: dict[str, list[dict[str, Any]]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per (tau bucket, price band) measured cells for one cohort."""
    cells: dict[str, dict[str, dict[str, Any]]] = {}
    for label, high, low in BUCKETS:
        rows = rows_by_bucket.get(label) or []
        for band_label, _, _ in PRICE_BANDS:
            band_rows = [row for row in rows if row.get("price_band") == band_label]
            if not band_rows:
                continue
            stats = _bucket_stats(band_rows, high)
            cells.setdefault(label, {})[band_label] = {
                "label": label,
                "price_band": band_label,
                "tau_high_hours": high,
                "tau_low_hours": low,
                **stats,
                "thin": stats["n_rates"] < MIN_RATES_PER_BUCKET,
            }
    return cells


def analyze_one(raw: dict[str, Any]) -> dict[str, Any]:
    return measure_market(raw)


def _measure_raws(
    raws: list[dict[str, Any]], *, source: str
) -> list[dict[str, Any]]:
    measured: list[dict[str, Any]] = []
    for raw in raws:
        try:
            market = analyze_one(raw)
        except (KeyError, TypeError, ValueError) as exc:
            log.info(
                "analyze: skip {} {}: {}",
                source,
                str(raw.get("condition_id") or "?")[:12],
                exc,
            )
            continue
        if market.get("buckets"):
            measured.append(market)
    return measured


def _analyze_set(
    *,
    raw_dir: Path,
    partial_dir: Path,
    source: str,
    refresh: bool,
    recent_only: bool,
) -> dict[str, dict[str, Any]]:
    """Measure one raw set (resolved discovery or reward census) by category.

    A category partial is reused only when it carries this build's
    ``ANALYSIS_VERSION`` and is newer than every raw file it covers, so a
    bounded census run resumes instead of re-measuring completed units.
    """
    raw_files = sorted(raw_dir.glob("0x*.json"))
    if not raw_files:
        raise SystemExit(f"no raw pulls under {raw_dir}")
    paths_by_cid = {_cid_of(path): path for path in raw_files}
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    t0 = time.time()
    for path in raw_files:
        try:
            raw = _load_json(path)
        except (OSError, ValueError):
            continue
        if "up or down" in str(raw.get("question") or "").lower():
            continue
        if recent_only and float(raw.get("resolution_ts") or 0.0) < (
            _now_ts() - MAX_HISTORY_DAYS * 86_400
        ):
            continue
        # Classify from the question at analyze time: the raw cache can outlive
        # a classifier fix (an "eps" substring once filed DeepSeek releases as
        # earnings).  A curated discovery tag remains authoritative only when
        # the question has no keyword of its own.
        category = classify_category(raw.get("question") or "")
        if category == "other" and str(raw.get("source") or "").startswith("gamma_tag:"):
            category = str(raw.get("category") or "other")
        by_category[category].append(raw)
    log.info(
        "analyze: {} raw markets={} categories={}",
        source,
        sum(len(rows) for rows in by_category.values()),
        {category: len(rows) for category, rows in by_category.items()},
    )
    partial_dir.mkdir(parents=True, exist_ok=True)
    partials: dict[str, dict[str, Any]] = {}
    for category, raws in sorted(by_category.items()):
        partial_path = partial_dir / f"{category}.json"
        newest_raw = max(
            paths_by_cid[raw["condition_id"]].stat().st_mtime
            for raw in raws
            if raw["condition_id"] in paths_by_cid
        )
        cached = None
        if partial_path.exists() and not refresh:
            try:
                cached = _load_json(partial_path)
            except (OSError, ValueError):
                cached = None
        if (
            cached is not None
            and partial_path.stat().st_mtime >= newest_raw
            and cached.get("version") == ANALYSIS_VERSION
        ):
            partial = cached
            log.info("analyze: {} {} cached n_markets={}", source, category, partial.get("n_markets"))
        else:
            measured = _measure_raws(raws, source=source)
            rows = _bucket_rows(measured, source=source)
            buckets = _aggregate_rows(rows)
            bands = _band_cells(rows)
            measured_ids = {str(row["condition_id"]) for row in measured}
            resolutions = [
                float(raw["resolution_ts"])
                for raw in raws
                if raw.get("resolution_ts") and raw["condition_id"] in measured_ids
            ]
            months = sorted(
                {datetime.fromtimestamp(ts, UTC).strftime("%Y-%m") for ts in resolutions}
            )
            partial = {
                "version": ANALYSIS_VERSION,
                "source": source,
                "category": category,
                "n_markets": len(measured),
                "months_covered": months,
                "resolution_ts_min": min(resolutions) if resolutions else None,
                "resolution_ts_max": max(resolutions) if resolutions else None,
                "condition_ids": [raw["condition_id"] for raw in raws],
                "measured_condition_ids": sorted(measured_ids),
                "n_raw": len(raws),
                "coverage": {
                    "price_rows": sum(len(raw.get("prices") or []) for raw in raws),
                    "final_price_rows": sum(
                        len(raw.get("final_prices") or []) for raw in raws
                    ),
                    "trade_rows": sum(len(raw.get("trades") or []) for raw in raws),
                    "markets_with_prices": sum(
                        1 for raw in raws if raw.get("prices")
                    ),
                    "markets_with_trades": sum(
                        1 for raw in raws if raw.get("trades")
                    ),
                    "fine_grain_markets": sum(
                        1 for raw in raws if raw.get("final_prices")
                    ),
                },
                "buckets": buckets,
                "bands": bands,
                "market_buckets": rows,
                "market_rates": {
                    label: [
                        float(row["loss_rate_per_usd_hour"])
                        for row in rows.get(label, [])
                        if row.get("loss_rate_per_usd_hour") is not None
                    ]
                    for label, _, _ in BUCKETS
                },
                "market_rates_p95_markout": {
                    label: [
                        float(row["loss_rate_p95_markout_per_usd_hour"])
                        for row in rows.get(label, [])
                        if row.get("loss_rate_p95_markout_per_usd_hour") is not None
                    ]
                    for label, _, _ in BUCKETS
                },
                "built_ts": _now_ts(),
            }
            _write_json(partial_path, partial)
            log.info(
                "analyze: {} {} measured={} months={} buckets={}",
                source,
                category,
                len(measured),
                months,
                {
                    row["label"]: (
                        round(row["loss_rate_per_usd_hour"], 8)
                        if row["loss_rate_per_usd_hour"] is not None
                        else None
                    )
                    for row in partial["buckets"]
                },
            )
        partials[category] = partial
    log.info("analyze: {} {} categories in {:.1f}s", source, len(partials), time.time() - t0)
    return partials


def analyze(*, refresh: bool = False) -> dict[str, Any]:
    """Measure the resolved discovery cache."""
    return _analyze_set(
        raw_dir=RAW_DIR,
        partial_dir=PARTIAL_DIR,
        source="resolved",
        refresh=refresh,
        recent_only=True,
    )


def analyze_census(*, refresh: bool = False) -> dict[str, Any]:
    """Measure the reward-census units pulled under ``CENSUS_RAW_DIR``.

    Census raws carry the parsed event boundary as ``resolution_ts``, so the
    same bucket/markout measurement applies: every price point and print is
    bucketed by its remaining hours to that boundary.
    """
    if not CENSUS_RAW_DIR.exists():
        log.info("analyze: census raw dir {} is empty", CENSUS_RAW_DIR)
        return {}
    try:
        return _analyze_set(
            raw_dir=CENSUS_RAW_DIR,
            partial_dir=CENSUS_PARTIAL_DIR,
            source="census",
            refresh=refresh,
            recent_only=False,
        )
    except SystemExit:
        log.info("analyze: no census raws under {}", CENSUS_RAW_DIR)
        return {}


def _cid_of(path: Path) -> str:
    return path.stem


# ------------------------------------------------------------------------ build
def _hourly_yield() -> dict[str, Any] | None:
    """Measured alternative capital yield (the system's own queue-fit hurdle).

    ``annual_capital_hurdle_rate`` is the 90th percentile of net annualised
    reward-pool yield at one common deployable notional, net of measured
    markouts and fills (``data/derived/queue_fit.json``).  Dividing by 8760
    converts the annual fraction to USD per USD per hour - the same unit as
    the measured toxic loss.
    """
    if not QUEUE_FIT.exists():
        return None
    payload = _load_json(QUEUE_FIT)
    field = (payload.get("fields") or {}).get("annual_capital_hurdle_rate") or {}
    value = field.get("value", payload.get("annual_capital_hurdle_rate"))
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        return None
    return {
        "source": "data/derived/queue_fit.json:fields.annual_capital_hurdle_rate.value",
        "definition": field.get("definition"),
        "annual_fraction": value,
        "hourly_per_usd": value / 8760.0,
        "measured_ts": payload.get("generated_at"),
        "window": field.get("window"),
    }


def _cutoff_rate(row: dict[str, Any]) -> float | None:
    """Conservative bucket rate for the cutoff: p95, falling back to median."""
    value = row.get("loss_rate_p95_per_usd_hour")
    if value is None:
        value = row.get("loss_rate_per_usd_hour")
    return None if value is None else float(value)


def _cutoff(buckets: list[dict[str, Any]], hourly_yield: float | None) -> tuple[float | None, str]:
    if hourly_yield is None:
        return None, "no measured reward yield"
    crossing: list[dict[str, Any]] = []
    for row in buckets:
        rate = _cutoff_rate(row)
        if (
            rate is not None
            and int(row.get("n_rates") or 0) >= MIN_RATES_PER_BUCKET
            and rate > hourly_yield
        ):
            crossing.append(row)
    if not crossing:
        return None, (
            "no bucket with at least "
            f"{MIN_RATES_PER_BUCKET} measured markets exceeds the reward yield"
        )
    return max(float(row["tau_high_hours"]) for row in crossing), "measured crossing"


def _merge_category_rows(
    partials: list[dict[str, Any]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Merge compact per-market bucket rows per category across raw sets."""
    merged: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for partial in partials:
        category = str(partial.get("category") or "other")
        for label, rows in (partial.get("market_buckets") or {}).items():
            merged[category][label].extend(rows)
    return merged


def _market_cohort(
    category_block: dict[str, Any],
    pooled_by_label: dict[str, dict[str, Any]],
    label: str,
    band: str | None,
) -> dict[str, Any] | None:
    """Chosen measured cohort at one (category, bucket, band) cell.

    Hierarchy: the market's own price-band cell, then the category bucket,
    then the pooled all-category bucket.  A level below the minimum cohort is
    skipped and the next wider measured cohort is used; nothing is set by hand.
    """
    if band is not None:
        cell = ((category_block.get("bands") or {}).get(label) or {}).get(band)
        if cell is not None and int(cell.get("n_rates") or 0) >= MIN_RATES_PER_BUCKET:
            return {"cohort": "cell", "row": cell}
    bucket = next(
        (row for row in category_block.get("buckets") or [] if row.get("label") == label),
        None,
    )
    if bucket is not None and int(bucket.get("n_rates") or 0) >= MIN_RATES_PER_BUCKET:
        return {"cohort": "category_bucket", "row": bucket}
    pooled = pooled_by_label.get(label)
    if pooled is not None and int(pooled.get("n_rates") or 0) >= MIN_RATES_PER_BUCKET:
        return {"cohort": "all_categories_bucket", "row": pooled}
    return None


def _cohort_basis(cohort: dict[str, Any]) -> str:
    source = str(cohort["cohort"])
    return "measured" if source == "cell" else f"pooled:{source}"


def _market_cutoff(
    category_block: dict[str, Any],
    pooled_by_label: dict[str, dict[str, Any]],
    band: str | None,
    price: float,
    hourly_rate: float,
) -> tuple[float | None, str | None]:
    """Price-scaled crossing: farthest bucket whose p95 rate beats the yield.

    The measured rate is per USD of notional per hour; the Bernoulli variance
    ratio ``4 P (1 - P)`` scales it to this market's price.  A bucket the fit
    cannot measure is skipped, never filled, so it cannot set a crossing.
    Returns ``(cutoff_hours, cohort_label_of_the_farthest_crossing)``.
    """
    variance_ratio = 4.0 * price * (1.0 - price)
    crossing: list[tuple[float, str]] = []
    for label, high, _ in BUCKETS:
        cohort = _market_cohort(category_block, pooled_by_label, label, band)
        if cohort is None:
            continue
        rate = _cutoff_rate(cohort["row"])
        if rate is None:
            continue
        if rate * variance_ratio > hourly_rate:
            crossing.append((high, str(cohort["cohort"])))
    if not crossing:
        return None, None
    high, source = max(crossing, key=lambda item: item[0])
    return high, source


def _per_market_rows(
    census: list[dict[str, Any]],
    categories: dict[str, dict[str, Any]],
    pooled_by_label: dict[str, dict[str, Any]],
    hourly_rate: float | None,
) -> list[dict[str, Any]]:
    """One labelled row per reward-census market.

    A row is ``measured`` when the market's own (category, bucket, band) cell
    clears the minimum cohort, ``pooled`` when it carries a wider measured
    cohort's curve, and ``refused`` when no measured term exists.  A market
    farther than the far bucket is labelled ``pooled:beyond_far_bucket`` and
    uses the far bucket's measured cohort, never a fabricated bucket.
    """
    now = _now_ts()
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for market in census:
        category = classify_category(str(market.get("question") or ""))
        block = categories.get(category) or {}
        row: dict[str, Any] = {
            "condition_id": str(market.get("condition_id") or ""),
            "category": category,
        }
        if row["condition_id"] in seen:
            # The census can list one condition twice (a duplicated scoring
            # line); one measured market gets one row.
            continue
        seen.add(row["condition_id"])
        try:
            boundary = float(market["explicit_event_ts"])
            price = float(market["mid_yes"])
        except (KeyError, TypeError, ValueError):
            row.update(
                {
                    "tau_hours": None,
                    "price": None,
                    "price_band": None,
                    "tau_bucket": "missing",
                    "cutoff_hours": None,
                    "basis": "refused:missing_boundary_or_price",
                    "status": "refused",
                    "cohort": None,
                    "cutoff_cohort": None,
                    "n": 0,
                    "n_cell": 0,
                }
            )
            rows.append(row)
            continue
        tau_hours = (boundary - now) / 3600.0
        band = price_band(price)
        label = tau_bucket(tau_hours)
        if label is not None:
            bucket_label = label
        elif tau_hours > MAX_BUCKET_HOURS:
            bucket_label = "beyond_far_bucket"
        else:
            bucket_label = "past_boundary"
        row.update(
            {
                "tau_hours": tau_hours,
                "price": price,
                "price_band": band,
                "tau_bucket": bucket_label,
            }
        )
        refusal: str | None = None
        own = None
        cell = None
        cutoff: float | None = None
        cutoff_cohort: str | None = None
        if hourly_rate is None:
            refusal = "refused:no_measured_reward_yield"
        elif tau_hours <= 0.0:
            refusal = "refused:past_boundary"
        elif band is None:
            refusal = "refused:price_out_of_band"
        else:
            own_label = label or BUCKETS[0][0]
            own = _market_cohort(block, pooled_by_label, own_label, band)
            cell = ((block.get("bands") or {}).get(own_label) or {}).get(band)
            if own is None:
                refusal = "refused:no_cohort_rate"
        if refusal is None and own is not None:
            cutoff, cutoff_cohort = _market_cutoff(
                block, pooled_by_label, band, price, float(hourly_rate)
            )
        if refusal is not None or own is None:
            row.update(
                {
                    "cutoff_hours": None,
                    "basis": refusal or "refused:no_cohort_rate",
                    "status": "refused",
                    "cohort": None,
                    "cutoff_cohort": None,
                    "n": 0,
                    "n_cell": int((cell or {}).get("n_rates") or 0),
                }
            )
            rows.append(row)
            continue
        if label is None:
            basis = "pooled:beyond_far_bucket"
            status = "pooled"
        else:
            basis = _cohort_basis(own)
            status = "measured" if own["cohort"] == "cell" else "pooled"
        if cutoff is None:
            row.update(
                {
                    "cutoff_hours": None,
                    "basis": f"{basis}:no_crossing",
                    "status": "refused",
                    "cohort": own["cohort"],
                    "cutoff_cohort": None,
                    "n": int(own["row"].get("n_rates") or 0),
                    "n_cell": int((cell or {}).get("n_rates") or 0),
                }
            )
        else:
            row.update(
                {
                    "cutoff_hours": cutoff,
                    "basis": basis,
                    "status": status,
                    "cohort": own["cohort"],
                    "cutoff_cohort": cutoff_cohort,
                    "n": int(own["row"].get("n_rates") or 0),
                    "n_cell": int((cell or {}).get("n_rates") or 0),
                }
            )
        rows.append(row)
    return rows


def _log_build_report(artifact: dict[str, Any]) -> None:
    summary = artifact["per_market_summary"]
    status = summary["by_status"]
    log.info(
        "build: artifact={} rows={} measured={} pooled={} refused={}",
        ARTIFACT,
        summary["n_rows"],
        int(status.get("measured", 0)),
        int(status.get("pooled", 0)),
        int(status.get("refused", 0)),
    )
    for category in CATEGORIES:
        block = artifact["categories"][category]
        log.info(
            "build: {} n_markets={} cutoff={} bucket_n={} rows={}",
            category,
            block["n_markets"],
            block["cutoff_hours"],
            {row["label"]: row["n_rates"] for row in block["buckets"]},
            summary["status_by_category"].get(category, {}),
        )
    for row in artifact["per_market_rows"][:10]:
        tau = row["tau_hours"]
        price = row["price"]
        cutoff = row["cutoff_hours"]
        log.info(
            "sample: {} category={} tau={} bucket={} P={} band={} cutoff={} basis={} n={}",
            row["condition_id"][:12],
            row["category"],
            f"{tau:.2f}" if tau is not None else "none",
            row["tau_bucket"],
            f"{price:.3f}" if price is not None else "none",
            row["price_band"],
            f"{cutoff:.2f}" if cutoff is not None else "none",
            row["basis"],
            row["n"],
        )


def build(
    partials: dict[str, dict[str, Any]],
    census_partials: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    hourly = _hourly_yield()
    hourly_rate = hourly["hourly_per_usd"] if hourly else None
    sources: list[dict[str, Any]] = list((partials or {}).values())
    if census_partials:
        sources.extend(census_partials.values())
    merged = _merge_category_rows(sources)
    categories: dict[str, dict[str, Any]] = {}
    for category in CATEGORIES:
        rows_by_bucket = merged.get(category) or {}
        buckets = _aggregate_rows(rows_by_bucket)
        bands = _band_cells(rows_by_bucket)
        cutoff, basis = _cutoff(buckets, hourly_rate)
        category_partials = [
            partial
            for partial in sources
            if str(partial.get("category") or "other") == category
        ]
        ids = {
            str(row["condition_id"])
            for label_rows in rows_by_bucket.values()
            for row in label_rows
        }
        months = sorted(
            {
                str(month)
                for partial in category_partials
                for month in (partial.get("months_covered") or [])
            }
        )
        resolutions = [
            float(partial[key])
            for partial in category_partials
            for key in ("resolution_ts_min", "resolution_ts_max")
            if partial.get(key) is not None
        ]
        categories[category] = {
            "cutoff_hours": cutoff,
            "cutoff_basis": basis,
            "cutoff_quantile": 0.95,
            "cutoff_rate_field": "loss_rate_p95_per_usd_hour",
            "insufficient_data": cutoff is None,
            "insufficient_reason": (
                None
                if cutoff is not None
                else (
                    "fewer than 3 measured markets"
                    if len(ids) < MIN_RATES_PER_BUCKET
                    else basis
                )
            ),
            "n_markets": len(ids),
            "n_raw": sum(
                int(partial.get("n_raw") or 0) for partial in category_partials
            ),
            "months_covered": months,
            "resolution_ts_min": min(resolutions) if resolutions else None,
            "resolution_ts_max": max(resolutions) if resolutions else None,
            "buckets": buckets,
            "bands": bands,
        }
    # Pooled curve used by schedule.expected_hourly_adverse_usd: the median of
    # the per-market rates is kept for the legacy median curve, and the
    # conservative p95 of the per-market rates is what the gate prices.
    all_ids: set[str] = set()
    all_months: set[str] = set()
    raw_count = 0
    for partial in sources:
        all_ids.update(
            str(value) for value in (partial.get("measured_condition_ids") or [])
        )
        all_months.update(
            str(value) for value in (partial.get("months_covered") or [])
        )
        raw_count += int(partial.get("n_raw") or 0)
    pooled_rows_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rows_by_bucket in merged.values():
        for label, rows in rows_by_bucket.items():
            pooled_rows_by_bucket[label].extend(rows)
    pooled_buckets = _aggregate_rows(pooled_rows_by_bucket)
    pooled_by_label = {row["label"]: row for row in pooled_buckets}
    try:
        census = _census_rows()
    except SystemExit:
        census = []
    market_rows = _per_market_rows(census, categories, pooled_by_label, hourly_rate)
    summary = {
        "n_rows": len(market_rows),
        "by_status": dict(Counter(row["status"] for row in market_rows)),
        "by_basis": dict(Counter(str(row["basis"]) for row in market_rows)),
        "by_category": dict(Counter(row["category"] for row in market_rows)),
        "by_tau_bucket": dict(Counter(str(row["tau_bucket"]) for row in market_rows)),
        "by_price_band": dict(Counter(str(row["price_band"]) for row in market_rows)),
        "status_by_category": {
            category: dict(
                Counter(
                    row["status"] for row in market_rows if row["category"] == category
                )
            )
            for category in CATEGORIES
        },
        "cohort_n": {
            category: {
                row["label"]: row["n_rates"] for row in categories[category]["buckets"]
            }
            for category in CATEGORIES
        },
    }
    artifact = {
        "schema_version": 1,
        "refit_version": ANALYSIS_VERSION,
        "measured_ts": _iso(_now_ts()),
        "n_markets": len(market_rows),
        "n_census_rows": len(census),
        "n_census_markets": len(market_rows),
        "n_measured_markets": len(all_ids),
        "n_raw_markets": raw_count,
        "months_covered": sorted(all_months),
        "lr_yield": hourly,
        "granularity": {
            "price_bucket_s": PRICE_BUCKET_S,
            "final_price_bucket_s": FINAL_PRICE_BUCKET_S,
            "final_window_hours": FINAL_WINDOW_H,
            "fine_grain_window_days": FINE_GRAIN_DAYS,
            "markout_horizon_s": MARKOUT_HORIZON_S,
            "markout_tolerance_s": MARKOUT_TOLERANCE_S,
            "price_series": "Data API /v2/prices-history last-trade price (mid proxy)",
            "price_band": [PRICE_FLOOR, PRICE_CEIL],
            "price_bands": [
                {"label": label, "low": low, "high": high}
                for label, low, high in PRICE_BANDS
            ],
            "buckets": [
                {"label": label, "tau_high_hours": high, "tau_low_hours": low}
                for label, high, low in BUCKETS
            ],
            "census": {
                "path": "data/derived/reward_market_measurements.json",
                "price_window_hours": CENSUS_PRICE_WINDOW_H,
                "measure_max_hours": CENSUS_MEASURE_MAX_HOURS,
                "price_page_size": CENSUS_PRICE_PAGE_SIZE,
                "trades_max_pages": CENSUS_TRADES_MAX_PAGES,
            },
        },
        "definition": {
            "category_cutoff": (
                "farthest bucket (largest tau) whose conservative p95 toxic loss "
                "per USD per hour (median fallback) exceeds the measured hourly "
                "reward yield"
            ),
            "category_cutoff_quantile": 0.95,
            "category_cutoff_rate_field": (
                "loss_rate_p95_per_usd_hour, falling back to "
                "loss_rate_per_usd_hour when the p95 field is absent"
            ),
            "loss_rate_per_usd_hour": (
                "median across markets of print_rate_per_hour * "
                "mean_adverse_markout_usd_per_share / mean_price; each print is "
                "assumed to fill a resting quote of any size at the touch (size "
                "cancels against inventory priced at the mark)"
            ),
            "loss_rate_p95_per_usd_hour": (
                "conservative cohort rate: max of the p95 across markets of each "
                "market's p95-markout rate and the p95 across markets of each "
                "market's median rate; winsorized at 1 / tau_high_hours"
            ),
            "loss_rate_p95_markout_per_usd_hour": (
                "p95 across markets of print_rate_per_hour * "
                "p95_adverse_markout_usd_per_share / mean_price, where the "
                "markout percentile is the nearest-rank p95 of the positive-part "
                "per-print adverse markouts"
            ),
            "loss_rate_p95_market_per_usd_hour": (
                "p95 across markets of each market's median hourly loss rate"
            ),
            "p95_method": (
                "nearest-rank, ceil(0.95 * n)-th ascending observation; a single "
                "observation returns its measured value (thin semantics unchanged)"
            ),
            "markout": (
                "taker-side signed drift: sign(side) * (price(t+300s) - trade_price) "
                "on the YES-equivalent claim, positive part only"
            ),
            "realized_variance": (
                "median across markets of sum of squared price changes / elapsed hours "
                "on the merged series (300 s, refined to 60 s inside the final 4 h "
                "where the API still serves that grain)"
            ),
            "bernoulli_scaling": "4 * P * (1 - P) applied by the loader",
            "reward_yield": "data/derived/queue_fit.json annual capital hurdle / 8760",
            "winsorization": (
                "each market's hourly rate is capped at 1 / tau_high_hours: a "
                "binary position held from the bucket's quoted time to resolution "
                "cannot lose more than its notional, so rate * tau_high <= 1. "
                "Measured sums of overlapping 5-minute markouts can exceed this "
                "bound; per-market mean-rate clips are counted in n_winsorized "
                "and single-fill p95 clips in n_p95_winsorized"
            ),
            "minimum_cohort_markets": MIN_RATES_PER_BUCKET,
            "thin_bucket": (
                "n_rates < minimum_cohort_markets; the bucket is measured and "
                "kept for interpolation, but its median is not a cohort property "
                "and it cannot set the category cutoff"
            ),
            "monotonicity": (
                "the term structure is measured, not smoothed; with sparse cohorts a "
                "nearer bucket can print below a farther one, and the loader "
                "log-interpolates the measured edges rather than forcing a shape"
            ),
            "price_bands": (
                "the cohort is fitted per (category, tau bucket, price band); each "
                "market bucket row is assigned the band of its mean bucket price, "
                "and the band bounds the Bernoulli variance 4*P*(1-P) of the "
                "included markets"
            ),
            "per_market_row": (
                "one row per reward-census condition_id with its category, its "
                "tau hours to the parsed event boundary, its mid price and band, "
                "and the cutoff implied by its measured cohort under 4*P*(1-P)"
            ),
            "per_market_cutoff": (
                "farthest bucket whose conservative p95 rate times 4*P*(1-P) "
                "exceeds the measured hourly reward yield; a bucket with no "
                "measured cohort is skipped, never filled"
            ),
            "per_market_basis": (
                "measured when the market's own (category, bucket, price band) "
                "cell has at least minimum_cohort_markets measured markets; "
                "pooled:<level> when it uses the next wider measured cohort "
                "(category bucket, then all-category bucket); refused:<reason> "
                "when no measured term exists"
            ),
        },
        "categories": categories,
        "toxicity_curve": pooled_buckets,
        "coverage": {
            key: sum(
                int((partial.get("coverage") or {}).get(key) or 0)
                for partial in sources
            )
            for key in (
                "price_rows",
                "final_price_rows",
                "trade_rows",
                "markets_with_prices",
                "markets_with_trades",
                "fine_grain_markets",
            )
        },
        "census": {
            "n_markets": len(market_rows),
            "n_unique_markets": len({str(row.get("condition_id") or "") for row in census}),
            "n_census_rows": len(census),
            "n_measurable_rows": sum(1 for row in census if _census_measurable(row)),
            "n_rows_measured": int(summary["by_status"].get("measured", 0)),
            "n_rows_pooled": int(summary["by_status"].get("pooled", 0)),
            "n_rows_refused": int(summary["by_status"].get("refused", 0)),
        },
        "per_market_rows": market_rows,
        "per_market_summary": summary,
        "sample": {
            "categories": {
                category: categories[category]["n_markets"] for category in CATEGORIES
            },
            "condition_ids": sorted(all_ids),
        },
    }
    _write_json(ARTIFACT, artifact)
    _log_build_report(artifact)
    return artifact


# ------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=("discover", "pull", "census", "census-pull", "census-analyze", "analyze", "build", "all"),
        nargs="?",
        default="all",
    )
    parser.add_argument("--pages", type=int, default=12, help="Gamma pages of 100 closed markets")
    parser.add_argument("--per-category", type=int, default=4)
    parser.add_argument("--days", type=int, default=90, help="market end-date window")
    parser.add_argument("--limit", type=int, default=None, help="max markets to pull this run")
    parser.add_argument(
        "--categories",
        default=None,
        help="comma-separated categories to pull (default: every discovered category)",
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=CENSUS_PULL_DEFAULT_SECONDS,
        help="time budget for one census pull run (resumable)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=CENSUS_PULL_WORKERS,
        help="census pull workers (the pool is rate-limited to the Data API cap)",
    )
    parser.add_argument("--refresh", action="store_true", help="redo analysis partials")
    args = parser.parse_args()
    categories = (
        {value.strip() for value in args.categories.split(",") if value.strip()}
        if args.categories
        else None
    )
    if args.phase in ("discover", "all"):
        discover(pages=args.pages, per_category=args.per_category, days=args.days)
    if args.phase in ("pull", "all"):
        pull_all(limit=args.limit, categories=categories)
    if args.phase in ("census", "census-pull"):
        pull_census(seconds=args.seconds, workers=args.workers, limit=args.limit)
    if args.phase in ("analyze", "build", "all", "census", "census-analyze"):
        partials: dict[str, dict[str, Any]] = {}
        if args.phase != "census-analyze":
            partials = analyze(refresh=args.refresh)
        census_partials = analyze_census(refresh=args.refresh)
        if args.phase in ("build", "all", "census"):
            build(partials, census_partials)


if __name__ == "__main__":
    main()
