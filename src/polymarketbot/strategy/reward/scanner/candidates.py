"""Candidate records and their construction from a screened raw market."""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from zoneinfo import ZoneInfo

from polymarketbot.logs import get_logger
from polymarketbot.market import MarketConfig, TokenConfig
from polymarketbot.strategy.reward.exit_model.underlying import (
    DEFAULT_VOL_WINDOW_HOURS,
    YAHOO_CHART_INTERVAL,
    YAHOO_CHART_RANGE,
    UnderlyingSnapshot,
    parse_underlying_target,
    snapshot_from_klines,
    snapshot_from_yahoo_chart,
)
from polymarketbot.strategy.reward.market_end import (
    SRC_NONE,
    SRC_QUESTION_EXPLICIT,
    resolve_market_end,
)
from polymarketbot.strategy.reward.scoring import quadratic_order_score
from polymarketbot.strategy.sizing import minimum_pair_shares

from .payload import (
    _MAX_REWARD_SPREAD_CENTS,
    _MIN_REWARD_SPREAD_CENTS,
    _coerce_float,
    _extract_daily_pool,
    _extract_market_metadata,
    _extract_market_tokens,
    _is_numeric_token_id,
    _market_state_rejection,
    _pair_cost_usd,
    _parse_iso_datetime,
)

logger = get_logger("rewards_scanner")



@dataclass
class MarketOpportunity:
    """Represents a scored liquidity reward market opportunity."""

    condition_id: str
    question: str
    rate_per_day: float
    rewards_min_size: float
    rewards_max_spread: float  # in cents (v)
    mid_price: float | None = None
    """Measured YES mid; ``None`` = unmeasured (never a 0.50 stand-in)."""
    category: str = "default"
    competing_depth: float | None = None
    """Measured in-band competing score of both token books; ``None`` = unmeasured."""
    competing_score: float | None = None
    """Same measurement, kept for callers that price the payout share."""
    tokens: list[TokenConfig] = field(default_factory=list)
    event_id: str | None = None

    # Scored yield components
    maker_score: float = 0.0
    gross_reward_payout: float = 0.0
    daily_reward_payout: float | None = None  # None = unmeasured, never a stand-in
    expected_spread_capture: float = 0.0
    expected_adverse_selection: float = 0.0
    net_expected_yield: float = 0.0  # Y_net
    net_yield_per_dollar: float = 0.0  # Y_net / allocated_capital
    passed_payout_floor: bool = False

    # Capital the **caller** allocated to this market (allocator.py sizes it),
    # the quote lifetime the fill table was read at, and the market's published
    # tick. All three are inputs, never defaults.
    allocated_capital_usd: float | None = None
    quote_horizon_s: float | None = None
    level_size_shares: float | None = None
    # The measured quantities this score was built from: horizon fill
    # probability, required flow, signed markout, quote size, fills per day and
    # the market's tape regime (with its window and print count).
    measured_inputs: dict[str, Any] = field(default_factory=dict)

    def to_market_config(self) -> MarketConfig:
        """Convert to MarketConfig for engine registration."""
        return MarketConfig(
            condition_id=self.condition_id,
            question=self.question,
            rate_per_day=self.rate_per_day,
            rewards_min_size=self.rewards_min_size,
            rewards_max_spread=self.rewards_max_spread,
            tokens=self.tokens,
            event_id=self.event_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition_id": self.condition_id,
            "question": self.question,
            "rate_per_day": round(self.rate_per_day, 2),
            "rewards_min_size": self.rewards_min_size,
            "rewards_max_spread": self.rewards_max_spread,
            "event_id": self.event_id,
            "mid_price": round(self.mid_price, 4) if self.mid_price is not None else None,
            "category": self.category,
            "gross_reward_payout": round(self.gross_reward_payout, 2),
            "daily_reward_payout": (
                round(self.daily_reward_payout, 2)
                if self.daily_reward_payout is not None
                else None
            ),
            "expected_spread_capture": round(self.expected_spread_capture, 2),
            "expected_adverse_selection": round(self.expected_adverse_selection, 2),
            "net_expected_yield": round(self.net_expected_yield, 2),
            "net_yield_per_dollar": round(self.net_yield_per_dollar, 4),
            "passed_payout_floor": self.passed_payout_floor,
            "allocated_capital_usd": self.allocated_capital_usd,
            "quote_horizon_s": self.quote_horizon_s,
            "tick_size": self.tick_size,
            "level_size_shares": self.level_size_shares,
            "measured_inputs": self.measured_inputs,
        }


def infer_market_category(question: str) -> str:
    """Descriptive label for a market question.

    This is a label only. It used to select ``scoring.CATEGORY_REGIMES``, a table
    of hand-set volatility, jump and trade-rate constants with no source and no
    window, which priced every market in a category off the same invented
    microstructure. Nothing in the yield calculation reads this any more: the
    regime is measured per market from the tape.
    """
    q = question.lower()
    if any(k in q for k in ["tax", "president", "senate", "election", "biden", "trump", "democrat", "republican", "gov", "vote"]):
        return "politics"
    elif any(k in q for k in ["btc", "eth", "crypto", "bitcoin", "solana"]):
        return "crypto"
    elif any(re.search(rf"\b{re.escape(k)}\b", q) for k in ["war", "israel", "iran", "ceasefire", "china", "taiwan", "russia", "ukraine", "un"]):
        return "geopolitics"
    elif any(re.search(rf"\b{re.escape(k)}\b", q) for k in ["nba", "nfl", "champion", "cup", "game", "match"]):
        return "sports"
    return "default"


# ---------------------------------------------------------------------------
# Underlying spot / realized-vol enrichment for the bucket-A exit model
# ---------------------------------------------------------------------------
UNDERLYING_CACHE_TTL_S: float = 300.0
"""How long one symbol's snapshot serves every market quoting it."""

UNDERLYING_KLINE_INTERVAL: str = "1h"

YAHOO_CHART_URL: str = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
"""Public Yahoo Finance chart endpoint for indices/stocks/FX/commodities."""

_YAHOO_HEADERS: dict[str, str] = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept": "application/json",
}


def _fetch_binance_klines(
    symbol: str, interval: str, start_ms: int, end_ms: int
) -> list[list]:
    """Public Binance klines, bypassing the study pipeline's day-file memo.

    The import is lazy so the scanner does not pull duckdb/pandas at module
    import time, and ``fresh=True`` keeps the snapshot current: a stale day
    file would silently price spot and vol from an old window.
    """
    from polymarketbot.tools.crypto_updown_study import fetch_klines

    return fetch_klines(symbol, interval, start_ms, end_ms, fresh=True)


def _fetch_yahoo_chart(symbol: str, interval: str, range_: str) -> dict[str, Any]:
    """Public Yahoo v8 chart payload for one symbol (1h bars, ``range_`` days).

    ``urllib`` is imported lazily so the module stays cheap to import in tests
    and offline runs; a network/HTTP/JSON failure propagates to the caller,
    which caches it as missing data for the TTL rather than inventing a price.
    """
    import json
    import urllib.parse
    import urllib.request

    query = urllib.parse.urlencode(
        {"interval": interval, "range": range_, "includePrePost": "false"}
    )
    encoded = urllib.parse.quote(symbol, safe="")
    request = urllib.request.Request(
        f"{YAHOO_CHART_URL.format(symbol=encoded)}?{query}",
        headers=_YAHOO_HEADERS,
    )
    with urllib.request.urlopen(request, timeout=10.0) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return payload if isinstance(payload, dict) else {}


class UnderlyingFeed:
    """Cached spot/vol snapshots, one fetch per symbol per TTL.

    Crypto targets are measured from public Binance USDT klines; indices,
    single stocks, FX pairs and commodities are measured from Yahoo Finance's
    public v8 chart (1h bars).  The cache (and its lock) is per instance so
    tests can inject fake fetchers and assert reuse.  A failed fetch is cached
    for the TTL too: an outage must not make every candidate in the same scan
    retry the network.  A missing snapshot stays missing; nothing here invents
    spot or vol.
    """

    def __init__(
        self,
        fetch: Callable[[str, str, int, int], list[list]] | None = None,
        *,
        yahoo_fetch: Callable[[str, str, str], Any] | None = None,
        cache_ttl_s: float = UNDERLYING_CACHE_TTL_S,
        window_hours: float = DEFAULT_VOL_WINDOW_HOURS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._fetch = fetch or _fetch_binance_klines
        self._yahoo_fetch = yahoo_fetch or _fetch_yahoo_chart
        self._cache_ttl_s = float(cache_ttl_s)
        self._window_hours = float(window_hours)
        self._clock = clock
        self._cache: dict[
            tuple[str, str], tuple[float, UnderlyingSnapshot | None]
        ] = {}
        self._lock = threading.Lock()

    def snapshot(
        self,
        feed_symbol: str,
        now_ts: float | None = None,
        *,
        provider: str = "binance",
    ) -> UnderlyingSnapshot | None:
        now = self._clock() if now_ts is None else float(now_ts)
        key = (provider, feed_symbol)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and now < cached[0]:
                return cached[1]
            snapshot = self._measure(feed_symbol, now, provider)
            self._cache[key] = (now + self._cache_ttl_s, snapshot)
            return snapshot

    def _measure(
        self, feed_symbol: str, now_ts: float, provider: str
    ) -> UnderlyingSnapshot | None:
        if provider == "yahoo":
            return self._measure_yahoo(feed_symbol, now_ts)
        return self._measure_binance(feed_symbol, now_ts)

    def _measure_binance(
        self, feed_symbol: str, now_ts: float
    ) -> UnderlyingSnapshot | None:
        end_ms = int(now_ts * 1000.0)
        start_ms = end_ms - int(self._window_hours * 3_600_000.0)
        try:
            klines = self._fetch(
                feed_symbol, UNDERLYING_KLINE_INTERVAL, start_ms, end_ms
            )
        except Exception as exc:  # noqa: BLE001 - a feed outage is missing data
            logger.warning(
                f"underlying feed unavailable for {feed_symbol}: {exc}"
            )
            return None
        return snapshot_from_klines(
            feed_symbol,
            klines,
            now_ts=now_ts,
            window_hours=self._window_hours,
        )

    def _measure_yahoo(
        self, feed_symbol: str, now_ts: float
    ) -> UnderlyingSnapshot | None:
        try:
            payload = self._yahoo_fetch(
                feed_symbol, YAHOO_CHART_INTERVAL, YAHOO_CHART_RANGE
            )
        except Exception as exc:  # noqa: BLE001 - a feed outage is missing data
            logger.warning(
                f"underlying feed unavailable for {feed_symbol}: {exc}"
            )
            return None
        return snapshot_from_yahoo_chart(
            feed_symbol,
            payload,
            now_ts=now_ts,
            window_hours=self._window_hours,
        )


_UNDERLYING_FEED = UnderlyingFeed()


def _underlying_tags(market: dict[str, Any]) -> tuple[Any, ...]:
    tags = market.get("tags")
    if tags is None:
        raw_market = market.get("raw_market")
        tags = raw_market.get("tags") if isinstance(raw_market, dict) else None
    if tags is None:
        return ()
    if isinstance(tags, str):
        return (tags,)
    return tuple(tags) if isinstance(tags, Sequence) else ()


def enrich_underlying_market(
    market: dict[str, Any],
    now_ts: float,
    *,
    feed: UnderlyingFeed | None = None,
) -> dict[str, Any]:
    """Add ``underlying_spot``/``underlying_strike``/``underlying_iv`` in place.

    A clean single-strike digital is enriched only when its public feed
    measured successfully: Binance USDT klines for crypto, Yahoo Finance's v8
    chart for indices, single stocks, FX pairs and commodities.  A ``between``
    range, an unknown residual (including economic data such as CPI/GDP),
    an unparseable question or a failed feed leaves the dict untouched, so
    ``exit_gate.build_inputs`` keeps the bucket-A inputs missing and the kernel
    exits conservatively instead of pricing a fabricated spot.

    ``underlying_provider``/``underlying_asset_class``/``underlying_feed_symbol``
    are carried alongside the values so the provenance of a live decision is
    auditable without re-parsing the question.
    """
    if not isinstance(market, dict):
        return market
    target = parse_underlying_target(
        question=str(market.get("question") or ""),
        tags=_underlying_tags(market),
    )
    if target is None or not target.single_strike:
        return market
    snapshot = (feed or _UNDERLYING_FEED).snapshot(
        target.feed_symbol, now_ts, provider=target.provider
    )
    if snapshot is None:
        return market
    market["underlying_symbol"] = target.symbol
    market["underlying_feed_symbol"] = target.feed_symbol
    market["underlying_provider"] = target.provider
    market["underlying_asset_class"] = target.asset_class
    market["underlying_spot"] = snapshot.spot
    market["underlying_strike"] = target.strike
    market["underlying_iv"] = snapshot.annualized_volatility
    market["underlying_direction"] = target.direction
    market["underlying_vol_source"] = snapshot.source
    market["underlying_as_of"] = snapshot.as_of_ts
    return market


_CATALYST_QUESTION_RE = re.compile(
    r"\b(?:say|says|mention|mentions|tweet|tweets|post|posts|hearing|press\s+conference|speech|debate|interview|opening\s+weekend|box\s+office|domestic\s+gross)\b",
    re.IGNORECASE,
)

_MONTH_NUM: dict[str, int] = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}


_QUESTION_DATETIME_RE = re.compile(
    r"\b("
    r"January|February|March|April|May|June|July|August|September|October|November|December|"
    r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
    r")\s+(\d{1,2})(?:st|nd|rd|th)?(?:,\s*(\d{4}))?"
    r"(?:,?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(AM|PM)"
    r"(?:\s*[-–]\s*(\d{1,2})(?::(\d{2}))?\s*(AM|PM))?)?"
    r"(?:\s*(ET|EST|EDT|CT|CST|CDT|PT|PST|PDT|UTC|GMT))?\b",
    re.IGNORECASE,
)

_TZ_BY_ABBR: dict[str, str] = {
    "ET": "America/New_York",
    "EST": "America/New_York",
    "EDT": "America/New_York",
    "CT": "America/Chicago",
    "CST": "America/Chicago",
    "CDT": "America/Chicago",
    "PT": "America/Los_Angeles",
    "PST": "America/Los_Angeles",
    "PDT": "America/Los_Angeles",
    "UTC": "UTC",
    "GMT": "UTC",
}


_START_PHRASE_RE = re.compile(
    r"\b(?:on\s+or\s+after|(?:starting|beginning)(?:\s+(?:on|at|from))?|after|since|from)\b\s*$",
    re.IGNORECASE,
)


def extract_explicit_market_event(
    question: str,
    now_utc: datetime,
    *,
    end_date: datetime | None = None,
) -> tuple[datetime | None, str | None]:
    """Extract the question's deterministic event window, if it states one.

    This is the scanner's *input* to the exit gate, not an authority: the gate
    routes the result through :func:`~polymarketbot.strategy.reward.market_end.
    resolve_market_end`, which caps it by Gamma's ``endDate``.  The same
    resolver is used here so the scanner cannot hold a second notion of the
    boundary:

    * an intraday clock window (``December 8, 4:15PM-4:30PM ET``) is fed in as
      ``question_hint_ts`` because the day+month parser cannot express it;
    * otherwise the day+month semantics apply (start phrases rejected, latest
      date wins for a range, end-of-day UTC);
    * ``end_date`` (the venue's own close from the reward payload) is passed
      as the Gamma row, so a question date never extends past it.

    A date won purely by the venue row is labelled ``market_end_date``, which
    the exit gate treats as "no question hint" and re-resolves itself.
    """
    clock_window = _explicit_clock_window(question, now_utc)
    if end_date is not None and end_date.tzinfo is None:
        end_date = end_date.replace(tzinfo=UTC)
    gamma_row = (
        {"end_date_iso": end_date.astimezone(UTC).isoformat()}
        if end_date is not None
        else None
    )
    estimate = resolve_market_end(
        question or "",
        gamma_row,
        now_utc,
        question_hint_ts=clock_window.timestamp() if clock_window is not None else None,
    )
    if (
        estimate.ts is not None
        and estimate.source != SRC_NONE
        and not estimate.source.endswith("_stale")
    ):
        source = estimate.source
        if source.startswith("gamma_end_date"):
            # The boundary came from the venue row, not the question text.
            source = "market_end_date"
        elif source == SRC_QUESTION_EXPLICIT:
            # Stable scanner label for the intraday clock window.
            source = "question_time_window"
        return datetime.fromtimestamp(estimate.ts, tz=UTC), source
    if end_date is not None:
        return end_date, "market_end_date"
    return None, None


def _explicit_clock_window(question: str, now_utc: datetime) -> datetime | None:
    """The latest explicit intraday clock window in ``question``, in UTC."""
    best_window: datetime | None = None
    for m in _QUESTION_DATETIME_RE.finditer(question or ""):
        month = _MONTH_NUM.get(m.group(1).lower())
        day = int(m.group(2))
        year = int(m.group(3)) if m.group(3) else now_utc.year
        # Require an explicit clock time: a bare date is the day+month parser's
        # job (and a range's end date is not necessarily the resolution time).
        if m.group(4) is None:
            continue
        prefix = (question or "")[max(0, m.start() - 28):m.start()]
        if _START_PHRASE_RE.search(prefix):
            # "starting on December 8, 4:00PM" opens a window; it is not a
            # deadline for the event itself.
            continue
        hour_raw = int(m.group(7) or m.group(4))
        min_raw = int(m.group(8) if m.group(7) and m.group(8) else (m.group(5) or 0))
        ampm = str(m.group(9) or m.group(6) or "").upper()
        if ampm == "PM" and hour_raw < 12:
            hour_raw += 12
        elif ampm == "AM" and hour_raw == 12:
            hour_raw = 0
        tz_abbr = str(m.group(10) or "UTC").upper()
        tz = ZoneInfo(_TZ_BY_ABBR.get(tz_abbr, "UTC"))
        try:
            local_dt = datetime(year, month, day, hour_raw, min_raw, 0, tzinfo=tz)
        except ValueError:
            continue
        if m.group(3) is None and (local_dt.astimezone(UTC) - now_utc).total_seconds() < -180 * 86400:
            try:
                local_dt = datetime(year + 1, month, day, hour_raw, min_raw, 0, tzinfo=tz)
            except ValueError:
                continue
        utc_dt = local_dt.astimezone(UTC)
        # Latest window wins, matching resolve_market_end's latest-date rule.
        if best_window is None or utc_dt > best_window:
            best_window = utc_dt
    return best_window


def _is_catalyst_cliff_question(question: str) -> bool:
    """Return True if the question tracks a single-moment speech or box-office catalyst."""
    return bool(_CATALYST_QUESTION_RE.search(question or ""))


def _screen_lp_candidate(
    raw_market: dict[str, Any],
    *,
    now_utc: datetime,
    min_days_to_expiry: float,
    min_mid_price: float,
    max_mid_price: float,
    bankroll_usd: float,
    exclude_catalysts: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Filter one raw reward pool. Returns (candidate, "") or (None, "code: reason")."""
    condition_id = raw_market.get("condition_id")
    if not isinstance(condition_id, str) or not condition_id.strip():
        return None, "condition_id: missing condition_id"
    question = raw_market.get("question") or "Unknown"
    if exclude_catalysts and _is_catalyst_cliff_question(str(question)):
        return None, "catalyst: single-moment speech/catalyst market excluded"

    daily_pool = _extract_daily_pool(raw_market)
    if daily_pool is None:
        return None, "daily_pool: unmeasured (no published campaign rate)"
    if daily_pool <= 0.0:
        return None, f"daily_pool: non-positive campaign rate (${daily_pool:.2f}/day)"

    state_reason = _market_state_rejection(raw_market)
    if state_reason is not None:
        return None, state_reason

    yes_token, no_token, mid_yes = _extract_market_tokens(raw_market)
    if not _is_numeric_token_id(yes_token):
        return None, f"token_yes: token id is missing or not numeric ({yes_token!r})"
    if not _is_numeric_token_id(no_token):
        return None, f"token_no: token id is missing or not numeric ({no_token!r})"

    min_size = _coerce_float(raw_market.get("rewards_min_size"))
    if min_size is None or min_size <= 0.0:
        return None, f"rewards_min_size: must be > 0, got {raw_market.get('rewards_min_size')!r}"

    max_spread = _coerce_float(raw_market.get("rewards_max_spread"))
    if max_spread is None or not (
        _MIN_REWARD_SPREAD_CENTS <= max_spread <= _MAX_REWARD_SPREAD_CENTS
    ):
        return None, (
            "rewards_max_spread: must be within "
            f"[{_MIN_REWARD_SPREAD_CENTS}, {_MAX_REWARD_SPREAD_CENTS}] cents, "
            f"got {raw_market.get('rewards_max_spread')!r}"
        )

    # Divergence / extreme probability filter (avoid markets where one side has already won)
    if mid_yes is None:
        return None, "mid_price: unmeasured (no published YES price)"
    if not (0.0 < mid_yes < 1.0):
        return None, f"mid_price: not a probability ({mid_yes!r})"
    # The caller's [min_mid_price, max_mid_price] band is advisory only.  A
    # fixed 12-88c band silently drops markets whose reward/risk the allocator
    # can price; the optimizer rejects unprofitable sizes from measured yield
    # and loss.  Keep the band observable without letting it gate the universe.
    if not (min_mid_price <= mid_yes <= max_mid_price):
        logger.debug(
            f"mid band advisory: {condition_id[:12]} YES mid {mid_yes:.4f} outside "
            f"[{min_mid_price}, {max_mid_price}]; admitting for the optimizer"
        )

    # Expiry / resolution filter (avoid markets ending soon with settlement jump risk).
    # The CLOB rewards payload publishes ``end_date`` ("2028-11-08 04:59:00+00") and
    # never ``end_date_iso``; reading only the latter marked every reward market
    # "distant expiry" and let already-ended ones through to the live validator.
    # A missing expiry is unknown, not "furthest away", and is refused below;
    # validate_market_for_live() is the stricter live-trading gate.
    end_date_raw = raw_market.get("end_date_iso") or raw_market.get("end_date")
    end_date = _parse_iso_datetime(end_date_raw)
    explicit_dt, explicit_src = extract_explicit_market_event(
        str(question), now_utc, end_date=end_date
    )
    if end_date is not None:
        effective_end = (
            min(end_date, explicit_dt)
            if (explicit_dt is not None and explicit_src != "market_end_date")
            else end_date
        )
        days_left = (effective_end - now_utc).total_seconds() / 86400.0
        if days_left <= 0.0:
            return None, f"expired: already ended ({days_left:.1f} days)"
        if min_days_to_expiry > 0.0 and days_left < min_days_to_expiry:
            return None, (
                f"near_expiry: expires in {days_left:.1f} days "
                f"(< {min_days_to_expiry:.1f})"
            )
    elif end_date_raw:
        return None, f"end_date_iso: unparseable ({end_date_raw!r})"
    else:
        # A missing expiry is unknown, not "furthest away": excluding it keeps an
        # ended market that omits the field out of the ranking.
        return None, "end_date_iso: missing (expiry unmeasured)"

    # Capital sizing: the scanner publishes the *activation lot* the allocator
    # actually funds, not the whole bankroll deployed into one market.  Sizing
    # every candidate at ``bankroll / pair_cost`` priced the fill/markout EV at
    # a size the MILP never deploys, so ``fill_risk_daily`` and
    # ``conservative_net_daily`` were size-inconsistent at large bankrolls.
    # The lot is the larger of the venue order floor (5 shares / $1.00 per leg,
    # priced at the measured legs) and the reward campaign's ``min_size``
    # shares, exactly as ``activation_lot_capital`` funds it.  Capital is the
    # pair's cost at that lot: one YES plus one NO share.
    pair_cost = _pair_cost_usd(raw_market, mid_yes)
    order_min_usd = _coerce_float(raw_market.get("orderMinSize"))
    if order_min_usd is None:
        order_min_usd = _coerce_float(raw_market.get("order_min_size"))
    reward_lot_shares = math.ceil(min_size * 100.0 - 1e-9) / 100.0
    clob_lot_shares = minimum_pair_shares(
        rewards_min_size=min_size,
        min_order_usd=order_min_usd or 0.0,
        leg_prices=(mid_yes, 1.0 - mid_yes),
    )
    quote_size = max(reward_lot_shares, clob_lot_shares)
    capital_required = quote_size * pair_cost  # cost of buying YES + NO
    # Compare on the cent grid: ``(100000 / 0.99) * 0.99`` is 100000.00000000001
    # in binary floating point and rejected every non-$1.00 pair at 100k.  The
    # venue prices in cents, so the comparison must too.
    if round(capital_required * 100.0) > round(bankroll_usd * 100.0):
        return None, (
            f"capital: activation lot {quote_size:.2f} shares needs "
            f"${capital_required:.2f} > ${bankroll_usd:.2f} bankroll"
        )

    metadata = _extract_market_metadata(raw_market)
    tick_size = metadata["tick_size"]
    candidate = {
        "condition_id": condition_id,
        "question": question,
        "daily_pool": daily_pool,
        "max_spread": max_spread,
        "min_size": min_size,
        "mid_yes": mid_yes,
        "days_left": days_left,
        "explicit_event_ts": explicit_dt.timestamp() if explicit_dt is not None else None,
        "explicit_event_utc": explicit_dt.strftime("%Y-%m-%dT%H:%M:%SZ") if explicit_dt is not None else None,
        "explicit_event_source": explicit_src,
        "quote_size": quote_size,
        "pair_cost": pair_cost,
        "capital_per_share": pair_cost,
        "capital_required": capital_required,
        # USD -> shares per side: the optimizer's score per USD is
        # alpha * (quote_size / capital_required) = alpha / pair_cost. The
        # allocator's 1.0 default is only right when a pair costs $1.00; a
        # 0.99 pair buys 1.01 shares per dollar.
        "score_per_usd": (
            quote_size / capital_required if capital_required > 0.0 else 1.0
        ),
        # Our quote rests at ``best_bid + tick``, which on a tick grid is at
        # least half a tick from the mid; ``alpha(tick/2)`` is therefore the
        # upper bound on the score this plan can earn, and the tick is the one
        # the venue published for this market.
        # The reward-campaign payload publishes no tick, so this is filled in
        # by the caller with the venue's own published value (see
        # ``fetch_tick_size``) before the payout is scored. ``None`` here means
        # "not yet resolved", never "assume a tick".
        "our_score": (
            quadratic_order_score(max_spread, tick_size * 100.0 / 2.0, quote_size)
            if tick_size is not None
            else None
        ),
        # The same distance ``our_score`` was scored at. The allocator refuses
        # a candidate that cannot state its quote distance, so the scanner
        # must publish the input it used, not just the resulting score.
        "spread_offset_cents": (
            tick_size * 100.0 / 2.0 if tick_size is not None else None
        ),
        "order_min_usd": order_min_usd,
        "quote_sides": 2,
        "yes_token": yes_token,
        "no_token": no_token,
        # Execution metadata required by the live runner; read, never invented.
        "neg_risk": metadata["neg_risk"],
        "event_id": raw_market.get("event_id"),
        "tick_size": tick_size,
        "fee_rate_bps": metadata["fee_rate_bps"],
        "end_date_iso": metadata["end_date_iso"],
        "accepting_orders": metadata["accepting_orders"],
        "raw_market": raw_market,
    }
    # Bucket-A inputs: only a clean parsed strike plus a successful public
    # measurement adds spot/strike/vol.  Crypto uses Binance klines; indices,
    # stocks, FX and commodities use the Yahoo chart.  Everything else stays
    # missing so the exit kernel exits conservatively instead of pricing a
    # guess.
    enrich_underlying_market(candidate, now_utc.timestamp())
    return candidate, ""
