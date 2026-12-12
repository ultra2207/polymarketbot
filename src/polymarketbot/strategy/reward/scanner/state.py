"""Shared scanner state: telemetry, TTL caches and the per-thread HTTP session.

Split out of the former single-file ``rewards/scanner`` module so the pricing,
venue-read and screening modules share one cache and one telemetry object
without importing each other. ``reset_scanner_telemetry`` rebinds
``GLOBAL_SCANNER_TELEMETRY``, so consumers read it as ``state.<name>`` rather
than copying it at import time.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from polymarketbot.logs import get_logger

logger = get_logger("rewards_scanner")

CLOB_REST_URL = "https://clob.polymarket.com"


@dataclass
class ScannerTelemetry:
    """Telemetry, hit rates, and error tracking for the opportunity scanner."""

    total_scans: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    http_429_errors: int = 0
    network_errors: int = 0
    total_book_queries: int = 0
    last_scan_timestamp: float = 0.0
    last_error_time: float = 0.0
    last_error_message: str = ""
    cached_candidates_count: int = 0
    # Measured per-stage and total duration of the most recent scan, so the
    # cadence can be attributed to a stage instead of inferred from a warning.
    last_scan_duration_s: float = 0.0
    last_stage_durations_s: dict[str, float] = field(default_factory=dict)
    # Pagination runs to cursor exhaustion (the reward feed is not ordered by
    # rate, so there is no rate-based stop); the 12000-pool safety wall is the
    # only path that truncates. These two publish the size of the universe that
    # reached the solver and whether it was a prefix, so a dashboard can alarm
    # on a non-global solve.
    reward_pools_fetched: int = 0
    universe_truncated: bool = False

    def to_dict(self) -> dict[str, Any]:
        hit_ratio = (self.cache_hits / (self.total_scans or 1)) * 100.0
        return {
            "total_scans": self.total_scans,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "cache_hit_ratio_pct": round(hit_ratio, 1),
            "http_429_errors": self.http_429_errors,
            "network_errors": self.network_errors,
            "total_book_queries": self.total_book_queries,
            "last_scan_timestamp": self.last_scan_timestamp,
            "last_error_time": self.last_error_time,
            "last_error_message": self.last_error_message,
            "cached_candidates_count": self.cached_candidates_count,
            "last_scan_duration_s": self.last_scan_duration_s,
            "last_stage_durations_s": dict(self.last_stage_durations_s),
            "reward_pools_fetched": self.reward_pools_fetched,
            "universe_truncated": self.universe_truncated,
        }


GLOBAL_SCANNER_TELEMETRY = ScannerTelemetry()
_SCANNER_CACHE: OrderedDict[str, tuple[float, list[dict[str, Any]]]] = OrderedDict()
_BOOK_CACHE: OrderedDict[
    str, tuple[float, tuple[float | None, float | None, float | None]]
] = OrderedDict()
SCANNER_CACHE_TTL_SECONDS: float = 5.0
# Rotation through parameter sets is slow, so the opportunity cache only needs
# enough entries to cover the distinct scan shapes a process actually uses.
_SCANNER_CACHE_MAX_ENTRIES: int = 64
# One entry per audited token id, trimmed LRU so long uptimes cannot grow leak-like.
_BOOK_CACHE_MAX_ENTRIES: int = 16384
# One entry per token: the venue publishes the tick per token, and it never
# changes for a live market.
_TICK_CACHE: OrderedDict[str, tuple[float, float | None]] = OrderedDict()
# One entry per token: the live bid-ask spread in cents, on the same clock as
# the L2 book so one scan reads one snapshot per token.
_SPREAD_CACHE: OrderedDict[str, tuple[float, float | None]] = OrderedDict()
# One entry per token: (bid shares inside max_spread_cents, distinct price levels).
_BID_DEPTH_CACHE: OrderedDict[str, tuple[float, tuple[float, int]]] = OrderedDict()
# One entry per token: compact (bids_desc, asks_asc) top levels for L2 liquidation pricing.
_BOOK_LEVELS_CACHE: OrderedDict[
    str, tuple[float, tuple[list[tuple[float, float]], list[tuple[float, float]]]]
] = OrderedDict()
# One entry per token: (bid_score, ask_score, qual_bid_shares, qual_ask_shares, mid).
_SIDE_SCORE_CACHE: OrderedDict[
    str, tuple[float, tuple[float, float, float, float, float]]
] = OrderedDict()
_TRADES_CACHE: OrderedDict[str, tuple[float, list[dict[str, Any]]]] = OrderedDict()
# Fallback lifetime only: the trades stage derives its cache TTL per scan
# (floored at the near-set refresh time, see ``lp_screen``); this constant
# covers a scan that cannot derive one.
TRADES_CACHE_TTL_SECONDS: float = 120.0
_TRADES_CACHE_MAX_ENTRIES: int = 4096
# The /v2/trades window the flow pass reads per candidate: two pages at the
# client's pacing interval (0.036 s = ~27.7 req/s, under the venue's
# documented 300 req/10s = 30 req/s ceiling for that endpoint). The near-set
# refresh time - and therefore the derived trades budget, cache TTL and
# switch-scan cadence - is ``live_set_size * TRADES_PAGES * TRADES_MIN_INTERVAL_S``
# with these measured constants, never a hand-set duration.
TRADES_PAGES: int = 2
TRADES_MIN_INTERVAL_S: float = 0.036
# One entry per process: the raw reward-pool universe exactly as fetched. The
# paginated fetch is 5-19 s of network for a pool census the venue changes
# slowly, while books and trades must stay fresh per scan - so the universe is
# cached for a measured TTL and re-fetched inline when it expires. ``300 s`` is
# the starting TTL, stated in the log with the age of every cached scan.
_UNIVERSE_CACHE: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
UNIVERSE_CACHE_TTL_SECONDS: float = 300.0
_UNIVERSE_CACHE_MAX_ENTRIES: int = 1
# The in-process copy only lives for ``UNIVERSE_CACHE_TTL_SECONDS``, which is
# shorter than the fetch it amortises (a 62,500-pool feed was still not
# exhausted after 240 s). The census is therefore persisted here and reused
# across restarts for an hour. ``reset_scanner_telemetry`` deletes it along with
# the in-memory caches, so a test or a tool starts from a clean slate instead of
# inheriting another process's venue snapshot.
UNIVERSE_CACHE_PATH = Path("data/derived/reward_universe_cache.json")
UNIVERSE_DISK_TTL_SECONDS: float = 3600.0
_CACHE_LOCK = threading.Lock()
_TELEMETRY_LOCK = threading.Lock()
_SCANNER_SESSION_LOCAL = threading.local()
_SCAN_EXECUTOR = ThreadPoolExecutor(max_workers=10, thread_name_prefix="rewards-scan")


def _cache_get_fresh(
    cache: OrderedDict[str, tuple[float, Any]],
    key: str,
    ttl_seconds: float,
) -> Any:
    """Return a cached value only while it is younger than ``ttl_seconds``."""
    with _CACHE_LOCK:
        entry = cache.get(key)
        if entry is None:
            return None
        timestamp, value = entry
        if (time.time() - timestamp) >= ttl_seconds:
            return None
        cache.move_to_end(key)
        return value


def _cache_get_stale(cache: OrderedDict[str, tuple[float, Any]], key: str) -> Any:
    """Return the last cached value regardless of age (error fallback)."""
    with _CACHE_LOCK:
        entry = cache.get(key)
        if entry is None:
            return None
        cache.move_to_end(key)
        return entry[1]


def _cache_put(
    cache: OrderedDict[str, tuple[float, Any]],
    key: str,
    value: Any,
    max_entries: int,
) -> None:
    """Store a value and evict the least-recently-used entries beyond the bound."""
    with _CACHE_LOCK:
        cache[key] = (time.time(), value)
        cache.move_to_end(key)
        while len(cache) > max_entries:
            cache.popitem(last=False)


def _get_scanner_session() -> requests.Session:
    """Return this worker thread's reusable HTTP session."""
    session = getattr(_SCANNER_SESSION_LOCAL, "session", None)
    if session is None:
        from polymarketbot.net import configure_http_pool

        session = configure_http_pool(requests.Session(), pool_size=64)
        session.headers.update({"User-Agent": "polymarketbot/optimal-selector"})
        _SCANNER_SESSION_LOCAL.session = session
    return session


def get_scanner_telemetry() -> ScannerTelemetry:
    """Return the global scanner telemetry instance."""
    return GLOBAL_SCANNER_TELEMETRY


def reset_scanner_telemetry() -> None:
    """Reset scanner telemetry and caches (useful for test isolation).

    Also deletes the persisted reward-universe census: a cache that outlives the
    process would otherwise hand one run's venue snapshot to the next.
    """
    global GLOBAL_SCANNER_TELEMETRY
    with _TELEMETRY_LOCK:
        GLOBAL_SCANNER_TELEMETRY = ScannerTelemetry()
    with _CACHE_LOCK:
        _SCANNER_CACHE.clear()
        _BOOK_CACHE.clear()
        _TICK_CACHE.clear()
        _SPREAD_CACHE.clear()
        _BID_DEPTH_CACHE.clear()
        _BOOK_LEVELS_CACHE.clear()
        _SIDE_SCORE_CACHE.clear()
        _TRADES_CACHE.clear()
        _UNIVERSE_CACHE.clear()
    try:
        UNIVERSE_CACHE_PATH.unlink(missing_ok=True)
    except OSError:
        logger.debug("could not remove the persisted reward-universe census")
