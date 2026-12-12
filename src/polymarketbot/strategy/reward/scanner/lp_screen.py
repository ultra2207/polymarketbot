"""The bankroll-sized LP universe screen: ``find_optimal_lp_markets``."""

from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.fill_measurement import expected_fill_yield
from polymarketbot.strategy.reward.scoring import (
    quadratic_order_score,
    single_sided_score_fraction,
)

from . import state
from .candidates import _screen_lp_candidate
from .payload import _first_present
from .venue import (
    compute_dust_mid_shift_cents,
    compute_pair_competing_bounds,
    fetch_tick_size,
    get_real_l2_score,
    prefetch_books_into_cache,
)

_ORIG_GET_REAL_L2_SCORE = get_real_l2_score

logger = get_logger("rewards_scanner")

# The /v2/trades flow pass below is bounded by construction, not by a clock:
# its live set is the capital curve's near set (``flow_candidate_limit``) plus
# any market outside it whose cold-priced marginal yield reaches the curve's
# water level (``flow_water_level``). The derived refresh time for that set is
# ``uncached * state.TRADES_PAGES * state.TRADES_MIN_INTERVAL_S`` (the pacer
# bound at the documented ~30 req/s ceiling); a caller-supplied
# ``trades_budget_s`` remains an explicit hard deadline for offline scans.

# The venue's published maximum page size for ``/rewards/markets/multi``: asking
# for more returns at most this many rows, so a larger page is not a cap the
# scanner can raise. Protocol constant, not a policy bound.
_PROTOCOL_PAGE_SIZE = 500

# The reward-universe fetch: ``/rewards/markets/multi`` paginates at the venue's
# published maximum of 500 rows per page, and the feed's order is arbitrary
# (measured 2026-12-10: a 5000-pool feed scattered its 1099 paying pools across
# every page; a 62,500-pool feed was still not exhausted after 240 s and paid
# $60,253.90/day across 6,606 pools, with half of the daily rate below rank
# 50,000). So the fetch runs to cursor exhaustion - no rate-based stop, no pool
# cap - under a measured *time* budget that is long enough to reach the deep
# pools. The budget is the only thing that can end the fetch before exhaustion,
# and when it does the scan logs ``[SCANNER UNIVERSE INCOMPLETE]`` with the
# pages/pools/cursor and the error bound (an unknown number of paying pools
# below it); nothing is truncated silently. No server-side rate filter is
# documented for this endpoint and 500 is the published page size, so pagination
# is the exhaustive path; the census is cached (state.UNIVERSE_CACHE_PATH) so the
# cost is amortised over an hour rather than paid every scan.
_FETCH_TIME_BUDGET_S = 600.0

# The universe cache is keyed by nothing but the fetch shape: the raw pool list
# is parameter-independent, and books/trades are re-measured every scan.
_UNIVERSE_CACHE_KEY = "reward_universe"

# The persisted census lives in ``state`` (path + disk TTL) because that module
# owns the cache lifecycle: ``reset_scanner_telemetry`` clears both copies.

# The ``/v2/trades`` window is the one stage whose request count grows with the
# live set while its rate ceiling is fixed by the venue (documented
# 300 req/10s = 30 req/s for that endpoint). The live set is bounded by the
# capital curve's near set (see the note at the top of this module), so the
# stage's duration is derived from that set's size at the measured pacing -
# never a hand-set budget. Candidates outside the live set are published with
# ``trades_unmeasured`` and priced by the static fill table, and the scan logs
# the exact measured / unmeasured split. No candidate is dropped for speed.


# Documented policy for the ghost-book gate, in units of the market's own paying
# band. The gate asks one question: can the venue's *minimum scoring lot* (the
# smallest order that earns anything) move the mid out of the band the pool pays
# inside? If it can, the measured book depth is smaller than one paying lot, so
# the band is not reachable at any size that scores - the pool is unquotable.
# A ratio of exactly 1.0 is that statement with no free parameter; the scan logs
# the measured shift, the band and the lot for every market it refuses.
_DUST_SHIFT_BAND_RATIO_POLICY = 1.0


def _universe_row(raw_market: dict[str, Any]) -> dict[str, Any]:
    """The persisted row for one reward pool: the fields the screen consumes."""
    tokens: list[dict[str, Any]] = []
    raw_tokens = raw_market.get("tokens")
    if isinstance(raw_tokens, (list, tuple)):
        for token in raw_tokens:
            if isinstance(token, dict):
                tokens.append(
                    {
                        "token_id": token.get("token_id"),
                        "outcome": token.get("outcome"),
                        "price": token.get("price"),
                    }
                )
    rate: float | None = None
    campaigns = raw_market.get("rewards_config")
    if isinstance(campaigns, (list, tuple)):
        for campaign in campaigns:
            if not isinstance(campaign, dict):
                continue
            value = campaign.get("rate_per_day")
            if isinstance(value, bool):
                continue
            try:
                if value is not None:
                    rate = (rate or 0.0) + float(value)
            except (TypeError, ValueError):
                continue
    if rate is None:
        fallback = raw_market.get("rewards_daily_rate")
        try:
            rate = float(fallback) if fallback is not None else None
        except (TypeError, ValueError):
            rate = None
    return {
        "condition_id": raw_market.get("condition_id"),
        "tokens": tokens,
        "rate_per_day": rate,
        "min_size": raw_market.get("rewards_min_size"),
        "max_spread": raw_market.get("rewards_max_spread"),
        "event_id": raw_market.get("event_id"),
        "question": raw_market.get("question"),
        "closed": raw_market.get("closed"),
        "archived": raw_market.get("archived"),
        "neg_risk": _first_present(raw_market, "neg_risk", "negRisk"),
        "accepting_orders": _first_present(
            raw_market, "accepting_orders", "acceptingOrders"
        ),
        "end_date_iso": raw_market.get("end_date_iso") or raw_market.get("end_date"),
    }


def _market_from_universe_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """Rebuild the venue-shaped payload the screen consumes from a disk row."""
    if not isinstance(row, dict):
        return None
    condition_id = row.get("condition_id")
    if not isinstance(condition_id, str) or not condition_id:
        return None
    rate = row.get("rate_per_day")
    market: dict[str, Any] = {
        "condition_id": condition_id,
        "question": row.get("question"),
        "rewards_config": [] if rate is None else [{"rate_per_day": rate}],
        "rewards_min_size": row.get("min_size"),
        "rewards_max_spread": row.get("max_spread"),
        "tokens": row.get("tokens") or [],
    }
    for key in ("event_id", "neg_risk", "end_date_iso", "closed", "archived", "accepting_orders"):
        value = row.get(key)
        if value is not None:
            market[key] = value
    return market


def _apply_intensity_fill_side(
    cand: dict[str, Any],
    *,
    horizon_s: float,
    intensity_row: dict[str, Any] | None,
) -> bool:
    """Replace cohort-table fill probability with this market's posterior.

    ``fills/day`` at the posterior **mean** converts to a horizon fill
    probability for EV pricing; the per-fill yield scales by the same
    ratio so markout-per-fill (the cohort cell) is unchanged. (The
    95% upper bound is sizing's conservative depth input, not an EV
    input — pricing EV at the upper bound made every candidate's fill
    side so negative the solve funded nothing, 2026-12-12 live.)
    A market with its own observed fills is marked
    ``fill_basis="per_market_intensity"`` and no longer counts as
    fill-unmeasured; a zero-history row changes nothing.
    """
    if not intensity_row or intensity_row.get("insufficient_data"):
        return False
    fills_day = float(
        intensity_row.get("lambda_day")
        if intensity_row.get("lambda_day") is not None
        else (intensity_row.get("ci95_hi") or 0.0)
    )
    if fills_day <= 0.0 or horizon_s <= 0.0:
        return False
    p_new = 1.0 - math.exp(-fills_day * (float(horizon_s) / 86_400.0))
    p_old = float(cand.get("p_fill") or 0.0)
    if p_old > 0.0 and cand.get("fill_yield_usd_per_usd_per_day") is not None:
        cand["fill_yield_usd_per_usd_per_day"] = (
            float(cand["fill_yield_usd_per_usd_per_day"]) * (p_new / p_old)
        )
    cand["p_fill"] = p_new
    cand["stay_fraction"] = max(0.0, 1.0 - p_new)
    cand["intensity_lambda_day"] = fills_day
    # The row's presence is the per-market basis: its posterior already
    # prices this market's own exposure (a zero-fill market's upper
    # bound is wide precisely because its fills are unobserved).
    # Cohort fallback applies only when no row exists at all.
    cand["fill_basis"] = "per_market_intensity"
    cand["fill_unmeasured"] = False
    return True


def _apply_event_competing_denominator(scored: list[dict[str, Any]]) -> None:
    """Price neg-risk candidates against the event competing book.

    The venue divides a neg-risk market's pool against the summed
    competing score of every sibling market in the event, not against
    the market's own snapshot alone (2026-12-12 live evidence: per-market
    snapshots of ~18-47 against venue-realized payouts an order of
    magnitude below the per-market model). Every sibling measured in
    this audit contributes its deduplicated competing score; the sum
    replaces each sibling's own denominator. A sibling whose competing
    score could not be read makes the event denominator unmeasured:
    members are flagged ``event_denominator_unmeasured`` and the KKT
    enrich refuses them rather than pricing a fraction of the book.
    Which events are neg-risk is measured per event from Gamma by the
    measurement daemon (the CLOB rewards payload carries no flag);
    multi-binary events keep per-market denominators, and an event
    absent from the map is unmeasured, not assumed binary.
    """
    from polymarketbot.strategy.reward.event_neg_risk import load_event_neg_risk

    neg_map = load_event_neg_risk()
    if neg_map is None:
        return
    groups: dict[str, list[dict[str, Any]]] = {}
    for cand in scored:
        if cand.get("event_id") is not None:
            groups.setdefault(str(cand["event_id"]), []).append(cand)
    applied = 0
    refused = 0
    for event_id, members in groups.items():
        if len(members) < 2:
            continue
        known = neg_map.get(event_id)
        if known is False:
            continue
        if known is None and not any(m.get("neg_risk") for m in members):
            # Event type unmeasured (Gamma fetch pending): the venue
            # denominator may be event-wide; refuse rather than guess.
            for member in members:
                member["event_denominator_unmeasured"] = True
            refused += len(members)
            continue
        values = [m.get("conservative_competing_score") for m in members]
        if any(v is None for v in values):
            for member in members:
                member["event_denominator_unmeasured"] = True
            refused += len(members)
            continue
        total = float(sum(float(v) for v in values))
        for member in members:
            member["conservative_competing_score"] = total
            member["event_competing_score"] = total
            member["event_siblings_measured"] = len(members)
        applied += len(members)
    if applied or refused:
        logger.info(
            f"[EVENT DENOMINATOR] neg-risk event competing applied to "
            f"{applied} candidate(s); {refused} refused (sibling competing "
            "unmeasured)"
        )


_UNIVERSE_READBACK_HEAD_BYTES = 4096


def _read_back_universe_census(
    path: Path, expected_size: int
) -> tuple[float, int] | None:
    """Read the census' own ``fetched_at``/``pools`` back off disk, or ``None``.

    The writer emits those two scalars first, so a bounded head read is enough:
    re-parsing a 74 MB / 124,500-row census just to check two fields would
    double the peak memory of the scan that wrote it. A size mismatch is
    reported by the caller before this is used.
    """
    try:
        if path.stat().st_size != expected_size:
            return None
        with path.open("rb") as handle:
            head = handle.read(_UNIVERSE_READBACK_HEAD_BYTES).decode("utf-8", "replace")
    except OSError:
        return None
    fetched = re.search(r'"fetched_at":\s*([0-9.eE+-]+)', head)
    pools = re.search(r'"pools":\s*(\d+)', head)
    if fetched is None or pools is None:
        return None
    try:
        return float(fetched.group(1)), int(pools.group(1))
    except ValueError:
        return None


def _universe_partial_path() -> Path:
    """Sidecar holding an in-progress/truncated walk (never the live census)."""
    path = Path(state.UNIVERSE_CACHE_PATH)
    return path.with_name(f"{path.stem}.partial{path.suffix}")


def _write_universe_disk(
    *,
    fetched_at: float,
    pages: int,
    fetch_s: float,
    truncation: tuple[str, str | None] | None,
    markets: list[dict[str, Any]],
) -> bool:
    """Persist the fetched universe and verify it landed; ``True`` only if it did.

    Routing: a COMPLETE census (``truncation is None``) replaces the shared
    cache file; every truncated write — budget stops and the every-20-pages
    progress callbacks — goes to the ``.partial`` sidecar instead. The
    previous complete census therefore survives any interrupted walk
    (measured 2026-12-12: progress writes to the main path overwrote a
    complete 124k census with a 60k prefix the moment a fresh walk started,
    and a kill left only the truncation). A successful complete write
    removes the now-superseded sidecar.

    A census write can fail silently after a ten-minute fetch (measured
    2026-12-10: a 124,500-pool fetch was never persisted and the next run paid
    603 s to refetch it). So every failure mode - serialisation, mkdir, the
    atomic replace, a short write, or content that does not read back with the
    same ``fetched_at``/``pools`` - logs one ``[SCANNER UNIVERSE NOT PERSISTED]``
    ERROR line naming the path, the size and the error, and the previous census
    is left untouched. The scan keeps the in-memory universe either way.
    """
    rows = [_universe_row(m) for m in markets if isinstance(m, dict)]
    payload = {
        "fetched_at": fetched_at,
        "pools": len(markets),
        "pages": pages,
        "fetch_s": round(fetch_s, 3),
        "cursor": truncation[1] if truncation is not None else None,
        "truncation": list(truncation) if truncation is not None else None,
        "rows": rows,
    }
    main_path = Path(state.UNIVERSE_CACHE_PATH).resolve()
    path = main_path if truncation is None else _universe_partial_path().resolve()
    temp = path.with_suffix(path.suffix + ".tmp")
    text = ""
    size = 0
    try:
        text = json.dumps(payload)  # ASCII by default, so len() is the byte count
        path.parent.mkdir(parents=True, exist_ok=True)
        temp.write_text(text, encoding="utf-8")
        temp.replace(path)
        size = path.stat().st_size
    except Exception as exc:  # noqa: BLE001 - a cache write must not kill the scan
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        logger.error(
            f"[SCANNER UNIVERSE NOT PERSISTED] write failed: "
            f"{type(exc).__name__}: {exc} (path={path}, rows={len(rows)}, "
            f"bytes={size or len(text)}); the previous census is left in place and "
            "the next scan will refetch the universe."
        )
        return False

    read_back = _read_back_universe_census(path, size)
    if read_back is None:
        logger.error(
            f"[SCANNER UNIVERSE NOT PERSISTED] read-back failed: no fetched_at/pools "
            f"in the first {_UNIVERSE_READBACK_HEAD_BYTES} bytes or the file size does "
            f"not match the {size} bytes written (path={path}, rows={len(rows)}); the "
            "census cannot be trusted, so the next scan will refetch."
        )
        return False
    written_at, written_pools = read_back
    if abs(written_at - fetched_at) > 1e-6 or written_pools != len(markets):
        logger.error(
            f"[SCANNER UNIVERSE NOT PERSISTED] read-back mismatch: wrote "
            f"fetched_at={fetched_at:.3f} pools={len(markets)}, read "
            f"fetched_at={written_at:.3f} pools={written_pools} (path={path}, "
            f"bytes={size}); the next scan will refetch."
        )
        return False
    logger.info(
        f"[SCANNER UNIVERSE PERSISTED] path={path} pools={len(markets)} "
        f"bytes={size} fetched_at={fetched_at:.0f}"
    )
    if truncation is None:
        # A complete census supersedes any in-progress sidecar: drop it so
        # the next walk cannot resume from a stale prefix.
        try:
            _universe_partial_path().resolve().unlink(missing_ok=True)
        except OSError:
            pass
    return True


def _read_partial_universe() -> tuple[list[dict[str, Any]], str] | None:
    """A truncated census and its resume cursor, regardless of TTL.

    A fetch that hits its time budget persists the pages it collected and the
    cursor it stopped at in the ``.partial`` sidecar (see
    ``_write_universe_disk`` routing). The next fetch resumes from that cursor
    instead of re-reading the pages already on disk, so a universe larger
    than one budget completes across consecutive walks instead of truncating
    forever. A legacy truncated main cache (written before the sidecar
    routing) is still honoured as a fallback seed.
    """
    for path in (_universe_partial_path(), Path(state.UNIVERSE_CACHE_PATH)):
        try:
            if not path.exists():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict):
            continue
        truncation = payload.get("truncation")
        cursor = payload.get("cursor")
        if not truncation or not cursor:
            continue
        rows = payload.get("rows")
        if not isinstance(rows, list):
            continue
        markets = [m for m in (_market_from_universe_row(r) for r in rows) if m]
        return markets, str(cursor)
    return None


def _read_universe_disk() -> dict[str, Any] | None:
    """Load the disk census at any age, or ``None`` when absent/unreadable.

    Age never refuses (operator rule 2026-12-12): the caller warns past
    7 days via ``warn_if_stale`` and uses the census anyway. The 1h disk
    TTL now only bounds in-process promotion, not disk readability.
    """
    try:
        path = Path(state.UNIVERSE_CACHE_PATH)
        if not path.exists():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(f"unreadable reward-universe cache ({exc}); refetching")
        return None
    if not isinstance(payload, dict):
        return None
    try:
        fetched_at = float(payload.get("fetched_at") or 0.0)
    except (TypeError, ValueError):
        return None
    age_s = time.time() - fetched_at
    if age_s < 0.0:
        return None
    rows = payload.get("rows")
    if not isinstance(rows, list):
        return None
    markets = [
        market for market in (_market_from_universe_row(row) for row in rows) if market
    ]
    stored_truncation = payload.get("truncation")
    truncation = tuple(stored_truncation[:2]) if stored_truncation else None
    return {
        "markets": markets,
        "pages": int(payload.get("pages") or 0),
        "fetch_s": float(payload.get("fetch_s") or 0.0),
        "fetched_at": fetched_at,
        "age_s": age_s,
        "truncation": truncation,
    }


@lru_cache(maxsize=32)
def _fill_policy(tick_size_cents: float, max_spread_cents: float):
    """The measured fill/markout table for one (tick, band), cached per scan."""
    from polymarketbot.strategy.sizing import load_fill_policy_table

    return load_fill_policy_table(
        tick_size_cents=tick_size_cents, max_spread_cents=max_spread_cents
    )


@lru_cache(maxsize=1)
def _tightness_policy():
    """The measured cohort distance-response table, cached per process."""
    from polymarketbot.strategy.reward.tightness import load_spread_policy

    try:
        return load_spread_policy()
    except Exception:  # noqa: BLE001 - tiers are an enhancement, never fatal
        logger.warning("tightness policy table unreadable; tiers disabled this process")
        return (0.0, {})


@lru_cache(maxsize=1)
def _maker_fee_usd() -> float | None:
    """Published maker fee per share from ``configs/fees.yaml``, or ``None``."""
    import yaml

    from polymarketbot import fees as fees_config

    try:
        payload = yaml.safe_load(fees_config.CONFIG.read_text(encoding="utf-8"))
        val = float((payload or {}).get("formula", {}).get("maker_fee"))
    except (OSError, TypeError, ValueError):
        return None
    return val if val >= 0.0 else None


def _seed_prefetched_from_cache(
    token_id: str,
    *,
    out_books: dict[str, tuple[float | None, float | None, float | None]],
    out_ticks: dict[str, float],
    out_spreads: dict[str, float],
    out_bid_depths: dict[str, tuple[float, int]],
    out_levels: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]],
) -> bool:
    """Reuse a book that is still inside the scan's own TTL, or return ``False``.

    The 5 s book TTL is the same clock the live L2 score uses, so a repeat scan
    inside it is looking at the snapshot it just measured. Seeding every derived
    dict from that snapshot is what keeps an unchanged pool from being re-audited
    while a moved one is re-fetched: only tokens with no fresh book enter the
    ``POST /books`` batch.
    """
    book = state._cache_get_fresh(
        state._BOOK_CACHE, token_id, state.SCANNER_CACHE_TTL_SECONDS
    )
    if book is None:
        return False
    out_books[token_id] = book
    tick = state._cache_get_fresh(state._TICK_CACHE, token_id, 300.0)
    if tick is not None:
        out_ticks[token_id] = tick
    spread = state._cache_get_fresh(
        state._SPREAD_CACHE, token_id, state.SCANNER_CACHE_TTL_SECONDS
    )
    if spread is not None:
        out_spreads[token_id] = spread
    depth = state._cache_get_fresh(
        state._BID_DEPTH_CACHE, token_id, state.SCANNER_CACHE_TTL_SECONDS
    )
    if isinstance(depth, tuple) and len(depth) == 2:
        out_bid_depths[token_id] = (float(depth[0]), int(depth[1]))
    levels = state._cache_get_fresh(
        state._BOOK_LEVELS_CACHE, token_id, state.SCANNER_CACHE_TTL_SECONDS
    )
    if isinstance(levels, tuple) and len(levels) == 2:
        out_levels[token_id] = levels
    return True


def _fetch_sponsored_metadata(session: requests.Session) -> dict[str, dict[str, Any]]:
    """Query ``/rewards/markets/current?sponsored=true`` for native vs external pool splits."""
    cache_key = "clob_sponsored_metadata"
    cached = state._cache_get_fresh(state._SCANNER_CACHE, cache_key, state.SCANNER_CACHE_TTL_SECONDS)
    if cached is not None and isinstance(cached, list) and cached and isinstance(cached[0], dict):
        return dict(cached[0])
    out: dict[str, dict[str, Any]] = {}
    url = f"{state.CLOB_REST_URL}/rewards/markets/current"
    cursor: str | None = None
    seen: set[str] = set()
    try:
        while True:
            params: dict[str, Any] = {"sponsored": "true"}
            if cursor:
                params["next_cursor"] = cursor
            resp = session.get(url, params=params, timeout=10.0)
            if resp.status_code != 200:
                break
            payload = resp.json()
            rows = payload.get("data", []) if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
            for row in rows or []:
                if not isinstance(row, dict):
                    continue
                cid = str(row.get("condition_id") or "")
                if not cid:
                    continue
                native_rate = float(row.get("native_daily_rate") or 0.0)
                spon_rate = float(row.get("sponsored_daily_rate") or 0.0)
                tot_rate = float(row.get("total_daily_rate") or (native_rate + spon_rate))
                share = (spon_rate / tot_rate) if tot_rate > 0.0 else (1.0 if spon_rate > 0.0 else 0.0)
                cfgs = [c for c in (row.get("rewards_config") or []) if isinstance(c, dict)]
                starts = [str(c["start_date"]) for c in cfgs if c.get("start_date")]
                cohort = (
                    "sponsored_only"
                    if native_rate <= 0.0 and spon_rate > 0.0
                    else ("hybrid" if spon_rate > 0.0 else "native")
                )
                out[cid] = {
                    "native_daily_rate": round(native_rate, 6),
                    "sponsored_daily_rate": round(spon_rate, 6),
                    "total_daily_rate": round(tot_rate, 6),
                    "sponsored_share": round(share, 4),
                    "sponsors_count": int(row.get("sponsors_count") or 0),
                    "sponsorship_cohort": cohort,
                    "sponsored_start_date": min(starts) if starts else None,
                }
            cursor = payload.get("next_cursor") if isinstance(payload, dict) else None
            if not cursor or cursor == "LTE=" or cursor in seen:
                break
            seen.add(str(cursor))
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        logger.debug(f"Sponsored pool metadata unavailable ({exc}); continuing with /multi rates only.")
        return out
    if out:
        state._cache_put(state._SCANNER_CACHE, cache_key, [out], state._SCANNER_CACHE_MAX_ENTRIES)
    return out


def _fetch_reward_universe(
    session: requests.Session,
    url: str,
    fetch_budget_s: float | None,
    now: float,
    seed_markets: list[dict[str, Any]] | None = None,
    seed_cursor: str | None = None,
    on_progress: Callable[
        [int, list[dict[str, Any]], str | None, float, bool], None
    ]
    | None = None,
) -> (
    tuple[
        list[dict[str, Any]],
        int,
        float,
        tuple[str, str | None] | None,
        bool,
    ]
    | None
):
    """Page the reward endpoint to exhaustion under the measured fetch budget.

    Returns ``(markets, pages, elapsed_s, truncation, measured)``, or
    ``None`` when the endpoint could not be read at all (the caller falls
    back to the stale candidate cache). Cursor exhaustion is the only
    "complete" ending; the caller's time budget is the only early one, and
    it is returned as a truncation with the cursor it stopped at. There is
    no rate-based stop and no pool cap: the measured feed scatters paying
    pools across every page.

    ``seed_markets``/``seed_cursor`` resume a census that a previous fetch
    truncated: the pages already collected are kept and pagination
    continues from the stored cursor, so a universe larger than one budget
    completes across consecutive scans.

    ``measured`` is False when the session handed back something that is not
    a real HTTP response (an offline/stubbed session): those rows still drive
    this scan, but they are never persisted to the shared census file, so a
    fixture or a dry run cannot poison the universe a live process loads.
    """
    markets: list[dict[str, Any]] = list(seed_markets or [])
    cursor: str | None = seed_cursor
    seen: set[str] = set()
    page_count = 0
    truncated: tuple[str, str | None] | None = None
    measured = True
    started = time.monotonic()
    logger.info(
        "Querying the reward universe from Polymarket CLOB "
        f"(page_size={_PROTOCOL_PAGE_SIZE}, fetch_budget_s={fetch_budget_s})..."
    )
    try:
        while True:
            if (
                fetch_budget_s is not None
                and markets
                and (time.monotonic() - started) >= float(fetch_budget_s)
            ):
                truncated = ("fetch_budget", cursor)
                break
            params: dict[str, Any] = {
                "order_by": "rate_per_day",
                "position": "DESC",
                "page_size": _PROTOCOL_PAGE_SIZE,
            }
            if cursor:
                params["next_cursor"] = cursor
            try:
                resp = session.get(url, params=params, timeout=15.0)
            except requests.RequestException:
                # Retry once briefly on transient DNS / socket hiccups.
                time.sleep(0.3)
                resp = session.get(url, params=params, timeout=15.0)
            if not isinstance(resp, requests.Response):
                measured = False
            if resp.status_code == 429:
                with state._TELEMETRY_LOCK:
                    state.GLOBAL_SCANNER_TELEMETRY.http_429_errors += 1
                    state.GLOBAL_SCANNER_TELEMETRY.last_error_time = now
                    state.GLOBAL_SCANNER_TELEMETRY.last_error_message = (
                        "HTTP 429 Too Many Requests on /rewards/markets/multi"
                    )
                logger.error("[SCANNER HTTP 429] Rate limit reached on CLOB multi-rewards endpoint.")
                if not markets:
                    return None
                truncated = ("http_429", cursor)
                break
            resp.raise_for_status()
            payload = resp.json()
            page_data = payload.get("data", []) or []
            if not page_data:
                break
            # No rate-based stop: the measured feed scatters positive-rate
            # pools across every page, so a page that pays nothing is not a
            # tail and the pools after it must still be fetched.
            markets.extend(page_data)
            page_count += 1
            if page_count % 20 == 0:
                logger.info(
                    f"reward universe walk: {page_count} page(s), {len(markets)} pool(s) "
                    f"in {time.monotonic() - started:.0f}s"
                )
            cursor = payload.get("next_cursor")
            if not cursor or cursor == "LTE=" or cursor in seen:
                break
            seen.add(str(cursor))
            if page_count % 20 == 0 and on_progress is not None:
                on_progress(
                    page_count, markets, str(cursor), time.monotonic() - started, measured
                )
    except requests.exceptions.RequestException as e:
        with state._TELEMETRY_LOCK:
            state.GLOBAL_SCANNER_TELEMETRY.network_errors += 1
            state.GLOBAL_SCANNER_TELEMETRY.last_error_time = now
            state.GLOBAL_SCANNER_TELEMETRY.last_error_message = (
                f"Network error on /rewards/markets/multi: {e}"
            )
        logger.error(f"[SCANNER NETWORK ERROR] Failed to fetch reward pools from CLOB: {e}")
        if not markets:
            return None
        # Keep the pages already fetched instead of throwing the universe
        # away; the incomplete set is stated with its error below.
        truncated = (f"network_error: {e}", cursor)
    except (ValueError, KeyError, TypeError) as e:
        logger.error(f"Failed to fetch reward pools from CLOB: {e}")
        if not markets:
            return None
        truncated = (f"payload_error: {e}", cursor)
    return markets, page_count, time.monotonic() - started, truncated, measured

def find_optimal_lp_markets(
    bankroll_usd: float,
    min_days_to_expiry: float = 0.0,
    min_mid_price: float = 0.0,
    max_mid_price: float = 1.0,
    max_candidates: int | None = None,
    limit_output: int | None = 15,
    exclude_catalysts: bool = False,
    max_touch_spread_ratio: float | None = None,
    max_range_1h_cents: float | None = None,
    max_range_24h_cents: float | None = None,
    max_trades_per_min: float | None = None,
    require_positive_net: bool = False,
    min_in_band_bid_ratio: float | None = None,
    min_in_band_bid_levels: int | None = None,
    max_dust_mid_shift_ratio: float | None = _DUST_SHIFT_BAND_RATIO_POLICY,
    use_live_microstructure: bool = False,
    fetch_budget_s: float | None = _FETCH_TIME_BUDGET_S,
    trades_budget_s: float | None = None,
    flow_candidate_limit: int | None = None,
    flow_water_level: float | None = None,
) -> list[dict[str, Any]]:
    """Scan the paying reward universe and publish every measurable candidate.

    ``bankroll_usd`` is required: the scan sizes each candidate's quote from the
    capital the caller actually has (``bankroll / pair_cost`` shares per leg),
    so a default would silently quote a bankroll nobody chose. A non-positive
    bankroll refuses the scan instead of returning a ranked universe priced on
    nothing.

    Universe policy. The reward endpoint's paging order is arbitrary (measured
    2026-12-10: a 5000-pool feed scattered its 1099 paying pools across every
    page; a 62,500-pool feed was still not exhausted and paid $60,254/day, half
    of it below rank 50,000), so pagination runs to cursor exhaustion under a
    measured time budget (``fetch_budget_s``, default ``_FETCH_TIME_BUDGET_S`` =
    600 s). Expiry of that budget is the only way the fetch ends early, and it
    logs ``[SCANNER UNIVERSE INCOMPLETE]`` with the pages/pools/cursor and the
    error bound (an unknown number of paying pools below it); nothing is cut
    silently. Exhaustion is complete, not truncated.

    The census is cached twice: in-process for
    ``state.UNIVERSE_CACHE_TTL_SECONDS`` (300 s, covering the 30 s scans) and on
    disk at ``state.UNIVERSE_CACHE_PATH`` for
    ``state.UNIVERSE_DISK_TTL_SECONDS`` (3600 s), so a restart reuses it instead
    of paying a multi-minute fetch. Only books, ticks and the trade window are
    re-measured per scan. Every scan logs ``universe=cached|disk age=...s
    pools=... fetch_s=...`` (or ``universe=refresh``), and a scan served from a
    cache issues no reward-universe request at all. ``max_candidates`` is
    deprecated and advisory only: it no longer stops the fetch, and a value
    that would have truncated the universe is logged with the number of pools
    it would have cut.

    Zero-rate pools are refused by the screen (``daily_pool <= 0``) before any
    L2 audit, so the audit and trade-window work scales with the paying pools
    rather than with the raw page count.

    Pre-solve gates. No economic filter runs here except the measured ones that
    make a candidate *unpriceable*: an unreadable venue tick, an unmeasured
    competing score, and an expiry before the measured fill horizon. Negative
    net yield, a mid outside the historical 12-88c comfort band, and a touch
    spread wider than a caller's ratio are **published as measurements** and
    left to the KKT allocator, which prices every candidate at its own marginal
    size. ``min_mid_price``/``max_mid_price`` are deprecated: their default is
    the full ``[0, 1]`` and no band is applied by this module.

    ``max_dust_mid_shift_ratio`` is the ghost-book policy documented on
    ``_DUST_SHIFT_BAND_RATIO_POLICY``; each refusal logs the measured shift, the
    band and the lot. ``None`` means "no policy applied by the caller".
    ``min_days_to_expiry`` is floored by the measured fill horizon
    (``fill_policy.horizon_s``), because a market that ends before one accrual
    horizon cannot collect the daily accrual the ranking prices.

    The rate-limited ``/v2/trades`` window runs only on the live set defined
    below; its duration is derived from that set's uncached size at the
    measured pacing (``state.TRADES_PAGES`` x ``state.TRADES_MIN_INTERVAL_S``),
    plus the largest single window fetch actually observed this scan. An
    explicit ``trades_budget_s`` overrides the derivation with a hard
    deadline (offline scans). Candidates outside the live set - or not
    reached inside an explicit deadline - are kept with
    ``trades_unmeasured`` and priced from the static fill table; the scan
    logs the measured/unmeasured split. Every other stage runs unbounded,
    and every scan logs its measured per-stage durations
    (``[SCANNER STAGE TIMING]``).

    ``flow_candidate_limit`` is the steady state's measured near set: the
    capital curve (``polymarketbot.strategy.reward.capital_curve``) reports
    how many markets can reach the water level at the current bankroll, and
    only that set is worth the per-market ``/v2/trades`` measurement. The set
    is ranked by **cold-priced marginal yield** - the allocator's own
    ``_marginal_at_lot`` over the static fill side, the quantity the KKT
    equalises - not by raw pool size. Any market outside the set whose cold
    yield reaches ``flow_water_level`` (the curve's water level at this
    bankroll) is promoted into the live set and measured too. The rest are
    still audited, still published and still priced by the solver, using the
    static fill table's own measured error bound; the limit bounds
    measurement spend, not the universe. ``None`` (no usable curve) leaves
    the live set unbounded: every candidate is measured, at the derived
    duration that implies.
    """
    if bankroll_usd is None or float(bankroll_usd) <= 0.0:
        logger.warning(
            f"no bankroll supplied to the LP scan (bankroll_usd={bankroll_usd!r}); "
            "unmeasured: caller supplied no capital"
        )
        return []
    with state._TELEMETRY_LOCK:
        state.GLOBAL_SCANNER_TELEMETRY.total_scans += 1
    now = time.time()
    cache_key = (
        f"{round(bankroll_usd, 2)}_{min_days_to_expiry}_{min_mid_price}_{max_mid_price}"
        f"_{max_candidates}_{limit_output}_{exclude_catalysts}"
        f"_{max_touch_spread_ratio}_{max_range_1h_cents}"
        f"_{max_range_24h_cents}_{max_trades_per_min}_{require_positive_net}"
        f"_{min_in_band_bid_ratio}_{min_in_band_bid_levels}_{max_dust_mid_shift_ratio}_{use_live_microstructure}"
        f"_{trades_budget_s}_{flow_candidate_limit}_{flow_water_level}"
    )

    # 1. 5-Second TTL In-Memory Opportunity Cache Check
    cached_markets = state._cache_get_fresh(state._SCANNER_CACHE, cache_key, state.SCANNER_CACHE_TTL_SECONDS)
    if cached_markets is not None:
        with state._TELEMETRY_LOCK:
            state.GLOBAL_SCANNER_TELEMETRY.cache_hits += 1
            hits = state.GLOBAL_SCANNER_TELEMETRY.cache_hits
            scans = state.GLOBAL_SCANNER_TELEMETRY.total_scans
        logger.info(
            f"[SCANNER CACHE HIT] Served {len(cached_markets)} candidate markets from "
            f"{state.SCANNER_CACHE_TTL_SECONDS:.1f}s TTL cache "
            f"(Hits: {hits}/{scans})"
        )
        return [dict(m) for m in cached_markets]

    with state._TELEMETRY_LOCK:
        state.GLOBAL_SCANNER_TELEMETRY.cache_misses += 1
    session = state._get_scanner_session()

    url = f"{state.CLOB_REST_URL}/rewards/markets/multi"
    fetch_started = time.monotonic()
    # Every stage below is timed so an operator can see which one owns the
    # cadence instead of inferring it from a supervisor warning.
    stage_timings: list[tuple[str, float]] = []
    # Non-None means the universe handed to the solver is a prefix: (reason,
    # cursor it stopped at). Every path that sets it logs the exact pool count
    # and states the error below the cursor; no path truncates silently.
    truncation: tuple[str, str | None] | None = None


    # The paginated fetch is seconds of network for a pool census that changes
    # slowly, so the raw list is cached for a measured TTL and the 30 s scans
    # reuse it. The payloads are cached verbatim - the screen reads market
    # state, expiry and campaign config as well as condition_id/tokens/rate/
    # min_size/max_spread - while books, ticks and the trade window are
    # re-measured every scan. This cache never serves a price, only the
    # universe of pools.
    cached_universe = state._cache_get_fresh(
        state._UNIVERSE_CACHE, _UNIVERSE_CACHE_KEY, state.UNIVERSE_CACHE_TTL_SECONDS
    )
    if cached_universe is not None:
        # The in-process TTL starts at promotion, not at measurement: a census
        # promoted just before the disk TTL expires would otherwise serve for
        # another in-process TTL. Bound the total age by the census's own
        # fetched_at so a 3600 s disk census can never serve at 3900 s.
        if (
            time.time() - float(cached_universe.get("fetched_at") or 0.0)
            >= state.UNIVERSE_DISK_TTL_SECONDS
        ):
            cached_universe = None
    universe_age_s: float | None = None
    universe_source = "refresh"
    if cached_universe is not None:
        universe_source = "cached"
        raw_markets = cached_universe["markets"]
        pages = int(cached_universe.get("pages") or 0)
        universe_fetch_s = float(cached_universe.get("fetch_s") or 0.0)
        stored_truncation = cached_universe.get("truncation")
        truncation = tuple(stored_truncation) if stored_truncation else None
        universe_age_s = max(
            0.0, time.time() - float(cached_universe.get("fetched_at") or 0.0)
        )
    else:
        # The in-process copy outlives only the 30 s cadence; the disk copy
        # outlives a restart. A fresh disk census is promoted into the
        # in-process cache with the fetch time it actually came from, so the
        # age a scan reports is the age of the measurement, not of the load.
        disk_universe = _read_universe_disk()
        if disk_universe is not None and (
            disk_universe.get("truncation") is None or fetch_budget_s is not None
        ):
            # A truncated disk census is still a complete cold universe for
            # a BOUNDED live scan: trading startup must not synchronously
            # walk the remaining tens of thousands of pools (measured
            # 2026-12-12: paper startup blocked >600s in the resume walk
            # while the daemon's hourly census owned the same cursor).
            # Completion is the daemon census's job (unlimited walk,
            #``refresh_universe_census``); a bounded scan prices from the
            # pools on disk and keeps the truncation visible downstream.
            # Only an unbounded caller (fetch_budget_s is None) resumes
            # the walk inline below.
            if disk_universe.get("truncation") is not None:
                logger.info(
                    f"[SCANNER UNIVERSE PARTIAL] using truncated disk census "
                    f"({len(disk_universe['markets'])} pools, truncation="
                    f"{disk_universe.get('truncation')!r}) for this bounded live "
                    "scan; completion deferred to the daemon census"
                )
            universe_source = "disk"
            from polymarketbot.strategy.reward.artifact_freshness import warn_if_stale

            warn_if_stale(state.UNIVERSE_CACHE_PATH, "reward universe census")
            raw_markets = disk_universe["markets"]
            pages = int(disk_universe["pages"])
            universe_fetch_s = float(disk_universe["fetch_s"])
            truncation = disk_universe["truncation"]
            universe_age_s = float(disk_universe["age_s"])
            state._cache_put(
                state._UNIVERSE_CACHE,
                _UNIVERSE_CACHE_KEY,
                {
                    "markets": raw_markets,
                    "pages": pages,
                    "fetch_s": universe_fetch_s,
                    "fetched_at": disk_universe["fetched_at"],
                    "truncation": list(truncation) if truncation is not None else None,
                },
                state._UNIVERSE_CACHE_MAX_ENTRIES,
            )
        elif fetch_budget_s is not None:
            # Bounded live/paper scan NEVER walks the census — completing
            # it is the measurement daemon's job (operator rule
            # 2026-12-12: live consumes daemon output read-only; the main
            # cache holds complete censuses only, partials live in the
            # sidecar). Consume the daemon's partial sidecar as-is; with
            # nothing on disk, refuse loudly instead of doing a 600s walk
            # inline (measured startup block, 2026-12-12 16:23).
            partial = _read_partial_universe()
            if not partial or not partial[0]:
                logger.error(
                    "[SCANNER UNIVERSE ABSENT] no reward census on disk "
                    f"({state.UNIVERSE_CACHE_PATH} or its .partial sidecar); "
                    "bounded live scan does not walk the universe — the "
                    "measurement daemon's census job owns it. Returning no "
                    "candidates until a census exists."
                )
                return []
            seed_markets_b, seed_cursor_b = partial
            sidecar_fetched_at = now
            for _candidate_path in (
                _universe_partial_path(),
                Path(state.UNIVERSE_CACHE_PATH),
            ):
                try:
                    _payload = json.loads(
                        _candidate_path.read_text(encoding="utf-8")
                    )
                    sidecar_fetched_at = float(_payload.get("fetched_at") or now)
                    break
                except (OSError, ValueError, TypeError):
                    continue
            logger.info(
                f"[SCANNER UNIVERSE PARTIAL] using daemon partial census "
                f"({len(seed_markets_b)} pools, cursor={seed_cursor_b!r}) for "
                "this bounded live scan; completion stays with the daemon"
            )
            universe_source = "partial-sidecar"
            raw_markets = seed_markets_b
            pages = -(-len(seed_markets_b) // int(_PROTOCOL_PAGE_SIZE))
            universe_fetch_s = 0.0
            truncation = ("in_progress", seed_cursor_b)
            universe_age_s = max(0.0, now - sidecar_fetched_at)
            state._cache_put(
                state._UNIVERSE_CACHE,
                _UNIVERSE_CACHE_KEY,
                {
                    "markets": raw_markets,
                    "pages": pages,
                    "fetch_s": universe_fetch_s,
                    "fetched_at": sidecar_fetched_at,
                    "truncation": list(truncation),
                },
                state._UNIVERSE_CACHE_MAX_ENTRIES,
            )
        else:
            partial = _read_partial_universe()
            seed_markets, seed_cursor = (
                partial if partial is not None else (None, None)
            )
            if seed_cursor is not None:
                logger.info(
                    f"[SCANNER UNIVERSE RESUME] resuming the truncated census from "
                    f"cursor {seed_cursor!r} with {len(seed_markets)} pools already "
                    "collected; pagination continues where the last fetch stopped"
                )
            def _persist_partial_walk(
                pages_done: int,
                walked: list[dict[str, Any]],
                cursor_now: str | None,
                elapsed_s: float,
                measured_now: bool,
            ) -> None:
                # Same partial persistence as the census refresher: an inline
                # walk that is killed (scan timeout, daemon job cap) resumes
                # from the cursor instead of restarting.
                if measured_now:
                    _write_universe_disk(
                        fetched_at=time.time(),
                        pages=pages_done,
                        fetch_s=elapsed_s,
                        truncation=("in_progress", cursor_now),
                        markets=list(walked),
                    )

            fetched = _fetch_reward_universe(
                session,
                url,
                fetch_budget_s,
                now,
                seed_markets,
                seed_cursor,
                on_progress=_persist_partial_walk,
            )
            if fetched is None:
                stale = state._cache_get_stale(state._SCANNER_CACHE, cache_key)
                if stale is not None:
                    logger.warning(
                        "[SCANNER STALE CACHE FALLBACK] Returning stale cached candidates: "
                        "the reward universe could not be read."
                    )
                    return [dict(m) for m in stale]
                return []
            raw_markets, pages, universe_fetch_s, truncation, measured = fetched
            fetched_at = time.time()
            if measured:
                # The writer logs [SCANNER UNIVERSE PERSISTED] only after the file
                # reads back with the same fetched_at/pools, and logs the exact
                # [SCANNER UNIVERSE NOT PERSISTED] reason otherwise. Never claim
                # persistence here: a failed write must stay visible.
                _write_universe_disk(
                    fetched_at=fetched_at,
                    pages=pages,
                    fetch_s=universe_fetch_s,
                    truncation=truncation,
                    markets=raw_markets,
                )
            else:
                logger.error(
                    "[SCANNER UNIVERSE NOT PERSISTED] session returned no real HTTP "
                    "response; this census is used for this scan only and the shared "
                    "census file is left untouched."
                )
            state._cache_put(
                state._UNIVERSE_CACHE,
                _UNIVERSE_CACHE_KEY,
                {
                    "markets": raw_markets,
                    "pages": pages,
                    "fetch_s": universe_fetch_s,
                    "fetched_at": fetched_at,
                    "truncation": list(truncation) if truncation is not None else None,
                },
                state._UNIVERSE_CACHE_MAX_ENTRIES,
            )

    stage_timings.append(("fetch", time.monotonic() - fetch_started))
    with state._TELEMETRY_LOCK:
        state.GLOBAL_SCANNER_TELEMETRY.reward_pools_fetched = len(raw_markets)
        state.GLOBAL_SCANNER_TELEMETRY.universe_truncated = truncation is not None
    if universe_source != "refresh":
        logger.info(
            f"[SCANNER UNIVERSE CACHE] universe={universe_source} "
            f"age={universe_age_s:.1f}s pools={len(raw_markets)} "
            f"fetch_s={universe_fetch_s:.2f} (TTL "
            f"{state.UNIVERSE_CACHE_TTL_SECONDS:.0f}s in-process / "
            f"{state.UNIVERSE_DISK_TTL_SECONDS:.0f}s disk; books, ticks and trades stay fresh per "
            "scan, so this scan issued no reward-universe request)"
        )
    else:
        logger.info(
            f"[SCANNER UNIVERSE REFRESH] universe=refresh fetch_s={universe_fetch_s:.2f} "
            f"pools={len(raw_markets)} pages={pages}"
        )
    if truncation is not None:
        reason, cursor_at_stop = truncation
        age_note = (
            f"; served from the {universe_age_s:.1f}s-old cached universe"
            if universe_age_s is not None
            else ""
        )
        logger.error(
            f"[SCANNER UNIVERSE INCOMPLETE] {reason} after {pages} page(s) / "
            f"{len(raw_markets)} pools in {universe_fetch_s:.2f}s, stopped at cursor "
            f"{cursor_at_stop!r}{age_note}. Pools below that cursor were not fetched, so "
            "this scan solves over a prefix of the universe: the error bound is an "
            "unknown number of reward pools of unknown rate, and the solve is not "
            "provably global."
        )
    if max_candidates is not None and len(raw_markets) > int(max_candidates):
        logger.warning(
            f"[SCANNER CAP IGNORED] caller max_candidates={max_candidates} would have cut "
            f"{len(raw_markets) - int(max_candidates)} of {len(raw_markets)} fetched pools; "
            "the full universe is retained for the solver (argument deprecated)."
        )

    logger.info(f"Received {len(raw_markets)} markets. Applying risk & viability filters...")

    candidates: list[dict[str, Any]] = []
    rejection_counts: Counter[str] = Counter()
    now_utc = datetime.now(UTC)
    sponsor_started = time.monotonic()
    sponsored_meta = _fetch_sponsored_metadata(session)
    stage_timings.append(("sponsor", time.monotonic() - sponsor_started))

    screen_started = time.monotonic()
    for raw_market in raw_markets:
        if not isinstance(raw_market, dict):
            rejection_counts["payload"] += 1
            logger.debug(f"[SCANNER REJECT] non-mapping market payload: {raw_market!r}")
            continue
        candidate, reason = _screen_lp_candidate(
            raw_market,
            now_utc=now_utc,
            min_days_to_expiry=min_days_to_expiry,
            min_mid_price=min_mid_price,
            max_mid_price=max_mid_price,
            bankroll_usd=bankroll_usd,
            exclude_catalysts=exclude_catalysts,
        )
        if candidate is None:
            rejection_counts[reason.split(":", 1)[0]] += 1
            logger.debug(
                f"[SCANNER REJECT] {raw_market.get('condition_id')!r} "
                f"({str(raw_market.get('question') or 'Unknown')[:60]!r}): {reason}"
            )
            continue
        smeta = sponsored_meta.get(str(candidate["condition_id"]))
        if smeta is not None:
            candidate.update(smeta)
        else:
            candidate["native_daily_rate"] = round(float(candidate["daily_pool"]), 6)
            candidate["sponsored_daily_rate"] = 0.0
            candidate["total_daily_rate"] = round(float(candidate["daily_pool"]), 6)
            candidate["sponsored_share"] = 0.0
            candidate["sponsors_count"] = 0
            candidate["sponsorship_cohort"] = "native"
            candidate["sponsored_start_date"] = None
        candidates.append(candidate)

    rejected_total = sum(rejection_counts.values())
    rejection_summary = ", ".join(
        f"{code}={count}" for code, count in rejection_counts.most_common()
    ) or "none"
    stage_timings.append(("screen", time.monotonic() - screen_started))
    logger.info(
        f"Screened {len(candidates)}/{len(raw_markets)} reward markets "
        f"(rejected {rejected_total}: {rejection_summary}). Auditing full L2 depth in parallel..."
    )

    prefetched_books: dict[str, tuple[float | None, float | None, float | None]] = {}
    prefetched_ticks: dict[str, float] = {}
    prefetched_spreads: dict[str, float] = {}
    prefetched_bid_depths: dict[str, tuple[float, int]] = {}
    prefetched_levels: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = {}
    books_started = time.monotonic()
    books_cached = 0
    if candidates and get_real_l2_score is _ORIG_GET_REAL_L2_SCORE and len(candidates) > 10:
        batch_pairs: list[tuple[str, float]] = []
        seen_tokens: set[str] = set()
        for c in candidates:
            spr = float(c["max_spread"])
            for tok in (str(c["yes_token"]), str(c.get("no_token") or "")):
                if not tok or tok in seen_tokens:
                    continue
                seen_tokens.add(tok)
                # A book inside its 5 s TTL is the same snapshot this scan would
                # fetch again, so reuse it (and everything scored from it)
                # instead of re-requesting the pair. Only missing/stale tokens
                # go into the POST /books batch.
                if _seed_prefetched_from_cache(
                    tok,
                    out_books=prefetched_books,
                    out_ticks=prefetched_ticks,
                    out_spreads=prefetched_spreads,
                    out_bid_depths=prefetched_bid_depths,
                    out_levels=prefetched_levels,
                ):
                    books_cached += 1
                    continue
                batch_pairs.append((tok, spr))
        prefetch_books_into_cache(
            batch_pairs,
            out_books=prefetched_books,
            out_ticks=prefetched_ticks,
            out_spreads=prefetched_spreads,
            out_bid_depths=prefetched_bid_depths,
            out_levels=prefetched_levels,
        )
    stage_timings.append(("books", time.monotonic() - books_started))
    logger.info(
        f"L2 book prefetch: {len(prefetched_books)} token book(s) available "
        f"({books_cached} reused from the {state.SCANNER_CACHE_TTL_SECONDS:.0f}s book TTL, "
        f"{len(prefetched_books) - books_cached} batched) in {stage_timings[-1][1]:.2f}s."
    )

    # The reward-campaign endpoint publishes no price tick, and the tick is the
    # grid every quote distance (and so every alpha) is measured on. Read the
    # venue's published value per surviving market instead of assuming one; a
    # market whose tick cannot be read has no measurable quote distance and is
    # dropped, counted in the log.
    hydrate_rejects: Counter[str] = Counter()

    def hydrate_tick(cand: dict[str, Any]) -> dict[str, Any] | None:
        if cand.get("tick_size") is not None and cand.get("our_score") is not None:
            return cand
        yes_tok = str(cand["yes_token"])
        no_tok = str(cand.get("no_token") or "")
        # Skip markets already known from POST /books to have empty/missing orderbooks
        # so we don't fire hundreds of doomed GET /tick-size HTTP requests.
        if (yes_tok in prefetched_books and prefetched_books[yes_tok][0] is None) or (
            no_tok and no_tok in prefetched_books and prefetched_books[no_tok][0] is None
        ):
            return None
        tick = prefetched_ticks.get(yes_tok)
        if tick is None:
            tick = fetch_tick_size(state._get_scanner_session(), yes_tok)
        if tick is None:
            return None
        cand["tick_size"] = tick
        # The allocator needs the distance the score was computed at; publish
        # it alongside the score once the venue tick is known.
        cand["spread_offset_cents"] = tick * 100.0 / 2.0
        cand["our_score"] = quadratic_order_score(
            float(cand["max_spread"]), tick * 100.0 / 2.0, float(cand["quote_size"])
        )
        # The fill side, from the same measured table and horizon the execution
        # policy prices spreads with. A bid that fills stops accruing; pricing
        # the pool share without that cost is the accrual-only overstatement
        # the allocator refuses to mix silently. A market whose (tick, band)
        # has no measured rows stays unpriced and the allocator says so.
        mid = float(cand.get("mid_yes") or 0.0)
        policy = _fill_policy(tick * 100.0, float(cand["max_spread"]))
        # Expiry is measured; the accrual horizon it must cover is measured too
        # (``fill_policy.horizon_s`` is the window the fill/markout table was
        # fitted on). A market that ends before one measured horizon cannot
        # collect the daily pool share its ROI is ranked on, so its yield is
        # unpriceable - refuse it here with the numbers, instead of admitting a
        # market whose ranking prices an accrual the calendar cannot deliver.
        # ``min_days_to_expiry`` is the caller's floor on top of that.
        if policy is not None:
            horizon_s = float(policy.horizon_s)
            horizon_days = horizon_s / 86_400.0
            required_days = max(float(min_days_to_expiry), horizon_days)
            cand["required_days_to_expiry"] = required_days
            cand["fill_horizon_s"] = horizon_s
            days_left = cand.get("days_left")
            if days_left is not None and float(days_left) < required_days:
                cand["clears_floor"] = False
                cand["expiry_before_horizon"] = True
                hydrate_rejects["expiry_before_horizon"] += 1
                logger.info(
                    f"[SCANNER EXPIRY < HORIZON] {cand['condition_id']}: "
                    f"{float(days_left):.5f} days left < required {required_days:.5f} days "
                    f"(measured fill horizon {horizon_s:.0f}s); the accrual the ranking "
                    "prices cannot be collected over one measured horizon."
                )
                return None
        if policy is not None and 0.0 < mid < 1.0:
            fy = expected_fill_yield(
                tick=tick,
                min_flow_shares=float(cand["min_size"]),
                horizon_s=float(policy.horizon_s),
                quote_price=mid - tick / 2.0,
                leg_mid=mid,
            )
            if fy is not None:
                cand["p_fill"] = fy.p_fill
                cand["stay_fraction"] = fy.stay_fraction
                cand["fill_yield_usd_per_usd_per_day"] = fy.fill_yield_usd_per_usd_per_day
                cand["fill_horizon_s"] = fy.horizon_s
                # Per-market basis where the daemon intensity model has
                # this market's own history: fills/day from its posterior
                # (95% upper bound, as sizing prices it), converted at
                # the same horizon; the per-fill markout stays the
                # measured cohort cell (per-market markout from sparse
                # fills is noise). No-history/zero-volume markets keep
                # the cohort table and stay flagged unmeasured.
                try:
                    from polymarketbot.strategy.reward.intensity_model import (
                        load_market_intensity,
                    )

                    _intensity_row = load_market_intensity().get(
                        str(cand.get("condition_id") or "")
                    )
                except Exception:  # noqa: BLE001 - artifact read must not abort the scan
                    _intensity_row = None
                _apply_intensity_fill_side(
                    cand,
                    horizon_s=float(fy.horizon_s),
                    intensity_row=_intensity_row,
                )
        return cand

    hydrate_started = time.monotonic()
    if candidates:
        # The only blocking work in the hydrate is a per-token venue tick
        # request, and the batched L2 prefetch already fills the tick cache for
        # every token whose book it read. Parallelise only when a round-trip is
        # actually needed; a tick-known universe is pure local arithmetic, where
        # a thread pool adds contention without adding concurrency.
        needs_venue_tick = any(
            cand.get("tick_size") is None
            and prefetched_ticks.get(str(cand["yes_token"])) is None
            for cand in candidates
        )
        if needs_venue_tick:
            with ThreadPoolExecutor(max_workers=8, thread_name_prefix="tick-hydrate") as pool:
                hydrated = list(pool.map(hydrate_tick, candidates))
        else:
            hydrated = [hydrate_tick(cand) for cand in candidates]
        kept = [item for item in hydrated if item is not None]
        expiry_rejected = hydrate_rejects["expiry_before_horizon"]
        missing_tick = len(hydrated) - len(kept) - expiry_rejected
        candidates = kept
        if missing_tick:
            logger.info(
                f"tick hydrate: dropped {missing_tick}/{len(hydrated)} candidates whose "
                "venue tick could not be read (quote distance unmeasurable)"
            )
        if expiry_rejected:
            logger.info(
                f"tick hydrate: dropped {expiry_rejected}/{len(hydrated)} candidates that "
                "expire before the measured accrual horizon"
            )
    stage_timings.append(("ticks", time.monotonic() - hydrate_started))

    def audit_market(cand: dict[str, Any]) -> dict[str, Any]:
        s = state._get_scanner_session()
        yes_tok = str(cand["yes_token"])
        no_tok = str(cand.get("no_token") or "")
        if yes_tok in prefetched_books:
            score_yes, qual_yes, real_mid_yes = prefetched_books[yes_tok]
        else:
            score_yes, qual_yes, real_mid_yes = get_real_l2_score(
                session=s,
                token_id=yes_tok,
                max_spread_cents=cand["max_spread"],
            )
        score_no: float | None = None
        qual_no: float | None = None
        if no_tok:
            if no_tok in prefetched_books:
                score_no, qual_no, _ = prefetched_books[no_tok]
            else:
                score_no, qual_no, _ = get_real_l2_score(
                    session=s,
                    token_id=no_tok,
                    max_spread_cents=cand["max_spread"],
                )

        # The market's competing score is the qual in-band depth of BOTH token
        # books - the pool is divided against the pair, not against one leg.
        # Both readings are measurements: when either book could not be read,
        # or the pair scores nothing at all, the denominator is unmeasured and
        # the market is excluded instead of being priced off a floor.
        cand["competing_score_measured"] = (
            score_yes is not None
            and score_no is not None
            and real_mid_yes is not None
            and (score_yes + score_no) > 0.0
        )
        if not cand["competing_score_measured"]:
            cand["competing_score"] = None
            cand["real_mid"] = real_mid_yes
            cand["qualifying_shares"] = None
            cand["raw_daily_payout"] = None
            cand["real_daily_payout"] = None
            cand["daily_roi_pct"] = 0.0
            cand["monthly_roi_pct"] = 0.0
            cand["clears_floor"] = False
            return cand
        audited_comp_score, dedup_comp_score, qual_shares = compute_pair_competing_bounds(
            yes_token=yes_tok,
            no_token=no_tok or None,
            score_yes=float(score_yes),
            qual_yes=float(qual_yes or 0.0),
            score_no=float(score_no) if score_no is not None else None,
            qual_no=float(qual_no) if qual_no is not None else None,
            mid_yes=real_mid_yes,
        )
        comp_score = audited_comp_score

        cand["competing_score"] = comp_score
        cand["conservative_competing_score"] = dedup_comp_score
        cand["qualifying_shares"] = qual_shares
        # Touch depth for the exit gate's taker-flatten route: the
        # smaller best-bid level across both legs (a taker flight that
        # covers the position at the touch flattens in one RTT instead
        # of waiting on passive fills).
        _touch_sizes: list[float] = []
        for _tok in (yes_tok, no_tok):
            if not _tok:
                continue
            _levels = prefetched_levels.get(_tok) or state._cache_get_stale(
                state._BOOK_LEVELS_CACHE, str(_tok)
            )
            if _levels and _levels[0]:
                _touch_sizes.append(float(_levels[0][0][1]))
        if _touch_sizes:
            cand["level_size_shares"] = min(_touch_sizes)
        cand["real_mid"] = real_mid_yes
        cand["touch_spread_cents"] = prefetched_spreads.get(yes_tok)
        if cand["touch_spread_cents"] is None:
            cand["touch_spread_cents"] = state._cache_get_fresh(
                state._SPREAD_CACHE, yes_tok, state.SCANNER_CACHE_TTL_SECONDS
            )
        bid_info_yes = prefetched_bid_depths.get(yes_tok)
        if bid_info_yes is None:
            bid_info_yes = state._cache_get_fresh(
                state._BID_DEPTH_CACHE, yes_tok, state.SCANNER_CACHE_TTL_SECONDS
            )
        bid_info_no = prefetched_bid_depths.get(no_tok) if no_tok else None
        if no_tok and bid_info_no is None:
            bid_info_no = state._cache_get_fresh(
                state._BID_DEPTH_CACHE, no_tok, state.SCANNER_CACHE_TTL_SECONDS
            )
        bid_yes = float(bid_info_yes[0]) if bid_info_yes is not None else None
        lvls_yes = int(bid_info_yes[1]) if bid_info_yes is not None else None
        bid_no = float(bid_info_no[0]) if bid_info_no is not None else None
        lvls_no = int(bid_info_no[1]) if bid_info_no is not None else None
        if bid_yes is not None:
            cand["qual_bid_yes_shares"] = bid_yes
            cand["qual_bid_yes_levels"] = lvls_yes
        if bid_no is not None:
            cand["qual_bid_no_shares"] = bid_no
            cand["qual_bid_no_levels"] = lvls_no
        lvl_yes_early = prefetched_levels.get(yes_tok) or state._cache_get_stale(
            state._BOOK_LEVELS_CACHE, yes_tok
        )
        dust_shift_c = compute_dust_mid_shift_cents(
            yes_token=yes_tok,
            min_size=float(cand.get("min_size") or 0.0),
            levels=lvl_yes_early,
        )
        if dust_shift_c is not None:
            cand["dust_mid_shift_cents"] = round(dust_shift_c, 4)
        if (
            max_dust_mid_shift_ratio is not None
            and dust_shift_c is not None
            and float(cand.get("max_spread") or 0.0) > 0.0
            and dust_shift_c >= float(cand["max_spread"]) * float(max_dust_mid_shift_ratio)
        ):
            cand["clears_floor"] = False
            cand["ghost_book_rejected"] = True
            band_cents = float(cand["max_spread"])
            cand["dust_mid_shift_ratio"] = round(dust_shift_c / band_cents, 4)
            with state._TELEMETRY_LOCK:
                ghost_rejects["dust_mid_shift"] += 1
            # Documented policy (``_DUST_SHIFT_BAND_RATIO_POLICY``): a single
            # minimum-scoring lot must not move the mid out of the paying band.
            # Refusals are counted, not logged per market: with thousands of
            # ghost books per scan the per-market line drowns every other
            # signal, and the aggregate counter below states the total.
            return cand
        if (
            min_in_band_bid_ratio is not None
            and float(cand.get("min_size") or 0.0) > 0.0
            and bid_yes is not None
            and (not no_tok or bid_no is not None)
        ):
            required_bid = float(cand["min_size"]) * float(min_in_band_bid_ratio)
            if bid_yes < required_bid or (no_tok and (bid_no or 0.0) < required_bid):
                cand["clears_floor"] = False
                cand["ghost_book_rejected"] = True
                return cand
        if (
            min_in_band_bid_levels is not None
            and lvls_yes is not None
            and (not no_tok or lvls_no is not None)
        ):
            req_lvls = int(min_in_band_bid_levels)
            if lvls_yes < req_lvls or (no_tok and (lvls_no or 0) < req_lvls):
                cand["clears_floor"] = False
                cand["ghost_book_rejected"] = True
                return cand

        # The venue pays Q_min = min(Q_one, Q_two) to a two-sided maker, so one
        # side's raw score is the right payout numerator only when both legs
        # rest. A one-sided plan is paid 1/c of its raw score inside the
        # [0.10, 0.90] midpoint band and nothing outside it: scoring it with
        # the two-sided rule claimed 3x. The audited YES mid decides the band.
        our_score = float(cand["our_score"])
        if int(cand.get("quote_sides", 2)) < 2:
            our_score *= single_sided_score_fraction(real_mid_yes)
        cand["our_score"] = our_score

        total_score = comp_score + our_score
        if total_score <= 0 or cand["daily_pool"] <= 0:
            cand["competing_score"] = None
            cand["raw_daily_payout"] = None
            cand["real_daily_payout"] = None
            cand["daily_roi_pct"] = 0.0
            cand["monthly_roi_pct"] = 0.0
            cand["clears_floor"] = False
            return cand
        raw_payout = cand["daily_pool"] * (our_score / total_score)

        cand["raw_daily_payout"] = raw_payout
        cand["clears_floor"] = raw_payout > 0.0
        cand["real_daily_payout"] = raw_payout
        cand["daily_roi_pct"] = (cand["real_daily_payout"] / cand["capital_required"]) * 100.0
        cand["monthly_roi_pct"] = cand["daily_roi_pct"] * 30.0
        return cand

    scored: list[dict[str, Any]] = []
    ghost_rejects: Counter[str] = Counter()
    audit_started = time.monotonic()
    # Every candidate is audited. The pool-rate / minimum-lot "upper bound"
    # was measured to be invalid (5,598 of 8,235 audited markets exceeded it,
    # because capital per share is below 1 for sub-$1 legs), and the whole
    # audit costs ~9 s, so no cutoff is applied here. The only remaining
    # measured-budget stage is the /v2/trades flow pass below.
    futures = [state._SCAN_EXECUTOR.submit(audit_market, c) for c in candidates]
    wide_touch = 0
    for f in as_completed(futures):
        res = f.result()
        # Only markets whose denominator and mid were actually measured can be
        # ranked: an unmeasured one has no payout to rank and no price to quote.
        # The midpoint itself is NOT gated here: every book inside (0, 1) is
        # quotable on both legs, and the allocator prices the ones it can fund.
        if (
            res.get("competing_score") is not None
            and res.get("real_mid") is not None
            and not res.get("ghost_book_rejected")
        ):
            touch = res.get("touch_spread_cents")
            band = float(res["max_spread"])
            if touch is not None and band > 0.0:
                # Publish the measured width relative to the paying band so the
                # allocator's fill/markout pricing sees it. A wide touch is a
                # cost, not a reason to erase the market from the solve.
                res["touch_spread_ratio"] = round(float(touch) / band, 4)
                if (
                    max_touch_spread_ratio is not None
                    and res["touch_spread_ratio"] > float(max_touch_spread_ratio)
                ):
                    wide_touch += 1
            scored.append(res)
    if wide_touch:
        logger.info(
            f"{wide_touch} candidate(s) quote wider than {float(max_touch_spread_ratio or 0.0):.2f}x "
            "the paying band (measured touch published as touch_spread_ratio); retained for "
            "the allocator, whose marginal-yield price already charges the fill cost."
        )
    if ghost_rejects:
        logger.info(
            "Ghost-book refusals (published band unreachable at the venue's minimum lot): "
            + ", ".join(f"{k}={v}" for k, v in ghost_rejects.most_common())
        )
    _apply_event_competing_denominator(scored)
    stage_timings.append(("audit", time.monotonic() - audit_started))

    trades_started = time.monotonic()
    if scored and (
        use_live_microstructure
        or max_range_1h_cents is not None
        or max_range_24h_cents is not None
        or max_trades_per_min is not None
        or require_positive_net
    ):
        from polymarketbot.dataapi import DataAPIClient
        from polymarketbot.strategy.sizing import (
            SizingInputsUnmeasured,
            conservative_spread_summary,
            live_microstructure_summary,
            summarize_live_trades,
        )

        cutoff_1h = now - 3600.0
        cutoff_24h = now - 86_400.0
        maker_fee = _maker_fee_usd()
        calm_rejects: Counter[str] = Counter()
        from polymarketbot.live.store import query_sponsorship_cohort_markouts

        cohort_markouts = query_sponsorship_cohort_markouts(Path("data/live_trading.db"))
        # Shared thread-safe DataAPI client paced at ~27.7 req/s (<30 req/s /v2/trades
        # limit) over a 64-connection pool so workers overlap network RTT instead of
        # sleeping 350ms per request sequentially.
        da_client = DataAPIClient(min_interval_s=state.TRADES_MIN_INTERVAL_S)

        # --- Cold ranking and the live set ---------------------------------
        # Rank by cold-priced marginal yield: the allocator's own
        # ``_marginal_at_lot`` over the static fill side hydrate measured
        # (payout after competition, minus the cold fill loss), which is the
        # quantity the KKT water level equalises. Raw pool size ranks a big
        # toxic pool above a smaller clean one; this ranking does not.
        # Candidates the allocator cannot parse at this bankroll (no alpha,
        # lot above capital, unmeasured denominator) carry no cold yield and
        # rank below every parsed one: live-measuring them cannot change a
        # solve that refuses them by name.
        from polymarketbot.strategy.reward.allocator_candidates import (
            parse_candidates as _parse_for_cold_rank,
        )
        from polymarketbot.strategy.reward.waterfill import (
            _marginal_at_lot as _cold_marginal_at_lot,
        )

        _parsed_cold, _ = _parse_for_cold_rank(
            scored, float(bankroll_usd), log_summary=False
        )
        _cold_yield_by_cid = {
            str(m["cand"].get("condition_id") or ""): float(
                _cold_marginal_at_lot(m)
            )
            for m in _parsed_cold
        }
        for _cand in scored:
            _cand["cold_marginal_yield_usd_per_usd_per_day"] = _cold_yield_by_cid.get(
                str(_cand.get("condition_id") or "")
            )
        ranked_for_flow = sorted(
            scored,
            key=lambda x: (
                1,
                float(x["cold_marginal_yield_usd_per_usd_per_day"]),
            )
            if x.get("cold_marginal_yield_usd_per_usd_per_day") is not None
            else (0, 0.0),
            reverse=True,
        )
        _limit = (
            int(flow_candidate_limit)
            if flow_candidate_limit is not None and int(flow_candidate_limit) > 0
            else len(ranked_for_flow)
        )
        near_set = ranked_for_flow[:_limit]
        # Promotion: a market outside the near set whose cold yield reaches
        # the curve's water level can win capital the curve did not foresee
        # (books move between curve builds); measure it live too.
        promoted = [
            c
            for c in ranked_for_flow[_limit:]
            if flow_water_level is not None
            and c.get("cold_marginal_yield_usd_per_usd_per_day") is not None
            and float(c["cold_marginal_yield_usd_per_usd_per_day"])
            >= float(flow_water_level)
        ]
        live_set = near_set + promoted
        _live_ids = {id(c) for c in live_set}
        cold_tier = [c for c in scored if id(c) not in _live_ids]
        for _cand in cold_tier:
            _cand["trades_unmeasured"] = True
        # Derived durations, all from the live set at the measured pacing:
        # the cache TTL is floored at the full-set refresh time and at the
        # last measured scan duration, so a repeat scan inside one cadence
        # reuses windows instead of re-spending the rate ceiling.
        _per_market_s = state.TRADES_PAGES * state.TRADES_MIN_INTERVAL_S
        with state._TELEMETRY_LOCK:
            _last_scan_s = float(
                state.GLOBAL_SCANNER_TELEMETRY.last_scan_duration_s or 0.0
            )
        flow_ttl_s = max(len(live_set) * _per_market_s, _last_scan_s)
        if flow_ttl_s <= 0.0:
            flow_ttl_s = state.TRADES_CACHE_TTL_SECONDS
        _uncached_live = sum(
            1
            for c in live_set
            if state._cache_get_fresh(
                state._TRADES_CACHE, str(c.get("condition_id") or ""), flow_ttl_s
            )
            is None
        )
        derived_budget_s = _uncached_live * _per_market_s
        flow_started = time.monotonic()
        derived_deadline = flow_started + derived_budget_s
        _call_durations_s: list[float] = []
        _call_durations_lock = threading.Lock()
        logger.info(
            f"[SCANNER TRADES] live set {len(live_set)} (near {len(near_set)} "
            f"+ promoted {len(promoted)}), uncached {_uncached_live}, derived "
            f"budget {derived_budget_s:.1f}s ({state.TRADES_PAGES} pages x "
            f"{state.TRADES_MIN_INTERVAL_S}s pacing); {len(cold_tier)} cold-tier "
            f"candidate(s) priced from the static fill table"
        )

        def _evaluate_candidate_flow(
            cand: dict[str, Any],
        ) -> dict[str, Any] | None:
            cid = str(cand["condition_id"])
            rows = state._cache_get_fresh(state._TRADES_CACHE, cid, flow_ttl_s)
            if rows is None:
                # The live set is bounded by construction, so the derived
                # deadline (uncached x pages x pacing, plus the largest
                # window fetch actually observed this scan) is a guard
                # against pathological retries, not the sizing mechanism.
                # An explicit ``trades_budget_s`` is a hard deadline instead.
                if trades_budget_s is not None:
                    _exceeded = time.monotonic() >= flow_started + float(
                        trades_budget_s
                    )
                else:
                    with _call_durations_lock:
                        _allowance_s = max(_call_durations_s, default=0.0)
                    _exceeded = time.monotonic() >= derived_deadline + _allowance_s
                if _exceeded:
                    calm_rejects["trades_budget"] += 1
                    cand["trades_unmeasured"] = True
                    return cand
            if rows is None:
                _fetch_t0 = time.monotonic()
                try:
                    rows = da_client.trades(
                        condition=cid,
                        start=int(cutoff_24h),
                        max_pages=state.TRADES_PAGES,
                    )
                    with _call_durations_lock:
                        _call_durations_s.append(time.monotonic() - _fetch_t0)
                    state._cache_put(
                        state._TRADES_CACHE,
                        cid,
                        rows,
                        state._TRADES_CACHE_MAX_ENTRIES,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"1h range check skipped for {cid[:12]}: {exc}")
                    calm_rejects["trades_error"] += 1
                    # Unmeasured, not absent: keep the candidate with the fields
                    # that were measured (payout, competing score, touch) and let
                    # the allocator refuse what it cannot price. Dropping it here
                    # made the universe depend on one DataAPI hiccup.
                    cand["trades_unmeasured"] = True
                    return cand
            pxs_1h: list[float] = []
            pxs_24h: list[float] = []
            for row in rows:
                px = row.get("price")
                ts_raw = row.get("timestamp")
                if px is None or ts_raw is None:
                    continue
                ts_val = float(ts_raw)
                val = float(px)
                if str(row.get("outcome", "")).lower() == "no":
                    val = 1.0 - val
                if ts_val >= cutoff_24h:
                    pxs_24h.append(val)
                if ts_val >= cutoff_1h:
                    pxs_1h.append(val)
            rng_1h = (max(pxs_1h) - min(pxs_1h)) * 100.0 if len(pxs_1h) >= 2 else 0.0
            rng_24h = (max(pxs_24h) - min(pxs_24h)) * 100.0 if len(pxs_24h) >= 2 else 0.0
            trade_stats = summarize_live_trades(
                rows,
                now=now,
                fallback_size=float(cand.get("quote_size") or 20.0),
            )
            tpm_24h = float(trade_stats["trades_per_min"])
            cand["range_1h_cents"] = round(rng_1h, 2)
            cand["range_24h_cents"] = round(rng_24h, 2)
            cand["trades_per_min_24h"] = round(tpm_24h, 4)
            if max_range_1h_cents is not None and rng_1h > float(max_range_1h_cents):
                calm_rejects["range_1h"] += 1
                return None
            if max_range_24h_cents is not None and rng_24h > float(max_range_24h_cents):
                calm_rejects["range_24h"] += 1
                return None
            if max_trades_per_min is not None and tpm_24h > float(max_trades_per_min):
                calm_rejects["trades_per_min"] += 1
                return None

            tick_c = float(cand.get("tick_size") or 0.0) * 100.0
            yes_tok = str(cand["yes_token"])
            no_tok = str(cand.get("no_token") or "")
            lvl_yes = prefetched_levels.get(yes_tok) or state._cache_get_stale(
                state._BOOK_LEVELS_CACHE, yes_tok
            )
            lvl_no = (
                prefetched_levels.get(no_tok) or state._cache_get_stale(state._BOOK_LEVELS_CACHE, no_tok)
                if no_tok
                else None
            )
            taker_rate = float(cand.get("fee_rate_bps") or 0.0) / 10_000.0
            cons_comp_score = float(
                cand.get("conservative_competing_score") or cand["competing_score"]
            )
            spon_share = float(cand.get("sponsored_share") or 0.0)
            nat_rate = cand.get("native_daily_rate")
            by_cond_m = (cohort_markouts.get("by_condition") or {}).get(cid) or {}
            cohort_key = "sponsored" if spon_share > 0.0 else "native"
            cohort_m = cohort_markouts.get(cohort_key) or {}
            realized_m5 = (
                by_cond_m.get("avg_markout_5m")
                if by_cond_m.get("avg_markout_5m") is not None
                else cohort_m.get("avg_markout_5m")
            )
            cand["realized_cohort_markout_5m"] = realized_m5
            summary: dict[str, float | int | None] | None = None
            try:
                if maker_fee is not None and tick_c > 0.0 and lvl_yes is not None and lvl_no is not None:
                    summary = live_microstructure_summary(
                        yes_bids=lvl_yes[0],
                        yes_asks=lvl_yes[1],
                        no_bids=lvl_no[0],
                        no_asks=lvl_no[1],
                        trade_stats=trade_stats,
                        max_spread_cents=float(cand["max_spread"]),
                        tick_size_cents=tick_c,
                        daily_reward_pool=float(cand["daily_pool"]),
                        quote_size=float(cand["quote_size"]),
                        competing_score=cons_comp_score,
                        maker_fee_usd_per_share=float(maker_fee),
                        taker_fee_rate=taker_rate,
                        range_1h_cents=rng_1h,
                        range_24h_cents=rng_24h,
                        sponsored_share=spon_share,
                        native_daily_rate=None if nat_rate is None else float(nat_rate),
                        realized_markout_usd_per_share=realized_m5,
                    )
                elif maker_fee is not None and tick_c > 0.0:
                    fill_rows = _fill_policy(tick_c, float(cand["max_spread"]))
                    summary = conservative_spread_summary(
                        max_spread_cents=float(cand["max_spread"]),
                        tick_size_cents=tick_c,
                        daily_reward_pool=float(cand["daily_pool"]),
                        quote_size=float(cand["quote_size"]),
                        competing_score=cons_comp_score,
                        mid_price=float(cand["real_mid"]),
                        capital_usd=float(cand["capital_required"]),
                        maker_fee_usd_per_share=float(maker_fee),
                        trades_per_min=tpm_24h,
                        fill_rows=fill_rows,
                        range_1h_cents=rng_1h,
                        range_24h_cents=rng_24h,
                        condition_id=str(cand.get("condition_id") or ""),
                        category=cand.get("category"),
                        fee_rate_bps=cand.get("fee_rate_bps"),
                        rewards_min_size=float(cand.get("min_size") or 0.0) or None,
                    )
            except SizingInputsUnmeasured as exc:
                # Unpriceable at the scanner's lot is not a screen verdict: keep
                # the candidate flagged so the optimizer refuses it by name at
                # its own marginal size, instead of silently erasing it here.
                calm_rejects["fill_risk_unmeasured"] += 1
                cand["fill_unmeasured"] = True
                cand["fill_unmeasured_reason"] = str(exc)
                logger.info(
                    f"[SCANNER FILL UNMEASURED] {cid[:12]} kept for optimizer: {exc}"
                )
                return cand

            if summary is not None:
                effective_daily = float(summary["conservative_net_daily"])
                loss_day = max(0.0, float(summary.get("fill_risk_daily") or 0.0)) + max(
                    0.0, float(summary.get("fees_daily") or 0.0)
                )
                cap_usd = max(float(cand.get("capital_required") or 0.0), 1e-9)
                cand["conservative_net_daily"] = round(effective_daily, 2)
                cand["fill_risk_daily"] = round(float(summary["fill_risk_daily"]), 2)
                cand["opt_reward_daily"] = round(float(summary["reward_daily"]), 2)
                cand["opt_k_ticks"] = int(summary["k_ticks"])
                cand["live_spread_policy"] = dict(summary)
                # Wire measured live microstructure fill losses and stay fraction
                # directly into KKT/MILP/marginal scoring so EV = R(c)*stay - losses
                # runs across 100% of screened markets even where the static horizon
                # table has no matching (tick, band) cell.
                cand["fill_yield_usd_per_usd_per_day"] = -loss_day / cap_usd
                if cand.get("p_fill") is None or cand.get("stay_fraction") is None:
                    pol = _fill_policy(tick_c, float(cand["max_spread"])) if tick_c > 0.0 else None
                    horizon_s = float(getattr(pol, "horizon_s", None) or 60.0)
                    fills_day = max(0.0, float(summary.get("fills_per_day") or 0.0))
                    p_fill_live = 1.0 - math.exp(-fills_day * (horizon_s / 86_400.0))
                    cand["p_fill"] = p_fill_live
                    cand["stay_fraction"] = max(0.0, 1.0 - p_fill_live)
                    cand["fill_horizon_s"] = horizon_s
            else:
                # No spread summary at this lot (missing book levels/maker fee,
                # or every depth unpriceable): keep flagged for the optimizer,
                # which refuses it by name at its own marginal size. The gross
                # payout is NOT substituted - the candidate carries no fill
                # pricing, so the allocator cannot rank it as profitable.
                calm_rejects["fill_risk_unmeasured"] += 1
                cand["fill_unmeasured"] = True
                cand["fill_unmeasured_reason"] = (
                    "no conservative spread summary at scanner lot "
                    f"(maker_fee={maker_fee!r}, tick_c={tick_c:g})"
                )
                logger.info(
                    f"[SCANNER FILL UNMEASURED] {cid[:12]} kept for optimizer: "
                    f"{cand['fill_unmeasured_reason']}"
                )
                return cand

            fee_penalty = 1.5 if float(cand.get("fee_rate_bps") or 0) > 0 else 1.0
            effective_roi_pct = (effective_daily / max(float(cand["capital_required"]), 1e-6)) * 100.0
            # Expected fill, VPIN drift, and 1h jump overshoot losses are already
            # deducted inside conservative_net_daily (`effective_daily`).
            cand["risk_adjusted_score"] = effective_roi_pct / fee_penalty
            # A negative net at THIS quote is not a reason to erase the market
            # from the universe. That quote is the whole bankroll in one market
            # (a size no allocator deploys); the KKT solve prices every candidate
            # at its own marginal lot and refuses the ones whose marginal yield
            # is below the k-th shadow price. The measured net is published on
            # the candidate so the refusal happens there, at the real size.
            if require_positive_net and summary is not None and effective_daily <= 0.0:
                calm_rejects["neg_net_retained"] += 1
            return cand

        # Spend the /v2/trades budget only on the live set (near set plus
        # promotions, ranked by cold yield above). The bound is the set's
        # derived size, not a clock: every cold-tier candidate is still
        # published (flagged ``trades_unmeasured``) and priced by the static
        # fill table, so no market is dropped for speed.
        try:
            with ThreadPoolExecutor(max_workers=24, thread_name_prefix="vol-1h") as vol_pool:
                checked = list(vol_pool.map(_evaluate_candidate_flow, live_set))
        finally:
            try:
                da_client.session.close()
            except Exception:  # noqa: BLE001, S110 - best-effort cleanup
                pass
        if calm_rejects:
            logger.info(
                "Microstructure pass counters: "
                + ", ".join(f"{k}={v}" for k, v in calm_rejects.most_common())
            )
        _stage_s = time.monotonic() - flow_started
        logger.info(
            f"[SCANNER TRADES] stage finished in {_stage_s:.1f}s (derived "
            f"budget {derived_budget_s:.1f}s); "
            f"{calm_rejects['trades_budget']} live-set candidate(s) not reached "
            f"inside the deadline, {len(cold_tier)} cold-tier candidate(s) "
            "published trades_unmeasured=True and priced from the static fill "
            "table (error bound: that table's measured uncertainty)"
        )
        if calm_rejects["trades_budget"]:
            logger.warning(
                "[SCANNER TRADES BUDGET] the derived deadline was exceeded "
                "(retries or slow windows); the candidates above the deadline "
                "keep their cold pricing and are flagged trades_unmeasured - "
                "recheck the pacing constants if this persists"
            )
        # A transient measurement failure never removes a market: the candidate
        # keeps its accrued payout and unmeasured fill fields, and the allocator
        # refuses it if it cannot be priced. Dropping it here would make the
        # universe depend on a single DataAPI hiccup.
        scored = [c for c in checked if c is not None] + cold_tier
    stage_timings.append(("trades", time.monotonic() - trades_started))

    rank_started = time.monotonic()
    # Sort by risk-adjusted score (when active) or Daily ROI descending.
    # A candidate whose trade window went unmeasured carries accrual-only ROI by
    # construction (no fill cost was deducted), so it can never be compared
    # against a measured net score: measured candidates rank first, unmeasured
    # ones after them. Both remain in the list - the tier orders, it does not cut.
    scored.sort(
        key=lambda x: (
            0 if (x.get("trades_unmeasured") or x.get("fill_unmeasured")) else 1,
            x.get("risk_adjusted_score", x["daily_roi_pct"]),
            x["daily_roi_pct"],
            x["raw_daily_payout"],
        ),
        reverse=True,
    )

    final_candidates = scored[:limit_output]
    # Tightness frontier for the published set only: measured distance
    # tiers the KKT enrich collapses per candidate (2-D pricing). Pure
    # arithmetic over cached tables; an unreadable artifact disables
    # tiers for this scan, never the scan itself.
    try:
        from polymarketbot.strategy.reward.intensity_model import (
            load_market_intensity,
        )
        from polymarketbot.strategy.reward.tightness import build_tightness_tiers

        _intensity_rows = load_market_intensity()
        _tight_policy = _tightness_policy()
        _n_tiered = 0
        for _cand in final_candidates:
            _tiers = build_tightness_tiers(
                _cand,
                intensity_row=_intensity_rows.get(str(_cand.get("condition_id") or "")),
                policy=_tight_policy,
            )
            if _tiers:
                _cand["tightness_tiers"] = _tiers
                _n_tiered += 1
        logger.debug(
            f"tightness tiers emitted for {_n_tiered}/{len(final_candidates)} "
            "published candidates"
        )
    except Exception as exc:  # noqa: BLE001 - tiers must never abort a scan
        logger.warning(f"tightness tier emission skipped: {exc}")
    stage_timings.append(("rank", time.monotonic() - rank_started))
    total_elapsed = time.monotonic() - fetch_started
    stage_summary = " ".join(f"{name}={secs:.2f}s" for name, secs in stage_timings)
    slowest = max(stage_timings, key=lambda item: item[1]) if stage_timings else ("none", 0.0)
    age_field = f"{universe_age_s:.1f}s" if universe_age_s is not None else "n/a"
    logger.info(
        f"[SCANNER STAGE TIMING] {stage_summary} | total={total_elapsed:.2f}s "
        f"(slowest={slowest[0]} {slowest[1]:.2f}s) universe={universe_source} "
        f"age={age_field} pools={len(raw_markets)} fetch_s={universe_fetch_s:.2f} "
        f"published={len(final_candidates)}"
    )
    with state._TELEMETRY_LOCK:
        state.GLOBAL_SCANNER_TELEMETRY.last_stage_durations_s = {
            name: round(secs, 4) for name, secs in stage_timings
        }
        state.GLOBAL_SCANNER_TELEMETRY.last_scan_duration_s = round(total_elapsed, 4)
    # Store in 5-second TTL in-memory cache
    state._cache_put(state._SCANNER_CACHE, cache_key, final_candidates, state._SCANNER_CACHE_MAX_ENTRIES)
    with state._TELEMETRY_LOCK:
        state.GLOBAL_SCANNER_TELEMETRY.cached_candidates_count = len(final_candidates)
        state.GLOBAL_SCANNER_TELEMETRY.last_scan_timestamp = now

    return final_candidates


_UNIVERSE_FETCH_LOCK = threading.Lock()


def refresh_universe_census(fetch_budget_s: float | None = None) -> int | None:
    """Walk the reward endpoint once and persist the shared census.

    Run this from a long-lived refresher, never from the trading process: the
    full walk is ~10 minutes of paged network, longer than a scan interval, and
    a scan that pays it publishes nothing. Resumes a truncated walk from its
    stored cursor. ``fetch_budget_s=None`` (the default) walks to cursor
    exhaustion with no time cap - the venue's deep-page pace varies ~50x
    between walks (measured 54 s and 687 s for the same ~123k pools), so a
    cap only decides how many times the walk restarts; progress is instead
    persisted every 20 pages through the walk callback, so an interrupted
    walk resumes from its cursor. A finite budget truncates the same way.
    Returns the persisted pool count, or ``None`` when the endpoint could
    not be read or another walk is already in progress.
    """
    if not _UNIVERSE_FETCH_LOCK.acquire(blocking=False):
        logger.info("[SCANNER UNIVERSE REFRESH] a walk is already in progress; skipping")
        return None
    try:
        session = state._get_scanner_session()
        url = f"{state.CLOB_REST_URL}/rewards/markets/multi"
        partial = _read_partial_universe()
        seed_markets, seed_cursor = partial if partial is not None else (None, None)
        from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            TimeElapsedColumn(),
            disable=not sys.stderr.isatty(),
        ) as progress:
            task = progress.add_task("reward universe walk", total=None)

            def _on_walk_progress(
                pages_done: int,
                walked: list[dict[str, Any]],
                cursor_now: str | None,
                elapsed_s: float,
                measured_now: bool,
            ) -> None:
                progress.update(
                    task,
                    description=(
                        f"reward universe walk: {pages_done} page(s), "
                        f"{len(walked)} pools"
                    ),
                )
                # Persist partial progress at the same cadence the walk logs
                # it, so killing an uncapped walk loses at most the pages
                # since the last callback instead of the whole walk. A stub
                # session's rows never reach the shared census.
                if measured_now:
                    _write_universe_disk(
                        fetched_at=time.time(),
                        pages=pages_done,
                        fetch_s=elapsed_s,
                        truncation=("in_progress", cursor_now),
                        markets=list(walked),
                    )

            fetched = _fetch_reward_universe(
                session,
                url,
                fetch_budget_s,
                time.time(),
                seed_markets,
                seed_cursor,
                on_progress=_on_walk_progress,
            )
        if fetched is None:
            return None
        markets, pages, fetch_s, truncation, measured = fetched
        if not measured:
            logger.error("[SCANNER UNIVERSE REFRESH] the session returned no real HTTP response")
            return None
        if truncation is not None:
            logger.warning(
                f"[SCANNER UNIVERSE REFRESH] budget hit after {pages} page(s) / "
                f"{len(markets)} pools; progress saved for the next walk"
            )
        _write_universe_disk(
            fetched_at=time.time(),
            pages=pages,
            fetch_s=fetch_s,
            truncation=truncation,
            markets=markets,
        )
        return len(markets)
    finally:
        _UNIVERSE_FETCH_LOCK.release()
