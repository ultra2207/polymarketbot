"""Venue-measured inputs: the published price tick and the live L2 book score."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import requests

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.scoring import quadratic_order_score

from . import state
from .payload import _coerce_float

logger = get_logger("rewards_scanner")


def fetch_tick_size(
    session: requests.Session, token_id: str, timeout: float = 6.0
) -> float | None:
    """The venue's published price tick for one token, or ``None``.

    Source: ``GET /tick-size?token_id=...`` -> ``minimum_tick_size``. The CLOB
    reward-campaign rows carry no tick, and the tick is the grid the quote
    distance (and therefore ``alpha``) is measured on, so it must be read from
    the venue. ``None`` means unmeasured; callers refuse the market instead of
    assuming a tick.
    """
    cached = state._cache_get_fresh(state._TICK_CACHE, token_id, 300.0)
    if cached is not None:
        return cached
    try:
        response = session.get(
            f"{state.CLOB_REST_URL}/tick-size",
            params={"token_id": token_id},
            timeout=timeout,
        )
        if response.status_code != 200:
            logger.debug(f"tick-size HTTP {response.status_code} for {str(token_id)[:14]}")
            return None
        tick = _coerce_float(response.json().get("minimum_tick_size"))
    except Exception as exc:  # noqa: BLE001 - an unread tick is missing data
        logger.debug(f"tick-size fetch failed for {str(token_id)[:14]}: {exc}")
        return None
    if tick is None or tick <= 0.0:
        return None
    state._cache_put(state._TICK_CACHE, token_id, tick, state._BOOK_CACHE_MAX_ENTRIES)
    return tick


def fetch_book_spread_cents(
    session: requests.Session, token_id: str, timeout: float = 4.0
) -> float | None:
    """The venue's live bid-ask spread for one token, in cents, or ``None``.

    A maker captures the half-spread it actually quotes into, so the spread has
    to be read from the live book rather than assumed from the tick grid. A
    one-sided, crossed or unreadable book returns ``None`` (unmeasured); callers
    refuse the market instead of substituting a half-tick.
    """
    cached = state._cache_get_fresh(
        state._SPREAD_CACHE, token_id, state.SCANNER_CACHE_TTL_SECONDS
    )
    if cached is not None:
        return cached
    try:
        response = session.get(
            f"{state.CLOB_REST_URL}/book",
            params={"token_id": token_id},
            timeout=timeout,
        )
        if response.status_code != 200:
            logger.debug(f"book HTTP {response.status_code} for {str(token_id)[:14]}")
            return None
        data = response.json()
        bids = data.get("bids") or []
        asks = data.get("asks") or []
        if not bids or not asks:
            return None
        best_bid = max(float(b.get("price", 0.0)) for b in bids)
        best_ask = min(float(a.get("price", 1.0)) for a in asks)
        if best_bid >= best_ask:
            return None
        spread_cents = (best_ask - best_bid) * 100.0
    except Exception as exc:  # noqa: BLE001 - an unread book is missing data
        logger.debug(f"book spread fetch failed for {str(token_id)[:14]}: {exc}")
        return None
    if spread_cents <= 0.0:
        return None
    state._cache_put(
        state._SPREAD_CACHE, token_id, spread_cents, state._BOOK_CACHE_MAX_ENTRIES
    )
    return spread_cents


def _score_book_payload(
    data: dict[str, Any],
    token_id: str,
    max_spread_cents: float,
) -> tuple[float | None, float | None, float | None]:
    """Score one parsed CLOB ``/book`` dict and populate spread/tick caches."""
    tick_val = _coerce_float(data.get("tick_size"))
    if tick_val is not None and tick_val > 0.0:
        state._cache_put(state._TICK_CACHE, token_id, tick_val, state._BOOK_CACHE_MAX_ENTRIES)
    bids = data.get("bids") or []
    asks = data.get("asks") or []
    if not bids and not asks:
        return None, None, None
    best_bid = max(float(b.get("price", 0.0)) for b in bids) if bids else None
    best_ask = min(float(a.get("price", 1.0)) for a in asks) if asks else None
    if (
        bids
        and asks
        and best_bid is not None
        and best_ask is not None
        and best_bid >= best_ask
    ):
        logger.debug(
            f"[L2 BOOK CROSSED] bid {best_bid} >= ask {best_ask} for "
            f"{str(token_id)[:14]}; refusing to score"
        )
        return None, None, None
    if best_bid is None or best_ask is None or not 0.0 < best_bid < best_ask < 1.0:
        return None, None, None
    mid = (best_bid + best_ask) / 2.0
    state._cache_put(
        state._SPREAD_CACHE,
        token_id,
        (best_ask - best_bid) * 100.0,
        state._BOOK_CACHE_MAX_ENTRIES,
    )

    bids_sorted = sorted(
        [(float(b.get("price", 0.0)), float(b.get("size", 0.0))) for b in bids if float(b.get("size", 0.0)) > 0.0],
        reverse=True,
    )
    asks_sorted = sorted(
        [(float(a.get("price", 0.0)), float(a.get("size", 0.0))) for a in asks if float(a.get("size", 0.0)) > 0.0]
    )
    bid_score = 0.0
    ask_score = 0.0
    qual_bid_shares = 0.0
    qual_ask_shares = 0.0
    qual_bid_prices: set[float] = set()
    for p, sz in bids_sorted:
        spread_c = (mid - p) * 100.0
        if 0.0 <= spread_c <= max_spread_cents:
            bid_score += quadratic_order_score(max_spread_cents, spread_c, sz)
            qual_bid_shares += sz
            qual_bid_prices.add(round(p, 6))
    for p, sz in asks_sorted:
        spread_c = (p - mid) * 100.0
        if 0.0 <= spread_c <= max_spread_cents:
            ask_score += quadratic_order_score(max_spread_cents, spread_c, sz)
            qual_ask_shares += sz
    comp_score = bid_score + ask_score
    total_qual_shares = qual_bid_shares + qual_ask_shares
    res = (comp_score, total_qual_shares, mid)
    state._cache_put(state._BOOK_CACHE, token_id, res, state._BOOK_CACHE_MAX_ENTRIES)
    state._cache_put(
        state._SIDE_SCORE_CACHE,
        token_id,
        (bid_score, ask_score, qual_bid_shares, qual_ask_shares, mid),
        state._BOOK_CACHE_MAX_ENTRIES,
    )
    state._cache_put(
        state._BID_DEPTH_CACHE,
        token_id,
        (qual_bid_shares, len(qual_bid_prices)),
        state._BOOK_CACHE_MAX_ENTRIES,
    )
    state._cache_put(
        state._BOOK_LEVELS_CACHE,
        token_id,
        (bids_sorted[:20], asks_sorted[:20]),
        state._BOOK_CACHE_MAX_ENTRIES,
    )
    return res


# Set by the live runner to the feed's maintained-book accessor. The scanner
# then prices every subscribed token from the websocket book it already holds
# instead of re-pulling the same L2 snapshots over REST every scan. A token
# without a fresh cached book falls through to the REST batch below.
_LIVE_BOOK_SOURCE = None


def set_live_book_source(source) -> None:
    """Install the feed's maintained-book reader (read-only; no subscription).

    The scanner asks for books on the whole screened universe (~17k tokens in
    one scan). One websocket connection cannot carry that many subscriptions
    (the venue drops on keepalive timeouts), so the scanner never subscribes:
    it reads whatever the supervisors already maintain and RESTs the rest.
    """
    global _LIVE_BOOK_SOURCE
    _LIVE_BOOK_SOURCE = source


def _feed_book_payload(token_id: str, book) -> dict[str, Any] | None:
    bids = getattr(book, "bids", None)
    asks = getattr(book, "asks", None)
    if not isinstance(bids, dict) or not isinstance(asks, dict):
        return None
    if not bids or not asks:
        return None
    return {
        "asset_id": token_id,
        "tick_size": float(getattr(book, "tick_size", 0.0) or 0.0),
        "bids": [{"price": p, "size": s} for p, s in bids.items()],
        "asks": [{"price": p, "size": s} for p, s in asks.items()],
    }


def prefetch_books_into_cache(
    tokens_and_spreads: list[tuple[str, float]],
    *,
    chunk_size: int = 100,
    timeout: float = 15.0,
    out_books: dict[str, tuple[float | None, float | None, float | None]] | None = None,
    out_ticks: dict[str, float] | None = None,
    out_spreads: dict[str, float] | None = None,
    out_bid_depths: dict[str, tuple[float, int]] | None = None,
    out_levels: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] | None = None,
) -> int:
    """Batch-fetch CLOB books via ``POST /books`` and warm tick/spread/L2 caches."""
    spread_by_tok: dict[str, float] = {}
    for tok, spr in tokens_and_spreads:
        if tok and spr > 0.0:
            spread_by_tok[str(tok)] = float(spr)
    all_tokens = list(spread_by_tok.keys())
    if not all_tokens:
        return 0
    from_feed = 0
    if _LIVE_BOOK_SOURCE is not None:
        for tid in list(all_tokens):
            try:
                book = _LIVE_BOOK_SOURCE(tid)
            except Exception:  # noqa: BLE001 - a bad cache read is a REST fallback, not a failure
                book = None
            payload = _feed_book_payload(tid, book) if book is not None else None
            if payload is None:
                continue
            res = _score_book_payload(payload, tid, spread_by_tok[tid])
            if out_books is not None:
                out_books[tid] = res
            if res[0] is not None:
                from_feed += 1
                if out_ticks is not None:
                    tick_val = _coerce_float(payload.get("tick_size"))
                    if tick_val is not None and tick_val > 0.0:
                        out_ticks[tid] = tick_val
                if out_spreads is not None:
                    spr_c = state._cache_get_stale(state._SPREAD_CACHE, tid)
                    if spr_c is not None:
                        out_spreads[tid] = float(spr_c)
                if out_bid_depths is not None:
                    bid_info = state._cache_get_stale(state._BID_DEPTH_CACHE, tid)
                    if bid_info is not None:
                        out_bid_depths[tid] = bid_info
                if out_levels is not None:
                    levels = state._cache_get_stale(state._BOOK_LEVELS_CACHE, tid)
                    if levels is not None:
                        out_levels[tid] = levels
    tokens_for_rest = [t for t in all_tokens if (out_books or {}).get(t) is None]
    logger.info(
        f"[SCANNER BOOKS] {from_feed} token book(s) priced from the live WS cache; "
        f"{len(tokens_for_rest)} need the REST batch "
        f"(provider={'on' if _LIVE_BOOK_SOURCE is not None else 'off'})"
    )
    spread_by_tok = {t: spread_by_tok[t] for t in tokens_for_rest}
    all_tokens = tokens_for_rest
    chunks = [all_tokens[i : i + chunk_size] for i in range(0, len(all_tokens), chunk_size)]

    def _fetch_chunk(chunk: list[str]) -> tuple[list[str], bool, list[dict[str, Any]]]:
        sess = state._get_scanner_session()
        try:
            resp = sess.post(
                f"{state.CLOB_REST_URL}/books",
                json=[{"token_id": tid} for tid in chunk],
                timeout=timeout,
            )
        except Exception:  # noqa: BLE001 - fall back to per-token queries
            return chunk, False, []
        if resp.status_code != 200:
            return chunk, False, []
        body = resp.json()
        return chunk, True, [b for b in body if isinstance(b, dict)] if isinstance(body, list) else []

    populated = 0
    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="books-batch") as pool:
        for chunk, ok, book_list in pool.map(_fetch_chunk, chunks):
            if ok and out_books is not None:
                for tid in chunk:
                    out_books[tid] = (None, None, None)
            for bk in book_list:
                tid = str(bk.get("asset_id") or "")
                spr = spread_by_tok.get(tid)
                if tid and spr is not None:
                    if out_ticks is not None:
                        tick_val = _coerce_float(bk.get("tick_size"))
                        if tick_val is not None and tick_val > 0.0:
                            out_ticks[tid] = tick_val
                    res = _score_book_payload(bk, tid, spr)
                    if out_books is not None:
                        out_books[tid] = res
                    if res[0] is not None:
                        populated += 1
                        if out_spreads is not None:
                            spr_c = state._cache_get_stale(state._SPREAD_CACHE, tid)
                            if spr_c is not None:
                                out_spreads[tid] = float(spr_c)
                        if out_bid_depths is not None:
                            bid_info = state._cache_get_stale(state._BID_DEPTH_CACHE, tid)
                            if isinstance(bid_info, tuple) and len(bid_info) == 2:
                                out_bid_depths[tid] = (float(bid_info[0]), int(bid_info[1]))
                        if out_levels is not None:
                            lvl_info = state._cache_get_stale(state._BOOK_LEVELS_CACHE, tid)
                            if isinstance(lvl_info, tuple) and len(lvl_info) == 2:
                                out_levels[tid] = lvl_info
    return populated


def get_real_l2_score(
    session: requests.Session,
    token_id: str,
    max_spread_cents: float,
    timeout: float = 4.0,
) -> tuple[float | None, float | None, float | None]:
    """Measure the venue's in-band competing score from the live L2 book.

    Returns ``(competing_score, total_qualifying_shares, mid)``, each
    ``Optional``. Every failure path - invalid spread, rate limit, non-200,
    empty book, crossed or one-sided book, network error - returns
    ``(None, None, None)``: it used to return ``(0.0, 0.0, 0.50)``, telling every
    caller that a market it could not read had a 0.50 midpoint and no
    competition, and a zero denominator then paid the whole pool. An unmeasured
    book is missing data and the caller must refuse the market.
    """
    unknown: tuple[None, None, None] = (None, None, None)
    now = time.time()
    # Check 5-second in-memory book cache
    cached_res = state._cache_get_fresh(state._BOOK_CACHE, token_id, state.SCANNER_CACHE_TTL_SECONDS)
    if cached_res is not None:
        return cached_res

    effective_spread = _coerce_float(max_spread_cents)
    if effective_spread is None or effective_spread <= 0.0:
        logger.debug(
            f"[L2 BOOK INVALID SPREAD] Refusing to score {str(token_id)[:14]} "
            f"with max_spread_cents={max_spread_cents!r}"
        )
        return unknown
    max_spread_cents = effective_spread

    with state._TELEMETRY_LOCK:
        state.GLOBAL_SCANNER_TELEMETRY.total_book_queries += 1
    url = f"{state.CLOB_REST_URL}/book"
    try:
        r = session.get(url, params={"token_id": token_id}, timeout=timeout)
        if r.status_code == 429:
            with state._TELEMETRY_LOCK:
                state.GLOBAL_SCANNER_TELEMETRY.http_429_errors += 1
                state.GLOBAL_SCANNER_TELEMETRY.last_error_time = now
                state.GLOBAL_SCANNER_TELEMETRY.last_error_message = (
                    f"HTTP 429 Too Many Requests on /book for token {token_id[:14]}"
                )
            logger.warning(f"[L2 BOOK 429 RATE LIMIT] Rate limited on /book for token {token_id[:14]}")
            stale = state._cache_get_stale(state._BOOK_CACHE, token_id)
            if stale is not None:
                return stale
            return unknown
        elif r.status_code != 200:
            return unknown

        data = r.json()
        res = _score_book_payload(data, token_id, max_spread_cents)
        if res[0] is None:
            stale = state._cache_get_stale(state._BOOK_CACHE, token_id)
            if stale is not None:
                return stale
        return res
    except requests.exceptions.RequestException as e:
        with state._TELEMETRY_LOCK:
            state.GLOBAL_SCANNER_TELEMETRY.network_errors += 1
            state.GLOBAL_SCANNER_TELEMETRY.last_error_time = now
            state.GLOBAL_SCANNER_TELEMETRY.last_error_message = (
                f"Network error on /book for {token_id[:14]}: {e}"
            )
        logger.debug(f"Network error fetching order book for {token_id[:14]}: {e}")
        stale = state._cache_get_stale(state._BOOK_CACHE, token_id)
        if stale is not None:
            return stale
        return unknown
    except (ValueError, KeyError, TypeError) as e:
        logger.debug(f"Error fetching order book for {token_id[:14]}: {e}")
        return unknown


def compute_pair_competing_bounds(
    *,
    yes_token: str,
    no_token: str | None,
    score_yes: float,
    qual_yes: float,
    score_no: float | None,
    qual_no: float | None,
    mid_yes: float | None = None,
    single_sided_c: float = 3.0,
) -> tuple[float, float, float]:
    """Return ``(effective_upper_score, dedup_total_score, unique_shares)``.

    Polymarket mirrors resting YES bids onto NO asks and NO bids onto YES asks,
    so summing both ``/book`` payloads counts every resting order twice. Taking
    ``q_one = max(yes_bids, no_asks)`` and ``q_two = max(no_bids, yes_asks)``
    removes the CLOB mirror duplicate.

    - ``effective_upper_score`` applies ``min(q_one, q_two) + abs(q_one - q_two) / c``
      (when single-sided makers dominate an asymmetric book this assumes excess
      competing flow contributes only ``1/c`` to ``sum_m Q_min(m)``).
    - ``dedup_total_score`` is ``q_one + q_two``, the unshrunk deduplicated
      competing score sum (matching paired competition / observed epoch denominators).
    """
    side_y = state._cache_get_stale(state._SIDE_SCORE_CACHE, str(yes_token))
    side_n = (
        state._cache_get_stale(state._SIDE_SCORE_CACHE, str(no_token))
        if no_token
        else None
    )
    y_matches = (
        side_y is not None
        and abs((float(side_y[0]) + float(side_y[1])) - float(score_yes)) <= 1e-6
    )
    n_matches = (
        side_n is not None
        and score_no is not None
        and abs((float(side_n[0]) + float(side_n[1])) - float(score_no)) <= 1e-6
    )
    if not y_matches or (no_token and not n_matches):
        fallback_score = float(score_yes) + float(score_no or 0.0)
        return fallback_score, fallback_score, float(qual_yes) + float(qual_no or 0.0)

    assert side_y is not None
    if side_n is not None:
        q_one = max(float(side_y[0]), float(side_n[1]))
        q_two = max(float(side_n[0]), float(side_y[1]))
        sh_one = max(float(side_y[2]), float(side_n[3]))
        sh_two = max(float(side_n[2]), float(side_y[3]))
    else:
        q_one = float(side_y[0])
        q_two = float(side_y[1])
        sh_one = float(side_y[2])
        sh_two = float(side_y[3])

    unique_shares = sh_one + sh_two
    dedup_total_score = q_one + q_two
    mid = float(mid_yes if mid_yes is not None else side_y[4])
    from polymarketbot.strategy.reward.scoring import effective_pair_denominator

    eff_score = effective_pair_denominator(
        q_one,
        q_two,
        mid,
        single_sided_c=float(single_sided_c),
    )
    return float(eff_score), float(dedup_total_score), float(unique_shares)


def compute_pair_competing_score(
    *,
    yes_token: str,
    no_token: str | None,
    score_yes: float,
    qual_yes: float,
    score_no: float | None,
    qual_no: float | None,
    mid_yes: float | None = None,
    single_sided_c: float = 3.0,
) -> tuple[float, float]:
    """Deduplicate mirrored YES/NO CLOB books and return ``(eff_score, unique_shares)``."""
    eff_score, _dedup_total_score, unique_shares = compute_pair_competing_bounds(
        yes_token=yes_token,
        no_token=no_token,
        score_yes=score_yes,
        qual_yes=qual_yes,
        score_no=score_no,
        qual_no=qual_no,
        mid_yes=mid_yes,
        single_sided_c=single_sided_c,
    )
    return float(eff_score), float(unique_shares)


def compute_dust_mid_shift_cents(
    *,
    yes_token: str,
    min_size: float,
    levels: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None = None,
) -> float | None:
    """Measure midpoint shift (cents) when stripping sub-``min_size`` touch dust.

    Returns ``None`` if L2 levels are unavailable, or ``0.0`` when touch levels
    are already backed by ``>= min_size`` cumulative depth (or when total depth
    on a thin side is cleanly below ``min_size`` without a deeper cliff).
    """
    book = levels if levels is not None else state._cache_get_stale(state._BOOK_LEVELS_CACHE, str(yes_token))
    if book is None:
        return None
    bids, asks = book
    if not bids or not asks:
        return None
    raw_bid = float(bids[0][0])
    raw_ask = float(asks[0][0])
    if raw_bid <= 0.0 or raw_ask <= raw_bid or raw_ask >= 1.0:
        return None
    raw_mid = (raw_bid + raw_ask) / 2.0

    req = float(min_size or 0.0)
    if req <= 0.0:
        return 0.0

    def _qual_px(side_levels: list[tuple[float, float]], fallback: float) -> float:
        cum = 0.0
        for px, sz in side_levels:
            cum += float(sz)
            if cum >= req - 1e-9:
                return float(px)
        return fallback

    qual_bid = _qual_px(bids, raw_bid)
    qual_ask = _qual_px(asks, raw_ask)
    qual_mid = (qual_bid + qual_ask) / 2.0
    return abs(raw_mid - qual_mid) * 100.0


def estimate_pair_bid_queue_exposure(
    *,
    yes_token: str | None,
    no_token: str | None,
    mid_yes: float,
    spread_cents: float,
    quote_size: float,
    tick_size: float,
) -> tuple[float | None, float | None]:
    """Measure resting queue shield ``(queue_ratio, level_size_shares)`` for a quoted bid pair.

    Reads the cached L2 ladder from ``_BOOK_LEVELS_CACHE`` populated by
    ``get_real_l2_score`` / ``prefetch_books_into_cache`` without extra HTTP calls,
    returning the leg with the smallest ``queue_ratio`` (most fill-exposed leg) or
    ``(None, None)`` when ladders are unavailable.
    """
    if quote_size <= 0.0 or tick_size <= 0.0 or not (0.0 < mid_yes < 1.0):
        return None, None
    tick = float(tick_size)
    half_tick = 0.5 * tick
    sz_q = float(quote_size)
    samples: list[tuple[float, float]] = []
    for tok, m_leg in ((yes_token, float(mid_yes)), (no_token, 1.0 - float(mid_yes))):
        if not tok or not (0.0 < m_leg < 1.0):
            continue
        book = state._cache_get_stale(state._BOOK_LEVELS_CACHE, str(tok))
        if not isinstance(book, tuple) or len(book) != 2:
            continue
        bids, _asks = book
        if not bids:
            continue
        target_bid = round((m_leg - float(spread_cents) / 100.0) / tick) * tick
        if not (0.0 < target_bid < 1.0):
            continue
        ahead_better = sum(
            float(sz) for p, sz in bids if float(p) > target_bid + half_tick and float(sz) > 0.0
        )
        same_level = sum(
            float(sz) for p, sz in bids if abs(float(p) - target_bid) <= half_tick and float(sz) > 0.0
        )
        total_ahead = ahead_better + same_level
        level_size = max(sz_q, same_level + sz_q)
        denom = max(sz_q, total_ahead + sz_q)
        samples.append((min(1.0, total_ahead / denom), level_size))
    if not samples:
        return None, None
    return min(samples, key=lambda x: x[0])
