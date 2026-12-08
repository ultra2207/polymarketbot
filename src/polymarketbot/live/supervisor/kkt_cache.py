"""Continuous cached KKT portfolio book, fast L2 micro-validation, and HTTP pooling.

Implements a decoupled Control Plane / Data Plane split for multi-market operation:
- Control plane continuously solves the full-universe KKT allocation in the background,
  maintaining a cached optimal book (global shadow price lambda, active allocations,
  and a ranked waitlist of viable marginal candidates).
- Data / execution plane pops replacement candidates from the cache upon slot drain,
  performs a targeted fast L2 micro-validation on those few markets (~100ms), and
  deploys asynchronously without stalling on full-universe scans.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import requests

from polymarketbot.logs import get_logger
from polymarketbot.net import configure_http_pool
from polymarketbot.strategy.reward.allocator_candidates import (
    activation_lot_capital,
    parse_candidates,
)
from polymarketbot.strategy.reward.marginal import _fill_side_of, marginal_total_yield

log = get_logger("real_money_trader")

DEFAULT_WAITLIST_CATALYST_LIMIT = 60
DEFAULT_KKT_CACHE_REFRESH_INTERVAL_S = 30.0
DEFAULT_COMPETING_DRIFT_RATIO = 2.5


def create_pooled_http_session(pool_size: int = 64) -> requests.Session:
    """Create a thread-safe pooled HTTP session sized for multi-market concurrency."""
    return configure_http_pool(requests.Session(), pool_size=pool_size)


@dataclass(frozen=True)
class CachedKktBook:
    """Immutable snapshot of a global KKT portfolio solve."""

    solved_ts: float
    budget_usd: float
    shadow_lambda: float
    allocations_by_cid: dict[str, dict[str, Any]]
    ranked_waitlist: list[dict[str, Any]]
    candidates_by_cid: dict[str, dict[str, Any]]
    version: int


@dataclass
class ContinuousKktCache:
    """Thread-safe container holding the continuously refreshed global KKT book."""

    latest: CachedKktBook | None = None
    _invalidated_until: dict[str, float] = field(default_factory=dict)
    _version: int = 0
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def invalidate_candidate(self, condition_id: str, ttl_s: float = 60.0, now: float | None = None) -> None:
        """Temporarily suppress a stale/drifted cached waitlist entry until next refresh."""
        ts = float(now if now is not None else time.time())
        cid = str(condition_id or "")
        if not cid:
            return
        with self._lock:
            self._invalidated_until[cid] = ts + max(5.0, float(ttl_s))

    def snapshot(self) -> CachedKktBook | None:
        with self._lock:
            return self.latest

    def update_from_solve(
        self,
        *,
        budget_usd: float,
        plans: Sequence[dict[str, Any]],
        enriched_candidates: Sequence[dict[str, Any]],
        active_cids: set[str] | None = None,
        now: float | None = None,
    ) -> CachedKktBook:
        """Publish a newly solved global KKT book + ranked waitlist."""
        ts = float(now if now is not None else time.time())
        active_set = set(active_cids or ())
        allocs_by_cid: dict[str, dict[str, Any]] = {}
        shadow_lambda = 0.0
        positive_marginals: list[float] = []

        for plan in plans:
            cid = str(plan.get("condition_id") or "")
            if not cid:
                continue
            alloc = plan.get("allocation")
            cand = plan.get("candidate") or {}
            cap = float(plan.get("allocated_capital_usd") or 0.0)
            allocs_by_cid[cid] = {
                "condition_id": cid,
                "allocated_capital_usd": cap,
                "expected_net_daily": float(plan.get("expected_net_daily") or 0.0),
                "candidate": cand,
                "allocation": alloc,
            }
            p_val = cand.get("daily_pool")
            d_val = cand.get("competing_score")
            if p_val and d_val and alloc is not None:
                parsed, _ = parse_candidates([cand], max(1.0, float(budget_usd)), floor_target=0.0)
                if parsed:
                    m = parsed[0]
                    stay, fill = _fill_side_of(m)
                    mu = marginal_total_yield(cap, m["P"], m["D"], m["alpha"], stay, fill)
                    if math.isfinite(mu) and mu > 0.0:
                        positive_marginals.append(mu)

        if positive_marginals:
            shadow_lambda = min(positive_marginals)

        cands_by_cid: dict[str, dict[str, Any]] = {}
        waitlist: list[dict[str, Any]] = []
        # Score remaining viable candidates by unconstrained marginal yield at their entry lot
        parsed_all, _ = parse_candidates(
            list(enriched_candidates), max(1.0, float(budget_usd)), floor_target=0.0
        )
        for m in parsed_all:
            cand = dict(m["cand"])
            cid = str(cand.get("condition_id") or "")
            if not cid:
                continue
            stay, fill = _fill_side_of(m)
            mu_entry = marginal_total_yield(m["c_min"], m["P"], m["D"], m["alpha"], stay, fill)
            cands_by_cid[cid] = cand
            if cid in active_set or cid in allocs_by_cid:
                continue
            if not math.isfinite(mu_entry) or mu_entry <= 0.0:
                continue
            lot_cap = activation_lot_capital(cand) or m["c_min"]
            waitlist.append(
                {
                    "condition_id": cid,
                    "question": str(cand.get("question") or cid),
                    "marginal_yield": float(mu_entry),
                    "lot_capital_usd": float(lot_cap),
                    "competing_score": float(m["D"]),
                    "real_mid": float(m["mid"]),
                    "max_spread": float(cand.get("max_spread") or 0.0),
                    "min_size": float(cand.get("min_size") or 0.0),
                    "daily_pool": float(m["P"]),
                    "solved_ts": ts,
                    "candidate": cand,
                }
            )

        waitlist.sort(key=lambda item: item["marginal_yield"], reverse=True)
        with self._lock:
            self._version += 1
            # Prune expired invalidations on full rebuild
            self._invalidated_until = {
                cid: exp for cid, exp in self._invalidated_until.items() if exp > ts and cid not in cands_by_cid
            }
            book = CachedKktBook(
                solved_ts=ts,
                budget_usd=float(budget_usd),
                shadow_lambda=float(shadow_lambda),
                allocations_by_cid=allocs_by_cid,
                ranked_waitlist=waitlist,
                candidates_by_cid=cands_by_cid,
                version=self._version,
            )
            self.latest = book
            return book

    def get_waitlist_candidates(
        self,
        *,
        excluded_conditions: set[str] | None = None,
        cooldown_conditions: set[str] | None = None,
        active_conditions: set[str] | None = None,
        max_budget_usd: float | None = None,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return live-eligible cached waitlist candidates ranked by marginal yield."""
        ts = float(now if now is not None else time.time())
        blocked = set(excluded_conditions or ()) | set(cooldown_conditions or ()) | set(active_conditions or ())
        with self._lock:
            book = self.latest
            if book is None:
                return []
            out: list[dict[str, Any]] = []
            for item in book.ranked_waitlist:
                cid = item["condition_id"]
                if cid in blocked:
                    continue
                if float(self._invalidated_until.get(cid, 0.0) or 0.0) > ts:
                    continue
                if max_budget_usd is not None and float(item.get("lot_capital_usd") or 0.0) > float(max_budget_usd) + 0.50:
                    continue
                cand = dict(item["candidate"])
                cand["_cached_marginal_yield"] = item["marginal_yield"]
                cand["_cached_solved_ts"] = item["solved_ts"]
                cand["_cached_competing_score"] = item["competing_score"]
                out.append(cand)
            return out


def build_prioritized_catalyst_targets(
    active_slots: Sequence[Any],
    waitlist_candidates: Sequence[Mapping[str, Any]],
    *,
    waitlist_limit: int = DEFAULT_WAITLIST_CATALYST_LIMIT,
) -> list[tuple[str, str, float]]:
    """Build strictly prioritized Bonsai LLM queue: Active slots first, then Top-K KKT waitlist.

    Prevents queuing 1,500+ irrelevant tail markets ahead of or alongside open positions.
    """
    seen: set[str] = set()
    targets: list[tuple[str, str, float]] = []

    for slot in active_slots:
        mkt = getattr(slot, "market", None) or {}
        cid = str(getattr(slot, "condition_id", None) or mkt.get("condition_id") or "").strip()
        q = str(mkt.get("question") or "").strip()
        if not cid or not q or cid in seen:
            continue
        seen.add(cid)
        exp_payout = float(mkt.get("expected_payout_usd") or 0.0)
        targets.append((cid, q, 10_000.0 + max(0.0, exp_payout)))

    added_waitlist = 0
    for cand in waitlist_candidates:
        if added_waitlist >= max(0, int(waitlist_limit)):
            break
        cid = str(cand.get("condition_id") or "").strip()
        q = str(cand.get("question") or "").strip()
        if not cid or not q or cid in seen:
            continue
        seen.add(cid)
        mu = float(
            cand.get("_cached_marginal_yield")
            or cand.get("marginal_yield_per_dollar_day")
            or cand.get("daily_roi_pct")
            or 0.0
        )
        targets.append((cid, q, max(0.0, mu) * 1000.0 + float(waitlist_limit - added_waitlist)))
        added_waitlist += 1
    return targets


def micro_validate_candidate(
    cand: dict[str, Any],
    *,
    http_session: requests.Session,
    min_mid: float = 0.10,
    max_mid: float = 0.90,
    max_competing_drift_ratio: float = DEFAULT_COMPETING_DRIFT_RATIO,
) -> dict[str, Any] | None:
    """Fast (~100ms) single-market live L2 check verifying cache accuracy before deployment."""
    from polymarketbot.strategy.reward.scanner import get_real_l2_score
    from polymarketbot.strategy.reward.scanner import state as scanner_state

    yes_tok = str(cand.get("yes_token") or "")
    no_tok = str(cand.get("no_token") or "")
    max_spr = float(cand.get("max_spread") or 0.0)
    if not yes_tok or max_spr <= 0.0:
        return None

    with scanner_state._CACHE_LOCK:
        scanner_state._BOOK_CACHE.pop(yes_tok, None)
        if no_tok:
            scanner_state._BOOK_CACHE.pop(no_tok, None)

    score_y, _qy, mid_y = get_real_l2_score(http_session, yes_tok, max_spr)
    if score_y is None or mid_y is None or not (min_mid <= float(mid_y) <= max_mid):
        return None

    total_score = float(score_y)
    if no_tok:
        score_n, _qn, _mid_n = get_real_l2_score(http_session, no_tok, max_spr)
        if score_n is None:
            return None
        total_score += float(score_n)

    if total_score <= 0.0:
        return None

    cached_comp = float(cand.get("_cached_competing_score") or cand.get("competing_score") or 0.0)
    if cached_comp > 0.0 and total_score > cached_comp * max_competing_drift_ratio:
        return None

    refreshed = dict(cand)
    refreshed["competing_score"] = total_score
    refreshed["conservative_competing_score"] = total_score
    refreshed["real_mid"] = float(mid_y)
    return refreshed
