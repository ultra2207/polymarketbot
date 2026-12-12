"""Continuous cached MILP portfolio book, fast L2 micro-validation, and HTTP pooling.

Implements a decoupled Control Plane / Data Plane split for multi-market operation:
- Control plane continuously solves the full-universe MILP allocation in the background,
  maintaining a cached optimal book (global shadow price lambda, active allocations,
  and a ranked waitlist of viable marginal candidates).
- Data / execution plane pops replacement candidates from the cache upon slot drain,
  performs a targeted fast L2 micro-validation on those few markets (~100ms), and
  deploys asynchronously without stalling on full-universe scans.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import requests

from polymarketbot.fees import FeeSchedule, taker_fee
from polymarketbot.logs import get_logger
from polymarketbot.net import configure_http_pool
from polymarketbot.strategy.reward.allocator_candidates import (
    activation_lot_capital,
    parse_candidates,
)
from polymarketbot.strategy.reward.marginal import _fill_side_of, marginal_total_yield

log = get_logger("real_money_trader")

# ``None`` is the derive sentinel, not a cap: the call sites pass this module
# attribute, so leaving them unchanged still means "size the catalyst waitlist
# from the resolved slot budget" instead of a fixed 60. A caller that states a
# positive integer gets exactly that many waitlist markets.
DEFAULT_WAITLIST_CATALYST_LIMIT: int | None = None
# 60s, the same cadence as the market-status scan (MARKET_STATUS_INTERVAL):
# the cache is the data plane's <60s-old book, refreshed on the scan cadence,
# never faster (operator rule 2026-12-12). Flip DECISIONS are separately
# gated by per-share maturity, so a faster data refresh bought nothing.
DEFAULT_MILP_CACHE_REFRESH_INTERVAL_S = 60.0
DEFAULT_COMPETING_DRIFT_RATIO = 2.5
#: Solves retained per cid/metric for the measured noise estimate and the
#: cadence median. 32 solves is ~32 min at the 60 s refresh: long
#: enough for a stable successive-change mean, short enough that ~1,080 cids x
#: 4 metrics stay bounded instead of growing for the whole run (millions of
#: floats/day unbounded).
_HISTORY_DEPTH = 32

#: Operator override for the derived waitlist budget (whole markets).
_WAITLIST_LIMIT_ENV = "POLYMARKET_CATALYST_WAITLIST_LIMIT"
#: Slot-budget detection runs nvidia-smi; resolve once per process.
_SLOT_BUDGET_CACHE: tuple[int, str] | None = None


def _resolved_catalyst_slots() -> tuple[int, str]:
    """The coordinator's resolved catalyst slot budget, with its provenance.

    Mirrors ``CatalystQueueCoordinator``'s own resolution order (explicit
    ``max_slots``/env before GPU detection) so a caller that cannot hand us the
    instance still derives the same slot count it is running with.
    """
    global _SLOT_BUDGET_CACHE
    env_slots = os.environ.get("POLYMARKET_CATALYST_SLOTS")
    if env_slots:
        return max(1, int(env_slots)), "POLYMARKET_CATALYST_SLOTS"
    if _SLOT_BUDGET_CACHE is None:
        from polymarketbot.strategy.reward.catalyst_guard import detect_gpu_slot_budget

        slots, _ctx, reason = detect_gpu_slot_budget()
        _SLOT_BUDGET_CACHE = (max(1, int(slots)), reason)
    return _SLOT_BUDGET_CACHE


def resolve_waitlist_catalyst_limit(coordinator: Any | None = None) -> int:
    """How many ranked waitlist markets the catalyst queue can still clear.

    The queue is worth sizing to the work its slots can finish before the next
    full MILP re-triage, not to a fixed count::

        limit = slots * round(horizon / measured_mean_seconds_per_market)

    Slots come from the coordinator's resolved budget (or, when the instance is
    not available, the same env/GPU resolution it uses); the horizon is the
    coordinator's re-triage horizon; per-market seconds are the coordinator's
    planning basis — its measured mean latency, or the measured 2026-12-09 G3k
    basis of ~75 s/market until the first sample lands. When the live coordinator
    is handed in its own backlog capacity is used verbatim, so the queue can never
    be sized deeper than the work the slots can clear in one horizon.
    ``POLYMARKET_CATALYST_WAITLIST_LIMIT`` overrides the whole product. Either way
    the value is logged with its inputs and an explicit ``source=`` string.
    """
    from polymarketbot.strategy.reward.catalyst_researcher import (
        _DEFAULT_QUEUE_HORIZON_SECONDS,
        _MEASURED_MARKET_ANALYSIS_SECONDS,
    )

    env_limit = os.environ.get(_WAITLIST_LIMIT_ENV)
    if env_limit:
        limit = max(1, int(env_limit))
        log.info(f"[CATALYST] waitlist limit {limit} from {_WAITLIST_LIMIT_ENV}")
        return limit

    capacity: int | None = None
    measured: float | None = None
    if coordinator is not None:
        # Usable concurrency follows the measured KV/slot budget, not the configured maximum.
        slots = max(
            1,
            int(
                getattr(coordinator, "active_slot_cap", None)
                or getattr(coordinator, "max_slots", 1)
                or 1
            ),
        )
        horizon_s = float(
            getattr(coordinator, "queue_horizon_seconds", None)
            or _DEFAULT_QUEUE_HORIZON_SECONDS
        )
        measured = getattr(coordinator, "mean_latency_seconds", None)
        basis = getattr(coordinator, "basis_latency_seconds", None)
        seconds_per_market = (
            float(basis)
            if basis is not None and float(basis) > 0.0
            else (
                float(measured)
                if measured is not None and float(measured) > 0.0
                else float(_MEASURED_MARKET_ANALYSIS_SECONDS)
            )
        )
        source = "coordinator"
        capacity = getattr(coordinator, "pending_capacity", None)
    else:
        slots, slot_reason = _resolved_catalyst_slots()
        horizon_s = float(
            os.environ.get("POLYMARKET_CATALYST_QUEUE_HORIZON_S")
            or _DEFAULT_QUEUE_HORIZON_SECONDS
        )
        seconds_per_market = float(_MEASURED_MARKET_ANALYSIS_SECONDS)
        source = f"resolved slot budget ({slot_reason})"
    basis_note = (
        "measured mean"
        if measured is not None and float(measured) > 0.0
        else "2026-12-09 G3k basis"
    )
    if capacity is not None and int(capacity) > 0:
        limit = max(1, int(capacity))
        log.info(
            f"[CATALYST] waitlist limit {limit} = {slots} slot(s) x "
            f"round({horizon_s:.0f}s horizon / {seconds_per_market:.0f}s per market, "
            f"{basis_note}) backlog capacity; source={source}"
        )
        return limit
    per_slot = max(1, round(horizon_s / seconds_per_market))
    limit = max(1, slots * per_slot)
    log.info(
        f"[CATALYST] waitlist limit {limit} = {slots} slot(s) x "
        f"round({horizon_s:.0f}s horizon / {seconds_per_market:.0f}s per market, "
        f"{basis_note}); source={source}"
    )
    return limit


def create_pooled_http_session(pool_size: int = 64) -> requests.Session:
    """Create a thread-safe pooled HTTP session sized for multi-market concurrency."""
    return configure_http_pool(requests.Session(), pool_size=pool_size)


def _book_switch_cost_usd(
    capital_usd: float,
    cand: Mapping[str, Any],
    horizon_days: float,
    noise_rate: float,
) -> tuple[float | None, str]:
    """Price a switch from the decision-time book when the journal has no own-cost history.

    Cost = (best ask - best bid) on the leg that must be crossed x allocated shares, plus the
    venue taker fee for that price (the candidate's published ``fee_rate_bps``), plus the
    observed solve-to-solve yield-rate noise over the same payback horizon. Returns
    ``(None, "")`` when the candidate carries no measured touch spread or no share price, so
    the caller can fall back to a run-level measurement instead of inventing a number.
    """
    touch = cand.get("touch_spread_cents")
    pair = float(cand.get("capital_per_share") or cand.get("pair_cost") or 0.0)
    price = float(cand.get("real_mid") or cand.get("mid_yes") or 0.0)
    if touch is None or pair <= 0.0 or not 0.0 < price < 1.0:
        return None, ""
    shares = max(0.0, float(capital_usd)) / pair
    spread_usd = abs(float(touch)) / 100.0 * shares
    bps = float(cand.get("fee_rate_bps") or 0.0)
    fee_usd = (
        taker_fee(shares, price, FeeSchedule(rate=bps / 10000.0)) if bps > 0.0 else 0.0
    )
    noise_usd = max(0.0, float(noise_rate)) * max(0.0, float(capital_usd)) * max(0.0, horizon_days)
    return spread_usd + fee_usd + noise_usd, "book"


@dataclass(frozen=True)
class CachedMilpBook:
    """Immutable snapshot of a global MILP portfolio solve."""

    solved_ts: float
    budget_usd: float
    shadow_lambda: float
    allocations_by_cid: dict[str, dict[str, Any]]
    ranked_waitlist: list[dict[str, Any]]
    candidates_by_cid: dict[str, dict[str, Any]]
    version: int
    retained_conditions: tuple[str, ...] = ()
    retention_sources: dict[str, str] = field(default_factory=dict)
    retained_candidates: tuple[str, ...] = ()


@dataclass
class ContinuousMilpCache:
    """Thread-safe container holding the continuously refreshed global MILP book."""

    latest: CachedMilpBook | None = None
    _invalidated_until: dict[str, float] = field(default_factory=dict)
    # Observed solve-to-solve yield rate per cid, retained for one bounded
    # history window; the mean absolute successive change is the noise.
    _rate_history: dict[str, deque[float]] = field(default_factory=dict)
    # Screen hysteresis: per-cid metric snapshots + the solve timestamps they came from.
    _screen_history: dict[str, dict[str, deque[float]]] = field(default_factory=dict)
    _screen_last: dict[str, dict[str, Any]] = field(default_factory=dict)
    _screen_last_ts: dict[str, float] = field(default_factory=dict)
    _solve_ts: deque[float] = field(default_factory=lambda: deque(maxlen=_HISTORY_DEPTH))
    _screen_retained: tuple[str, ...] = ()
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

    @staticmethod
    def _screen_metrics(cand: Mapping[str, Any]) -> dict[str, float]:
        """The screen metrics whose solve-to-solve noise governs eligibility."""
        out: dict[str, float] = {}
        for key in ("touch_spread_cents", "qualifying_shares", "real_daily_payout", "real_mid"):
            value = cand.get(key)
            if value is None and key == "real_daily_payout":
                value = cand.get("conservative_net_daily")
            try:
                if value is not None:
                    out[key] = float(value)
            except (TypeError, ValueError):
                continue
        return out

    @staticmethod
    def _screen_passes(cand: Mapping[str, Any]) -> bool:
        touch = cand.get("touch_spread_cents")
        max_spread = cand.get("max_spread")
        try:
            if touch is not None and max_spread is not None and float(touch) > float(max_spread):
                return False
            if float(cand.get("qualifying_shares") or 0.0) <= 0.0:
                return False
        except (TypeError, ValueError):
            return False
        return bool(cand.get("clears_floor", True))

    def _metric_noise(self, cid: str, metric: str) -> float:
        values = list((self._screen_history.get(str(cid)) or {}).get(metric) or ())
        if len(values) < 2:
            return 0.0
        deltas = [abs(b - a) for a, b in zip(values, values[1:])]
        return sum(deltas) / len(deltas)

    def _measured_cadence(self) -> float | None:
        """Median observed interval between solves; None until at least two are recorded."""
        ts = list(self._solve_ts)
        if len(ts) < 2:
            return None
        gaps = sorted(b - a for a, b in zip(ts, ts[1:]) if b > a)
        if not gaps:
            return None
        return gaps[len(gaps) // 2]

    def stabilize_candidates(
        self,
        candidates: Sequence[Mapping[str, Any]],
        *,
        now: float | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Keep recently-eligible candidates across scanner-universe churn.

        A cid that was in the previous enriched pool stays eligible when its last screen
        snapshot still passes, its age is within the measured solve cadence, and no metric
        moved adversely by more than that metric's own measured solve-to-solve noise. A cid
        that degraded beyond noise (or went stale by more than the measured cadence) is
        dropped immediately. Returns the stabilized list plus the decision counters.
        """
        ts = float(now if now is not None else time.time())
        previous = set(self._screen_last)
        self._solve_ts.append(ts)
        new: list[dict[str, Any]] = [dict(c) for c in candidates if isinstance(c, Mapping)]
        new_cids: set[str] = set()
        for cand in new:
            cid = str(cand.get("condition_id") or "")
            if not cid:
                continue
            new_cids.add(cid)
            metrics = self._screen_metrics(cand)
            hist = self._screen_history.setdefault(cid, {})
            for metric, value in metrics.items():
                hist.setdefault(metric, deque(maxlen=_HISTORY_DEPTH)).append(value)
            self._screen_last[cid] = cand
            self._screen_last_ts[cid] = ts

        cadence = self._measured_cadence()
        if len(self._solve_ts) == _HISTORY_DEPTH:
            log.info(
                f"[MILP] Skin-in-the-game histories at their retained depth "
                f"({_HISTORY_DEPTH} solves per cid/metric, ~"
                f"{0.0 if cadence is None else cadence * _HISTORY_DEPTH:.0f}s window); "
                "older noise deltas are evicted, not accumulated."
            )
        retained: list[str] = []
        stale = degraded = 0
        degraded_detail: list[str] = []
        if cadence is not None:
            for cid, last in list(self._screen_last.items()):
                if cid in new_cids or cid not in previous:
                    continue
                last_ts = float(self._screen_last_ts.get(cid) or 0.0)
                if ts - last_ts > 1.5 * cadence:
                    stale += 1
                    # Evict churned cids so the history is bounded by the live
                    # universe, not by every market the run ever scanned.
                    self._screen_history.pop(cid, None)
                    self._screen_last.pop(cid, None)
                    self._screen_last_ts.pop(cid, None)
                    continue
                if not self._screen_passes(last):
                    degraded += 1
                    degraded_detail.append(f"{cid[:12]}:screen_floor_failed")
                    continue
                worsened = False
                # Direction of "worse" per metric: a wider touch, thinner qualifying depth,
                # or a lower measured payout beyond that metric's own observed noise.
                for metric, worsening_sign in (
                    ("touch_spread_cents", 1.0),
                    ("qualifying_shares", -1.0),
                    ("real_daily_payout", -1.0),
                ):
                    values = (self._screen_history.get(cid) or {}).get(metric) or []
                    if len(values) >= 2:
                        delta = values[-1] - values[-2]
                        noise = self._metric_noise(cid, metric)
                        if abs(delta) > noise and delta * worsening_sign > 0.0:
                            worsened = True
                            degraded_detail.append(
                                f"{cid[:12]}:{metric}{delta:+.3f}>noise{noise:.3f}"
                            )
                            break
                if worsened:
                    degraded += 1
                    continue
                retained.append(cid)
                new.append(dict(last, _retained_by_screen=True))
        self._screen_retained = tuple(retained)
        stats = {
            "retained": len(retained),
            "stale": stale,
            "degraded": degraded,
            "cadence_s": cadence,
            "universe": len(candidates),
            "degraded_detail": tuple(degraded_detail[:4]),
        }
        if retained or stale or degraded:
            log.info(
                f"[MILP] Screen hysteresis retained {len(retained)}/{len(candidates)} "
                f"candidate(s) (stale={stale}, degraded={degraded}, "
                f"cadence={'n/a' if cadence is None else f'{cadence:.0f}s'}"
                + (f", e.g. {'; '.join(degraded_detail[:2])}" if degraded_detail else "")
                + f", history_depth={_HISTORY_DEPTH})."
            )
        return new, stats

    def _rate_noise(self, cid: str) -> float:
        """Mean absolute solve-to-solve change in this cid's yield rate (USD/USD/day)."""
        rates = list(self._rate_history.get(str(cid)) or ())
        if len(rates) < 2:
            return 0.0
        deltas = [abs(b - a) for a, b in zip(rates, rates[1:])]
        return sum(deltas) / len(deltas)

    def snapshot(self) -> CachedMilpBook | None:
        with self._lock:
            return self.latest

    def update_from_solve(
        self,
        *,
        budget_usd: float,
        plans: Sequence[dict[str, Any]],
        enriched_candidates: Sequence[dict[str, Any]],
        active_cids: set[str] | None = None,
        switch_cost_usd_by_cid: Mapping[str, float] | None = None,
        payback_horizon_seconds: float = 3600.0,
        now: float | None = None,
        shadow_lambda_override: float | None = None,
    ) -> CachedMilpBook:
        """Publish a newly solved global MILP book + ranked waitlist."""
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
                "marginal_yield": (
                    float(plan.get("expected_net_daily") or 0.0) / cap if cap > 0.0 else 0.0
                ),
                "candidate": cand,
                "allocation": alloc,
            }
            p_val = cand.get("daily_pool")
            d_val = cand.get("competing_score")
            if p_val and d_val and alloc is not None:
                parsed, _ = parse_candidates(
                    [cand],
                    max(1.0, float(budget_usd)),
                    log_summary=False,
                )
                if parsed:
                    m = parsed[0]
                    stay, fill = _fill_side_of(m)
                    mu = marginal_total_yield(cap, m["P"], m["D"], m["alpha"], stay, fill)
                    if math.isfinite(mu) and mu > 0.0:
                        positive_marginals.append(mu)
                    # Parsed pricing params for O(1) re-pricing at any cap:
                    # rotation reads flat slots' live yield from these
                    # instead of re-solving a single-candidate book per
                    # flat slot per scan. The parse above already happened
                    # for the shadow approximation, so this costs nothing.
                    allocs_by_cid[cid]["yield_params"] = {
                        "P": float(m["P"]),
                        "D": float(m["D"]),
                        "alpha": float(m["alpha"]),
                        "stay": float(stay),
                        "fill_flow": float(m.get("fill_flow") or 0.0),
                        "c_reward": float(m.get("c_reward") or 0.0),
                    }

        if positive_marginals:
            shadow_lambda = min(positive_marginals)
        # Exact shadow price from the solve's own MILP lambda when the caller
        # captured it (water_out): the min-marginal above is only an
        # approximation (lot-bound slices price away from lambda), and
        # rotation screening reads this number as the water level.
        if shadow_lambda_override is not None:
            try:
                _ov = float(shadow_lambda_override)
            except (TypeError, ValueError):
                _ov = 0.0
            if math.isfinite(_ov) and _ov > 0.0:
                shadow_lambda = _ov

        cands_by_cid: dict[str, dict[str, Any]] = {}
        waitlist: list[dict[str, Any]] = []
        # Score remaining viable candidates by unconstrained marginal yield at their entry lot
        enriched_cids = {
            str(c.get("condition_id") or "")
            for c in enriched_candidates
            if isinstance(c, Mapping)
        }
        parsed_all, _ = parse_candidates(
            list(enriched_candidates), max(1.0, float(budget_usd))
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
            lot_cap = activation_lot_capital(cand) or 0.0
            if m["c_min"] > 0.0:
                # ``c_min`` already carries the rewards minimum pair lot
                # (``min_size`` shares on each leg at the measured touch), so
                # a promoted waitlist entry is never capitalised below what
                # the venue will accept as a two-sided quote.
                lot_cap = max(float(lot_cap), float(m["c_min"]))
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

        for cid, item in allocs_by_cid.items():
            self._rate_history.setdefault(cid, deque(maxlen=_HISTORY_DEPTH)).append(
                float(item.get("marginal_yield") or 0.0)
            )
        # ---- measured switching-cost hysteresis -------------------------------------------
        # A solve that merely reallocates the same capital must not churn the selected set.
        # An incumbent is dropped only when the best new allocation's marginal-yield
        # improvement over the payback horizon is worth more than the venue already charged
        # to hold/rotate that market (measured fees + adverse fill + de-skew spend).
        retained_cids: list[str] = []
        retained_sources: dict[str, str] = {}
        prev_allocs = self.latest.allocations_by_cid if self.latest is not None else {}
        switch_costs = dict(switch_cost_usd_by_cid or {})
        horizon_days = max(0.0, float(payback_horizon_seconds)) / 86400.0
        new_rates = [
            float(item.get("marginal_yield") or 0.0) for item in allocs_by_cid.values()
        ]
        best_new_rate = max(new_rates, default=0.0)
        retained_journal = retained_book = unpriced = 0
        if best_new_rate > 0.0 and horizon_days > 0.0 and prev_allocs:
            measured_avg = (
                sum(switch_costs.values()) / len(switch_costs) if switch_costs else None
            )
            for cid, old in prev_allocs.items():
                if cid in allocs_by_cid or cid in active_set:
                    continue
                if cid not in cands_by_cid and cid not in enriched_cids:
                    continue
                if float(self._invalidated_until.get(cid, 0.0) or 0.0) > ts:
                    continue
                cap = float(old.get("allocated_capital_usd") or 0.0)
                if cap <= 0.0:
                    continue
                incumbent_rate = float(old.get("expected_net_daily") or 0.0) / cap
                gain_usd = max(0.0, best_new_rate - incumbent_rate) * cap * horizon_days
                # Precedence: this cid's own journal actuals, then the decision-time book
                # (measured touch spread + venue taker fee + observed yield noise), then the
                # run's average journal cost. Truly unpriceable incumbents are not retained.
                if cid in switch_costs:
                    cost_usd, source = switch_costs[cid], "journal"
                else:
                    cand = old.get("candidate") or cands_by_cid.get(cid) or {}
                    cost_usd, source = _book_switch_cost_usd(
                        cap, cand, horizon_days, self._rate_noise(cid)
                    )
                    if cost_usd is None:
                        cost_usd, source = measured_avg, "journal_avg"
                if cost_usd is None:
                    unpriced += 1
                    continue
                if gain_usd <= cost_usd:
                    retained_cids.append(cid)
                    retained_sources[cid] = source
                    retained_journal += int(source.startswith("journal"))
                    retained_book += int(source == "book")
                    allocs_by_cid[cid] = dict(old)
            # Budget integrity: retaining an incumbent displaces the weakest non-active
            # entrant; if that is still not enough, drop the smallest retained lot.
            budget = max(0.0, float(budget_usd))
            total_cap = sum(float(a.get("allocated_capital_usd") or 0.0) for a in allocs_by_cid.values())
            if total_cap > budget and retained_cids:
                removable = sorted(
                    (
                        (cid, float(a.get("marginal_yield") or 0.0))
                        for cid, a in allocs_by_cid.items()
                        if cid not in active_set and cid not in retained_cids
                    ),
                    key=lambda pair: pair[1],
                )
                for cid, _rate in removable:
                    if total_cap <= budget:
                        break
                    total_cap -= float(allocs_by_cid.pop(cid).get("allocated_capital_usd") or 0.0)
                while total_cap > budget and retained_cids:
                    worst = min(
                        retained_cids,
                        key=lambda c: float(allocs_by_cid[c].get("allocated_capital_usd") or 0.0),
                    )
                    retained_cids.remove(worst)
                    total_cap -= float(allocs_by_cid.pop(worst).get("allocated_capital_usd") or 0.0)
            if retained_cids or unpriced:
                log.info(
                    f"[MILP] Switch hysteresis retained {len(retained_cids)}/"
                    f"{len(prev_allocs)} allocation(s) (journal={retained_journal}, "
                    f"book={retained_book}, unpriced={unpriced}; horizon="
                    f"{float(payback_horizon_seconds):.0f}s, journal_priced="
                    f"{len(switch_costs)} cid(s), noise={sum(1 for c in retained_cids if self._rate_noise(c) > 0.0)} cid(s))."
                )
        # Bound the rate history to the markets this solve still ranks (after the
        # hysteresis priced its incumbents); a cid that left the universe has no
        # future solve to compare against.
        live_cids = set(cands_by_cid) | set(allocs_by_cid) | set(retained_cids)
        for stale_cid in [c for c in self._rate_history if c not in live_cids]:
            self._rate_history.pop(stale_cid, None)
        with self._lock:
            self._version += 1
            # Prune expired invalidations on full rebuild
            self._invalidated_until = {
                cid: exp for cid, exp in self._invalidated_until.items() if exp > ts and cid not in cands_by_cid
            }
            book = CachedMilpBook(
                solved_ts=ts,
                budget_usd=float(budget_usd),
                shadow_lambda=float(shadow_lambda),
                allocations_by_cid=allocs_by_cid,
                ranked_waitlist=waitlist,
                candidates_by_cid=cands_by_cid,
                version=self._version,
                retained_conditions=tuple(retained_cids),
                retention_sources=retained_sources,
                retained_candidates=self._screen_retained,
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
    waitlist_limit: int | None = DEFAULT_WAITLIST_CATALYST_LIMIT,
    coordinator: Any | None = None,
    allocations_by_cid: Mapping[str, Mapping[str, Any]] | None = None,
    compute_horizon_seconds: float | None = None,
    admission_out: dict[str, Any] | None = None,
) -> list[tuple[str, str, float, bool]]:
    """Build the Bonsai LLM queue ordered by capital at risk: funded markets, then waitlist.

    Ordering key is USD: the capital already allocated to a market for every market in
    ``allocations_by_cid`` (the full MILP-selected set) and every active slot, then the
    prospective lot capital of the ranked waitlist. The queue is therefore served
    highest-capital first instead of in arrival order; the coordinator keeps the same
    key and never evicts a funded market to make room for speculative work.

    Every selected market is emitted: the compute capacity is applied at admission, not
    here, so a large book is queued completely and only waitlist work is truncated.

    ``waitlist_limit`` bounds only the speculative tail. ``None`` (the module default,
    which the call sites pass straight through) derives it with
    :func:`resolve_waitlist_catalyst_limit` from the coordinator's usable slots /
    measured per-market seconds.
    """
    seen: set[str] = set()
    selected: list[tuple[str, str, float, bool]] = []
    active_slot_cids: set[str] = set()

    def _slot_capital(slot: Any, mkt: Mapping[str, Any]) -> float:
        capital = getattr(slot, "allocated_capital_usd", None)
        if capital is None:
            capital = mkt.get("allocated_capital_usd")
        if capital is None:
            capital = mkt.get("expected_payout_usd")
        try:
            return max(0.0, float(capital or 0.0))
        except (TypeError, ValueError):
            return 0.0

    for slot in active_slots:
        mkt = getattr(slot, "market", None) or {}
        cid = str(getattr(slot, "condition_id", None) or mkt.get("condition_id") or "").strip()
        q = str(mkt.get("question") or "").strip()
        if not cid or not q or cid in seen:
            continue
        seen.add(cid)
        active_slot_cids.add(cid)
        selected.append((cid, q, _slot_capital(slot, mkt), True))

    # The rest of the MILP-selected book: capital is already allocated here, so these
    # markets outrank any prospective waitlist entry regardless of their size.
    for cid, plan in (allocations_by_cid or {}).items():
        key = str(cid or "").strip()
        if not key or key in seen:
            continue
        cand = plan.get("candidate") or {}
        q = str(plan.get("question") or cand.get("question") or "").strip()
        if not q:
            continue
        seen.add(key)
        try:
            capital = max(0.0, float(plan.get("allocated_capital_usd") or 0.0))
        except (TypeError, ValueError):
            capital = 0.0
        selected.append((key, q, capital, True))

    limit = (
        resolve_waitlist_catalyst_limit(coordinator)
        if waitlist_limit is None
        else max(0, int(waitlist_limit))
    )
    waitlist: list[tuple[str, str, float, bool]] = []
    for cand in waitlist_candidates:
        if len(waitlist) >= limit:
            break
        cid = str(cand.get("condition_id") or "").strip()
        q = str(cand.get("question") or "").strip()
        if not cid or not q or cid in seen:
            continue
        seen.add(cid)
        try:
            capital = max(0.0, float(cand.get("lot_capital_usd") or 0.0))
        except (TypeError, ValueError):
            capital = 0.0
        waitlist.append((cid, q, capital, False))

    selected.sort(key=lambda t: t[2], reverse=True)
    waitlist.sort(key=lambda t: t[2], reverse=True)

    # ---- research-slot MILP solve -----------------------------------------------------
    # Slots are a scarce measured resource. Capacity is the coordinator's measured analysis
    # rate over the effective compute horizon (the remaining run window when the caller knows
    # it, otherwise the queue horizon); candidate value is the expected reward over the
    # catalyst analysis validity horizon per analysis-second of slot time. Admit the highest
    # value density until capacity clears, defer the tail: deferred markets remain in the
    # tradable universe (allocations_by_cid is untouched) and simply stop pending analyses.
    rate = None
    try:
        rate = float(getattr(coordinator, "analyses_per_minute", 0.0) or 0.0)
    except (TypeError, ValueError):
        rate = None
    if rate is not None and rate > 0.0:
        horizon_s = float(
            compute_horizon_seconds
            if compute_horizon_seconds is not None
            else (getattr(coordinator, "queue_horizon_seconds", None) or 3600.0)
        )
        horizon_s = max(1.0, horizon_s)
        capacity = max(1, int(round(rate * horizon_s / 60.0)))
        validity_s = float(getattr(coordinator, "unscheduled_ttl_seconds", 12 * 3600.0) or 12 * 3600.0)
        validity_days = max(1e-6, validity_s / 86400.0)
        latency_s = float(getattr(coordinator, "basis_latency_seconds", 0.0) or 1.0)
        value_by_cid: dict[str, float] = {}
        for cid, _q, cap, _sel in selected:
            plan = (allocations_by_cid or {}).get(cid) or {}
            value_by_cid[cid] = max(0.0, float(plan.get("expected_net_daily") or 0.0)) * validity_days
        waitlist_value = {
            str(c.get("condition_id") or ""): max(
                0.0,
                float(c.get("lot_capital_usd") or 0.0)
                * float(c.get("marginal_yield") or 0.0)
                * validity_days,
            )
            for c in waitlist_candidates
        }
        for cid, _q, lot_cap, _sel in waitlist:
            # prospective: entry-lot capital x its marginal yield x validity horizon
            value_by_cid[cid] = waitlist_value.get(cid, max(0.0, lot_cap * validity_days))
        active_entries = [t for t in selected if t[0] in active_slot_cids]
        alloc_entries = [t for t in selected if t[0] not in active_slot_cids]
        active_cids = set(active_slot_cids)
        # Active slots are already deployed: admit them first, then fill the remaining
        # capacity by value density (all analyses cost the measured mean latency).
        ranked = sorted(alloc_entries, key=lambda t: value_by_cid.get(t[0], 0.0), reverse=True)
        remaining = max(0, capacity - len(active_entries))
        admitted_alloc = ranked[:remaining]
        deferred = ranked[remaining:]
        admitted_ids = {t[0] for t in admitted_alloc}
        admitted_wait: list[tuple[str, str, float, bool]] = []
        for entry in waitlist:
            if len(active_entries) + len(admitted_alloc) + len(admitted_wait) >= capacity:
                break
            admitted_wait.append(entry)
        total_cap = sum(float(t[2]) for t in selected)
        deferred_cap = sum(float(t[2]) for t in deferred)
        shadow = 0.0
        if deferred:
            shadow = max(value_by_cid.get(t[0], 0.0) for t in deferred) / max(1e-9, latency_s)
        tail_eta = (
            (len(active_entries) + len(admitted_alloc) + len(deferred)) * 60.0 / rate
            if rate
            else 0.0
        )
        if admission_out is not None:
            admission_out.update(
                {
                    "capacity": capacity,
                    "admitted": len(active_entries) + len(admitted_alloc),
                    "deferred": len(deferred),
                    "deferred_cids": tuple(t[0] for t in deferred),
                    "shadow_price_usd_per_analysis_s": shadow,
                    "deferred_capital_fraction": deferred_cap / max(1e-9, total_cap),
                    "tail_eta_seconds": tail_eta,
                    "rate_per_min": rate,
                    "horizon_seconds": horizon_s,
                }
            )
        log.info(
            f"[CATALYST] MILP admitted {len(active_entries) + len(admitted_alloc)}/"
            f"{len(selected)} selected + {len(admitted_wait)} waitlist (capacity={capacity}, "
            f"rate={rate:.2f}/min, horizon={horizon_s:.0f}s, shadow=${shadow:.4f}/analysis-s, "
            f"deferred={len(deferred)} ({deferred_cap / max(1e-9, total_cap):.1%} of capital), "
            f"tail_eta={tail_eta:.0f}s)."
        )
        selected = active_entries + admitted_alloc
        waitlist = admitted_wait
        if deferred:
            log.info(
                "[CATALYST] Deferred markets remain in the tradable universe; only their "
                "pending analyses are dropped (no exclusion, no min-size change)."
            )
    selected.sort(key=lambda t: t[2], reverse=True)
    waitlist.sort(key=lambda t: t[2], reverse=True)
    return selected + waitlist


def micro_validate_candidate(
    cand: dict[str, Any],
    *,
    http_session: requests.Session,
    max_competing_drift_ratio: float = DEFAULT_COMPETING_DRIFT_RATIO,
) -> dict[str, Any] | None:
    """Fast (~100ms) single-market live L2 check verifying cache accuracy before deployment.

    Only *measurement* refusals remain: an unreadable book, an unmeasured mid,
    an unmeasurable score, or a competing score that has drifted beyond the
    measured ratio. The historical 12-88c mid comfort band is gone - it was a
    second hard gate on the money path, and the MILP allocator's own marginal
    condition already prices where a market's capital belongs.
    """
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
    if score_y is None or mid_y is None:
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
