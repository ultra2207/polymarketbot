"""The rewards re-scan and the market migration it drives.

The measured switching cost is the hurdle, never an extra margin the runner
invents, and a migration is refused unless the old market's quotes are proven
cancelled and its inventory verified flat.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

from polymarketbot.live.runner_market import (
    MARKET_STATUS_INTERVAL,
    MarketSwitchBlocked,
    _coerce_float,
    build_switching_engine,
    market_opportunity,
    neg_risk_settlement_available,
    rebind_engine_to_market,
    resolve_candidate_market_details,
)
from polymarketbot.live.store import (
    get_cached_catalyst_analyses_bulk,
    measured_switch_costs,
    resolve_catalyst_db_path,
)
from polymarketbot.live.supervisor.exit_gate import exit_reason as gate_exit_reason
from polymarketbot.live.supervisor.milp_cache import (
    DEFAULT_WAITLIST_CATALYST_LIMIT,
    ContinuousMilpCache,
    build_prioritized_catalyst_targets,
    create_pooled_http_session,
    micro_validate_candidate,
)
from polymarketbot.live.supervisor.portfolio import (
    _enrich_candidate_for_milp,
    _gate_market_at_size,
    active_cooldown_cids,
    apply_candidate_metadata_to_market,
    extract_engine_cooldown_window,
    live_lp_scan_kwargs,
    market_url,
    record_condition_cooldown,
    solve_portfolio_milp,
)
from polymarketbot.live.supervisor.sizing import (
    _smallest_pair_unit_cost,
    fit_pair_to_budget,
    matched_pair_quote_size,
    measure_crossing_friction_pct,
    measure_spread_inputs,
)
from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.accrual import REWARD_ELIGIBILITY_SECONDS
from polymarketbot.strategy.reward.capital_curve import dynamic_scan_interval
from polymarketbot.strategy.reward.marginal import calculate_alpha, marginal_total_yield
from polymarketbot.strategy.reward.switching import SwitchDecision, SwitchEvent
from polymarketbot.strategy.sizing import resolve_min_k_ticks

if TYPE_CHECKING:  # the run record only appears in annotations
    from polymarketbot.live.supervisor.context import RunContext

log = get_logger("real_money_trader")

#: Minimum seconds between switch EXECUTION attempts (operator-stated
#: 2026-12-12, revised 600s -> 300s same day: the 60s scan keeps data
#: fresh, so a 5-minute floor cannot strand stale decisions). Refused
#: attempts also consume the interval, so a stream of unmeasurable
#: candidates cannot spin the scan/decide loop (2026-12-12: six
#: candidate proposals in ~60s, none executable).
SWITCH_MIN_INTERVAL_S = 300.0


def init_switcher(ctx: RunContext) -> None:
    """Build the re-scan engine for an auto-selected market (a pinned one never moves)."""
    ctx.switcher = None
    # Candidates the live engine refused (neg-risk, invalid, unsizable) are
    # filtered from later scans so the next-best market can be considered.
    ctx.switch_excluded_conditions = set()
    ctx.condition_cooldowns = {}
    if getattr(ctx, "slots", None):
        # Unified slot deployment (1..N markets): rotation/rebalance is
        # owned by the portfolio epoch/MILP machinery for every slot
        # count; the legacy single-market switcher never builds.
        return
    if ctx.market.get("auto_selected"):
        try:
            live_yield = float(ctx.engine.get_current_daily_yield())
        except Exception as exc:  # noqa: BLE001 - a measurement must not stop startup
            live_yield = 0.0
            log.warning(f"[MARKET SWITCH] Live yield measurement failed: {exc}")
        ctx.switcher = build_switching_engine(
            ctx.market,
            bankroll_usd=ctx.trading_bankroll,
            live_yield=live_yield,
        )


def _candidate_to_opportunity(c: dict[str, Any]) -> Any:
    """Convert one ``find_optimal_lp_markets`` candidate into a ``MarketOpportunity``."""
    raw_mkt = c.get("raw_market") or {}
    net_est = float(c.get("conservative_net_daily") or c.get("real_daily_payout") or 0.0)
    # Price at realized epoch economics (daemon-measured venue/modelled
    # ratio), like the MILP solve — never the published list rate alone.
    from polymarketbot.strategy.reward.realized_calibration import (
        realized_ratio_for,
    )

    _ratio = realized_ratio_for(str(c.get("condition_id") or ""))
    if _ratio is not None:
        net_est *= _ratio
    opp_details = {
        "condition_id": str(c.get("condition_id") or ""),
        "question": str(c.get("question") or c.get("condition_id") or ""),
        "token_yes": str(c.get("yes_token") or ""),
        "token_no": str(c.get("no_token") or ""),
        "daily_reward": float(c.get("daily_pool") or 0.0) * (_ratio or 1.0),
        "max_spread": float(c.get("max_spread") or 0.0),
        "min_size": float(c.get("min_size") or 0.0),
        "mid_price": float(c.get("real_mid") or 0.5),
        "end_timestamp": c.get("end_timestamp"),
        "category": raw_mkt.get("category") or "general",
    }
    opp = market_opportunity(opp_details, net_expected_yield=net_est)
    if raw_mkt.get("event_id") is not None:
        opp.event_id = str(raw_mkt.get("event_id"))
    # Preserve every measured exit-gate input through the conversion; dropping
    # them made the gate refuse a candidate the scanner had already measured.
    for key in (
        "explicit_event_ts",
        "explicit_event_utc",
        "explicit_event_source",
        "days_left",
        "tick_size",
        "quote_size",
        "p_fill",
        "stay_fraction",
        "fill_yield_usd_per_usd_per_day",
        "fill_horizon_s",
        "net_yield_per_dollar",
        "conservative_net_daily",
        "allocated_capital_usd",
        "spread_offset_cents",
        "tightness_k_ticks",
        "tightness_spread_offset_cents",
        "raw_market",
    ):
        if c.get(key) is not None:
            setattr(opp, key, c.get(key))
    return opp


def _scanner_spread_fallback(candidate: Any, new_details: Any) -> float | None:
    """Scanner-measured spread offset for a cold switch candidate, or None.

    The single-market migration re-optimizes spread from live tape
    (``optimize_spread_offset``), which refuses every candidate without
    live fills history — while the scanner already priced that candidate
    from the measured static fill table and the portfolio deploy path
    sizes cold candidates on exactly that basis. The fallback is only
    ever that measured scanner offset (candidate first, resolved details
    second), validated inside the venue band; never a guessed default.
    """
    raw = getattr(candidate, "spread_offset_cents", None)
    if raw is None and isinstance(new_details, dict):
        raw = new_details.get("spread_offset_cents")
    try:
        off = float(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None
    if off is None or not (0.0 < off):
        return None
    if not isinstance(new_details, dict):
        return None
    try:
        max_spr = float(new_details.get("max_spread") or 0.0)
    except (TypeError, ValueError):
        return None
    return off if max_spr > 0.0 and off <= max_spr else None


def _skip_neg_risk_for_ctx(ctx: RunContext) -> bool:
    """True only when no settlement path can close a neg-risk pair.

    A v1 neg-risk pair settles through ``NegRiskAdapter.mergePositions`` from an
    EOA (``ctf_client.is_settlement_enabled``) or through the relayer's CTF
    collateral adapter, so the market is admissible whenever either exists.
    """
    live = not bool(getattr(ctx.clob_client, "dry_run", True))
    return live and not neg_risk_settlement_available(
        ctx.clob_client, getattr(ctx, "ctf_client", None)
    )


def _supported_scan_kwargs(fn: Any, raw_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter scanner kwargs to those accepted by ``fn`` so test stubs stay compatible."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return raw_kwargs
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return raw_kwargs
    return {k: v for k, v in raw_kwargs.items() if k in sig.parameters}


def _resolve_catalyst_db_path(ctx: RunContext) -> str:
    """Resolve the shared SQLite path storing catalyst analyses."""
    return resolve_catalyst_db_path(getattr(ctx, "catalyst_db_path", None))


def _active_catalyst_exit_reason(ctx: RunContext, cid: str, now: float) -> str | None:
    """Return the deterministic exit-gate reason for the active ``cid`` slot."""
    cid = str(cid or "")
    if not cid:
        return None
    for slot in getattr(ctx, "slots", None) or []:
        if str(getattr(slot, "condition_id", "") or "") == cid:
            return gate_exit_reason(slot, now)
    market = getattr(ctx, "market", None)
    if isinstance(market, dict) and str(market.get("condition_id") or "") == cid:
        return gate_exit_reason(market, now, engine=getattr(ctx, "engine", None))
    return None


def _active_invested_by_cid(ctx: RunContext) -> dict[str, float]:
    """Return currently allocated USD per condition_id across live slots or active switcher market."""
    invested: dict[str, float] = {}
    for slot in getattr(ctx, "slots", []) or []:
        if getattr(slot, "draining", False) or getattr(slot, "market_halt_done", False):
            continue
        cid = str(getattr(slot, "condition_id", "") or "")
        cap = float(getattr(slot, "allocated_capital_usd", 0.0) or 0.0)
        if cid and cap > 0.0:
            invested[cid] = invested.get(cid, 0.0) + cap
    switcher = getattr(ctx, "switcher", None)
    active = getattr(switcher, "active_opportunity", None) if switcher is not None else None
    if active is not None:
        cid = str(getattr(active, "condition_id", "") or "")
        cap = float(
            getattr(active, "allocated_capital_usd", None)
            or getattr(switcher, "allocated_capital_usd", 0.0)
            or 0.0
        )
        if cid and cap > 0.0 and cid not in invested:
            invested[cid] = cap
    return invested


def compute_marginal_opportunity_score(
    item: Any,
    current_invested_usd: float = 0.0,
) -> float:
    """Compute marginal next-dollar daily yield dE[yield]/dc at ``current_invested_usd``."""
    if isinstance(item, dict):
        daily_pool = item.get("daily_pool", item.get("daily_reward"))
        competing = item.get("competing_score")
        max_spr = item.get("max_spread", item.get("rewards_max_spread"))
        spread_off = item.get("spread_offset_cents")
        mid = item.get("real_mid", item.get("mid_yes", item.get("mid_price")))
        quote_price = item.get("quote_price")
        stay = item.get("stay_fraction")
        fill_y = item.get("fill_yield_usd_per_usd_per_day")
        score_per_usd = float(item.get("score_per_usd", 1.0) or 1.0)
        fallback_per_dollar = item.get("net_yield_per_dollar")
        if fallback_per_dollar is None:
            ny = item.get("net_expected_yield")
            ac = item.get("allocated_capital_usd") or 1.0
            fallback_per_dollar = (float(ny) / max(float(ac), 1.0)) if ny is not None else 0.0
    else:
        daily_pool = getattr(item, "daily_reward", None)
        competing = getattr(item, "competing_score", None)
        max_spr = getattr(item, "max_spread_cents", None)
        spread_off = getattr(item, "spread_offset_cents", None)
        mid = getattr(item, "mid_price", None)
        quote_price = None
        measured_in = getattr(item, "measured_inputs", None) or {}
        stay = measured_in.get("stay_fraction")
        fill_y = measured_in.get("fill_yield_usd_per_usd_per_day")
        score_per_usd = 1.0
        fallback_per_dollar = getattr(item, "net_yield_per_dollar", None)
        if fallback_per_dollar is None:
            ny = getattr(item, "net_expected_yield", 0.0) or 0.0
            ac = getattr(item, "allocated_capital_usd", None) or 1.0
            fallback_per_dollar = float(ny) / max(float(ac), 1.0)

    if spread_off is None and quote_price is not None and mid is not None:
        spread_off = abs(float(quote_price) - float(mid)) * 100.0
    try:
        p = float(daily_pool) if daily_pool is not None else 0.0
        d = float(competing) if competing is not None else 0.0
        v = float(max_spr) if max_spr is not None else 0.0
        s = float(spread_off) if spread_off is not None else 0.5
        if p > 0.0 and d > 0.0 and v > 0.0 and 0.0 <= s < v and score_per_usd > 0.0:
            alpha = calculate_alpha(v, s) * score_per_usd
            if alpha > 0.0:
                # Evaluate the next-$1 marginal derivative (marginal_payout returns 0.0 at c == 0.0).
                probe_cap = max(0.0, float(current_invested_usd)) + 1.0
                return float(
                    marginal_total_yield(
                        probe_cap,
                        p,
                        d,
                        alpha,
                        float(stay) if stay is not None else 1.0,
                        float(fill_y) if fill_y is not None else 0.0,
                    )
                )
    except (TypeError, ValueError):
        pass
    return float(fallback_per_dollar or 0.0)


def refresh_marginal_opportunities(
    ctx: RunContext,
    items: list[Any],
    *,
    now: float | None = None,
) -> tuple[list[Any], list[tuple[str, str, float]]]:
    """Maintain ``ctx.marginal_opportunities`` sorted dynamically by next-dollar marginal yield."""
    ts = float(now if now is not None else time.time())
    invested_by_cid = _active_invested_by_cid(ctx)
    excluded = (
        getattr(ctx, "switch_excluded_conditions", set())
        | active_cooldown_cids(ctx, ts)
    )

    scored: list[tuple[float, float, Any, dict[str, Any]]] = []
    for item in items:
        if isinstance(item, dict):
            cid = str(item.get("condition_id") or "")
            question = str(item.get("question") or "")
            cur_inv = float(item.get("existing_capital_usd") or invested_by_cid.get(cid, 0.0))
            headline = float(item.get("net_yield_per_dollar") or item.get("net_expected_yield") or 0.0)
        else:
            cid = str(getattr(item, "condition_id", "") or "")
            question = str(getattr(item, "question", "") or "")
            cur_inv = float(invested_by_cid.get(cid, 0.0))
            headline = float(
                getattr(item, "net_yield_per_dollar", None)
                or getattr(item, "net_expected_yield", 0.0)
                or 0.0
            )
        if not cid or cid in excluded:
            continue
        marg = compute_marginal_opportunity_score(item, current_invested_usd=cur_inv)
        if isinstance(item, dict):
            item["current_invested_usd"] = cur_inv
            item["marginal_yield_per_dollar_day"] = marg
        entry = {
            "condition_id": cid,
            "question": question,
            "current_invested_usd": round(cur_inv, 2),
            "marginal_yield_per_dollar_day": marg,
            "headline_yield": headline,
            "updated_ts": ts,
        }
        scored.append((marg, headline, item, entry))

    scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
    ctx.marginal_opportunities = [row[3] for row in scored]
    ctx.last_marginal_list_ts = ts
    ordered_items = [row[2] for row in scored]
    priority_targets = [
        (row[3]["condition_id"], row[3]["question"], row[0])
        for row in scored
        if row[3]["question"]
    ]
    return ordered_items, priority_targets


def filter_candidates_optimistic_catalyst(
    ctx: RunContext,
    items: list[Any],
    *,
    now: float,
) -> tuple[list[Any], list[tuple[str, str]]]:
    """Screen candidates with the deterministic exit gate.

    Every candidate is priced from measured inputs only: a deterministic event
    timestamp, a measured reward yield, and measured fill/flatten telemetry.  A
    candidate the gate cannot price is excluded (the ``$40 super safe`` mode),
    never quoted on a guess.  The returned ``missing`` list is populated only
    when an LLM catalyst coordinator was explicitly opted into; it is research
    input and never part of the exit decision.
    """
    if not items:
        ctx._pending_catalyst_targets = []
        return [], []
    ordered_items, _targets = refresh_marginal_opportunities(ctx, items, now=now)
    coord = getattr(ctx, "catalyst_coordinator", None)
    db_path = _resolve_catalyst_db_path(ctx)
    cached_map: dict[str, Any] = {}
    if coord is not None and db_path:
        cids = [
            str(item.get("condition_id") or "")
            if isinstance(item, dict)
            else str(getattr(item, "condition_id", "") or "")
            for item in ordered_items
        ]
        cids = [cid for cid in cids if cid]
        if cids:
            cached_map = get_cached_catalyst_analyses_bulk(db_path, cids, now=now)

    kept: list[Any] = []
    missing: list[tuple[str, str]] = []
    targets: list[tuple[str, str, float]] = []
    excluded_reasons: dict[str, int] = {}
    for item in ordered_items:
        if isinstance(item, dict):
            cid = str(item.get("condition_id") or "")
            question = str(item.get("question") or "")
            prio = float(item.get("marginal_yield_per_dollar_day") or 0.0)
        else:
            cid = str(getattr(item, "condition_id", "") or "")
            question = str(getattr(item, "question", "") or "")
            prio = compute_marginal_opportunity_score(item)
        if not cid:
            kept.append(item)
            continue
        reason = gate_exit_reason(item, now)
        if reason is not None:
            excluded_reasons[reason] = excluded_reasons.get(reason, 0) + 1
            log.debug(f"[EXIT GATE] Excluding {cid[:12]} from switch candidates: {reason}")
            continue
        if coord is not None and question:
            cached = cached_map.get(cid)
            if cached is None:
                missing.append((cid, question))
                targets.append((cid, question, prio))
            elif isinstance(item, dict):
                item["catalyst_analysis"] = cached
        kept.append(item)
    if excluded_reasons:
        summary = ", ".join(
            f"{reason}={count}"
            for reason, count in sorted(
                excluded_reasons.items(), key=lambda kv: (-kv[1], kv[0])
            )
        )
        log.info(
            f"[EXIT GATE] Excluded {sum(excluded_reasons.values())} switch "
            f"candidate(s): {summary}"
        )
    ctx._pending_catalyst_targets = targets
    return kept, missing

def _enqueue_missing_catalysts(
    ctx: RunContext,
    missing: list[Any],
    now: float,
    *,
    replace_pending: bool = True,
) -> None:
    coord = getattr(ctx, "catalyst_coordinator", None)
    if coord is not None and missing:
        targets = getattr(ctx, "_pending_catalyst_targets", None)
        payload = targets if (targets and len(targets) == len(missing)) else missing
        try:
            coord.enqueue(payload, replace_pending=replace_pending, now_ts=now)
        except TypeError:
            coord.enqueue([(x[0], x[1]) for x in missing], now_ts=now)


def _cooldown_eviction_decision(
    ctx: RunContext,
    *,
    old_cid: str,
    old_question: str,
    excluded: set[str],
    reason: str = "volatility_cooldown_eviction",
) -> SwitchDecision | None:
    """Find the best replacement market directly via live microstructure scan on eviction."""
    from polymarketbot.strategy.reward.scanner import find_optimal_lp_markets

    skip_neg_risk = _skip_neg_risk_for_ctx(ctx)
    scan_kwargs = _supported_scan_kwargs(
        find_optimal_lp_markets,
        live_lp_scan_kwargs(ctx.trading_bankroll, limit_output=15),
    )
    cands = find_optimal_lp_markets(**scan_kwargs)
    for c in cands:
        cid = str(c.get("condition_id") or "")
        raw_mkt = c.get("raw_market") or {}
        if not cid or cid in excluded:
            continue
        if skip_neg_risk and bool(raw_mkt.get("neg_risk")):
            continue
        opp = _candidate_to_opportunity(c)
        net_est = float(opp.net_expected_yield)
        return SwitchDecision(
            timestamp=time.time(),
            should_switch=True,
            from_condition_id=old_cid,
            to_condition_id=cid,
            from_question=old_question,
            to_question=opp.question,
            y_net_from=0.0,
            y_net_to=net_est,
            expected_gain_per_day=net_est,
            switching_cost_usd=0.0,
            amortized_cost_per_day=0.0,
            hurdle_threshold=0.0,
            reason=reason,
            candidate=opp,
        )
    return None


def _rescan_with_measured_friction(
    ctx: RunContext,
    live_yield: float | None,
    *,
    force_cooldown_evict: bool = False,
    evict_reason: str = "volatility_cooldown_eviction",
) -> SwitchDecision | None:
    """Rank candidates, price the crossing into the best one, then apply the hurdle.

    ``SwitchingConfig.crossing_spread_friction_pct`` is a measurement of the
    *candidate*, not a property of the active market, so it is re-measured for
    the top candidate on every scan. A missing book or fee schedule leaves it
    ``None``, which makes the switching cost infinite and keeps the current
    market: the refusal is the correct answer, and the log names the missing
    input.
    """
    from polymarketbot.strategy.reward.scanner import (
        OpportunityScanner,
        find_optimal_lp_markets,
    )

    switcher = ctx.switcher
    if switcher is None:
        return None
    is_plain_opp_scanner = (
        type(switcher.scanner) is OpportunityScanner
        and getattr(switcher.scanner.scan_and_rank_markets, "__func__", None)
        is OpportunityScanner.scan_and_rank_markets
    )
    ranked: list[Any] = []
    if not is_plain_opp_scanner:
        try:
            ranked = list(
                switcher.scanner.scan_and_rank_markets(
                    allocated_capital_usd=switcher.allocated_capital_usd,
                    quote_horizon_s=switcher.quote_horizon_s,
                )
            )
        except Exception as exc:  # noqa: BLE001 - a refusal must not kill the rescan
            # One market whose hold is outside the measured markout support must
            # not abort the whole rescan: treat it as no ranked candidate and
            # let the full-universe supplement below decide.
            log.warning(f"[MARKET SWITCH] Ranked rescan refused: {exc}")
            ranked = []
    if isinstance(switcher.scanner, OpportunityScanner):
        lp_fn = getattr(getattr(ctx, "deps", None), "find_optimal_lp_markets", None) or find_optimal_lp_markets
        try:
            lp_kwargs = _supported_scan_kwargs(
                lp_fn,
                live_lp_scan_kwargs(switcher.allocated_capital_usd, limit_output=None),
            )
            full_cands = lp_fn(**lp_kwargs) or []
        except Exception as exc:  # noqa: BLE001 - keep fallback results if universe scan errors
            log.log("NOTIFY", f"[MARKET SWITCH] Full-universe rescan supplement failed: {exc}")
            full_cands = []
        if is_plain_opp_scanner and not full_cands:
            try:
                ranked = list(
                    switcher.scanner.scan_and_rank_markets(
                        allocated_capital_usd=switcher.allocated_capital_usd,
                        quote_horizon_s=switcher.quote_horizon_s,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - a refusal must not kill the rescan
                log.warning(f"[MARKET SWITCH] Ranked rescan refused: {exc}")
                ranked = []
        skip_neg_risk = _skip_neg_risk_for_ctx(ctx)
        by_cid = {opp.condition_id: opp for opp in ranked}
        for c in full_cands:
            cid = str(c.get("condition_id") or "")
            raw_mkt = c.get("raw_market") or {}
            if not cid:
                continue
            if skip_neg_risk and bool(raw_mkt.get("neg_risk") if isinstance(raw_mkt, dict) else False):
                continue
            if c.get("fill_unmeasured"):
                # No measured fill pricing: its payout is a gross number the
                # spread optimizer will refuse by name at migration. Ranking it
                # as a switch target wastes a whole scan per refusal.
                continue
            opp = _candidate_to_opportunity(c)
            prev = by_cid.get(cid)
            if prev is None or opp.net_expected_yield > prev.net_expected_yield:
                by_cid[cid] = opp
        ranked = sorted(
            by_cid.values(), key=lambda item: float(item.net_expected_yield), reverse=True
        )
    ranked, missing_catalysts = filter_candidates_optimistic_catalyst(ctx, ranked, now=time.time())
    ctx._pending_catalyst_enqueue = missing_catalysts
    # Keep the active market's own yield current when it is actively quoting,
    # so both sides of the comparison come from one scan. When volatility
    # cooldown has paused quoting (`force_cooldown_evict`), its realized
    # earn rate is 0 rather than the unpaused scanner projection.
    active = switcher.active_opportunity
    if active is not None:
        if force_cooldown_evict:
            active.net_expected_yield = float(live_yield if live_yield is not None else 0.0)
        else:
            measured = next(
                (opp for opp in ranked if opp.condition_id == active.condition_id), None
            )
            if measured is not None:
                switcher.refresh_active_market(measured)
            elif live_yield is not None:
                active.net_expected_yield = float(live_yield)

    excluded = (
        set(getattr(ctx, "switch_excluded_conditions", set()))
        | active_cooldown_cids(ctx, time.time())
    )
    eval_excluded = set(excluded)
    if force_cooldown_evict and active is not None and active.condition_id:
        eval_excluded.add(active.condition_id)
    top = next((opp for opp in ranked if opp.condition_id not in eval_excluded), None)
    if top is not None and (active is None or top.condition_id != active.condition_id):
        token_yes = str(top.tokens[0].token_id) if top.tokens else ""
        switcher.config.crossing_spread_friction_pct = measure_crossing_friction_pct(
            condition_id=top.condition_id,
            token_yes=token_yes,
            http_session=ctx.l2_session,
        )
    switcher.check_opportunity_switch(ranked, exclude_condition_ids=eval_excluded)
    decision = switcher.last_decision
    if not force_cooldown_evict:
        decision = _apply_accrual_hurdle(
            decision, active, now=time.time(), live_yield=live_yield
        )
    if force_cooldown_evict and (decision is None or not decision.should_switch):
        fallback = _cooldown_eviction_decision(
            ctx,
            old_cid=str(ctx.market.get("condition_id") or ""),
            old_question=str(ctx.market.get("question") or ""),
            excluded=eval_excluded,
            reason=evict_reason,
        )
        if fallback is not None:
            return fallback
    return decision


def _next_utc_reset_ts(now: float) -> float:
    """The venue's next daily reward boundary (00:00 UTC)."""
    stamp = datetime.fromtimestamp(now, UTC)
    reset = stamp.replace(hour=0, minute=0, second=0, microsecond=0)
    if reset.timestamp() <= now:
        reset = reset + timedelta(days=1)
    return reset.timestamp()


def _apply_accrual_hurdle(
    decision: SwitchDecision | None,
    active: Any,
    *,
    now: float,
    live_yield: float | None = None,
) -> SwitchDecision | None:
    """Refuse a switch whose gain over the remaining day cannot pay the ramp.

    Scored reward minutes are per-epoch (1440/day) and are never forfeited; a
    switch costs about ten minutes of the current market's rate while the new
    quotes ramp and the old ones are pulled. Staying is worth
    ``old_rate * T``; switching is worth ``new_rate * T - old_rate * 10/1440``
    where ``T`` is the days left before the 00:00 UTC reset. Move only when the
    right-hand side is larger.
    """
    if decision is None or not decision.should_switch:
        return decision
    # The realized rate the engine is actually accruing is the honest "old
    # rate"; the scanner projection is the fallback before the first epoch.
    realized = float(live_yield) if live_yield is not None and float(live_yield) > 0.0 else 0.0
    projected = float(getattr(active, "net_expected_yield", 0.0) or 0.0) if active is not None else 0.0
    old_rate = realized if realized > 0.0 else projected
    if old_rate <= 0.0:
        return decision
    t_days = max(0.0, (_next_utc_reset_ts(now) - now) / 86_400.0)
    penalty = old_rate * (10.0 / 1_440.0)
    gain_over_day = float(decision.expected_gain_per_day) * t_days
    if gain_over_day <= penalty:
        log.info(
            f"[MARKET SWITCH] refused: expected gain ${float(decision.expected_gain_per_day):+.2f}/day "
            f"over the remaining {t_days * 24.0 * 60.0:.0f} min = ${gain_over_day:.4f} "
            f"does not beat the 10-minute accrual penalty ${penalty:.4f} of the "
            f"current ${old_rate:.2f}/day market; keeping it"
        )
        return None
    return decision


def _hostile_market_reason_for_engine(
    engine: Any, market: dict[str, Any], now: float
) -> str | None:
    """Detect cooldown or hostile post-open bot churn on a flat market."""
    if not market.get("auto_selected") or engine is None:
        return None
    cid = str(market.get("condition_id") or "")
    pos = engine.get_position(cid) if cid and hasattr(engine, "get_position") else None
    is_flat = bool(pos is None or (abs(pos.shares_yes) < 1e-6 and abs(pos.shares_no) < 1e-6))
    if not is_flat:
        return None

    rm = getattr(engine, "risk_manager", None)
    if rm is not None and callable(getattr(rm, "is_in_cooldown", None)):
        in_cooldown = bool(
            rm.is_in_cooldown(market.get("token_yes", ""), now)
            or rm.is_in_cooldown(market.get("token_no", ""), now)
        )
        if in_cooldown:
            return "volatility_cooldown"
    is_vol_cd = getattr(engine, "is_volatility_cooldown_active", None)
    if callable(is_vol_cd) and is_vol_cd():
        return "volatility_cooldown"
    if float(getattr(engine, "_volatility_cooldown_until", 0.0) or 0.0) > now:
        return "volatility_cooldown"

    if bool(getattr(engine, "_no_quotable_legs", False)):
        # Both legs refused a band-scoring price (queue-aware veto on a
        # book whose touch sits outside the reward band): the slot earns
        # $0 live at ANY cash level, so the insufficient-lot rescue below
        # (top-up / hold unquoted for the next allocation) can only loop
        # — the allocator re-funds the same cold-priced market forever
        # while its capital sits free (2026-12-12: 7 slots, ~$440 idle).
        # Drain the flat slot and exclude the condition from re-picks
        # until a later universe scan re-prices it from a fresh book.
        return "no_quotable_leg"

    if bool(getattr(engine, "_min_size_suppressed", False)) or bool(
        getattr(engine, "_min_size_rotation_pending", False)
    ):
        # The slot's capital cannot fund the venue's integer lot: it places no
        # quote, so the rewards it accrued before the refusal are not evidence
        # that it can still earn. Checked before the accrued-rewards gate so a
        # suppressed slot is always rescued or rotated.
        return "insufficient_lot_cash"

    accrued = float(getattr(engine, "actual_market_reward_usd", 0.0) or 0.0)
    if accrued > 0.0:
        return None

    entry_ts = float(getattr(engine, "_market_entry_ts", now) or now)
    window_s = float(MARKET_STATUS_INTERVAL)
    if now - entry_ts < window_s:
        return None

    cutoff = now - window_s
    cadence_s = max(float(getattr(engine, "min_reprice_interval_s", 2.0) or 2.0), 1.0)
    replaces = sum(
        1
        for t in (getattr(engine, "_market_reprice_timestamps", None) or ())
        if float(t) >= cutoff
    )
    # Each live replacement destroys at least (3.5s eligibility reset + reprice cadence)
    # of earning time; if trailing replacements consume the full window, a hostile
    # bot or book flicker is starving Q_min.
    if float(replaces) * (float(REWARD_ELIGIBILITY_SECONDS) + cadence_s) > window_s:
        return "hostile_bot_churn"

    suppresses = sum(
        1
        for t in (getattr(engine, "_market_suppress_timestamps", None) or ())
        if float(t) >= cutoff
    )
    if float(suppresses) * cadence_s > 0.5 * window_s:
        return "toxic_flow_suppression"
    return None


def _is_flat_zero_reward_cooldown(ctx: RunContext, now: float) -> bool:
    """True when volatility cooldown or hostile bot churn emptied flat unrewarded quotes."""
    return _hostile_market_reason_for_engine(ctx.engine, ctx.market, now) is not None


async def refresh_milp_cache_once(ctx: RunContext, now: float) -> None:
    """Control-plane solve: scan universe, solve global MILP, update cache & top-N Bonsai queue."""
    from polymarketbot.strategy.reward.scanner import find_optimal_lp_markets

    portfolio = getattr(ctx, "portfolio", None)
    if portfolio is None or not getattr(ctx, "slots", None):
        return
    scanner = getattr(ctx.deps, "find_optimal_lp_markets", None) or find_optimal_lp_markets
    scan_budget = max(
        float(ctx.trading_bankroll or 0.0),
        max((float(s.allocated_capital_usd) for s in ctx.slots), default=0.0),
    )
    if scan_budget < 1.0:
        return
    scan_kwargs = _supported_scan_kwargs(
        scanner,
        live_lp_scan_kwargs(scan_budget, limit_output=None),
    )
    try:
        candidates = await asyncio.to_thread(scanner, **scan_kwargs)
    except Exception as exc:  # noqa: BLE001
        log.warning(f"[MILP CACHE] Universe scan failed: {exc}")
        return

    filtered_cands, _missing = filter_candidates_optimistic_catalyst(
        ctx, list(candidates or []), now=now
    )
    active_slots = [s for s in ctx.slots if not s.draining and not s.market_halt_done]
    active_cids = {s.condition_id for s in ctx.slots}
    cooldown_now = active_cooldown_cids(ctx, now)
    excluded = set(getattr(ctx, "switch_excluded_conditions", set())) | cooldown_now
    skip_neg_risk = _skip_neg_risk_for_ctx(ctx)

    cache = getattr(ctx, "milp_cache", None)
    if cache is None:
        cache = ContinuousMilpCache()
        ctx.milp_cache = cache
    try:
        # Keep a candidate across scanner-universe churn until its own screen metrics fail
        # by more than their measured noise; degradation beyond noise leaves immediately.
        filtered_cands, _screen_stats = cache.stabilize_candidates(filtered_cands, now=now)
    except Exception as exc:  # noqa: BLE001 - screen hysteresis must never block a solve
        log.debug(f"[MILP] Screen hysteresis unavailable: {exc}")

    def _solve_bg() -> tuple[Any, list[dict[str, Any]]]:
        enriched_pool: list[dict[str, Any]] = []
        for cand in filtered_cands:
            cid = str(cand.get("condition_id") or "")
            if not cid or cid in excluded:
                continue
            item = _enrich_candidate_for_milp(cand, ctx)
            if item is not None:
                enriched_pool.append(item)
        water: list[float] = []
        plans = solve_portfolio_milp(
            candidates=enriched_pool,
            budget_usd=float(ctx.trading_bankroll or 0.0),
            skip_neg_risk=skip_neg_risk,
            excluded_conditions=excluded,
            now=now,
            water_out=water,
            ctx=ctx,
        )
        cache = getattr(ctx, "milp_cache", None)
        if cache is None:
            cache = ContinuousMilpCache()
            ctx.milp_cache = cache
        # Measured per-market round-trip cost over the catalyst horizon: fees + adverse
        # fill + de-skew spend already paid for this condition. An allocation is retained
        # unless the new solve's marginal-yield gain beats this measured cost.
        switch_costs = {}
        journal_db = getattr(getattr(ctx, "args", None), "db", None)
        if journal_db:
            # Cost window = this run so far: early fills/de-skews price later solves, so the
            # hysteresis is informed by actual venue cost rather than a fixed lookback.
            run_window_s = max(60.0, now - float(getattr(ctx, "start_time", now) or now))
            try:
                switch_costs = measured_switch_costs(journal_db, window_s=run_window_s, now=now)
            except Exception as exc:  # noqa: BLE001 - hysteresis must never block a solve
                log.debug(f"[MILP] switch-cost telemetry unavailable: {exc}")
        cache.update_from_solve(
            budget_usd=float(ctx.trading_bankroll or 0.0),
            plans=plans,
            enriched_candidates=enriched_pool,
            active_cids=active_cids,
            switch_cost_usd_by_cid=switch_costs,
            now=now,
            shadow_lambda_override=water[0] if water else None,
        )
        waitlist = cache.get_waitlist_candidates(
            excluded_conditions=excluded,
            cooldown_conditions=cooldown_now,
            active_conditions=active_cids,
            now=now,
        )
        return cache, waitlist

    cache, waitlist = await asyncio.to_thread(_solve_bg)
    coord = getattr(ctx, "catalyst_coordinator", None)
    if coord is not None:
        book = cache.snapshot()
        _duration = float(getattr(getattr(ctx, "args", None), "duration", 0.0) or 0.0)
        _remaining = (
            max(1.0, _duration - max(0.0, now - float(getattr(ctx, "start_time", now) or now)))
            if _duration > 0.0
            else None
        )
        targets = build_prioritized_catalyst_targets(
            active_slots,
            waitlist,
            waitlist_limit=DEFAULT_WAITLIST_CATALYST_LIMIT,
            coordinator=coord,
            allocations_by_cid=getattr(book, "allocations_by_cid", None),
            compute_horizon_seconds=_remaining,
        )
        if targets:
            try:
                coord.enqueue(targets, replace_pending=True, now_ts=now)
            except TypeError:
                coord.enqueue([(t[0], t[1]) for t in targets], now_ts=now)


async def _micro_validate_waitlist_batch(
    candidates: list[dict[str, Any]],
    *,
    ctx: RunContext,
    max_validate: int = 16,
) -> list[dict[str, Any]]:
    """Concurrently validate top waitlist candidates on live L2 books (~100ms)."""
    if not candidates:
        return []
    session = getattr(ctx, "l2_session", None)
    if session is None:
        session = create_pooled_http_session(32)
    cache = getattr(ctx, "milp_cache", None)
    sem = asyncio.Semaphore(12)
    batch = candidates[: max(1, int(max_validate))]

    async def _check_one(cand: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        cid = str(cand.get("condition_id") or "")
        async with sem:
            res = await asyncio.to_thread(micro_validate_candidate, cand, http_session=session)
        return cid, res

    checked = await asyncio.gather(*[_check_one(c) for c in batch])
    validated: list[dict[str, Any]] = []
    for cid, res in checked:
        if res is not None:
            validated.append(res)
        elif cache is not None and cid:
            cache.invalidate_candidate(cid)
    return validated


async def _deploy_replacement_plan(
    ctx: RunContext,
    plan: dict[str, Any],
    *,
    portfolio: Any,
    feed_stale: bool,
    mode: str,
    now: float,
    sem: asyncio.Semaphore,
    sync_feed_token_map: Any,
    _close_engine_quietly: Any,
    build_engine_for_market: Any,
    size_market_for_allocation: Any,
    MarketSlot: Any,
) -> float | None:
    """Resolve, size, reconcile, seed, and attach one replacement market slot concurrently.

    Returns the effective capital actually deployed, or ``None`` when the plan
    was refused (resolve, measured cap, reconcile or baseline). The caller uses
    the difference between the plan's ask and what was deployed as capital the
    same pass must re-solve.
    """
    cid = plan["condition_id"]
    cand = plan["candidate"]
    session = getattr(ctx, "l2_session", None)
    async with sem:
        try:
            mkt = await asyncio.to_thread(
                resolve_candidate_market_details,
                ctx.deps.resolve_market_details,
                ctx.feed,
                ctx.clob_client,
                cid,
                float(plan["allocated_capital_usd"]),
                cand,
            )
        except (SystemExit, ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
            ctx.switch_excluded_conditions.add(cid)
            log.warning(f"[PORTFOLIO] Cannot resolve replacement {cid[:12]}: {exc}")
            return None
        apply_candidate_metadata_to_market(
            mkt,
            cand,
            expected_net_daily=float(plan["expected_net_daily"]),
        )
        # An unpriceable candidate (no depth measurably fills: insufficient
        # tape/listings data) must retire THIS plan only. Uncaught, it
        # aborted the whole rescan and stranded freed capital every scan
        # while the same candidate ranked first (measured 2026-12-12
        # 17:33 live: $22.56 idle for 6+ minutes).
        from polymarketbot.strategy.sizing import SizingInputsUnmeasured

        try:
            sized = await asyncio.to_thread(
                size_market_for_allocation,
                ctx,
                market=mkt,
                allocation_usd=float(plan["allocated_capital_usd"]),
                remaining_wallet_slack_usd=0.0,
                http_session=session,
                # The candidate's measured score (refreshed by the waitlist
                # micro-validation), never the older market copy.
                competing_score_override=_coerce_float(cand.get("competing_score")),
            )
        except SizingInputsUnmeasured as exc:
            ctx.switch_excluded_conditions.add(cid)
            cache = getattr(ctx, "milp_cache", None)
            if cache is not None:
                cache.invalidate_candidate(cid, now=now)
            log.info(
                f"[PORTFOLIO] Replacement {cid[:12]} unpriceable ({exc}); "
                "excluded, freed capital re-solves to the next candidate."
            )
            return None
        if sized is None:
            # Was silent: idle cash sat unexplained for hours (2026-12-13)
            # because every redeploy plan died here without a log line.
            log.warning(
                f"[PORTFOLIO] Replacement {cid[:12]} sizing refused (no "
                "quotable pair inside its slice); excluded, freed capital "
                "re-solves to the next candidate."
            )
            cache = getattr(ctx, "milp_cache", None)
            if cache is not None:
                cache.invalidate_candidate(cid, now=now)
            return None
        quote_sz, spread_off, effective_cap, spread_policy, comp_score = sized
        gate_reason = _gate_market_at_size(
            mkt, effective_cap, quote_sz, now, candidate=cand
        )
        if gate_reason is not None:
            log.info(
                f"[PORTFOLIO] Exit gate rejects replacement {cid[:12]} at "
                f"${effective_cap:.2f}/{quote_sz:.0f}sh: {gate_reason}; its freed "
                "capital is re-solved to the next valid candidate."
            )
            ctx.switch_excluded_conditions.add(cid)
            cache = getattr(ctx, "milp_cache", None)
            if cache is not None:
                cache.invalidate_candidate(cid, now=now)
            return None
        eng = await asyncio.to_thread(
            build_engine_for_market,
            ctx,
            market=mkt,
            allocated_capital_usd=effective_cap,
            quote_sz=quote_sz,
            spread_off=spread_off,
            comp_score=comp_score,
        )
        try:
            await asyncio.to_thread(eng.reconcile_startup)
        except Exception as exc:  # noqa: BLE001
            log.warning(f"[PORTFOLIO] Reconcile failed for {cid[:12]}: {exc}")
            await _close_engine_quietly(eng)
            return None
        for tok_label, tok_id in (("YES", mkt["token_yes"]), ("NO", mkt["token_no"])):
            try:
                snap = await asyncio.to_thread(ctx.feed.get_book_sync, tok_id)
                if snap is not None and (snap.bids or snap.asks):
                    await asyncio.to_thread(eng.on_book_update, tok_label, snap.bids, snap.asks)
            except Exception as exc:  # noqa: BLE001
                log.debug(f"[PORTFOLIO] Initial {tok_label} book sync failed for {cid[:12]}: {exc}")
        finalize = getattr(eng, "finalize_initial_baseline", None)
        if callable(finalize) and not finalize():
            await _close_engine_quietly(eng)
            return None
        if ctx.recorder is not None:
            eng.event_hook = ctx.recorder.record_event
        sess_id = None
        if hasattr(eng, "record_reward_market_session_start"):
            sess_id = await asyncio.to_thread(
                eng.record_reward_market_session_start,
                condition_id=cid,
                question=str(mkt.get("question", "")),
                selection_reason="portfolio_milp_deploy",
                daily_reward=mkt.get("daily_reward"),
                expected_payout_usd=mkt.get("expected_payout_usd"),
                quote_size=quote_sz,
                spread_offset_cents=spread_off,
                native_daily_rate=mkt.get("native_daily_rate"),
                sponsored_daily_rate=mkt.get("sponsored_daily_rate"),
                sponsored_share=mkt.get("sponsored_share"),
                sponsors_count=mkt.get("sponsors_count"),
                started_ts=now,
                mode=mode,
            )
            try:
                eng._active_reward_session_id = sess_id
            except AttributeError:
                pass
        slot = MarketSlot(
            market=mkt,
            engine=eng,
            allocated_capital_usd=effective_cap,
            quote_sz=quote_sz,
            spread_off=spread_off,
            spread_policy=spread_policy,
            comp_score=comp_score,
            market_session_id=sess_id,
            expected_daily_usd=float(mkt.get("expected_payout_usd") or 0.0),
        )
        portfolio.attach_slot(slot)
        ctx.slots.append(slot)
        eng.trading_enabled = not feed_stale and bool(ctx.feed.is_ws_connected)
        log.log("NOTIFY", 
            f"[PORTFOLIO] Deployed freed ${effective_cap:.2f} into '{mkt['question'][:40]}' "
            f"({quote_sz:.0f}sh @ {spread_off:.2f}c) {market_url(mkt)}"
        )
        return float(effective_cap)


async def _drain_and_deploy_portfolio(ctx: RunContext, now: float, feed_stale: bool) -> None:
    """Cleanly close drained slots once flat and fill free budget via MILP."""
    from polymarketbot.live.supervisor.feed import sync_feed_token_map
    from polymarketbot.live.supervisor.helpers import _close_engine_quietly
    from polymarketbot.live.supervisor.portfolio import (
        MarketSlot,
        apply_slot_capital_allocation,
        build_engine_for_market,
        rebalance_active_portfolio,
        rotate_crowded_slots,
        size_market_for_allocation,
    )
    from polymarketbot.strategy.reward.scanner import find_optimal_lp_markets

    portfolio = ctx.portfolio
    if portfolio is None:
        return

    # 1. Finalize any slots marked for draining once quotes are cancelled & flat.
    removed_any = False
    for slot in list(ctx.slots):
        if not slot.draining:
            continue
        cancel_raised = False
        if not slot.quotes_cancelled:
            try:
                slot.quotes_cancelled = bool(await asyncio.to_thread(slot.engine.cancel_all_quotes))
            except Exception as exc:  # noqa: BLE001
                cancel_raised = True
                log.warning(f"[PORTFOLIO] Drain cancel failed for {slot.condition_id[:12]}: {exc}")
        if not slot.quotes_cancelled and not cancel_raised:
            # Cancel-all now actively cancels every venue-listed id
            # (even untracked ones) and re-reads before reporting
            # (engine/lifecycle.py). A listing that STILL holds ids
            # after that active round is venue cache lag over terminal
            # orders; tracked-live empty here + the flat check below
            # is then the deterministic empty condition for this
            # engine — a tracked order still live would block below.
            active_quotes = getattr(slot.engine, "active_quotes", None)
            if isinstance(active_quotes, dict) and not any(
                str(qd.get("order_id") or "")
                for qd in active_quotes.values()
                if isinstance(qd, dict)
            ):
                slot.quotes_cancelled = True
                log.info(
                    f"[PORTFOLIO] Drain finalize {slot.condition_id[:12]}: no tracked "
                    "live quotes remain (venue listing lags terminal orders); proceeding."
                )
        if not slot.quotes_cancelled:
            continue
        pos = slot.engine.get_position(slot.condition_id) if hasattr(slot.engine, "get_position") else None
        is_flat = bool(pos is None or (abs(pos.shares_yes) <= 1e-6 and abs(pos.shares_no) <= 1e-6))
        if not is_flat:
            continue
        if hasattr(slot.engine, "close_reward_market_session"):
            await asyncio.to_thread(
                slot.engine.close_reward_market_session,
                slot.market_session_id,
                ended_ts=now,
                end_reason=slot.drain_reason or "portfolio_rebalance",
                accrued_reward_usd=getattr(slot.engine, "actual_market_reward_usd", None),
            )
        _planned_cid = str(getattr(slot, "planned_incoming_cid", "") or "")
        if _planned_cid:
            ctx._drained_planned_cid = _planned_cid  # type: ignore[attr-defined]
        await _close_engine_quietly(slot.engine)
        portfolio.detach_slot(slot.condition_id)
        if slot in ctx.slots:
            ctx.slots.remove(slot)
        removed_any = True
        log.info(f"[PORTFOLIO] Closed drained slot {slot.condition_id[:12]} ({slot.drain_reason or 'rebalance'}).")

    if removed_any and ctx.slots:
        ctx.market = ctx.slots[0].market
        ctx.engine = ctx.slots[0].engine
        sync_feed_token_map(ctx)

    force_rebalance = bool(getattr(ctx, "budget_rebalance_needed", False)) or removed_any
    bankroll = float(getattr(ctx, "trading_bankroll", 0.0) or 0.0)
    scan_interval = dynamic_scan_interval(bankroll)
    log.info(
        f"[SCAN POLICY] multi-market re-scan interval {scan_interval:.0f}s "
        f"for bankroll ${bankroll:,.2f}"
    )
    if not force_rebalance and (now - ctx.last_market_switch_scan) < scan_interval:
        return
    ctx.last_market_switch_scan = now
    ctx.budget_rebalance_needed = False
    if feed_stale:
        return

    # 2. Rescue bricked minimum-size flat slots when free budget exists; drain unrescuable ones & cooldown/hostile slots.
    free_before_drain = max(
        0.0,
        float(ctx.trading_bankroll or 0.0)
        - sum(
            float(s.allocated_capital_usd)
            for s in ctx.slots
            # A draining slot's capital is still locked until it closes; only
            # halted slots release theirs. Omitting draining slots here let a
            # top-up or deploy spend capital the drain had not returned yet.
            if not s.market_halt_done
        ),
    )
    for slot in list(ctx.slots):
        if slot.draining or slot.market_halt_done:
            continue
        reason = _hostile_market_reason_for_engine(slot.engine, slot.market, now)
        if reason == "insufficient_lot_cash" and free_before_drain > 0.05:
            min_sz = float(getattr(slot.engine, "rewards_min_size", 0.0) or 0.0)
            tick_u = max(0.01, float(getattr(slot.engine, "tick_size", 0.01) or 0.01))
            # Rescue to the measured lot, not a guessed increment. The quoting
            # layer publishes the pair prices and 0.01-share floor it last priced
            # from the live book; that notional plus one tick of repricing is
            # the capital the slot must hold to be quotable. Without a
            # published lot, fall back to the rewards minimum at the cheaper
            # leg (a matched pair costs at most that many dollars).
            from polymarketbot.live.quoting import get_live_pair_lot

            live = get_live_pair_lot(slot.condition_id)
            if live is not None:
                live_yes, live_no, live_floor = live
                lot_capital = float(live_floor) * (
                    float(live_yes) + float(live_no) + tick_u
                )
            else:
                lot_capital = min_sz * max(tick_u, 1.0 - tick_u)
            rescue_cap = round(max(float(slot.allocated_capital_usd), lot_capital), 2)
            need = max(0.0, rescue_cap - float(slot.allocated_capital_usd))
            if min_sz > 0.0 and need <= free_before_drain + 1e-6:
                if apply_slot_capital_allocation(ctx, slot, rescue_cap, remaining_wallet_slack_usd=0.0, now=now):
                    slot.engine._min_size_suppressed = False
                    slot.engine._min_size_rotation_pending = False
                    slot.engine._quote_floor_unfunded = False
                    free_before_drain = max(0.0, free_before_drain - need)
                    log.info(
                        f"[PORTFOLIO] Topped up bricked slot {slot.condition_id[:12]} -> ${rescue_cap:.2f} "
                        f"to clear the ${lot_capital:.2f} measured integer lot."
                    )
                    continue
        pre_event_reason = gate_exit_reason(slot, now)
        drain_why = reason or pre_event_reason
        if drain_why == "insufficient_lot_cash":
            # The slot cannot fund the venue's integer lot right now. Closing
            # it forfeits the pool's day accrual and re-enters elsewhere; the
            # MILP rescan (every scan interval) reallocates capital. Hold the
            # slot unquoted until then instead of draining it.
            # Once per episode: while already halted for this reason,
            # repeating warn+halt re-cancels venue orders and re-logs
            # every pass (2026-12-13 00:15: identical WARNING + cancel
            # churn each ~13s pass). The rescue branch above (or a
            # resize) is what clears it, via apply_slot_capital_allocation.
            if getattr(slot.engine, "trading_enabled", True):
                log.warning(
                    f"[PORTFOLIO] {slot.condition_id[:12]} cannot fund the venue lot "
                    "with free cash; holding the slot unquoted for the next allocation"
                )
                slot.engine.halt_trading("insufficient lot cash", cancel=True)
            drain_why = None
        if drain_why == "volatility_cooldown":
            # The breaker already cancelled the quotes and suppresses quoting
            # for its measured cooldown (234-900 s). Draining the slot instead
            # forfeits the day's accrual in that pool and re-enters elsewhere
            # with a fresh epoch. A 60 s jump is a pause signal, not a
            # permanent exit; the exit kernel's own variance cutoff still
            # drains the market when it is structurally too dangerous.
            # Warn once per cooldown episode, not every scan pass while the
            # hold runs (2026-12-12 live: identical WARNING each minute).
            _cd_until = float(getattr(slot.engine, "_volatility_cooldown_until", 0.0) or 0.0)
            if float(getattr(slot, "_cd_warned_until", 0.0) or 0.0) != _cd_until:
                slot._cd_warned_until = _cd_until  # type: ignore[attr-defined]
                log.warning(
                    f"[PORTFOLIO] '{str(slot.market.get('question') or slot.condition_id[:12])[:40]}' "
                    "volatility cooldown; pausing quotes and keeping the slot"
                )
            drain_why = None
        if drain_why == "missing_hourly_lr_yield":
            # A missing yield measurement is not an exit: the slot was funded
            # from a measured positive yield and its inventory is real. Draining
            # it here dumps a filled position on a transient API/epoch failure.
            # Keep the slot, keep the inventory; the next epoch retries the read.
            log.warning(
                f"[PORTFOLIO] {slot.condition_id[:12]} has no measured hourly LR "
                "yield this cycle; keeping the slot and its inventory (a missing "
                "measurement is not an exit)."
            )
            drain_why = None
        if drain_why is not None:
            slot.draining = True
            slot.drain_reason = drain_why
            slot.drain_finalize_kicked = False
            slot.engine.halt_trading(drain_why.replace("_", " "), cancel=False)
            if drain_why == "volatility_cooldown":
                started_ts, until_ts = extract_engine_cooldown_window(slot.engine, slot.market, now)
                record_condition_cooldown(
                    ctx,
                    condition_id=slot.condition_id,
                    started_ts=started_ts,
                    until_ts=until_ts,
                    reason=drain_why,
                )
            elif drain_why != "insufficient_lot_cash":
                ctx.switch_excluded_conditions.add(slot.condition_id)
            log.info(
                f"[PORTFOLIO] Draining {drain_why} slot {slot.condition_id[:12]}."
            )

    active_slots = [s for s in ctx.slots if not s.draining and not s.market_halt_done]
    committed_cap = sum(float(s.allocated_capital_usd) for s in active_slots)
    skip_neg_risk = _skip_neg_risk_for_ctx(ctx)

    # Fast drawdown path: cut two-sidedly immediately without waiting on a universe scan.
    if committed_cap > float(ctx.trading_bankroll) + 1e-6:
        await asyncio.to_thread(
            rebalance_active_portfolio,
            ctx,
            new_candidates=[],
            skip_neg_risk=skip_neg_risk,
            now=now,
        )
        return

    free_cap = round(max(0.0, float(ctx.trading_bankroll) - committed_cap), 2)
    scan_budget = (
        free_cap
        if free_cap >= 1.0
        else max(
            (float(s.allocated_capital_usd) for s in active_slots),
            default=float(ctx.trading_bankroll or 0.0),
        )
    )
    if scan_budget < 1.0:
        return

    active_cids = {s.condition_id for s in ctx.slots}
    cooldown_now = active_cooldown_cids(ctx, now)
    cache = getattr(ctx, "milp_cache", None)
    cached_book = cache.snapshot() if cache is not None else None
    if cached_book is not None and cached_book.ranked_waitlist:
        waitlist_cands = cache.get_waitlist_candidates(
            excluded_conditions=ctx.switch_excluded_conditions,
            cooldown_conditions=cooldown_now,
            active_conditions=active_cids,
            now=now,
        )
        filtered_cands, _missing = filter_candidates_optimistic_catalyst(
            ctx, waitlist_cands, now=now
        )
        if filtered_cands and (free_cap >= 1.0 or (now - ctx.last_market_switch_scan) >= MARKET_STATUS_INTERVAL):
            filtered_cands = await _micro_validate_waitlist_batch(
                filtered_cands, ctx=ctx, max_validate=16
            )
    else:
        scanner = getattr(ctx.deps, "find_optimal_lp_markets", None) or find_optimal_lp_markets
        try:
            free_kwargs = _supported_scan_kwargs(
                scanner,
                live_lp_scan_kwargs(scan_budget, limit_output=None),
            )
            candidates = await asyncio.to_thread(
                scanner,
                **free_kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning(f"[PORTFOLIO] Freed-capital scan failed: {exc}")
            return
        # Guard against concurrent equity change landing while the universe scan was in flight.
        if (
            getattr(ctx, "rescan_plan_budget_usd", None) is not None
            and abs(float(ctx.trading_bankroll) - float(ctx.rescan_plan_budget_usd)) > 1e-6
        ):
            log.info(
                "[PORTFOLIO BUDGET] Target budget shifted mid-scan "
                f"(${float(ctx.rescan_plan_budget_usd):.2f} -> ${float(ctx.trading_bankroll):.2f}); "
                "deferring stale deployment until re-planned."
            )
            ctx.budget_rebalance_needed = True
            return
        filtered_cands, missing_cands = filter_candidates_optimistic_catalyst(
            ctx, list(candidates or []), now=now
        )
        _enqueue_missing_catalysts(ctx, missing_cands, now, replace_pending=True)

    await asyncio.to_thread(
        rotate_crowded_slots,
        ctx,
        candidates=filtered_cands,
        skip_neg_risk=skip_neg_risk,
        now=now,
    )
    if free_cap < 1.0:
        return
    mode = "dry_run" if (ctx.args.dry_run or not ctx.args.live) else "live"
    deploy_sem = asyncio.Semaphore(12)

    def _free_budget_now() -> float:
        committed = sum(
            float(s.allocated_capital_usd)
            for s in (getattr(ctx, "slots", None) or [])
            if not s.market_halt_done
        )
        return round(max(0.0, float(ctx.trading_bankroll or 0.0) - committed), 2)

    min_pair_step = _smallest_pair_unit_cost(ctx)
    remaining_cands = [
        c
        for c in filtered_cands
        if str(c.get("condition_id") or "")
        not in (ctx.switch_excluded_conditions | cooldown_now | active_cids)
    ]
    _planned_cid = str(getattr(ctx, "_drained_planned_cid", "") or "")
    if _planned_cid:
        ctx._drained_planned_cid = ""
        remaining_cands.sort(
            key=lambda c: 0
            if str(c.get("condition_id") or "") == _planned_cid
            else 1
        )
    tried: set[str] = set()
    deployed_any = False
    while True:
        plans = await asyncio.to_thread(
            rebalance_active_portfolio,
            ctx,
            new_candidates=[
                c
                for c in remaining_cands
                if str(c.get("condition_id") or "") not in tried
            ],
            skip_neg_risk=skip_neg_risk,
            now=now,
        )
        if not plans:
            break
        deploy_results = await asyncio.gather(
            *[
                _deploy_replacement_plan(
                    ctx,
                    plan,
                    portfolio=portfolio,
                    feed_stale=feed_stale,
                    mode=mode,
                    now=now,
                    sem=deploy_sem,
                    sync_feed_token_map=sync_feed_token_map,
                    _close_engine_quietly=_close_engine_quietly,
                    build_engine_for_market=build_engine_for_market,
                    size_market_for_allocation=size_market_for_allocation,
                    MarketSlot=MarketSlot,
                )
                for plan in plans
            ],
            return_exceptions=True,
        )
        # One plan's unexpected failure retires that plan only; freed
        # capital re-solves to the next candidate in this same pass.
        deployed_caps: list[float | None] = []
        for plan, res in zip(plans, deploy_results):
            if isinstance(res, BaseException):
                failed_cid = str(plan.get("condition_id") or "")
                ctx.switch_excluded_conditions.add(failed_cid)
                log.warning(
                    f"[PORTFOLIO] Replacement {failed_cid[:12]} failed to "
                    f"deploy ({res}); excluded, capital re-solves."
                )
                deployed_caps.append(None)
            else:
                deployed_caps.append(res)
        # A plan that could not be sized retires this pass; its capital stays in
        # the pool and the next iteration solves it out to the next-best
        # candidate immediately, instead of idling until the next 60 s cycle.
        tried.update(
            str(plan.get("condition_id") or "")
            for plan, cap in zip(plans, deployed_caps)
            if cap is None
        )
        if any(cap is not None for cap in deployed_caps):
            deployed_any = True
        if _free_budget_now() + 1e-9 < min_pair_step:
            break
        active_now = {s.condition_id for s in (getattr(ctx, "slots", None) or [])}
        pending = [
            c
            for c in remaining_cands
            if str(c.get("condition_id") or "") not in tried
            and str(c.get("condition_id") or "") not in active_now
        ]
        if not pending:
            break
        remaining_cands = pending
    if deployed_any and ctx.slots:
        ctx.market = ctx.slots[0].market
        ctx.engine = ctx.slots[0].engine
        sync_feed_token_map(ctx)


async def rewards_rescan(ctx: RunContext, now: float, feed_stale: bool) -> None:
    """Re-scan the rewards universe on the market-lifecycle cadence."""
    if getattr(ctx.args, "pin_markets", None):
        # Pinned test basket: composition is operator-fixed for the run; a
        # MILP re-solve would replace the pins with funded reward markets.
        if not getattr(ctx, "_pin_rescan_logged", False):
            ctx._pin_rescan_logged = True
            log.info(
                "[MARKET SWITCH] pinned basket active; rescan/re-solve disabled "
                "for the whole run"
            )
        return
    if getattr(ctx, "portfolio", None) is not None and getattr(ctx, "slots", None):
        try:
            await _drain_and_deploy_portfolio(ctx, now, feed_stale)
        except Exception as exc:  # noqa: BLE001 - one refused market must not kill the rescan
            from polymarketbot.strategy.sizing import SizingInputsUnmeasured

            if isinstance(exc, SizingInputsUnmeasured):
                log.warning(
                    "[MARKET SWITCH] Portfolio rescan refused a candidate's "
                    f"measurement; keeping the current portfolio: {exc}"
                )
            else:
                log.error(f"[MARKET SWITCH] Portfolio rescan failed: {exc}")
        return
    # -- Rewards re-scan & opportunistic switch (every 60 s) -------------
    # The 60s scan stays (operator-stated 2026-12-12): decisions and
    # rotations always price on data <60s old. Frequency is bounded at
    # EXECUTION by SWITCH_MIN_INTERVAL_S, not by scanning less often.
    if ctx.switcher is not None and now - ctx.last_market_switch_scan >= MARKET_STATUS_INTERVAL:
        ctx.last_market_switch_scan = now
        hostile_reason = _hostile_market_reason_for_engine(ctx.engine, ctx.market, now)
        pre_event_reason = _active_catalyst_exit_reason(
            ctx, str(ctx.market.get("condition_id") or ""), now
        )
        evict_why = hostile_reason or pre_event_reason
        cooldown_evict = evict_why is not None
        if feed_stale or ctx.market_halt_done:
            log.debug(
                "[MARKET SWITCH] Re-scan skipped while quoting is halted "
                f"(feed_stale={feed_stale}, market_halt_done={ctx.market_halt_done})."
            )
        else:
            if cooldown_evict and evict_why is not None:
                cid_now = str(ctx.market.get("condition_id") or "")
                if evict_why == "volatility_cooldown":
                    started_ts, until_ts = extract_engine_cooldown_window(
                        ctx.engine, ctx.market, now
                    )
                    record_condition_cooldown(
                        ctx,
                        condition_id=cid_now,
                        started_ts=started_ts,
                        until_ts=until_ts,
                        reason=evict_why,
                    )
                else:
                    ctx.switch_excluded_conditions.add(cid_now)
                log.log("NOTIFY", 
                    "[SWITCH PLANNED] rotate "
                    f"'{str(ctx.market.get('question') or ctx.market['condition_id'][:12])[:40]}' "
                    f"(evict: {evict_why})"
                )
            try:
                live_yield = (
                    0.0
                    if cooldown_evict
                    else float(ctx.engine.get_current_daily_yield())
                )
            except Exception as exc:  # noqa: BLE001 - a measurement must not stop supervision
                live_yield = None
                log.warning(f"[MARKET SWITCH] Live yield measurement failed: {exc}")
            evict_decision_reason = f"{evict_why or 'volatility_cooldown'}_eviction"
            ctx._pending_catalyst_enqueue = []
            try:
                decision: SwitchDecision | None = await asyncio.to_thread(
                    lambda: _rescan_with_measured_friction(
                        ctx,
                        live_yield,
                        force_cooldown_evict=cooldown_evict,
                        evict_reason=evict_decision_reason,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - keep the current market and keep looping
                decision = None
                log.error(
                    "[MARKET SWITCH] Rewards re-scan failed; keeping "
                    f"{ctx.market['condition_id'][:12]}: {exc}"
                )
            finally:
                # Pace from scan completion: measured full-universe passes ran
                # 9-46 s with 30-77 s gaps, so the next pass starts one
                # MARKET_STATUS_INTERVAL after this one finished instead of
                # running back-to-back.
                ctx.last_market_switch_scan = max(now, time.time())
                pending = list(getattr(ctx, "_pending_catalyst_enqueue", []) or [])
                ctx._pending_catalyst_enqueue = []
                _enqueue_missing_catalysts(ctx, pending, now)
            if decision is not None:
                # Console shows only the switch itself (operator request
                # 2026-12-12); gain/forfeit/hurdle/reason stay on the
                # journaled SwitchEvent below, not in the print.
                _sw_tag = "SWITCH PLANNED" if decision.should_switch else "MARKET SWITCH"
                _sw_verb = "" if decision.should_switch else "HOLD "
                _sw_msg = (
                    f"[{_sw_tag}] {_sw_verb}"
                    f"'{decision.from_question[:40]}' -> "
                    f"'{decision.to_question[:40]}'"
                )
                # One scan per minute repeats the identical verdict while the
                # migration is blocked; log a state change at INFO, not every
                # pass, so a stuck switch is still visible exactly once.
                key = (
                    bool(decision.should_switch),
                    str(decision.to_condition_id or ""),
                    str(decision.reason or ""),
                )
                if key != getattr(ctx, "_last_switch_log_key", None):
                    ctx._last_switch_log_key = key
                    (log.info if decision.should_switch else log.debug)(_sw_msg)
                else:
                    log.debug(_sw_msg)
                candidate = decision.candidate
                _sw_allowed = True
                if (
                    decision.should_switch
                    and candidate is not None
                    and candidate.condition_id != ctx.market["condition_id"]
                ):
                    _last_sw = float(
                        getattr(ctx, "_last_switch_attempt_ts", 0.0) or 0.0
                    )
                    # Forced evictions (hostile/exit-gate/cooldown on the
                    # current market) rotate immediately — the operator rule
                    # is switch on exiting for any reason; the minimum
                    # interval only throttles opportunistic switches. The
                    # attempt stamp is taken at committed execution (halt
                    # below), not here: stamping a pricing-refused attempt
                    # burned the whole interval and silently deferred the
                    # next candidates (2026-12-12 live run).
                    if now - _last_sw < SWITCH_MIN_INTERVAL_S and not cooldown_evict:
                        _sw_allowed = False
                        defer_key = (str(candidate.condition_id), str(decision.reason or ""))
                        if defer_key != getattr(ctx, "_last_switch_defer_key", None):
                            ctx._last_switch_defer_key = defer_key
                            log.log("NOTIFY", 
                                "[SWITCH PLANNED] deferred -> "
                                f"'{decision.to_question[:40]}'"
                            )
                if (
                    _sw_allowed
                    and decision.should_switch
                    and candidate is not None
                    and candidate.condition_id != ctx.market["condition_id"]
                ):
                    try:
                        new_details: dict[str, Any] | None = await asyncio.to_thread(
                            resolve_candidate_market_details,
                            ctx.deps.resolve_market_details,
                            ctx.feed,
                            ctx.clob_client,
                            candidate.condition_id,
                            ctx.trading_bankroll,
                            candidate,
                            ctf_client=getattr(ctx, "ctf_client", None),
                        )
                    except SystemExit as exc:
                        new_details = None
                        ctx.switch_excluded_conditions.add(candidate.condition_id)
                        log.warning(
                            f"[MARKET SWITCH] Candidate {candidate.condition_id[:12]} "
                            f"could not be resolved; keeping the current market: {exc}"
                        )
                    except Exception as exc:  # noqa: BLE001 - keep the current market
                        new_details = None
                        ctx.switch_excluded_conditions.add(candidate.condition_id)
                        log.error(
                            "[MARKET SWITCH] Candidate "
                            f"'{decision.to_question[:40]}' "
                            f"({candidate.condition_id[:12]}) resolution failed; "
                            f"keeping the current market: {exc}"
                        )
                    if (
                        new_details is not None
                        and new_details["neg_risk"]
                        and _skip_neg_risk_for_ctx(ctx)
                    ):
                        log.warning(
                            "[MARKET SWITCH] Candidate "
                            f"'{decision.to_question[:40]}' ({new_details['condition_id'][:12]}) is neg-risk and no "
                            "settlement path is available; keeping the current market."
                        )
                        ctx.switch_excluded_conditions.add(candidate.condition_id)
                        new_details = None
                    measured_inputs: dict[str, float] | None = None
                    if new_details is not None and ctx.args.spread_offset is None:
                        try:
                            measured_inputs = await asyncio.to_thread(
                                measure_spread_inputs,
                                condition_id=new_details["condition_id"],
                                token_yes=new_details["token_yes"],
                                token_no=new_details.get("token_no"),
                                mid_price=new_details["mid_price"],
                                max_spread_cents=new_details["max_spread"],
                                tick_size_cents=new_details["tick_size_cents"],
                                competing_score=new_details.get("competing_score_override"),
                                capital_usd=ctx.trading_bankroll,
                                http_session=ctx.l2_session,
                                # Same measured inputs the startup/portfolio
                                # sizing passes: without the venue fee the
                                # taker_pair pathway can never price and every
                                # single-market switch is refused at every
                                # offset (2026-12-12 live run: $43.30 wallet,
                                # candidate excluded, migration aborted).
                                fee_rate_bps=new_details.get("fee_rate_bps"),
                                category=new_details.get("category"),
                            )
                        except Exception as exc:  # noqa: BLE001 - keep current market if measurement errors
                            log.warning(
                                "[MARKET SWITCH] Candidate "
                                f"'{decision.to_question[:40]}' "
                                f"({candidate.condition_id[:12]}) spread measurement failed: {exc}"
                            )
                            measured_inputs = None
                        if measured_inputs is None:
                            ctx.switch_excluded_conditions.add(candidate.condition_id)
                            log.warning(
                                "[MARKET SWITCH] Candidate "
                                f"'{decision.to_question[:40]}' "
                                f"({candidate.condition_id[:12]}) has no measured spread "
                                "inputs; keeping the current market."
                            )
                            new_details = None
                    if new_details is not None:
                        new_quote_size = (
                            float(ctx.args.quote_size)
                            if ctx.args.quote_size is not None
                            else ctx.deps.derive_quote_size(
                                initial_cash=ctx.trading_bankroll,
                                mid_price=new_details["mid_price"],
                                min_size=new_details["min_size"],
                                order_min_usd=new_details.get("order_min_usd"),
                            )
                        )
                        if new_quote_size <= 0.0:
                            ctx.switch_excluded_conditions.add(candidate.condition_id)
                            log.warning(
                                "[MARKET SWITCH] Candidate "
                                f"'{decision.to_question[:40]}' "
                                f"({candidate.condition_id[:12]}) quote size resolved to "
                                f"{new_quote_size}; keeping the current market."
                            )
                        else:
                            new_spread_policy: dict[str, Any] | None = None
                            if ctx.args.spread_offset is not None:
                                new_spread_offset = float(ctx.args.spread_offset)
                            else:
                                assert measured_inputs is not None  # guarded above
                                tick_c = float(new_details["tick_size_cents"])
                                try:
                                    new_spread_offset, new_spread_policy = await asyncio.to_thread(
                                        ctx.deps.optimize_spread_offset,
                                        max_spread_cents=new_details["max_spread"],
                                        tick_size_cents=tick_c,
                                        daily_reward_pool=new_details["daily_reward"],
                                        quote_size=new_quote_size,
                                        min_k_ticks=resolve_min_k_ticks(
                                            max_spread_cents=float(new_details["max_spread"]),
                                            tick_size_cents=tick_c,
                                            range_1h_cents=new_details.get("range_1h_cents"),
                                            range_24h_cents=new_details.get("range_24h_cents"),
                                        ),
                                        **measured_inputs,
                                    )
                                except Exception as exc:  # noqa: BLE001 - refuse candidate safely
                                    from polymarketbot.strategy.sizing import (
                                        SizingInputsUnmeasured,
                                    )

                                    _fallback_off = (
                                        _scanner_spread_fallback(candidate, new_details)
                                        if isinstance(exc, SizingInputsUnmeasured)
                                        else None
                                    )
                                    if _fallback_off is not None:
                                        # Scanner-measured offset (static fill
                                        # table grid — the same basis the
                                        # portfolio deploy path sizes cold
                                        # candidates with) instead of refusing
                                        # every cold candidate for lacking
                                        # live tape (2026-12-12 live: planned
                                        # every scan, executed never). Only a
                                        # measured candidate offset inside the
                                        # venue band qualifies; never a guess.
                                        new_spread_offset = _fallback_off
                                        new_spread_policy = None
                                        log.info(
                                            "[MARKET SWITCH] "
                                            f"'{decision.from_question[:40]}' -> "
                                            f"'{decision.to_question[:40]}' "
                                            f"(scanner spread {_fallback_off:.2f}c; "
                                            "live-tape optimization unmeasured)"
                                        )
                                    else:
                                        ctx.switch_excluded_conditions.add(candidate.condition_id)
                                        # Scan pacing stands: the next pass runs one
                                        # interval after this one completed, and the
                                        # attempt gate bounds switch frequency.
                                        log.warning(
                                            "[MARKET SWITCH] Candidate "
                                            f"'{decision.to_question[:40]}' "
                                            f"({candidate.condition_id[:12]}) spread optimization refused: {exc}; "
                                            "keeping the current market."
                                        )
                                        return
                            # The candidate's venue minimum is a notional too:
                            # raise both legs to one notional-clearing count,
                            # and keep the current market if the pair cannot be
                            # funded at that count. Never quote unequal legs.
                            new_mid = float(new_details["mid_price"])
                            new_tick = float(new_details["tick_size"])
                            new_order_min = float(new_details.get("order_min_usd") or 0.0)
                            pair_size, pair_cost = matched_pair_quote_size(
                                configured_size=new_quote_size,
                                mid_price=new_mid,
                                spread_offset_cents=new_spread_offset,
                                tick_size=new_tick,
                                min_order_usd=new_order_min,
                            )
                            min_floor_size, _ = matched_pair_quote_size(
                                configured_size=max(1.0, float(new_details.get("min_size") or 0.0)),
                                mid_price=new_mid,
                                spread_offset_cents=new_spread_offset,
                                tick_size=new_tick,
                                min_order_usd=new_order_min,
                            )
                            pair_size, pair_cost, effective_cap = fit_pair_to_budget(
                                pair_size=pair_size,
                                pair_cost=pair_cost,
                                budget_usd=float(ctx.trading_bankroll),
                                total_wallet_usd=float(ctx.total_wallet),
                                min_floor_size=min_floor_size,
                                allow_resize=ctx.args.quote_size is None,
                            )
                            if (
                                pair_size <= 0.0
                                or pair_cost > effective_cap + 1e-9
                                or not ctx.running
                            ):
                                if pair_size <= 0.0 or pair_cost > effective_cap + 1e-9:
                                    ctx.switch_excluded_conditions.add(
                                        candidate.condition_id
                                    )
                                    log.warning(
                                        "[MARKET SWITCH] Candidate "
                                        f"'{decision.to_question[:40]}' ({candidate.condition_id[:12]}) cannot fund one "
                                        f"quotable matched pair ({min_floor_size:.0f} shares "
                                        f"minimum) inside the ${ctx.trading_bankroll:.2f} "
                                        "sizing cap; keeping the current market."
                                    )
                                return
                            new_quote_size = pair_size
                            old_cid = ctx.market["condition_id"]
                            old_question = ctx.market["question"]
                            old_yes = ctx.market["token_yes"]
                            old_no = ctx.market["token_no"]
                            old_market_reward_usd = getattr(
                                ctx.engine, "actual_market_reward_usd", None
                            )
                            was_trading = bool(ctx.engine.trading_enabled)
                            # Committed execution point: from here the switch
                            # is genuinely attempted (cancel/rebind), so the
                            # minimum-interval stamp belongs here.
                            ctx._last_switch_attempt_ts = time.time()
                            ctx.engine.halt_trading("market switch", cancel=False)
                            try:
                                cancelled = bool(
                                    await asyncio.to_thread(ctx.engine.cancel_all_quotes)
                                )
                            except Exception as exc:  # noqa: BLE001 - an unproven cancel defers
                                cancelled = False
                                log.error(
                                    f"[MARKET SWITCH] Quote cancellation failed: {exc}"
                                )
                            if not cancelled:
                                log.warning(
                                    "[MARKET SWITCH] Quote cancellation is NOT confirmed "
                                    "by the venue; keeping the current market and "
                                    "deferring the migration."
                                )
                                if was_trading:
                                    ctx.engine.resume_trading()
                                elif feed_stale:
                                    ctx.engine.halt_reason = "feed stale"
                                else:
                                    ctx.engine.halt_reason = None
                            else:
                                try:
                                    unlocked_cash = await asyncio.to_thread(
                                        rebind_engine_to_market,
                                        ctx.engine,
                                        new_details,
                                        quote_size=new_quote_size,
                                        spread_offset_cents=new_spread_offset,
                                    )
                                except MarketSwitchBlocked as exc:
                                    log.warning(
                                        "[MARKET SWITCH] Migration deferred; keeping "
                                        f"{old_cid[:12]}: {exc}."
                                    )
                                    # The target is decided but the book cannot
                                    # move with inventory: price the residual as
                                    # a forced exit on every subsequent tick
                                    # instead of holding it to age out.
                                    ctx.engine._switch_flatten_required = True
                                    if was_trading:
                                        ctx.engine.resume_trading()
                                    elif feed_stale:
                                        ctx.engine.halt_reason = "feed stale"
                                    else:
                                        ctx.engine.halt_reason = None
                                except Exception as exc:  # noqa: BLE001 - stop rather than quote
                                    log.critical(
                                        "[MARKET SWITCH] Rebinding the engine failed after "
                                        "quoting was halted; stopping instead of quoting an "
                                        f"inconsistent engine: {exc}"
                                    )
                                    ctx.running = False
                                else:
                                    ctx.engine._switch_flatten_required = False
                                    unsubscribe = getattr(ctx.feed, "unsubscribe", None)
                                    if callable(unsubscribe):
                                        unsubscribe([old_yes, old_no])
                                    ctx.feed.subscribe(
                                        [new_details["token_yes"], new_details["token_no"]]
                                    )
                                    for label, token in (
                                        ("YES", new_details["token_yes"]),
                                        ("NO", new_details["token_no"]),
                                    ):
                                        try:
                                            snapshot = await asyncio.to_thread(
                                                ctx.feed.get_book_sync, token
                                            )
                                        except (OSError, ValueError, KeyError, TypeError) as exc:
                                            log.warning(
                                                f"[MARKET SWITCH] {label} book sync failed: {exc}"
                                            )
                                            continue
                                        if snapshot is not None and (
                                            snapshot.bids or snapshot.asks
                                        ):
                                            await asyncio.to_thread(
                                                ctx.engine.on_book_update,
                                                label,
                                                snapshot.bids,
                                                snapshot.asks,
                                            )
                                    refresh = getattr(ctx.engine, "refresh_book_liveness", None)
                                    if callable(refresh):
                                        refresh(time.time())

                                    ctx.market.update(new_details)
                                    ctx.market["auto_selected"] = True
                                    ctx.market["quote_size"] = new_quote_size
                                    ctx.market["spread_offset_cents"] = new_spread_offset
                                    ctx.market["_rew_session_start_ts"] = time.time()
                                    ctx.market["_rew_baseline_usd"] = None
                                    ctx.daily_rew = new_details["daily_reward"]
                                    ctx.max_spr = new_details["max_spread"]
                                    ctx.min_sz = new_details["min_size"]
                                    ctx.quote_sz = new_quote_size
                                    ctx.spread_off = new_spread_offset
                                    ctx.spread_policy = new_spread_policy
                                    ctx.competing_override = ctx.args.competing_score is not None
                                    ctx.comp_score = (
                                        ctx.args.competing_score
                                        if ctx.competing_override
                                        else new_details.get("competing_score_override")
                                    )
                                    if ctx.recorder is not None:
                                        ctx.recorder.market = dict(ctx.market)
                                    ctx.switcher.refresh_active_market(candidate)
                                    log.log("NOTIFY", 
                                        "[SWITCH EXECUTED] "
                                        f"'{old_question[:40]}' -> "
                                        f"'{str(new_details['question'])[:40]}' "
                                        f"{market_url(new_details)}"
                                    )
                                    if hasattr(ctx.engine, "close_reward_market_session"):
                                        await asyncio.to_thread(
                                            ctx.engine.close_reward_market_session,
                                            getattr(ctx, "_market_session_id", None),
                                            ended_ts=now,
                                            end_reason=str(decision.reason or "opportunity_switch"),
                                            accrued_reward_usd=old_market_reward_usd,
                                        )
                                    if hasattr(ctx.engine, "record_reward_market_session_start"):
                                        mode = (
                                            "dry_run"
                                            if (ctx.args.dry_run or not ctx.args.live)
                                            else "live"
                                        )
                                        ctx._market_session_id = await asyncio.to_thread(
                                            ctx.engine.record_reward_market_session_start,
                                            condition_id=str(new_details["condition_id"]),
                                            question=str(new_details["question"]),
                                            selection_reason=str(decision.reason or "opportunity_switch"),
                                            daily_reward=new_details.get("daily_reward"),
                                            expected_payout_usd=decision.y_net_to,
                                            quote_size=new_quote_size,
                                            spread_offset_cents=new_spread_offset,
                                            native_daily_rate=new_details.get("native_daily_rate"),
                                            sponsored_daily_rate=new_details.get("sponsored_daily_rate"),
                                            sponsored_share=new_details.get("sponsored_share"),
                                            sponsors_count=new_details.get("sponsors_count"),
                                            started_ts=now,
                                            mode=mode,
                                        )
                                        try:
                                            ctx.engine._active_reward_session_id = ctx._market_session_id
                                        except AttributeError:
                                            pass
                                    ctx.switcher.history.append(
                                        SwitchEvent(
                                            timestamp=time.time(),
                                            from_condition_id=old_cid,
                                            from_question=old_question,
                                            to_condition_id=new_details["condition_id"],
                                            to_question=new_details["question"],
                                            y_net_from=decision.y_net_from,
                                            y_net_to=decision.y_net_to,
                                            switching_cost=decision.switching_cost_usd,
                                            hurdle_threshold=decision.hurdle_threshold,
                                            reason=decision.reason,
                                            unlocked_cash_usd=unlocked_cash,
                                        )
                                    )
                                    if was_trading:
                                        if not ctx.engine.resume_trading():
                                            log.warning(
                                                "[MARKET SWITCH] Quoting stays halted: a risk "
                                                "breaker or kill switch is active."
                                            )
                                    elif feed_stale:
                                        ctx.engine.halt_reason = "feed stale"
                                    else:
                                        ctx.engine.halt_reason = None
                                    # No post-switch detail print (operator
                                    # request 2026-12-12): the EXECUTED line
                                    # above is the switch; size/offset/unlocked
                                    # cash stay on the journaled SwitchEvent.
            # Forced eviction that could not redeploy this pass (every
            # candidate refused/unpriceable, or none ranked): stop requoting
            # the market the exit gate says must be left NOW instead of
            # quoting it for another scan cycle (2026-12-12 live: planned
            # every scan, executed never, must-exit market kept quoting).
            # Flat engine cancels immediately; a filled engine keeps the
            # graceful drain so its inventory exit stays reachable. A
            # flatten-required residual belongs to the deskew path, not
            # this halt. Next pass retries redeploy from the halted state;
            # a successful execution above has already changed market.
            if (
                cooldown_evict
                and bool(getattr(ctx.engine, "trading_enabled", False))
                and not bool(getattr(ctx.engine, "_switch_flatten_required", False))
                and not (
                    decision is not None
                    and decision.candidate is not None
                    and str(ctx.market.get("condition_id") or "")
                    == str(decision.candidate.condition_id or "")
                )
            ):
                _cid_now = str(ctx.market.get("condition_id") or "")
                _flat = True
                if _cid_now and hasattr(ctx.engine, "get_position"):
                    try:
                        _pos = ctx.engine.get_position(_cid_now)
                    except Exception:  # noqa: BLE001 - unreadable position reads as filled
                        _pos = "unreadable"
                    _flat = _pos is None or (
                        isinstance(_pos, object)
                        and not isinstance(_pos, str)
                        and abs(float(getattr(_pos, "shares_yes", 0.0) or 0.0)) <= 1e-6
                        and abs(float(getattr(_pos, "shares_no", 0.0) or 0.0)) <= 1e-6
                    )
                ctx.engine.halt_trading(
                    f"forced eviction unredeployed: {evict_why}", cancel=_flat
                )
                log.warning(
                    "[MARKET SWITCH] Forced eviction "
                    f"'{str(ctx.market.get('question') or _cid_now[:12])[:40]}' "
                    f"({evict_why}) could not redeploy this pass; quoting "
                    "halted until a candidate prices."
                )
