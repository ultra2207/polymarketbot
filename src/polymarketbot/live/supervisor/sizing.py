"""The sizing cap and the quote sizing it feeds. Never cash."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import requests
import yaml

from polymarketbot import fees as fees_config
from polymarketbot.fill_model import queue_fill_multiplier
from polymarketbot.live.runner_market import _coerce_float
from polymarketbot.live.supervisor.markets import _compute_competing_score
from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.fill_measurement import markout_tail_cents
from polymarketbot.strategy.reward.regime import (
    measure_live_trades_per_min_cached,
    measure_regimes,
)
from polymarketbot.strategy.sizing import (
    CLOB_MIN_ORDER_NOTIONAL_USD,
    CLOB_MIN_ORDER_SHARES,
    DEFAULT_MAX_BUDGET_PCT,
    MINUTES_PER_DAY,
    SECONDS_PER_DAY,
    minimum_pair_shares,
    resolve_sizing_cap,
)

if TYPE_CHECKING:  # the run record only appears in annotations
    from polymarketbot.live.supervisor.context import RunContext

log = get_logger("real_money_trader")

#: One-sided 95% normal quantile for the adverse-markout upper bound. The
#: fill-rate bound is already the artifact's own 95% Wilson upper interval;
#: both sides of the measured fill risk are priced at their upper confidence
#: so a thin sample cannot justify a large resting order on its point estimate.
FILL_RISK_Z = 1.645


def measured_maker_fee_usd_per_share() -> float | None:
    """Maker fee per share from the venue's published fee table, or ``None``.

    Polymarket charges makers nothing (``formula.maker_fee: 0.0`` in
    ``configs/fees.yaml``, and every per-market schedule is ``takerOnly``).
    The zero is therefore a *measured* published parameter rather than a
    default: an unreadable table returns ``None`` and the caller refuses to
    size, because a maker fee that cannot be read could be non-zero.
    """
    try:
        payload = yaml.safe_load(fees_config.CONFIG.read_text(encoding="utf-8"))
        value = (payload or {}).get("formula", {}).get("maker_fee")
    except (OSError, ValueError, AttributeError) as exc:
        log.warning(f"[SIZING] Published fee table unreadable ({exc}); refusing to size.")
        return None
    fee = _coerce_float(value)
    if fee is None or fee < 0.0:
        log.warning(
            f"[SIZING] Published fee table carries no maker fee ({value!r}); refusing to size."
        )
        return None
    return fee


def measure_spread_inputs(
    *,
    condition_id: str,
    token_yes: str,
    token_no: str | None = None,
    mid_price: float | None,
    max_spread_cents: float,
    tick_size_cents: float,
    competing_score: float | None,
    capital_usd: float,
    http_session: requests.Session | None,
    category: str | None = None,
    fee_rate_bps: float | None = None,
    maker_rebate_usd_per_share: float = 0.0,
) -> dict[str, Any] | None:
    """Measure every input the spread optimizer prices with, or return ``None``.

    Sources, all measured rather than assumed:

    * ``competing_score`` - the caller's measured L2 value, otherwise
      :func:`_compute_competing_score` over the live book.
    * ``trades_per_min`` - the market's tape regime
      (:func:`polymarketbot.strategy.reward.regime.measure_regimes`), a
      window-stamped measurement over the recorded prints. It bounds the fill
      rate: a quote cannot fill more often than the market prints.
    * ``fill_rows`` - ``data/derived/spread_policy_fill_by_ticks.json``, the
      FIFO-replayed P(fill) and adverse markout at **every integer depth** in
      the band, for this market's tick and reward band (falling back to the
      scope pooled across bands for the same tick, which reports its own
      error). A depth with no measured row refuses the market instead of being
      priced at an invented probability.
    * ``maker_fee_usd_per_share`` - the published maker fee (zero today).

    ``None`` means the market's data could not be measured; the caller must
    refuse to size instead of substituting a number.
    """
    cid = str(condition_id or "")
    mid = _coerce_float(mid_price)
    if not cid or mid is None or not 0.0 < mid < 1.0:
        log.warning(
            f"[SIZING] No measured mid for {cid or '<no condition id>'}; "
            "refusing to derive a quote distance."
        )
        return None
    capital = _coerce_float(capital_usd)
    if capital is None or capital <= 0.0:
        log.warning(f"[SIZING] No positive capital for {cid[:12]}; refusing to derive a quote distance.")
        return None

    competing = _coerce_float(competing_score)
    if competing is not None and competing > 0.0:
        # The caller's freshly measured score is the denominator the sizing cap
        # and the allocation both price with. Re-reading the book here would
        # price the two against different books, so a positive override is used
        # as given and the book is only measured when it is absent/non-positive.
        log.debug(
            f"[SIZING] {cid[:12]} competing score {competing:.4g} supplied by the "
            "caller; the L2 book is not re-read."
        )
    session = http_session
    owns_session = False
    if session is None and (competing is None or competing <= 0.0):
        from polymarketbot.net import configure_http_pool

        session = configure_http_pool(requests.Session(), pool_size=64)
        owns_session = True
    try:
        if competing is None or competing <= 0.0:
            competing = _compute_competing_score(session, token_yes, max_spread_cents, token_no)
        if competing is None or competing <= 0.0:
            log.warning(
                f"[SIZING] The L2 book carries no measured competing score for {cid[:12]}; "
                "refusing to derive a quote distance."
            )
            return None

        live_tpm = measure_live_trades_per_min_cached(cid)
        if live_tpm is not None:
            trades_per_min = float(live_tpm)
            log.debug(
                f"[SIZING] Measured live trades_per_min={trades_per_min:.4f}/min "
                f"from Data API v2 for {cid[:12]}."
            )
        else:
            try:
                measurement = measure_regimes({cid: float(max_spread_cents)})
            except Exception as exc:  # noqa: BLE001 - a failed tape read is missing data
                log.warning(
                    f"[SIZING] Tape regime measurement failed for {cid[:12]}: {exc}. "
                    "Refusing to derive a quote distance."
                )
                return None
            regime = measurement.regimes.get(cid)
            if regime is None:
                log.warning(
                    f"[SIZING] {measurement.reason_for(cid)} for {cid[:12]}; "
                    "refusing to derive a quote distance."
                )
                return None
            trades_per_min = float(regime.trades_per_min)

        # The 400 s depth table is no longer part of the EV: fills/day and the
        # routed loss are measured per market (intensity + markout + pathway
        # mix), so this path does not read it at all.
        fill_rows = None

        maker_fee = measured_maker_fee_usd_per_share()
        if maker_fee is None:
            return None
    finally:
        if owns_session:
            session.close()

    return {
        "competing_score": float(competing),
        "mid_price": float(mid),
        "trades_per_min": float(trades_per_min),
        "capital_usd": float(capital),
        "maker_fee_usd_per_share": float(maker_fee),
        "fill_rows": fill_rows,
        "condition_id": cid,
        "category": category,
        "fee_rate_bps": fee_rate_bps,
        "maker_rebate_usd_per_share": float(maker_rebate_usd_per_share),
    }


def apply_sizing_cap(ctx: RunContext) -> int | None:
    """Turn the wallet and the budget flags into the one sizing limit."""
    # -- Sizing cap (never cash) --------------------------------------------
    try:
        cap = resolve_sizing_cap(
            ctx.total_wallet,
            max_budget=ctx.args.max_budget,
            budget_pct=ctx.args.budget_pct,
            default_pct=DEFAULT_MAX_BUDGET_PCT,
        )
    except ValueError as exc:
        log.critical(f"{exc} Aborting.")
        return 1

    ctx.max_budget = cap.max_budget
    ctx.budget_pct = cap.budget_pct
    ctx.trading_bankroll = cap.trading_bankroll
    if ctx.trading_bankroll <= 0.0:
        log.critical(
            f"Sizing cap is ${ctx.trading_bankroll:.2f} from a ${ctx.total_wallet:.2f} wallet at "
            f"{ctx.budget_pct * 100.0:.1f}%. Nothing can be quoted; aborting."
        )
        return 1
    if cap.used_default_pct:
        log.log("NOTIFY", 
            f"[SIZING CAP] Default --max-budget-percentage {DEFAULT_MAX_BUDGET_PCT * 100.0:.1f}% applied "
            f"(no --max-budget or --max-budget-percentage passed): "
            f"${ctx.trading_bankroll:.2f} of ${ctx.total_wallet:.2f} wallet."
        )
    else:
        log.info(
            f"[SIZING CAP] ${ctx.trading_bankroll:.2f} = {ctx.budget_pct * 100.0:.1f}% of "
            f"${ctx.total_wallet:.2f} wallet"
            + (f", capped at --max-budget ${ctx.max_budget:.2f}" if ctx.max_budget is not None else "")
            + ". This is a sizing limit, not cash."
        )
    if ctx.dry_run:
        ctx.clob_client._mock_balance_usd = ctx.total_wallet
    return None


def _smallest_pair_unit_cost(ctx: RunContext) -> float:
    """Measured minimum USD cost of one matched pair increment across active state."""
    unit_costs: list[float] = []
    for slot in getattr(ctx, "slots", None) or []:
        cap = float(getattr(slot, "allocated_capital_usd", 0.0) or 0.0)
        qsz = float(getattr(slot, "quote_sz", 0.0) or 0.0)
        if cap > 0.0 and qsz > 0.0:
            unit_costs.append(cap / qsz)
    if not unit_costs:
        qsz = float(getattr(ctx, "quote_sz", 0.0) or 0.0)
        cap = float(getattr(ctx, "trading_bankroll", 0.0) or 0.0)
        if cap > 0.0 and qsz > 0.0:
            unit_costs.append(cap / qsz)
    return min(unit_costs) if unit_costs else 1.0


def sync_dynamic_sizing_cap(
    ctx: RunContext,
    current_equity_usd: float,
) -> tuple[bool, float, float]:
    """Recompute dynamic ``budget_pct * equity`` sizing cap from live portfolio value.

    Returns ``(material_change, old_bankroll, new_bankroll)``. A change is
    material when either committed capital now exceeds ``new_bankroll``
    (drawdown requiring immediate two-sided cut) or the dollar budget changed
    by at least one matched-pair share increment of the cheapest active market.
    """
    equity = float(current_equity_usd)
    if not math.isfinite(equity) or equity <= 0.0:
        return False, float(ctx.trading_bankroll), float(ctx.trading_bankroll)

    cap = resolve_sizing_cap(
        equity,
        max_budget=ctx.max_budget,
        budget_pct=ctx.budget_pct,
        default_pct=DEFAULT_MAX_BUDGET_PCT,
    )
    old_bankroll = float(ctx.trading_bankroll)
    new_bankroll = float(cap.trading_bankroll)
    ctx.total_wallet = equity

    slots = [
        s
        for s in (getattr(ctx, "slots", None) or [])
        if not getattr(s, "draining", False) and not getattr(s, "market_halt_done", False)
    ]
    committed_cap = sum(float(s.allocated_capital_usd) for s in slots)
    step_cost = _smallest_pair_unit_cost(ctx)
    delta_material = abs(new_bankroll - old_bankroll) >= step_cost
    plan_budget = getattr(ctx, "rescan_plan_budget_usd", None)
    stale_in_flight = (
        plan_budget is not None and abs(new_bankroll - float(plan_budget)) >= step_cost
    )
    # Drawdown breach fires on ENTRY only, under the same $0.50 operator
    # tolerance as the portfolio pass (SMALL_OVERAGE_TOLERANCE_USD). The
    # old level test (committed > bankroll + 1e-6, any sync) re-fired
    # every balance sync while the drawdown solve retained the book:
    # live 2026-12-13 00:14 logged "budget shifted ($41.97 -> $41.97);
    # triggering immediate rebalance" every sync, forcing a portfolio
    # pass (and re-halt/cancel churn) on cent jitter. The entry sync
    # already flagged the rebalance; later passes run on scan cadence.
    breach_now = bool(slots) and (
        committed_cap > new_bankroll + SMALL_OVERAGE_TOLERANCE_USD
    )
    breach_before = bool(slots) and (
        committed_cap > old_bankroll + SMALL_OVERAGE_TOLERANCE_USD
    )
    drawdown_entry = breach_now and not breach_before
    changed = bool(drawdown_entry or delta_material or stale_in_flight)

    if changed:
        ctx.trading_bankroll = new_bankroll
        ctx.equity_epoch = int(getattr(ctx, "equity_epoch", 0)) + 1
        ctx.budget_rebalance_needed = True
        portfolio = getattr(ctx, "portfolio", None)
        if portfolio is not None and hasattr(portfolio, "update_budget_ceiling"):
            portfolio.update_budget_ceiling(
                total_wallet_usd=equity,
                budget_cap_usd=new_bankroll,
            )
    return changed, old_bankroll, new_bankroll


SMALL_OVERAGE_TOLERANCE_USD = 0.50


def fit_pair_to_budget(
    *,
    pair_size: float,
    pair_cost: float,
    budget_usd: float,
    total_wallet_usd: float,
    min_floor_size: float,
    allow_resize: bool,
) -> tuple[float, float, float]:
    """Fit a 0.01-share matched pair inside ``budget_usd`` at or above the lot.

    Returns ``(pair_size, pair_cost, effective_budget_usd)``. The returned
    count is on the 0.01-share grid at or above ``min_floor_size`` (the
    reward-eligible lot): a count below it earns no reward, so the sizing
    layer funds the reward lot or refuses the slice.

    Extra wallet cash may fund up to ``$0.49`` (strictly ``< $0.50``) above
    ``budget_usd`` so a lot that lands a few cents over the slice still fits.
    When even the whole-share lot cannot be funded inside that headroom the
    function returns ``(0.0, 0.0, budget_usd)``; the caller must treat zero as
    "this slice cannot be quoted" and drain or exclude the slot.

    ``allow_resize=False`` (an operator-stated quote size) keeps the requested
    count, but it is still clamped up to the venue floor: the floor is a venue
    constraint, not a preference. The count is clamped down only when resizing
    is allowed.
    """
    floor_n = max(0.01, math.ceil(float(min_floor_size) * 100.0 - 1e-9) / 100.0)
    if pair_size <= 0.0 or pair_cost <= 0.0 or budget_usd <= 0.0:
        return pair_size, pair_cost, budget_usd
    unit_cost = pair_cost / pair_size
    if unit_cost <= 0.0:
        return pair_size, pair_cost, budget_usd

    effective_budget = float(budget_usd)
    # 0.01-share lots fit inside the dollar budget exactly, so there is no
    # whole-share overage to absorb: deploying the old $0.49 slack would rest
    # systematically above the operator's cap.
    max_with_slack = min(float(total_wallet_usd), effective_budget)
    affordable = math.floor(max_with_slack / unit_cost * 100.0 + 1e-6) / 100.0
    if affordable < floor_n:
        # Not even one quotable integer lot fits the slice and its slack.
        return 0.0, 0.0, effective_budget

    if not allow_resize:
        if pair_size > affordable + 1e-9:
            return 0.0, 0.0, effective_budget
        if pair_size + 1e-9 < floor_n:
            return 0.0, 0.0, effective_budget
        fitted = math.floor(pair_size * 100.0 + 1e-6) / 100.0
        fitted_cost = fitted * unit_cost
        # The cap must never round below the cost it funds: with 0.01-share
        # lots the cost has sub-cent precision, and a cent-rounded-down cap
        # reads as an over-budget pair at the caller's comparison.
        return fitted, fitted_cost, max(
            effective_budget, math.ceil(fitted_cost * 100.0 - 1e-9) / 100.0
        )

    # Never below the venue lot and never above what the slice plus its slack
    # can fund. A count already inside the slack ceiling grows to it (the
    # pre-existing whole-share top-up); a count above the ceiling is reduced to
    # the budget, but the reduction stops at the venue lot.
    if pair_size <= affordable + 1e-9:
        fitted = float(affordable)
    else:
        budget_affordable = math.floor(effective_budget / unit_cost * 100.0 + 1e-6) / 100.0
        fitted = max(floor_n, min(pair_size, budget_affordable))
    fitted = min(fitted, affordable)
    fitted_cost = fitted * unit_cost
    if fitted_cost > effective_budget + 1e-9:
        effective_budget = math.ceil(fitted_cost * 100.0 - 1e-9) / 100.0
    return fitted, fitted_cost, effective_budget


def _pair_leg_bids(
    mid_price: float,
    spread_offset_cents: float,
    tick_size: float,
) -> tuple[float, float, float]:
    """Model the two posted bids exactly as the engine rounds them.

    Returns ``(yes_bid, no_bid, tick)``. Prices mirror the engine's quoting
    (``mid - offset`` on YES, ``1 - mid - offset`` on NO, rounded to the market
    tick), so a size fitted here is fitted to the orders the engine submits.
    """
    tick = float(tick_size) if float(tick_size) > 0.0 else 0.01
    offset = max(0.0, float(spread_offset_cents)) / 100.0
    min_price = max(tick, 0.001)
    max_price = min(1.0 - tick, 0.999)

    def _round(price: float) -> float:
        rounded = round(round(price / tick) * tick, 6)
        return round(min(max(rounded, min_price), max_price), 6)

    yes_bid = _round(float(mid_price) - offset)
    no_bid = _round(1.0 - float(mid_price) - offset)
    return yes_bid, no_bid, tick


#: The coarsest price grid a venue order can rest on. A scanner reads the
#: per-token venue tick, which can be finer (0.0001) than the market detail's
#: order tick (0.001) that the engine rounds every order to. The notional floor
#: is checked against the price the engine actually submits, so the modeled
#: cheap leg is rounded DOWN onto this grid before the lot is computed: a finer
#: scanner tick otherwise leaves the lot a fraction of a share short (0.0421
#: vs 0.0420 is 23.76 shares against the venue's 23.81).
CLOB_ORDER_PRICE_TICK = 0.001


def _cheap_leg_floor_price(yes_bid: float, no_bid: float, tick: float) -> float:
    """The lowest per-share price the cheap leg can be submitted at.

    The post-only placement can land one tick under the modeled bid, and the
    resulting price is rounded down onto the coarsest venue order grid so the
    notional floor is never computed against a finer (cheaper) grid than the
    order is checked on.
    """
    coarse = max(float(tick), CLOB_ORDER_PRICE_TICK)
    lowest = max(coarse, min(float(yes_bid), float(no_bid)) - float(tick))
    return max(coarse, math.floor(lowest / coarse + 1e-9) * coarse)


def venue_pair_floor_shares(
    *,
    cheap_leg_price: float,
    min_order_shares: float = 0.0,
) -> float:
    """Smallest 0.01-share pair that clears the CLOB floor on the cheap leg.

    The CLOB order floor is 5 shares AND $1.00 notional per order. A pair is
    quoted at one share count on both legs, so the cheap leg's ``$1.00 /
    price`` notional requirement binds. The count is rounded up on the
    0.01-share grid; it is never rounded down.
    """
    return minimum_pair_shares(
        rewards_min_size=0.0,
        min_order_usd=float(min_order_shares or 0.0),
        leg_prices=[float(cheap_leg_price)],
    )


def matched_pair_quote_size(
    *,
    configured_size: float,
    mid_price: float,
    spread_offset_cents: float,
    tick_size: float,
    min_order_usd: float,
) -> tuple[float, float]:
    """Shares per leg for one notional-clearing matched pair, and its cost.

    The CLOB order floor is 5 shares AND $1.00 notional per order, so the size
    that clears the notional on the expensive leg is sub-floor on the cheap
    one. Both legs are quoted at a single 0.01-share count: the one that clears
    the floor on the cheap leg. Sizing the legs by equal dollars instead leaves
    an unhedged residual in the cheap leg — a directional bet, not a pair.

    Prices mirror the engine's quoting (``mid - offset`` on YES,
    ``1 - mid - offset`` on NO, rounded to the market tick), so the returned
    size is the one the engine will actually submit. The returned cost is the
    matched pair's notional, which the caller compares with the sizing cap.
    """
    yes_bid, no_bid, tick = _pair_leg_bids(mid_price, spread_offset_cents, tick_size)
    # The engine clamps each bid to ``best_ask - tick`` (and rounds to the
    # tick), so a modeled bid can land one tick lower. Size against that floor:
    # under-sizing by a tick fails the venue's notional check on the cheap leg.
    cheap = _cheap_leg_floor_price(yes_bid, no_bid, tick)
    # Two separate venue floors, never one in the other's units: the share
    # floor is ``CLOB_MIN_ORDER_SHARES`` and the published ``orderMinSize``
    # (a share count) can only raise it; the notional floor is
    # ``CLOB_MIN_ORDER_NOTIONAL_USD`` dollars, which a cheap leg clears only at
    # ``$1.00 / cheap`` shares. The count is rounded up on the 0.01 grid.
    required = venue_pair_floor_shares(
        cheap_leg_price=cheap,
        min_order_shares=float(min_order_usd or 0.0),
    )
    size = max(float(configured_size), required)
    return size, size * (yes_bid + no_bid)


def reward_bounded_pair_size(
    *,
    mid_price: float,
    max_spread_cents: float,
    spread_offset_cents: float,
    tick_size_cents: float,
    daily_reward_pool: float,
    competing_score: float,
    maker_fee_usd_per_share: float,
    trades_per_min: float,
    fill_rows: Any,
    min_floor_size: float,
    queue_ratio: float | None = None,
    queue_level_size_shares: float | None = None,
    quote_size_shares: float | None = None,
    tail_markout_cents: float | None = None,
    condition_id: str | None = None,
    category: str | None = None,
    fee_rate_bps: float | None = None,
    maker_rebate_usd_per_share: float = 0.0,
    rewards_min_size: float | None = None,
) -> tuple[float, str]:
    """Largest symmetric pair the measured reward/queue economics can carry.

    Returns ``(shares, reason)`` where ``shares`` is the net-maximising
    0.01-share count at the chosen quote distance, or ``0.0`` when no quotable
    pair is justified. The caller must treat ``0.0`` as "do not quote this market" and
    must still fit the returned count inside ``allocation_usd``.

    The venue pays a *diminishing* share of the pool,
    ``pool * a*s / (a*s + competing)`` with ``a = ratio**2`` and ``ratio`` the
    fraction of the reward band the quote keeps, so reward is concave in
    shares. Every measured fill costs ``fills_per_day * shares * (markout +
    maker fee)``, which is linear. Net daily is therefore concave with a single
    maximum; the first-order condition is::

        pool*a*K / (a*s + K)**2 = c   ->   s* = (sqrt(pool*a*K/c) - K) / a

    with ``K`` the measured competing score and ``c`` the measured per-share
    daily fill cost. ``c`` is priced at the *upper confidence* of both measured
    fill inputs: the artifact's 95% Wilson upper bound on P(fill) and
    ``max(0, markout) + 1.645 * stderr`` (the mean is floored, never its
    measured dispersion), so a thin sample (two fills at one depth) cannot
    justify a large resting order on its point estimate. ``s*`` is the
    largest size whose *marginal* reward still covers its *marginal* fill risk;
    at ``s*`` total reward strictly exceeds total fill risk, so this is a
    reward-funded risk budget rather than a capital slice. A non-positive
    measured cost (favourite markout, or a tape that never prints) leaves the
    allocation as the only bound. When ``s*`` falls short of the venue's
    0.01-share order lot, the count is lifted to that lot if the lot still
    pays its own fill risk; a lot that would rest at a measured loss is
    refused instead. Refuses when ``s*`` lies below the reward lot or earns
    less than the protocol's daily payout floor: resting there takes fill
    risk for no payable reward.

    The fill rate is additionally scaled by the measured L3 queue model
    (``queue_fill_multiplier``): ``queue_ratio`` is the most fill-exposed leg's
    ``q_ahead / (q_ahead + our size)`` at the intended quote distance. A quote
    at the front of the level raises the measured fills/day; a deep queue ahead
    lowers it. ``None`` means the ladder was not cached and the depth table is
    used unchanged.
    """
    pool = float(daily_reward_pool)
    competing = float(competing_score)
    band = float(max_spread_cents)
    tick_c = float(tick_size_cents)
    mid = float(mid_price)
    if pool <= 0.0 or competing <= 0.0 or band <= 0.0 or tick_c <= 0.0:
        return 0.0, (
            f"no measured reward pool ({pool:g}/day), competing score "
            f"({competing:g}) or reward band ({band:g}c)"
        )
    if not 0.0 < mid < 1.0:
        return 0.0, f"no measured mid ({mid:g}) to locate the quote on the venue grid"
    tick = tick_c / 100.0
    target_cents = min(band, max(0.0, float(spread_offset_cents)))
    # The achieved distance is not ``k * tick`` when the measured mid sits off
    # the tick grid; locate the integer depth whose floored bid the optimizer
    # actually priced, and use that row's own distance.
    candidates: list[tuple[int, float]] = []
    for kk in range(int(math.floor(band / tick_c + 1e-9)) + 1):
        price = round(math.floor((mid - kk * tick) / tick + 1e-6) * tick, 6)
        if not tick - 1e-12 <= price <= 1.0 - tick + 1e-12:
            continue
        distance_c = (mid - price) * 100.0
        if distance_c > band + 1e-9:
            continue
        candidates.append((kk, max(0.0, distance_c)))
    if not candidates:
        return 0.0, f"no quotable depth inside the {band:g}c reward band"
    _k, s_cents = min(candidates, key=lambda item: abs(item[1] - target_cents))
    ratio = (band - s_cents) / band
    a = ratio * ratio
    if a <= 0.0:
        return 0.0, (
            f"a {s_cents:g}c quote keeps no reward band "
            f"(max spread {band:g}c)"
        )
    prints_per_day = max(0.0, float(trades_per_min)) * MINUTES_PER_DAY
    # Measured fill economics: the long-window fills/day posterior and the
    # routed loss per fill at the hold from now to the payout reset. No 400 s
    # trial probability, no markout at a trial window.
    from polymarketbot.strategy.reward.fill_economics import resolve_fill_economics

    if not condition_id:
        return 0.0, (
            "no condition id: fills/day and the routed loss per fill are "
            "measured per market"
        )
    price = round(math.floor((mid - s_cents / 100.0) / tick + 1e-6) * tick, 6)
    econ = resolve_fill_economics(
        condition_id=str(condition_id),
        mid=mid,
        price=price,
        fee_rate_bps=fee_rate_bps,
        quote_size=float(quote_size_shares or min_floor_size or 1.0),
        tick=tick,
        category=category,
        maker_rebate_usd_per_share=maker_rebate_usd_per_share,
        rewards_min_size=rewards_min_size,
    )
    if not econ.measured:
        return 0.0, f"fill economics unmeasured: {econ.refusal}"
    hold_s = econ.hold_horizon_s
    scale = max(1e-9, hold_s / SECONDS_PER_DAY)
    raw_fills_hold = econ.fills_over_risk(hold_s)
    prints_hold = prints_per_day * scale
    fills_hold = min(raw_fills_hold, prints_hold) if prints_hold > 0.0 else 0.0
    queue_multiplier = queue_fill_multiplier(
        queue_ratio, queue_level_size_shares, quote_size_shares
    )
    fills_hold *= queue_multiplier
    queue_note = (
        f"queue x{queue_multiplier:.3g} (ratio {queue_ratio:.3g})"
        if queue_ratio is not None
        else "queue unmeasured (depth table only)"
    )
    fills_per_day = fills_hold / scale
    per_share_daily_cost = fills_per_day * (
        econ.loss_per_share + max(0.0, float(maker_fee_usd_per_share))
    )
    if per_share_daily_cost <= 0.0:
        return float("inf"), (
            f"measured fill cost is non-positive ({per_share_daily_cost:.6g}/share/day); "
            "the allocation is the only bound"
        )

    break_even = (math.sqrt(pool * a * competing / per_share_daily_cost) - competing) / a
    if break_even <= 0.0:
        return 0.0, (
            f"expected marginal fill cost ${per_share_daily_cost:.6g}/share/day "
            f"(fills/day {fills_per_day:.2f} at the 95% bound, {queue_note}, "
            f"routed loss/fill {econ.loss_per_share * 100:.2f}c "
            f"= drift {econ.adverse_drift_usd * 100:.2f}c + exit, basis {econ.basis}) "
            f"exceeds the ${pool:g}/day pool against score {competing:g}; no size pays"
        )
    shares = math.floor(break_even * 100.0 + 1e-6) / 100.0
    if shares + 1e-9 < float(min_floor_size):
        return 0.0, (
            f"reward/queue break-even {break_even:.1f}sh is below the venue lot "
            f"{float(min_floor_size):.0f}sh"
        )
    # The venue lot is a hard order constraint, not a preference: a sub-lot
    # count is rejected outright, so the net-maximum is lifted to the smallest
    # quotable pair when that lot still pays its own fill risk. Refuse rather
    # than rest a lot whose expected fills cost more than the pool pays.
    yes_bid, no_bid, tick = _pair_leg_bids(mid, spread_offset_cents, tick)
    venue_floor = venue_pair_floor_shares(
        cheap_leg_price=_cheap_leg_floor_price(yes_bid, no_bid, tick),
    )
    lot_note = ""
    if shares + 1e-9 < venue_floor:
        if venue_floor > break_even:
            net_at_lot = (
                pool * (a * venue_floor) / (a * venue_floor + competing)
                - per_share_daily_cost * venue_floor
            )
            if net_at_lot <= 0.0:
                return 0.0, (
                    f"the venue lot {venue_floor:.2f}sh (cheap leg "
                    f"${min(yes_bid, no_bid):.4f}) exceeds the reward/queue "
                    f"break-even {break_even:.2f}sh and does not pay its "
                    f"${per_share_daily_cost * venue_floor:.2f}/day fill risk"
                )
        lot_note = f" (lifted to the venue lot from {break_even:.2f}sh)"
        shares = venue_floor
    gross = pool * (a * shares) / (a * shares + competing)
    return shares, (
        f"net-max {shares:.2f}sh at {s_cents:g}c{lot_note}: pool ${pool:g}/day x score "
        f"{a * shares:.2f}/{a * shares + competing:.2f} -> ${gross:.2f}/day against "
        f"${per_share_daily_cost * shares:.2f}/day fill risk "
        f"({fills_per_day:.2f} fills/day, {queue_note}, "
        f"routed loss/fill {econ.loss_per_share * 100:.2f}c "
        f"= drift {econ.adverse_drift_usd * 100:.2f}c + exit, basis {econ.basis})"
    )


def apply_quote_sizing(ctx: RunContext) -> int | None:
    """Derive the quote size and spread offset, and record them for the dashboard."""
    ctx.daily_rew = ctx.args.daily_reward if ctx.args.daily_reward is not None else ctx.market["daily_reward"]
    ctx.max_spr = ctx.args.max_spread if ctx.args.max_spread is not None else ctx.market["max_spread"]
    ctx.min_sz = ctx.args.min_size if ctx.args.min_size is not None else ctx.market["min_size"]
    ctx.competing_override = ctx.args.competing_score is not None
    ctx.comp_score = ctx.args.competing_score if ctx.competing_override else ctx.market.get("competing_score_override")

    if ctx.args.quote_size is not None:
        ctx.quote_sz = float(ctx.args.quote_size)
    else:
        ctx.quote_sz = ctx.deps.derive_quote_size(
            initial_cash=ctx.trading_bankroll,
            mid_price=ctx.market["mid_price"],
            min_size=ctx.min_sz,
            order_min_usd=ctx.market.get("order_min_usd"),
        )
    if ctx.quote_sz <= 0.0:
        reason = ""
        published = float(ctx.market.get("order_min_usd") or 0.0)
        if published > 0.0:
            reason = (
                f": the {max(CLOB_MIN_ORDER_SHARES, published):.0f}-share / "
                f"${CLOB_MIN_ORDER_NOTIONAL_USD:.2f}-notional order floor "
                "cannot be funded by the sizing cap"
            )
        log.critical(
            f"Derived quote size is {ctx.quote_sz}{reason}. Aborting rather than "
            "quoting zero or a sub-minimum order."
        )
        return 1

    measured: dict[str, Any] | None = None
    quote_capped = False
    if ctx.args.spread_offset is not None:
        # An operator-stated distance is the required input, not a fallback.
        ctx.spread_off = float(ctx.args.spread_offset)
    else:
        from polymarketbot.strategy.sizing import (
            optimize_spread_offset,
            resolve_min_k_ticks,
        )

        live_policy = ctx.market.get("live_spread_policy")
        no_cli_overrides = (
            ctx.args.daily_reward is None
            and ctx.args.max_spread is None
            and ctx.args.competing_score is None
            and ctx.args.quote_size is None
        )
        if (
            ctx.deps.optimize_spread_offset is optimize_spread_offset
            and isinstance(live_policy, dict)
            and no_cli_overrides
            and live_policy.get("s_cents") is not None
        ):
            ctx.spread_off = float(live_policy["s_cents"])
            ctx.spread_policy = dict(live_policy)
            log.debug(
                f"Live microstructure quote pricing: {ctx.spread_off:.2f}c from mid "
                f"(offset k*={int(live_policy.get('k_ticks', 0))} ticks, max spread {float(ctx.max_spr):g}c) | "
                f"Est. live net ${float(live_policy.get('live_net_daily', 0.0)):.2f}/day "
                f"(${float(live_policy.get('reward_daily', 0.0)):.2f} rewards - "
                f"${float(live_policy.get('fill_risk_daily', 0.0)):.2f} L2/flow risk)"
            )
        else:
            measured = measure_spread_inputs(
                condition_id=ctx.market["condition_id"],
                token_yes=ctx.market["token_yes"],
                token_no=ctx.market.get("token_no"),
                mid_price=ctx.market["mid_price"],
                max_spread_cents=ctx.max_spr,
                tick_size_cents=ctx.market["tick_size_cents"],
                competing_score=ctx.comp_score,
                capital_usd=ctx.trading_bankroll,
                http_session=ctx.l2_session,
                category=ctx.market.get("category"),
                fee_rate_bps=ctx.market.get("fee_rate_bps"),
            )
            if measured is None:
                log.critical(
                    "[SIZING] The spread offset cannot be derived from measured market "
                    "inputs. Refusing to size; pass --spread-offset to state the distance "
                    "explicitly."
                )
                return 1
            tick_c = float(ctx.market["tick_size_cents"])
            min_k = resolve_min_k_ticks(
                max_spread_cents=float(ctx.max_spr),
                tick_size_cents=tick_c,
                range_1h_cents=ctx.market.get("range_1h_cents"),
                range_24h_cents=ctx.market.get("range_24h_cents"),
            )
            from polymarketbot.strategy.sizing import SizingInputsUnmeasured

            try:
                ctx.spread_off, ctx.spread_policy = ctx.deps.optimize_spread_offset(
                    max_spread_cents=ctx.max_spr,
                    tick_size_cents=tick_c,
                    daily_reward_pool=ctx.daily_rew,
                    quote_size=ctx.quote_sz,
                    min_k_ticks=min_k,
                    **measured,
                )
            except SizingInputsUnmeasured as exc:
                # Measured inputs exist but no fill cell can be priced (e.g. a
                # pinned market with no tape history): refuse cleanly like
                # the unmeasured-inputs branch above instead of crashing.
                log.critical(
                    "[SIZING] The spread offset cannot be priced from measured "
                    f"fill cells ({exc}). Refusing to size; pass --spread-offset "
                    "to state the distance explicitly."
                )
                return 1

    # The capital slice is a spending limit, not an economic justification for
    # resting it: the quote's expected fill risk must be covered by the reward
    # the venue pool actually pays at that size. A $34/day pool cannot fund a
    # $7,200 pair merely because the MILP slice handed out $10,917 of capital.
    # An operator-stated size bypasses this (allow_resize=False below).
    if measured is not None and ctx.args.quote_size is None:
        from polymarketbot.strategy.reward.scanner.venue import (
            estimate_pair_bid_queue_exposure,
        )

        q_ratio, q_level = estimate_pair_bid_queue_exposure(
            yes_token=ctx.market.get("token_yes"),
            no_token=ctx.market.get("token_no"),
            mid_yes=float(ctx.market["mid_price"]),
            spread_cents=float(ctx.spread_off),
            quote_size=float(ctx.quote_sz),
            tick_size=float(ctx.market["tick_size_cents"]) / 100.0,
        )
        if q_ratio is None:
            log.warning(
                f"[SIZING] {ctx.market['condition_id'][:12]} queue shield unmeasured "
                "(no cached L2 ladder); sizing on the depth table alone."
            )
        else:
            log.info(
                f"[SIZING] {ctx.market['condition_id'][:12]} queue shield "
                f"ratio {q_ratio:.3g} at level {float(q_level or 0.0):.0f}sh "
                f"for {float(ctx.quote_sz):.0f}sh."
            )
        tail_cents = markout_tail_cents(
            float(ctx.market["tick_size_cents"]) / 100.0,
            float(measured["fill_rows"].horizon_s),
        )
        tail_cents = max(
            tail_cents or 0.0, float(ctx.market.get("range_1h_cents") or 0.0)
        ) or None
        reward_cap, cap_reason = reward_bounded_pair_size(
            mid_price=float(ctx.market["mid_price"]),
            max_spread_cents=float(ctx.max_spr),
            spread_offset_cents=float(ctx.spread_off),
            tick_size_cents=float(ctx.market["tick_size_cents"]),
            daily_reward_pool=float(ctx.daily_rew),
            competing_score=float(measured["competing_score"]),
            maker_fee_usd_per_share=float(measured["maker_fee_usd_per_share"]),
            trades_per_min=float(measured["trades_per_min"]),
            fill_rows=measured["fill_rows"],
            min_floor_size=float(ctx.min_sz or 0.0),
            queue_ratio=q_ratio,
            queue_level_size_shares=q_level,
            quote_size_shares=float(ctx.quote_sz),
            tail_markout_cents=tail_cents,
            condition_id=str(ctx.market["condition_id"]),
            category=ctx.market.get("category"),
            fee_rate_bps=ctx.market.get("fee_rate_bps"),
        )
        if reward_cap <= 0.0:
            log.critical(
                f"[SIZING] No pair size is funded by the measured reward/queue "
                f"economics for {ctx.market['condition_id'][:12]}: {cap_reason}. "
                "Refusing to rest fill risk for unpaid reward."
            )
            return 1
        if reward_cap + 1e-9 < ctx.quote_sz:
            log.info(
                f"[SIZING] quote size {ctx.quote_sz:.0f} -> {reward_cap:.0f} shares: "
                f"{cap_reason}; allocation ${float(ctx.trading_bankroll):.2f} is the "
                "ceiling, the reward/queue break-even is the binding bound."
            )
            ctx.quote_sz = reward_cap
            quote_capped = True
    # The venue's per-order floor is 5 shares AND $1.00 notional; the published
    # ``orderMinSize`` is a share count. The configured share count may not be
    # placeable on the cheap leg, so raise both legs to the one count that
    # clears the floor, and refuse rather than quote two unequal sizes.
    order_min_usd = float(ctx.market.get("order_min_usd") or 0.0)
    mid_f = float(ctx.market["mid_price"])
    tick_f = float(ctx.market.get("tick_size") or 0.01)
    pair_size, pair_cost = matched_pair_quote_size(
        configured_size=ctx.quote_sz,
        mid_price=mid_f,
        spread_offset_cents=ctx.spread_off,
        tick_size=tick_f,
        min_order_usd=order_min_usd,
    )
    min_floor_size, _ = matched_pair_quote_size(
        configured_size=max(1.0, float(ctx.min_sz or 0.0)),
        mid_price=mid_f,
        spread_offset_cents=ctx.spread_off,
        tick_size=tick_f,
        min_order_usd=order_min_usd,
    )
    prev_budget = float(ctx.trading_bankroll)
    pair_budget = prev_budget
    if quote_capped and pair_size > 0.0:
        unit_cost = pair_cost / pair_size
        pair_budget = min(prev_budget, pair_size * unit_cost)
    pair_size, pair_cost, effective_budget = fit_pair_to_budget(
        pair_size=pair_size,
        pair_cost=pair_cost,
        budget_usd=pair_budget,
        total_wallet_usd=float(ctx.total_wallet),
        min_floor_size=min_floor_size,
        allow_resize=ctx.args.quote_size is None,
    )
    if pair_size <= 0.0:
        if quote_capped:
            log.critical(
                f"[SIZING] The venue's {min_floor_size:.0f}-share lot cannot be funded by the "
                f"${pair_budget:.2f} reward/queue bound for "
                f"{ctx.market['condition_id'][:12]}; refusing to quote a sub-lot pair."
            )
        else:
            log.critical(
                f"[SIZING] No matched pair fits ${pair_budget:.2f} for "
                f"{ctx.market['condition_id'][:12]}: the {min_floor_size:.0f}-share lot "
                f"(venue floor {CLOB_MIN_ORDER_SHARES:.0f}sh and "
                f"${CLOB_MIN_ORDER_NOTIONAL_USD:.2f} notional per leg, or the reward lot) "
                "is not affordable. Refusing to quote a zero/sub-lot size."
            )
        return 1
    reward_lot = float(ctx.min_sz or 0.0)
    if pair_size + 1e-9 < reward_lot:
        log.critical(
            f"[SIZING] Fitted pair {pair_size:.2f} shares is below the reward-scoring lot "
            f"{reward_lot:.0f} shares for {ctx.market['condition_id'][:12]} "
            f"(${pair_cost:.2f} pair inside ${pair_budget:.2f}). A sub-lot order earns no "
            "reward and rests ineligible; refusing to quote it."
        )
        return 1
    if effective_budget > prev_budget + 1e-9:
        log.info(
            f"[SIZING] Matched pair costs ${pair_cost:.2f} (${pair_cost - prev_budget:.2f} "
            f"above ${prev_budget:.2f} cap, within $0.50 tolerance); using extra available "
            f"wallet cash (${float(ctx.total_wallet):.2f})."
        )
        ctx.trading_bankroll = effective_budget
    elif pair_size < ctx.quote_sz - 1e-9:
        log.info(
            f"[SIZING] quote size trimmed {ctx.quote_sz:.2f} -> {pair_size:.0f} shares "
            f"(${pair_cost:.2f}) to fit within ${prev_budget:.2f} sizing cap."
        )
    elif pair_size > ctx.quote_sz + 1e-9:
        log.info(
            f"[SIZING] quote size raised {ctx.quote_sz:.2f} -> {pair_size:.0f} shares: "
            f"the venue's {CLOB_MIN_ORDER_SHARES:.0f}-share / "
            f"${CLOB_MIN_ORDER_NOTIONAL_USD:.2f}-notional order floor / full-budget fit."
        )
    ctx.quote_sz = pair_size
    if pair_cost > ctx.trading_bankroll + 1e-9:
        log.critical(
            f"[SIZING] One matched pair costs ${pair_cost:.2f} ({pair_size:.0f} shares "
            f"x ${(pair_cost / pair_size if pair_size > 0 else 0.0):.3f}), above the "
            f"${ctx.trading_bankroll:.2f} sizing cap. Refusing to quote the two legs "
            f"at different share counts; raise the cap to at least ${pair_cost:.2f}."
        )
        return 1
    # Sizing telemetry for the dashboard (not engine state).
    ctx.market["quote_size"] = ctx.quote_sz
    ctx.market["spread_offset_cents"] = ctx.spread_off
    return None


def measure_crossing_friction_pct(
    *,
    condition_id: str,
    token_yes: str,
    http_session: requests.Session | None,
    gamma: Any | None = None,
) -> float | None:
    """Measured cost of crossing into a candidate market, as a fraction of capital.

    Two measured components:

    * half the candidate's spread at the touch, relative to its mid
      (``(ask - mid) / mid``) — what a marketable buy pays above mid;
    * the candidate's own taker fee at that price, from its published fee
      schedule (``schedule_for_market``), relative to the notional crossed.

    Returns ``None`` when either input is missing, and says which one: an
    unmeasured crossing cost makes the switching cost infinite, which is the
    correct refusal (the old hand-set 25 bps priced crossings as cheaper than
    the venue's own curve on a 1¢ spread).
    """
    if not token_yes:
        log.warning("[MARKET SWITCH] Crossing friction unmeasured: candidate has no YES token")
        return None

    book = None
    feed = getattr(gamma, "feed", None) if gamma is not None else None
    if feed is None:
        # No injected feed: fall back to the runner's live REST reader.
        try:
            from polymarketbot.strategy.venue.feed import LivePolymarketFeed

            feed = LivePolymarketFeed()
        except Exception as exc:  # noqa: BLE001 - a missing book is a refusal
            log.warning(f"[MARKET SWITCH] Crossing friction unmeasured: no book reader ({exc})")
            return None
    try:
        book = feed.get_book_sync(token_yes)
    except Exception as exc:  # noqa: BLE001 - a missing book is a refusal
        log.warning(f"[MARKET SWITCH] Crossing friction unmeasured: book read failed ({exc})")
        return None
    if book is None:
        log.warning(
            f"[MARKET SWITCH] Crossing friction unmeasured: no book for candidate token "
            f"{token_yes[:12]}"
        )
        return None
    bid = float(getattr(book, "best_bid", 0.0) or 0.0)
    ask = float(getattr(book, "best_ask", 1.0) or 1.0)
    if not (0.0 < bid < ask < 1.0):
        log.warning(
            f"[MARKET SWITCH] Crossing friction unmeasured: candidate book at the touch is "
            f"not two-sided (bid={bid}, ask={ask})"
        )
        return None
    mid = (bid + ask) / 2.0
    half_spread_pct = (ask - mid) / mid

    try:
        from polymarketbot.fees import (
            FeeScheduleUnreadable,
            schedule_for_market,
            taker_fee,
        )
        from polymarketbot.gamma import GammaClient

        row = (gamma or GammaClient()).market(condition_id)
        if not row:
            log.warning(
                f"[MARKET SWITCH] Crossing friction unmeasured: Gamma published no market "
                f"row for {condition_id[:12]}"
            )
            return None
        schedule = schedule_for_market(row)
    except FeeScheduleUnreadable as exc:
        log.warning(f"[MARKET SWITCH] Crossing friction unmeasured: {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 - an unreadable schedule is a refusal
        log.warning(f"[MARKET SWITCH] Crossing friction unmeasured: fee schedule read failed ({exc})")
        return None

    # One share crossed at the ask: fee is charged on the notional (price).
    fee_usd = float(taker_fee(1.0, ask, schedule))
    fee_pct = fee_usd / ask if ask > 0.0 else 0.0
    friction = half_spread_pct + fee_pct
    log.info(
        f"[MARKET SWITCH] Crossing friction for {condition_id[:12]}: "
        f"half-spread {half_spread_pct * 100:.3f}% + taker fee {fee_pct * 100:.3f}% "
        f"= {friction * 100:.3f}% (bid {bid:.4f} ask {ask:.4f}, rate {schedule.rate})"
    )
    return friction
