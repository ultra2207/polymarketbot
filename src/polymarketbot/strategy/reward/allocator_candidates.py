"""Candidate building for the reward allocator: filter, parse, prune.

A candidate dict is turned into the solver's market record here - the measured
pool, the measured competing denominator, the score per dollar, the activation
lot and the fill side - so the MILP and the KKT fallback solve the same set.
The dominance prune that follows is part of the same screen: a market whose
marginal yield is below the optimum's shadow price cannot be active, so it is
dropped with the bound logged.
"""

from __future__ import annotations

import math
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.realized_calibration import (
    load_realized_calibration,
    realized_ratio_for,
)
from polymarketbot.strategy.reward.marginal import (
    VENUE_MIN_DAILY_PAYOUT_USD,
    _fill_side_of,
    calculate_alpha,
    evaluate_market_total_yield_concave,
    fill_flow_usd_per_day,
    fill_side,
    marginal_total_yield,
)

log = get_logger("rewards_allocator")

SHARE_GRID = 0.01
"""The venue's fractional-share grid: sizes carry two decimals, so 0.01 shares
is the smallest step a funded slice can take."""


def pair_capital_per_share(m: dict[str, Any]) -> float:
    """USD one share of the plan locks: the pair cost, or its $1.00 upper bound.

    ``0.0`` means the number is unusable (non-finite or non-positive), which is
    missing data for every caller rather than a zero-cost share.
    """
    pair_sum = float(m.get("pair_sum") or 0.0)
    if not math.isfinite(pair_sum) or pair_sum <= 0.0:
        pair_sum = float(m.get("capital_per_share") or 1.0)
    if not math.isfinite(pair_sum) or pair_sum <= 0.0:
        return 0.0
    return pair_sum


def quotable_shares(m: dict[str, Any], cap: float) -> float:
    """0.01-share leg count a funded slice can rest at the venue.

    ``cap`` is the slice the solve granted (an increment for an active slot);
    the slot's total is ``cap + existing_capital_usd``. Shares are fractional
    at 2 decimal places (12.34 valid, 12.345 not), so the count is floored on
    the 0.01 grid and the slice's notional is ``shares x pair_sum``.
    """
    pair_sum = pair_capital_per_share(m)
    if pair_sum <= 0.0:
        return 0.0
    existing = max(0.0, float(m.get("existing_capital_usd") or 0.0))
    total = max(0.0, float(cap)) + existing
    return math.floor(total / pair_sum * 100.0 + 1e-6) / 100.0


def integer_slice_capital(m: dict[str, Any], cap: float) -> tuple[float, float]:
    """``(slice capital, shares)`` this market can actually rest for ``cap``.

    The solve grants a dollar slice; the venue locks ``shares x pair_sum`` on
    the 0.01-share grid and refuses a size below the market's measured integer
    lot. The slice capital is what that lot takes out of the budget: the whole
    integer notch above ``existing_capital_usd`` for an active slot, the whole
    pair for a new one. Unrounded, because a 0.01-share notch is worth less
    than one cent at any pair cost below $1.00.
    """
    pair_sum = pair_capital_per_share(m)
    if pair_sum <= 0.0:
        return 0.0, 0.0
    lot_shares = float(m.get("lot_shares") or 0.0)
    existing = max(0.0, float(m.get("existing_capital_usd") or 0.0))
    shares = max(quotable_shares(m, cap), lot_shares)
    if shares <= 0.0:
        return 0.0, 0.0
    return max(0.0, shares * pair_sum - existing), shares


def _slice_marginal_value(m: dict[str, Any], cap: float) -> float:
    """The solver's value order for a slice (marginal yield, else lot yield)."""
    value = m.get("marginal_at_floor")
    if value is not None:
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
    stay, fill = _fill_side_of(m)
    return float(
        marginal_total_yield(cap, m["P"], m["D"], m["alpha"], stay, fill)
    )


def reconcile_integer_capital(
    funded: list[tuple[dict[str, Any], float]],
    usable_capital: float,
    *,
    label: str,
) -> list[tuple[dict[str, Any], float]]:
    """Make the summed 0.01-share notional fit ``usable_capital``.

    Lot rounding is per slice: a slice funded at its 0.01-share lot can rest up
    to one lot's pair cost above the dollar slice it was granted (the solver's
    ``cap`` is a dollar level; the venue locks ``shares x pair_sum``). Summed
    over ~300-400 markets that rounding slack can push total locked capital
    above the global sizing cap. This reconciles the actual posts:

    1. price every funded slice at its 0.01-share count (never below the
       market's lot, so no slice is shrunk below quotability),
    2. sum the notional each slice will really lock,
    3. when that total exceeds ``usable_capital``, re-solve on the fixed lot
       grid: the budget cut falls on the slice with the lowest marginal yield,
       which gives up whole 0.01-share notches down to its own lot before any
       whole slice is removed. Dropping a $19 slice to save 9c of overage was
       the previous behaviour and it gave away the yield the slice still
       earned; a notch costs exactly the capital it frees.

    Returns the surviving ``(market, slice capital)`` pairs, each floored to
    the cent the slot cap is reported in so the summed result stays inside the
    cap. The cut and its measured slack are logged once per solve.
    """
    entries: list[list[float | dict[str, Any]]] = []
    for m, cap in funded:
        pair_sum = pair_capital_per_share(m)
        if pair_sum <= 0.0:
            continue
        lot_shares = float(m.get("lot_shares") or 0.0)
        shares = max(quotable_shares(m, cap), lot_shares)
        existing = max(0.0, float(m.get("existing_capital_usd") or 0.0))
        integer_notional = float(shares) * pair_sum
        # The capital this solve consumes: the whole notch above existing
        # capital for an active slot, the whole pair for a new one.
        slice_capital = max(0.0, integer_notional - existing)
        entries.append(
            [m, slice_capital, shares, lot_shares, _slice_marginal_value(m, cap)]
        )

    def total_capital() -> float:
        return sum(float(entry[1]) for entry in entries)

    granted = sum(float(cap) for _m, cap in funded)
    eps = 1e-9
    if total_capital() <= float(usable_capital) + eps:
        slack = total_capital() - granted
        if abs(slack) > 1e-9:
            log.info(
                f"allocator: {label} integer lot reconciliation: integer notional "
                f"${total_capital():.2f} vs ${float(usable_capital):.2f} cap "
                f"(rounding slack {slack:+.2f}); no trim"
            )
        return [
            (m, math.floor(float(capital) * 100.0 + 1e-6) / 100.0)
            for m, capital, *_ in entries
        ]

    # Lowest marginal yield first: that is where the shadow price of the cut
    # binds, so a notch taken there costs the least reward yield.
    order = sorted(range(len(entries)), key=lambda i: float(entries[i][4]))
    overflow = total_capital() - float(usable_capital)
    shrunk: list[tuple[str, float, float, float]] = []
    for i in order:
        if overflow <= eps:
            break
        m, capital, shares, lot_shares, value = entries[i]
        pair_sum = pair_capital_per_share(m)
        notch = SHARE_GRID * pair_sum
        notches_available = math.floor(
            (float(shares) - float(lot_shares)) / SHARE_GRID + 1e-9
        )
        if notch <= 0.0 or notches_available <= 0:
            continue
        notches_taken = min(notches_available, math.floor(overflow / notch + 1e-9))
        if notches_taken <= 0:
            continue
        reduction = notches_taken * notch
        entries[i][1] = float(capital) - reduction
        entries[i][2] = float(shares) - notches_taken * SHARE_GRID
        overflow -= reduction
        shrunk.append(
            (
                str(m["cand"].get("condition_id") or ""),
                float(value),
                float(shares) - notches_taken * SHARE_GRID,
                reduction,
            )
        )

    # A slice already at its lot cannot give up a notch; only those are removed.
    removed: list[tuple[str, float, float, float]] = []
    for i in order:
        if overflow <= eps:
            break
        m, capital, shares, lot_shares, value = entries[i]
        if float(shares) > float(lot_shares) + 1e-9:
            continue
        entries[i][1] = 0.0
        entries[i][2] = 0.0
        overflow -= float(capital)
        removed.append(
            (str(m["cand"].get("condition_id") or ""), float(value), float(shares), float(capital))
        )

    kept = [
        (m, math.floor(float(capital) * 100.0 + 1e-6) / 100.0)
        for m, capital, shares, *_rest in entries
        if float(shares) > 0.0 and float(capital) > 0.0
    ]
    total = sum(capital for _m, capital in kept)
    parts = []
    if shrunk:
        parts.append(f"shrunk {len(shrunk)} lowest-value slice(s) by notches")
    if removed:
        parts.append(f"removed {len(removed)} slice(s) already at their lot")
    ids = ",".join(
        cid or "?"
        for cid, *_ in (removed + shrunk)[:12]
    )
    if len(removed) + len(shrunk) > 12:
        ids += f",+{len(removed) + len(shrunk) - 12}"
    log.info(
        f"allocator: {label} integer lot reconciliation: integer notional "
        f"${total + overflow:.2f} vs ${float(usable_capital):.2f} cap "
        f"(rounding slack {total + overflow - granted:+.2f}); "
        + ("; ".join(parts) if parts else "no trim")
        + f" to ${total:.2f}; ids={ids}"
    )
    return kept


def candidate_pair_lot(cand: dict[str, Any]) -> tuple[float, float, bool] | None:
    """Smallest 0.01-share pair lot and the USD it commits, from actual legs.

    The venue qualifies a two-sided quote per share count, so a funded slice
    must cover the count that clears the CLOB floor (5 shares AND $1.00
    notional per leg) at each leg's own resting price
    (:func:`polymarketbot.strategy.sizing.minimum_pair_shares`)::

        n = max(5, max_legs (1.00 / leg_price))
        notional = n * (leg_yes_price + leg_no_price)

    Leg prices are the candidate's own measured legs when it carries them
    (the strategy candidate builder does); otherwise they are derived from the
    measured mid and quote distance **clamped to the market's published tick**,
    which is where the quoting layer clamps a resting bid. That clamp matters:
    a mid pinned at one cent would otherwise produce a negative leg price and
    no floor at all, while the live quote actually rests at one tick ($0.01)
    and needs ``ceil(order_min_usd / 0.01)`` shares - the G10k 500-share case.
    The second return value is the provenance: ``False`` = per-leg measured
    prices, ``True`` = mid/offset-derived (tick-clamped), so the caller logs
    which basis its drops were computed on.

    For an **active** candidate the engine's last quoting tick wins when it is
    larger: :func:`polymarketbot.live.quoting.get_live_pair_lot` carries the
    pair prices and floor the engine actually rested at, so a slot whose live
    leg is pinned at the tick cannot be re-admitted on a benign stored mid.

    Returns ``None`` when the leg prices, the tick or the reward minimum are
    not measurable: a missing lot is missing data, never a zero-share floor.
    """
    # Imported lazily: ``strategy.sizing`` imports the reward package, so a
    # module-level import here would close a cycle through ``reward.__init__``.
    from polymarketbot.strategy.sizing import minimum_pair_shares
    try:
        min_sz = float(cand.get("min_size", 0.0))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(min_sz) or min_sz <= 0.0:
        return None
    try:
        order_min = float(cand.get("order_min_usd") or 0.0)
    except (TypeError, ValueError):
        order_min = 0.0
    if not math.isfinite(order_min) or order_min < 0.0:
        return None

    prices: list[float] = []
    estimated = False
    legs = cand.get("legs")
    if isinstance(legs, (list, tuple)) and len(legs) == 2:
        try:
            prices = [float(leg["price"]) for leg in legs]
        except (KeyError, TypeError, ValueError):
            prices = []
    if len(prices) != 2 or not all(0.0 < price < 1.0 for price in prices):
        try:
            mid = float(cand.get("real_mid", cand.get("mid_yes", 0.0)))
            offset = float(cand.get("spread_offset_cents") or 0.0) / 100.0
            tick = float(cand.get("tick_size") or cand.get("tick") or 0.0)
        except (TypeError, ValueError):
            return None
        if not 0.0 < mid < 1.0 or offset < 0.0 or tick <= 0.0:
            return None
        # The engine clamps a resting bid into [tick, 1 - tick] and rounds it
        # to the tick grid before placing it, so price the lot at the same
        # rounded prices: a mid/offset that lands off-grid would otherwise
        # under-state the pair the engine actually rests by up to one tick.
        low, high = tick, 1.0 - tick

        def _rest(price: float) -> float:
            rounded = round(round(price / tick) * tick, 6)
            return max(low, min(high, rounded))

        prices = [
            _rest(mid - offset),
            _rest(1.0 - mid - offset),
        ]
        estimated = True
    if not all(0.0 < price < 1.0 for price in prices):
        return None

    shares = minimum_pair_shares(
        rewards_min_size=min_sz,
        min_order_usd=order_min,
        leg_prices=prices,
    )
    if shares <= 0:
        return None
    notional = shares * (prices[0] + prices[1])
    if cand.get("already_active"):
        live = _live_pair_lot(str(cand.get("condition_id") or ""))
        if live is not None:
            live_yes, live_no, live_floor = live
            live_notional = live_floor * (live_yes + live_no)
            if live_notional > notional:
                return float(live_floor), live_notional, False
    return shares, notional, estimated


def _live_pair_lot(condition_id: str) -> tuple[float, float, float] | None:
    """Engine-observed pair lot for an attached slot (lazy to avoid a cycle)."""
    if not condition_id:
        return None
    from polymarketbot.live.quoting import get_live_pair_lot

    return get_live_pair_lot(condition_id)


def candidate_min_pair_notional(cand: dict[str, Any]) -> tuple[float, bool]:
    """``(concrete minimum pair notional, prices_estimated)`` for ``cand``.

    ``(0.0, False)`` when the lot cannot be measured; callers keep their
    other bounds rather than funding a slice against an invented minimum.
    """
    lot = candidate_pair_lot(cand)
    if lot is None:
        return 0.0, False
    _shares, notional, estimated = lot
    return notional, estimated


def activation_lot_capital(cand: dict[str, Any]) -> float | None:
    """USD capital for the venue's binding minimum order, one or two legs.

    ``capital_per_share`` is the capital one share of the plan commits: the
    matched pair's cost on the two-sided live path, the single leg's quote
    price on the one-sided paper path. A caller that does not state it gets
    $1.00, the definitional upper bound for a binary pair, so legacy callers
    keep the conservative pair semantics.

    The venue publishes ``orderMinSize`` as a USDC notional per order; the
    rewards campaign publishes ``min_size`` as a share count. The binding
    count is the larger of the two at the cheap leg's rest price:

    ``q = max(min_size, ceil(order_min_usd / min(p, 1 - p)))``

    A matched binary pair redeems for exactly $1.00 and its two bids sum to at
    most $1.00, so the pair's capital is ``q`` dollars. Funding only
    ``min_size * price`` under-budgets the second leg. A candidate that cannot
    state its minimum or price returns ``None`` (missing is not zero).
    """
    try:
        min_sz = float(cand.get("min_size", 0.0))
        mid = float(cand.get("real_mid", cand.get("mid_yes", 0.0)))
        lot_price = float(cand.get("lot_price", mid))
        order_min = float(cand.get("order_min_usd") or 0.0)
        capital_per_share = float(cand.get("capital_per_share") or 1.0)
    except (TypeError, ValueError):
        return None
    if (
        min_sz <= 0.0
        or not 0.0 < mid < 1.0
        or not 0.0 < lot_price < 1.0
        or not 0.0 < capital_per_share <= 1.0
    ):
        return None
    # CLOB floor: 5 shares AND $1.00 notional per order. ``order_min`` carries
    # the published 5 (shares, not $5) and the $1.00 value is the protocol
    # constant. The reward campaign's ``min_size`` is a scoring threshold and
    # is priced separately as ``c_reward``; it is not an order floor.
    cheap = min(lot_price, 1.0 - lot_price)
    if cheap <= 0.0:
        return None
    shares = max(5.0, float(order_min or 0.0), 1.0 / cheap)
    shares = math.ceil(shares * 100.0 - 1e-9) / 100.0
    return round(shares * capital_per_share, 2)


def parse_candidates(
    candidates: list[dict[str, Any]],
    usable_capital: float,
    *,
    log_summary: bool = True,
) -> tuple[list[dict[str, Any]], int]:
    """The solver's market records that can be funded, and the unmeasured count.

    ``unmeasured`` counts candidates refused for a missing or non-positive pool
    or competing denominator, so the caller can state why the set is empty.
    ``log_summary`` is the scan-level aggregate (set count + ids, one line per
    rescan); a caller re-parsing single candidates for book-keeping passes
    ``False`` so the aggregate stays one line per rescan rather than one per
    market.
    """
    parsed_candidates: list[dict[str, Any]] = []
    unmeasured = 0
    floor_estimated = 0
    reward_floor_blocked: list[
        tuple[str, int, float, bool, float]
    ] = []
    reallocate_slots: list[tuple[str, int, float, float]] = []
    _calibration = load_realized_calibration()
    _calibration_scaled = 0
    _tightness_chosen = 0
    for cand in candidates:
        # The pool and the competing score are measurements: a missing one
        # is missing data, not zero. Reading a missing competing score as
        # 0.0 told the optimizer there was no competition and paid the whole
        # pool on any size, so an unmeasured market is refused here.
        raw_pool = cand.get("daily_pool")
        raw_competing = cand.get("competing_score")
        if raw_pool is None or raw_competing is None:
            unmeasured += 1
            continue
        p = float(raw_pool)
        # Price the pool at what the venue epoch actually settles, not
        # the published list rate: the daemon-measured realized ratio
        # (per market where settled days exist, else global).
        _ratio = realized_ratio_for(
            str(cand.get("condition_id") or ""), _calibration
        )
        if _ratio is not None:
            p *= _ratio
            _calibration_scaled += 1
        d = float(raw_competing)
        if not math.isfinite(p) or not math.isfinite(d) or p <= 0.0 or d <= 0.0:
            unmeasured += 1
            continue
        max_spr = float(cand.get("max_spread", 0.0))
        min_sz = float(cand.get("min_size", 0.0))
        mid = float(cand.get("real_mid", cand.get("mid_yes", 0.0)))

        # Alpha is a property of *our* resting distance from the mid, so it
        # must come from the candidate's measured quote, never from a
        # default offset. A candidate that cannot state its distance is not
        # scoreable and is dropped (missing is not zero).
        offset = cand.get("spread_offset_cents")
        if offset is None:
            quote_price = cand.get("quote_price")
            if quote_price is None or not 0.0 < mid < 1.0:
                continue
            offset = abs(float(quote_price) - mid) * 100.0
        alpha = calculate_alpha(max_spr, float(offset))
        if alpha <= 0.0 or not 0.0 < mid < 1.0 or min_sz <= 0.0:
            continue
        score_per_usd = float(cand.get("score_per_usd", 1.0))
        if score_per_usd <= 0.0:
            continue
        eff_alpha = alpha * score_per_usd
        lot_price = float(cand.get("lot_price", mid))
        if not 0.0 < lot_price < 1.0:
            continue
        try:
            capital_per_share = float(
                cand.get("capital_per_share")
                or cand.get("pair_cost")
                or cand.get("quote_price")
                or 1.0
            )
        except (TypeError, ValueError):
            continue
        if not 0.0 < capital_per_share <= 1.0:
            continue

        already_active = bool(cand.get("already_active"))
        existing_cap = max(0.0, float(cand.get("existing_capital_usd") or 0.0)) if already_active else 0.0
        # A slice below the concrete integer pair lot cannot be quoted: the
        # venue refuses a size below the rewards minimum or below the per-leg
        # exchange notional, so the constraint belongs in the optimizer rather
        # than in a post-hoc rejection. The lot is priced from the candidate's
        # own measured leg prices (or the measured mid and quote distance
        # clamped to the tick), including the per-leg ``order_min_usd``, so a
        # funded slice can never reach the engine under-lot.
        lot = candidate_pair_lot({**cand, "min_size": min_sz})
        lot_shares = 0
        reward_floor = 0.0
        pair_sum = capital_per_share
        estimated = False
        if lot is not None:
            lot_shares, reward_floor, estimated = lot
            if estimated:
                floor_estimated += 1
            if lot_shares > 0:
                pair_sum = reward_floor / lot_shares
        lot_capital = float(lot_shares) * float(pair_sum)
        # The activation lower bound is the larger of the venue's minimum
        # limit order (``MINIMUM_LIMIT_ORDER_SHARES``, 5 shares) and the reward
        # campaign's scoring threshold (``rewards_min_size``): below the
        # threshold the pair's score would be zero, so the optimizer must fund
        # at least that many shares. Both are named parameters, not literals.
        from polymarketbot.strategy.sizing import MINIMUM_LIMIT_ORDER_SHARES

        reward_lot_shares = math.ceil(
            max(MINIMUM_LIMIT_ORDER_SHARES, float(min_sz)) * 100.0 - 1e-9
        ) / 100.0
        reward_lot_capital = reward_lot_shares * float(pair_sum)
        required_capital = max(lot_capital, reward_lot_capital) if lot_shares > 0 else reward_floor
        if already_active and existing_cap > 0.0:
            # Exact shifted marginal pool curve for incremental capital delta >= 0
            # above existing_cap: R(c0 + delta) - R(c0) == P_eff * alpha * delta / (D_eff + alpha * delta).
            denom_shift = d + eff_alpha * existing_cap
            p_eff = p * (d / denom_shift) if denom_shift > 0.0 else 0.0
            d_eff = denom_shift
            # The slot must already cover the live integer pair lot. When the
            # book moved the floor above its allocation, a token increment
            # cannot make it quotable: require the whole gap, so the solve
            # either funds it or drops the market and its capital returns to
            # the pool for the remaining candidates.
            c_min = max(0.0, max(lot_capital, reward_lot_capital) - existing_cap)
        else:
            p_eff = p
            d_eff = d
            activation_capital = activation_lot_capital(
                {
                    **cand,
                    "min_size": min_sz,
                    "real_mid": mid,
                    "lot_price": lot_price,
                    "capital_per_share": capital_per_share,
                }
            )
            if activation_capital is None:
                continue
            c_min = max(activation_capital, lot_capital, reward_lot_capital)
        if not math.isfinite(c_min) or c_min > usable_capital:
            if required_capital > usable_capital + existing_cap:
                cid = str(cand.get("condition_id") or "")
                if already_active and existing_cap > 0.0:
                    reallocate_slots.append((cid, lot_shares, required_capital, existing_cap))
                else:
                    try:
                        order_min = float(cand.get("order_min_usd") or 0.0)
                    except (TypeError, ValueError):
                        order_min = 0.0
                    reward_floor_blocked.append(
                        (cid, lot_shares, required_capital, estimated, order_min)
                    )
            continue

        raw_max_cap = cand.get("max_capital_usd")
        c_max = usable_capital
        if raw_max_cap is not None:
            c_max = min(usable_capital, max(0.0, float(raw_max_cap)))
            if c_max + 1e-9 < c_min:
                continue

        entry_cost_usd = max(0.0, float(cand.get("amortized_entry_cost_usd") or 0.0)) if not already_active else 0.0

        parsed_candidates.append({
            "cand": cand,
            "P": p_eff,
            "D": d_eff,
            "alpha": eff_alpha,
            "c_min": c_min,
            "c_max": c_max,
            "c_reward": c_min,
            "amortized_entry_cost_usd": entry_cost_usd,
            "min_size": min_sz,
            "mid": mid,
            "capital_per_share": capital_per_share,
            "lot_shares": float(lot_shares),
            "lot_notional": float(reward_floor),
            "pair_sum": float(pair_sum),
            "existing_capital_usd": float(existing_cap),
            "fill_side": fill_side(cand),
            "fill_flow": fill_flow_usd_per_day(cand),
        })
        if cand.get("tightness_k_ticks") is not None:
            _tightness_chosen += 1
    if log_summary and _calibration is not None and _calibration_scaled:
        log.info(
            f"allocator: realized calibration scaled {_calibration_scaled}/"
            f"{len(candidates)} pool(s) by the venue/modelled ratio "
            f"(global={_calibration.get('global_ratio')})"
        )
    if not log_summary:
        return parsed_candidates, unmeasured
    unpriced = sum(1 for m in parsed_candidates if m["fill_side"] is None)
    if unpriced:
        # The accrual half alone is what this module priced before the fill
        # side existed: an empty book's tiny ``D`` then wins the pool share
        # with no regard for the fact that nothing trades there. Saying so
        # is the difference between a study and an allocation.
        log.info(
            f"allocator: {unpriced}/{len(parsed_candidates)} candidate(s) carry no "
            "measured fill side; accrual-only objective (measured share, unpriced fills)"
        )

    if _tightness_chosen:
        log.info(
            f"allocator: tightness tier chosen over the scanner offset for "
            f"{_tightness_chosen}/{len(parsed_candidates)} parsed candidate(s) "
            "(joint market/tightness collapse at lot capital)"
        )

    thin = [
        m for m in parsed_candidates
        if bool(m["cand"].get("competing_low_confidence"))
    ]
    if thin:
        # The venue divides by the epoch average of up to 1,440 samples; a
        # ranking built on one snapshot is a point estimate and is labelled
        # as such rather than reported as the epoch rate.
        log.info(
            f"allocator: {len(thin)}/{len(parsed_candidates)} candidate(s) rank on a "
            "LOW-CONFIDENCE competing score (one snapshot, not an epoch average); "
            "the estimate firms up as the venue-cadence window fills"
        )

    if unmeasured:
        log.info(
            f"allocator: refused {unmeasured}/{len(candidates)} candidates whose "
            "daily pool or competing score was unmeasured (a missing denominator "
            "is never read as zero)"
        )
    dropped = len(candidates) - len(parsed_candidates) - unmeasured
    if dropped:
        drop_detail = "(quote distance, alpha, or activation lot)"
        log.info(
            f"allocator: dropped {dropped}/{len(candidates)} candidates that could "
            f"not be scored or funded at this capital {drop_detail}"
        )
    if floor_estimated:
        # One line per scan, not one per market per tick: the estimate is a
        # property of the whole candidate set, and repeating it drowns the
        # signal it exists to give.
        log.info(
            f"allocator: {floor_estimated} candidate(s) carry no per-leg measured "
            "prices; the rewards floor is priced from the measured mid and quote "
            "distance clamped to the venue tick, so a leg pinned at the touch is "
            "priced at the tick and its exchange notional floor is included"
        )
    if reallocate_slots:
        ids = ",".join(cid or "?" for cid, *_ in reallocate_slots[:16])
        if len(reallocate_slots) > 16:
            ids += f",+{len(reallocate_slots) - 16}"
        lots = sorted({round(item[2], 2) for item in reallocate_slots})
        caps = sorted({round(item[3], 2) for item in reallocate_slots})
        shares = sorted({item[1] for item in reallocate_slots})
        log.info(
            f"allocator: marked {len(reallocate_slots)} active slot(s) for reallocation: "
            f"live integer pair lot ${lots[0]:.2f}"
            + (f"-${lots[-1]:.2f}" if len(lots) > 1 else "")
            + f" ({shares[0]}" + (f"-{shares[-1]}" if len(shares) > 1 else "") + " shares/leg)"
            + f" exceeds allocated ${caps[0]:.2f}"
            + (f"-${caps[-1]:.2f}" if len(caps) > 1 else "")
            + f" by more than ${usable_capital:.2f} available; dropped from this solve, "
            f"capital returns to the pool; ids={ids}"
        )
    if reward_floor_blocked:
        ids = ",".join(cid or "?" for cid, *_ in reward_floor_blocked[:16])
        if len(reward_floor_blocked) > 16:
            ids += f",+{len(reward_floor_blocked) - 16}"
        floors = sorted({round(item[2], 2) for item in reward_floor_blocked})
        shares = sorted({item[1] for item in reward_floor_blocked})
        measured = sum(1 for item in reward_floor_blocked if not item[3])
        derived = len(reward_floor_blocked) - measured
        order_mins = sorted({round(item[4], 2) for item in reward_floor_blocked if item[4] > 0.0})
        basis = (
            f"{measured} measured leg-price pair(s)"
            + (f", {derived} mid/offset-derived" if derived else "")
            + (f", order_min=${order_mins[0]:.2f}" + (f"-${order_mins[-1]:.2f}" if len(order_mins) > 1 else "") if order_mins else "")
        )
        log.info(
            f"allocator: refused {len(reward_floor_blocked)} candidate(s): a quotable "
            f"integer pair lot requires ${floors[0]:.2f}"
            + (f"-${floors[-1]:.2f}" if len(floors) > 1 else "")
            + f" ({shares[0]}"
            + (f"-{shares[-1]}" if len(shares) > 1 else "")
            + f" shares/leg incl. one venue tick; {basis}) exceeds ${usable_capital:.2f} "
            "usable capital; ids=" + ids
        )
    return parsed_candidates, unmeasured


def prune_dominated(
    parsed_candidates: list[dict[str, Any]], usable_capital: float
) -> tuple[list[dict[str, Any]], float | None]:
    """Drop candidates that cannot be active, with the shadow-price bound logged.

    Returns the surviving candidates ranked by marginal yield, and the shadow
    yield floor used to prune them (``None`` when nothing was dropped).
    """
    # Sound dominance prune, with a logged bound. For a separable concave
    # payout the optimum's shadow price is at least the marginal yield of
    # the k_max-th ranked market, where k_max bounds the number of markets
    # whose activation lot can fit in the budget. Anything ranked below that
    # has a marginal yield under the shadow price and cannot be active, so
    # dropping it loses exactly nothing while shrinking the MILP.
    for m in parsed_candidates:
        stay, fill = _fill_side_of(m)
        m["marginal_at_floor"] = marginal_total_yield(
            m["c_min"], m["P"], m["D"], m["alpha"], stay, fill
        )
        # Average yield at the lot (gains-per-dollar): the activation-
        # relevant quantity for semicontinuous lots. A saturated market
        # (D -> 0) has marginal-at-lot -> fill yield ~ 0 while its
        # gains at lot are enormous (diag 2026-12-13: EV $18.35/day at
        # lot, marginal 0.0000) — ranking by derivative alone prunes
        # exactly the markets whose lot is worth funding.
        _lot = float(m["c_min"])
        _tot = (
            evaluate_market_total_yield_concave(
                _lot, m["P"], m["D"], m["alpha"], stay, float(m.get("fill_flow") or 0.0)
            )
            if _lot > 0.0
            else 0.0
        )
        m["avg_at_floor"] = _tot / _lot if _lot > 0.0 else 0.0
    # Venue $1/day floor BEFORE the dominance prune: a tiny-pool market
    # against near-zero competing depth has a huge marginal-at-lot yet
    # its total calibrated payout cannot clear the floor — pruning to
    # it first wastes the whole solve on candidates the floor then
    # refuses (2026-12-12: prune kept 2, floor refused both, funded $0).
    def _clears_payout_floor(m: dict[str, Any]) -> bool:
        # Reward payout only: the venue floor applies to rewards paid.
        # Fill PnL must not carry a sub-floor pool over the line.
        stay, _fill = _fill_side_of(m)
        reward_pool = float(m["P"]) * stay
        if reward_pool <= 0.0:
            return False
        cap = float(m["c_max"]) if m.get("c_max") is not None else float(usable_capital)
        budget_at_cap = min(float(usable_capital), cap)
        denom = float(m["D"]) + float(m["alpha"]) * budget_at_cap
        return denom > 0.0 and (
            reward_pool * float(m["alpha"]) * budget_at_cap / denom
            >= VENUE_MIN_DAILY_PAYOUT_USD
        )

    survivors = [m for m in parsed_candidates if _clears_payout_floor(m)]
    floor_dropped = len(parsed_candidates) - len(survivors)
    if floor_dropped:
        log.info(
            f"allocator prune: dropped {floor_dropped} candidate(s) whose "
            f"calibrated payout at full budget cannot clear the venue "
            f"${VENUE_MIN_DAILY_PAYOUT_USD:.2f}/day minimum (pre-prune floor)"
        )
    if not survivors:
        return [], None
    shadow_floor: float | None = None
    k_max = 0
    spent = 0.0
    for m in sorted(survivors, key=lambda item: item["c_min"]):
        if spent + m["c_min"] > usable_capital:
            break
        spent += m["c_min"]
        k_max += 1
    ranked = sorted(survivors, key=lambda item: item["marginal_at_floor"], reverse=True)
    if 0 < k_max < len(ranked):
        shadow_floor = ranked[k_max - 1]["marginal_at_floor"]
        # Union criterion: keep a candidate clearing EITHER floor. An
        # active market at an interior allocation clears the marginal
        # floor (f'(lot) >= lambda); one active exactly at its lot
        # clears the average floor (gains-at-lot >= lambda). Ranking by
        # derivative alone drops saturated markets (D -> 0: marginal
        # -> 0, gains-at-lot maximal) that the optimum activates.
        avg_floor = sorted(survivors, key=lambda item: item["avg_at_floor"], reverse=True)[
            k_max - 1
        ]["avg_at_floor"]
        kept = [
            m
            for m in ranked
            if m["marginal_at_floor"] >= shadow_floor or m["avg_at_floor"] >= avg_floor
        ]
        log.info(
            f"allocator prune: {len(ranked)} -> {len(kept)} candidates "
            f"(k_max={k_max} lots of >= ${min(m['c_min'] for m in kept):.2f}, "
            f"shadow yield floor {shadow_floor:.8f}/USD/day marginal / "
            f"{avg_floor:.8f}/USD/day avg-at-lot, dropped below both floors)"
        )
        return kept, shadow_floor
    return ranked, shadow_floor
