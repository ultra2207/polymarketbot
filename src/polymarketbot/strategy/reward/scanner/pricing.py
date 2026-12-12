"""Measured yield pricing: the fill table, deskew costs and the capture arithmetic.

``calculate_expected_yield`` reads the measured horizon-fill probability and the
per-market deskew pathway costs, and prices spread capture and adverse selection
from them. The adverse term is the expected non-volatile loss
``E = N * s * L`` (fills/day x shares/fill x $/share) from
:mod:`polymarketbot.strategy.reward.deskew_cost`; the old hold-to-reset markout is
not used. A cell, pathway row or pathway cost the measurement does not cover is
refused with the missing term named, never estimated.
"""

from __future__ import annotations

import threading
from typing import Any

from polymarketbot.fill_model import queue_fill_multiplier
from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.deskew_cost import (
    DeskewMarket,
    expected_nonvol_loss_24h,
    price_market,
)
from polymarketbot.strategy.reward.deskew_cost import (
    reset_caches as reset_deskew_cost_caches,
)
from polymarketbot.strategy.reward.regime import MarketRegime
from polymarketbot.strategy.reward.scoring import (
    quadratic_order_score,
    single_sided_score_fraction,
)

logger = get_logger("rewards_scanner")


def _yield_refusal(reason: str) -> dict[str, Any]:
    """A refusal record: no estimate, and the reason it does not exist.

    ``daily_reward_payout is None`` is the gate every caller tests, so a
    refused market can never be ranked or adopted on a stand-in number.
    """
    return {
        "maker_score": 0.0,
        "gross_reward_payout": 0.0,
        "daily_reward_payout": None,
        "expected_spread_capture": 0.0,
        "expected_adverse_selection": 0.0,
        "net_expected_yield": 0.0,
        "net_yield_per_dollar": 0.0,
        "passed_payout_floor": False,
        "unmeasured_reason": reason,
        "p_fill": None,
        "priced_horizon_s": None,
        "deskew_loss_per_share": None,
        "deskew_hold_cost_usd_per_share": None,
        "quote_size_shares": None,
        "expected_fills_per_day": None,
        "shares_per_fill": None,
        "deskew_loss_usd_per_share": None,
        "deskew_costs_usd_per_share": None,
        "deskew_weights": None,
        "deskew_basis": None,
        "nonvol_loss_24h_usd": None,
    }


_FILL_HORIZON: Any | None = None
_FILL_HORIZON_TRIED = False

# The loaders run on the scanner's thread pool. Publishing the tried flag before
# the table was assigned let a thread entering during the load window read
# TRIED=True, skip the load and get None - a refusal priced as "no measurement"
# for the whole process lifetime. The lock serialises the load and the flag
# flips only after the table is assigned, so a reader either waits for the real
# table or sees the post-failure None, never the half-built object.
_TABLE_LOCK = threading.Lock()

# One day, a unit definition: fills per day from a per-horizon probability.
_SECONDS_PER_DAY = 86_400.0


def _fill_horizon_table() -> Any | None:
    """The measured horizon fill table, or ``None`` when it cannot be loaded.

    Same artifact and same loader the paper reward gate prices with
    (``data/derived/ctf_quote_fill_horizon.json``, 8,773,815 tape placements),
    so the scanner and the harvester cannot disagree about how often a resting
    quote is filled.
    """
    global _FILL_HORIZON, _FILL_HORIZON_TRIED
    if _FILL_HORIZON_TRIED:
        return _FILL_HORIZON
    with _TABLE_LOCK:
        if not _FILL_HORIZON_TRIED:
            try:
                from polymarketbot.strategy.reward.measurement import (
                    load_quote_fill_horizon,
                )

                _FILL_HORIZON = load_quote_fill_horizon()
            except Exception as exc:  # noqa: BLE001 - a missing measurement is data
                logger.warning(
                    f"fill probability unavailable, yield not estimable: {exc}"
                )
                _FILL_HORIZON = None
            _FILL_HORIZON_TRIED = True
    return _FILL_HORIZON


def reset_measured_tables() -> None:
    """Drop the cached measurement tables (test isolation)."""
    global _FILL_HORIZON, _FILL_HORIZON_TRIED
    with _TABLE_LOCK:
        _FILL_HORIZON = None
        _FILL_HORIZON_TRIED = False
    reset_deskew_cost_caches()


def calculate_expected_yield(
    daily_rate: float,
    max_spread_cents: float,
    min_size: float,
    *,
    allocated_capital_usd: float,
    tick_size: float,
    quote_horizon_s: float,
    spread_cents: float | None = None,
    mid_price: float | None = None,
    competing_score: float | None = None,
    regime: MarketRegime | None = None,
    quote_sides: int = 2,
    queue_ratio: float | None = None,
    level_size_shares: float | None = None,
    condition_id: str | None = None,
    fee_rate_bps: float | None = None,
    maker_rebate_usd_per_share: float | None = None,
    tau_hours: float | None = None,
    category: str | None = None,
    mean_print_size: float | None = None,
) -> dict[str, Any]:
    """Net expected marginal yield on the capital **the caller** allocates.

    Y_net = reward payout + E[spread capture] - E[adverse selection]

    with the venue's strict $1.00 daily payout floor (``Y_gross < $1.00 ->
    $0.00``).

    Capital
    -------
    ``allocated_capital_usd`` is required and there is no default: capital
    allocation belongs to ``allocator.py`` (its MILP plus the MILP shadow price),
    not to a scanner. The old ``bankroll_usd=300 * concentration_pct=0.75`` pair
    decided here that three quarters of a hard-coded bankroll went into every
    market independently, so the scanner "allocated" 75 % of the bankroll to
    every one of fifty markets at once. The caller now states the capital for
    *this* market; a missing or non-positive allocation is refused (logged),
    never replaced by a default.

    Quote size is ``max(min_size, allocated_capital / (quote_sides * mid))``:
    ``quote_sides`` legs each resting ``quote_size`` shares at the measured mid,
    and the venue's published ``min_size`` is the smallest order that scores at
    all.

    Measured microstructure
    -----------------------
    ``tick_size`` and ``quote_horizon_s`` (the lifetime a quote rests before it
    is replaced) select a cell of the measured fill table:
    ``data/derived/ctf_quote_fill_horizon.json``, built from 8,773,815 tape
    placements over the recorded L2 tape and keyed by ``(horizon, tick,
    required flow)``; the required flow is the venue's published ``min_size``,
    the smallest print that can fill our order. ``p_fill`` is that cell's
    measured ``p_fill_exact`` probability, read through
    ``QuoteFillHorizon.clamped_p_fill`` (the same call the harvester's gate
    makes). A cell the table does not cover is **missing data** and the market
    is refused: the old model instead invented ``touch_depth=1000`` and capped
    ``quote_size / (touch_depth + quote_size)`` at ``0.30``, i.e. it claimed a
    30 % fill share for every market regardless of its tick, flow or lifetime.

    ``regime`` is the market's own tape statistics
    (``polymarketbot.strategy.reward.regime``): prints per minute, mean print size,
    realised per-minute volatility and jump frequency, measured over the
    trailing 24 h of ``data/tape/clob_trades``. Nothing here reads a category
    table any more - the old ``CATEGORY_REGIMES`` priced every market in a
    category off the same hand-set ``vol_1m_bps``/``jump_prob_1h``/
    ``trade_rate_per_min`` with no source and no window. A market whose prints
    cannot identify its mean size is refused (the regime is ``None``).

    Per day: ``N = p_fill * 86400 / priced_horizon * queue_multiplier``, and each
    fill takes ``s = min(quote_size, mean_print_size)`` - the model never claims
    to sweep more shares in one fill than the market's measured average print.
    Spread capture is ``N * s * s_spread``. Adverse selection is the expected
    non-volatile loss ``N * s * L`` with
    ``L = sum_p w[p] * c[p]`` from
    :mod:`polymarketbot.strategy.reward.deskew_cost`: the market's measured
    pathway mix times the per-share cost of each de-skew pathway, priced from
    this market's own book and the measured holding horizon, merge gas and exit
    calibration. A missing pathway row or pathway cost refuses the market.

    ``condition_id``, ``fee_rate_bps``, ``maker_rebate_usd_per_share``,
    ``tau_hours``, ``category`` and ``mean_print_size`` are the measured inputs
    the deskew model consumes. ``condition_id`` falls back to the regime's own
    condition when omitted; every other missing term is refused by name.

    Unchanged measured inputs
    -------------------------
    ``spread_cents`` (``s``) and ``mid_price`` have no defaults: the old
    0.5c/0.50 pair priced every caller as if the book were one tick wide around
    50 %.

    ``competing_score`` is the market's measured in-band competing depth summed
    over both outcome-token books; the payout share is
    ``our_score / (competing_score + our_score)``, so a missing denominator
    would either fabricate a floor or - worse - pay the whole pool.

    ``quote_sides`` states how many sides of the binary the plan rests on. The
    venue pays ``Q_min = min(Q_one, Q_two)`` to a two-sided maker and only
    ``1/c`` of its raw score (``c = 3``) to a one-sided one inside the
    [0.10, 0.90] midpoint band, nothing outside it.
    """
    if spread_cents is None or mid_price is None or competing_score is None or competing_score <= 0.0:
        reason = (
            "unmeasured: unmeasured quote distance, mid or competing score "
            f"(spread_cents={spread_cents!r}, mid_price={mid_price!r}, "
            f"competing_score={competing_score!r})"
        )
        logger.warning(f"yield not estimable: {reason}")
        return _yield_refusal(reason)
    if allocated_capital_usd is None or float(allocated_capital_usd) <= 0.0:
        reason = (
            "unmeasured: caller allocated no capital "
            f"(allocated_capital_usd={allocated_capital_usd!r}); sizing belongs "
            "to allocator.py"
        )
        logger.warning(f"yield not estimable: {reason}")
        return _yield_refusal(reason)
    v = max_spread_cents
    # The measured distance is used as measured: beyond the band the venue
    # scores nothing, which ``quadratic_order_score`` already returns.
    s = spread_cents
    if (
        v <= 0.0
        or daily_rate <= 0.0
        or not 0.0 < mid_price < 1.0
        or tick_size is None
        or float(tick_size) <= 0.0
        or quote_horizon_s is None
        or float(quote_horizon_s) <= 0.0
    ):
        reason = (
            "unmeasured: campaign or quote geometry not priceable "
            f"(max_spread={v!r}, daily_rate={daily_rate!r}, mid={mid_price!r}, "
            f"tick={tick_size!r}, horizon={quote_horizon_s!r})"
        )
        logger.warning(f"yield not estimable: {reason}")
        return _yield_refusal(reason)

    # --- measured fill probability: the same cell the harvester's gate prices --
    fill_table = _fill_horizon_table()
    if fill_table is None:
        reason = "unmeasured: horizon fill measurement unavailable"
        logger.warning(f"yield not estimable: {reason}")
        return _yield_refusal(reason)
    pinned = fill_table.clamped_p_fill(
        float(quote_horizon_s), float(tick_size), float(min_size)
    )
    if pinned is None:
        supported = fill_table.supported_horizons(float(tick_size), float(min_size))
        reason = (
            "unmeasured: no measured fill probability for "
            f"tick={float(tick_size):g}, required flow={float(min_size):g} shares, "
            f"horizon={float(quote_horizon_s):g}s "
            f"(measured horizons for this cell: {supported or 'none'})"
        )
        logger.warning(f"yield not estimable: {reason}")
        return _yield_refusal(reason)
    p_fill, priced_horizon_s = float(pinned[0]), float(pinned[1])

    print_size = (
        float(mean_print_size)
        if mean_print_size is not None
        else (
            float(regime.mean_trade_size_shares)
            if regime is not None and regime.mean_trade_size_shares is not None
            else None
        )
    )
    if print_size is None or not 0.0 < print_size:
        reason = (
            "unmeasured: mean print size "
            f"(mean_print_size={mean_print_size!r}, "
            f"regime_prints={None if regime is None else regime.mean_trade_size_shares!r})"
        )
        logger.warning(f"yield not estimable: {reason}")
        return _yield_refusal(reason)
    cid = condition_id or (regime.condition_id if regime is not None else None)
    if not cid:
        reason = "unmeasured: no condition_id to read the de-skew pathway mix"
        logger.warning(f"yield not estimable: {reason}")
        return _yield_refusal(reason)

    # Capital committed to quoting this market: ``quote_sides`` legs, each
    # ``quote_size`` shares at the measured mid.
    allocated_capital = float(allocated_capital_usd)
    quote_size = max(min_size, allocated_capital / (float(quote_sides) * mid_price))

    # 1. Quadratic Maker Score, net of the venue's two-sided rule
    score_fraction = (
        1.0 if quote_sides >= 2 else single_sided_score_fraction(mid_price)
    )
    maker_score = quadratic_order_score(
        max_spread_cents=v,
        spread_cents=s,
        size=quote_size,
    ) * score_fraction

    # 2. Competing Liquidity Score (D_comp): the measured denominator, never a
    # ladder guess. ``competing_score`` was validated above.
    d_comp = float(competing_score)

    total_score = maker_score + d_comp
    reward_share = (maker_score / total_score) if total_score > 0.0 else 0.0

    # Gross payout
    gross_payout = reward_share * daily_rate

    # Daily payout contribution (the $1.00 minimum is evaluated on the day's total).
    passed_floor = gross_payout >= 1.00
    daily_reward_payout = gross_payout

    # 3. Expected spread capture and the deskew loss
    #
    # Fills per day is the measured arrival probability over the quote's own
    # lifetime, repeated: ``p_fill * 86400 / horizon``, times the measured
    # queue-position multiplier. One fill cannot take more shares than the
    # market's own measured average print, and cannot exceed what we display.
    queue_multiplier = queue_fill_multiplier(
        queue_ratio, level_size_shares, quote_size
    )
    fills_per_day_raw = (
        p_fill * (_SECONDS_PER_DAY / priced_horizon_s) * queue_multiplier
    )
    # The per-market trade-intensity model is a queue-free upper bound on how
    # many prints at the touch can fill a resting quote in 24 h. Expected fills
    # can never exceed it: cap the fill-table rate, never raise it. A market
    # absent from the artifact has no measured bound and is refused by name.
    from polymarketbot.strategy.reward.intensity_model import load_market_intensity

    intensity = load_market_intensity().get(str(cid))
    intensity_lambda = (
        float(intensity["lambda_day"])
        if intensity is not None
        and intensity.get("lambda_day") is not None
        and float(intensity["lambda_day"]) > 0.0
        else None
    )
    intensity_basis = "intensity"
    if intensity_lambda is None:
        from polymarketbot.strategy.reward.fill_economics import live_window_fills

        fb = live_window_fills(str(cid), rewards_min_size=float(min_size))
        if fb is not None and fb.n > 0 and fb.fills_per_day > 0.0:
            intensity_lambda = fb.fills_per_day
            intensity = {"lambda_day": intensity_lambda, "ci95_hi": intensity_lambda}
            intensity_basis = f"live-window fallback (tape 24h, n={fb.n})"
            logger.info(
                f"fill-intensity fallback: {str(cid)[:12]} {intensity_basis} "
                f"lambda={intensity_lambda:.4f}/day flow={fb.flow:g}"
            )
        elif fb is not None:
            reason = (
                "unmeasured: no per-market fill-intensity row for "
                f"{cid!r} and live-window fallback (tape 24h, n=0) "
                "(run polymarketbot.tools.fit_intensity_model)"
            )
            logger.warning(f"yield not estimable: {reason}")
            return _yield_refusal(reason)
        else:
            reason = (
                "unmeasured: no per-market fill-intensity row for "
                f"{cid!r} and live-window tape unavailable "
                "(run polymarketbot.tools.fit_intensity_model)"
            )
            logger.warning(f"yield not estimable: {reason}")
            return _yield_refusal(reason)
    fills_per_day = min(fills_per_day_raw, intensity_lambda)
    capped = fills_per_day < fills_per_day_raw
    if capped:
        logger.info(
            f"fill-intensity cap: {cid[:12]} fill-table {fills_per_day_raw:.4f}/day "
            f"-> market upper bound {intensity_lambda:.4f}/day"
        )
    shares_per_fill = min(quote_size, print_size)
    spread_capture = fills_per_day * shares_per_fill * (s / 100.0)

    # 4. Expected Adverse Selection = the deskew model's 24 h non-volatile loss
    #
    # The fill is no longer carried to the day reset. Its inventory is restored
    # by the market's measured mix of de-skew pathways, priced from this
    # market's own book and the measured artifacts; a missing pathway row or a
    # missing pathway cost refuses the market rather than pricing a stand-in.
    half_spread_usd = (s / 100.0) / 2.0
    deskew_market = DeskewMarket(
        condition_id=str(cid),
        mid_held=float(mid_price),
        bid_held=float(mid_price) - half_spread_usd,
        ask_held=float(mid_price) + half_spread_usd,
        mid_opp=1.0 - float(mid_price),
        bid_opp=1.0 - float(mid_price) - half_spread_usd,
        ask_opp=1.0 - float(mid_price) + half_spread_usd,
        fee_rate_bps=None if fee_rate_bps is None else float(fee_rate_bps),
        maker_rebate_usd_per_share=(
            None
            if maker_rebate_usd_per_share is None
            else float(maker_rebate_usd_per_share)
        ),
        tick_size=float(tick_size),
        quote_size=quote_size,
        mean_print_size=print_size,
        tau_hours=None if tau_hours is None else float(tau_hours),
        category=category,
    )
    deskew = price_market(deskew_market)
    if not deskew.measured:
        reason = deskew.refusal_reason or "unmeasured: de-skew pathway cost"
        logger.warning(f"market {cid} refused - {reason}")
        return _yield_refusal(reason)
    loss_per_share = float(deskew.loss_per_share)
    nonvol = expected_nonvol_loss_24h(
        p_fill=p_fill,
        quote_horizon_s=priced_horizon_s,
        queue_multiplier=queue_multiplier,
        quote_size=quote_size,
        mean_print_size=print_size,
        loss_per_share=loss_per_share,
    )
    if nonvol["E"] is None:
        reason = (
            "unmeasured: 24 h non-volatile loss (N/s/L) "
            f"(N={nonvol['N']!r}, s={nonvol['s']!r}, L={loss_per_share!r})"
        )
        logger.warning(f"yield not estimable: {reason}")
        return _yield_refusal(reason)
    adverse_selection = float(nonvol["E"])

    if regime is None:
        regime_note = "tape[none]"
    else:
        vol = (
            regime.realised_vol_bps_per_min
            if regime.realised_vol_bps_per_min is not None
            else float("nan")
        )
        regime_note = (
            f"tape[prints={regime.trades} rate={regime.trades_per_min:.3f}/min "
            f"mean_size={regime.mean_trade_size_shares:.2f} vol={vol:.1f} bps/min "
            f"jump_freq={regime.jump_freq:.4f} window={regime.window_hours:.1f} h]"
        )
    deskew_costs_log = {
        pathway: (None if cost is None else round(float(cost), 9))
        for pathway, cost in deskew.costs.items()
    }
    deskew_weights_log = {
        pathway: round(float(weight), 6)
        for pathway, weight in (deskew.weights or {}).items()
    }
    logger.info(
        f"measured yield inputs: capital=${allocated_capital:.2f} "
        f"quote_size={quote_size:.2f} shares tick={float(tick_size):g} "
        f"quote_horizon={priced_horizon_s:g}s flow={float(min_size):g} shares "
        f"p_fill={p_fill:.3e} fills/day={fills_per_day:.4f} "
        f"(raw={fills_per_day_raw:.4f} intensity_lambda={intensity_lambda:.4f}) "
        f"shares/fill={shares_per_fill:.2f} spread={s:.4f}c "
        f"deskew_basis={deskew.basis} deskew_costs={deskew_costs_log} "
        f"deskew_weights={deskew_weights_log} L={loss_per_share:.6f} $/share "
        f"E[nonvol_loss_24h]={adverse_selection:.6f} $/day {regime_note}"
    )

    # Net Yield
    net_yield = daily_reward_payout + spread_capture - adverse_selection
    net_yield_per_dollar = net_yield / allocated_capital

    return {
        "maker_score": maker_score,
        "gross_reward_payout": gross_payout,
        "daily_reward_payout": daily_reward_payout,
        "expected_spread_capture": spread_capture,
        "expected_adverse_selection": adverse_selection,
        "net_expected_yield": net_yield,
        "net_yield_per_dollar": net_yield_per_dollar,
        "passed_payout_floor": passed_floor,
        "unmeasured_reason": None,
        "p_fill": p_fill,
        "fills_per_day_raw": float(fills_per_day_raw),
        "intensity_basis": intensity_basis,
        "intensity_lambda_day": intensity_lambda,
        "fills_capped_by_intensity": bool(capped),
        "intensity_ci95_hi": float(intensity.get("ci95_hi") or 0.0),
        "priced_horizon_s": priced_horizon_s,
        "deskew_loss_per_share": loss_per_share,
        "deskew_hold_cost_usd_per_share": deskew.costs.get("hold_to_resolution"),
        "quote_size_shares": quote_size,
        "expected_fills_per_day": float(nonvol["N"]),
        "shares_per_fill": float(nonvol["s"]),
        "deskew_loss_usd_per_share": loss_per_share,
        "deskew_costs_usd_per_share": dict(deskew.costs),
        "deskew_weights": dict(deskew.weights or {}),
        "deskew_basis": deskew.basis,
        "nonvol_loss_24h_usd": adverse_selection,
    }
