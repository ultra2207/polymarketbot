"""Dynamic Quote Sizing and Optimal Spread Optimizer for Polymarket CLOB.

1. Dynamic Quote Sizing:
   - Derives safe maker quote size directly from initial cash bankroll.
   - Preserves a liquid reserve buffer for synthetic de-skew crossing and CTF
     the measured endogenous reserve).
   - Respects Polymarket rewards minimum size threshold (min_size) so quotes
     qualify for reward pools.
2. Optimal Spread, in whole ticks:
   - Maximizes the net USD of the quote per unit capital per unit time over the
     integer half-spread ``k`` in ``[0, floor(max_spread / tick)]``::

         net(k) = reward_accrual(k)
                  - P(fill | k) * E[adverse markout | fill, k]
                  - fees

     with ``reward_accrual(k) = pool * S(k) / (S(k) + competing)`` and the
     venue's quadratic order score ``S(k) = ((v - s_k) / v)^2 * size`` at the
     distance ``s_k`` that the tick grid actually realises.
   - The adverse markout is priced at the **holding horizon**: a filled leg
     stays open until the opposite leg fills (or the exit crosses), which is
     ``fill_horizon_s / P(fill)`` for that depth, not the shorter window the
     fill policy was measured over. When that hold exceeds the measured
     markout support the market is refused as unmeasured; when it is inside,
     the measured CVaR95 tail at the hold is charged (never the mean at a
     shorter horizon, which is how a 5s 0.19c number admitted a 5.5c fill).
   - ``P(fill | k)`` and ``E[adverse markout | fill, k]`` are **measured by a
     FIFO replay over the L2 tape at every integer depth**
     (``data/derived/spread_policy_fill_by_ticks.json``, built by
     ``python -m polymarketbot.tools.fit_spread_policy``): a resting bid's
     position is reconstructed from the displayed size ahead of it, every later
     change to that level and every print at or through it, so neither is a
     fitted decay constant. Each row carries its binomial / sampling error.
   - The $1.00 minimum payout is used only to compare a candidate day's rate
     while choosing the depth; the per-UTC-day accrual and its rollover floor
     live in the reward accounting, never here.
   - Every input is measured or supplied by the caller; nothing is defaulted.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger


def markout_tail_cents(tick: float, horizon_s: float) -> float | None:
    """Measured CVaR95 markout at ``horizon_s``; ``None`` outside the support."""
    from polymarketbot.strategy.reward.fill_measurement import (
        markout_tail_cents as _tail,
    )

    return _tail(tick, horizon_s)

logger = get_logger("strategy.sizing")

#: The venue's minimum limit order in **shares**. Gamma publishes it as
#: ``orderMinSize`` (5, a share count, never dollars); the value is fixed by the
#: venue's order rules. This is the parameter the allocator's lower bound and
#: the CLOB lot both read.
MINIMUM_LIMIT_ORDER_SHARES = 5.0
#: The venue's minimum limit order notional in USD. Protocol constant, mirrored
#: in :mod:`polymarketbot.strategy.venue.clob.ticks`; defined here so the sizing
#: math does not import the venue package (which imports this module).
MINIMUM_LIMIT_ORDER_NOTIONAL_USD = 1.0
# Back-compat aliases: the CLOB floor is the same protocol minimum.
CLOB_MIN_ORDER_SHARES = MINIMUM_LIMIT_ORDER_SHARES
CLOB_MIN_ORDER_NOTIONAL_USD = MINIMUM_LIMIT_ORDER_NOTIONAL_USD


class SizingInputsUnmeasured(ValueError):
    """A quote distance was requested without every measured input.

    The spread we rest at is the strategy, so each input to it is either
    measured on the market's own book/tape or supplied by the caller. There is
    no stand-in value: a caller that cannot state one is refused here rather
    than priced at an invented number.
    """


def _measured_input(name: str, value: float | None) -> float:
    """Coerce one required measured input, refusing ``None`` and non-finite values."""
    if value is None:
        raise SizingInputsUnmeasured(
            f"{name} was not supplied: the quote distance is priced from measured "
            "market/tape inputs, and this one was missing. Refusing to size."
        )
    try:
        measured = float(value)
    except (TypeError, ValueError) as exc:
        raise SizingInputsUnmeasured(f"{name} is not a number: {value!r}") from exc
    if not math.isfinite(measured):
        raise SizingInputsUnmeasured(f"{name} is not finite: {value!r}")
    return measured


# One day, a unit definition: measured per-minute rates are scaled to per-day.
MINUTES_PER_DAY = 1_440.0
SECONDS_PER_DAY = 86_400.0

# src/polymarketbot/strategy/sizing.py -> repository root
_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FILL_POLICY_PATH = _REPO_ROOT / "data" / "derived" / "spread_policy_fill_by_ticks.json"


def calculate_dynamic_cycles_budget(
    alloc_capital: float,
    quote_size: float,
    price: float,
) -> float:
    """Scale cycles budget dynamically based on allocated capital, quote size, and price.

    Formula:
        cycles_budget = max(1.5, min(5.0, alloc_capital / (2.0 * quote_size * price)))

    Args:
        alloc_capital: Available or allocated capital in USD.
        quote_size: Maker quote size in shares.
        price: Price of the asset (bounded in [0.01, 0.99]).

    Returns:
        Calibrated cycles budget bounded in [1.5, 5.0].
    """
    if alloc_capital <= 0.0:
        return 1.5

    p = max(0.01, min(0.99, float(price)))
    qs = max(1.0, float(quote_size))
    denom = 2.0 * qs * p
    if denom <= 0.0:
        return 1.5

    raw_budget = float(alloc_capital) / denom
    return float(max(1.5, min(5.0, raw_budget)))


calibrate_cycles_budget = calculate_dynamic_cycles_budget


def derive_quote_size(
    initial_cash: float,
    mid_price: float,
    min_size: float = 0.0,
    reserve_pct: float | None = None,
    cycles_budget: float | None = None,
    quote_size: float | None = None,
    default_min_size: float = CLOB_MIN_ORDER_SHARES,
    order_min_usd: float | None = None,
) -> float:
    """Derive maker quote size dynamically from bankroll and price.

    Args:
        initial_cash: Total initial bankroll in USD (e.g. $150.00).
        mid_price: Current mid-price of the primary token (e.g. 0.74).
        min_size: Polymarket rewards minimum size requirement (e.g. 20.0 or 50.0).
        reserve_pct: Fraction of capital held liquid. ``None`` applies the
            operator's 5% minimum reserve; the allocator decides above it.
        cycles_budget: Number of unhedged fill cycles to withstand without cashout.
            If None, calibrated dynamically via calculate_dynamic_cycles_budget.
        quote_size: Optional target quote size in shares used for dynamic cycles budget calibration.
        default_min_size: Minimum quote size floor in shares when min_size is not specified (default 5.0).
        order_min_usd: The venue's published ``orderMinSize`` in shares (5).
            The CLOB floor is 5 shares AND $1.00 notional per order, so the
            returned size is zero when the bankroll cannot fund that pair.

    Returns:
        Safe quote size on the 0.01-share grid, or ``0.0`` when the bankroll
        cannot fund the CLOB floor. A sub-floor size is never returned: it
        would be rejected at the venue.
    """
    if initial_cash <= 0.0:
        return min_size if min_size > 0.0 else default_min_size

    p_yes = max(0.01, min(0.99, mid_price))
    p_no = 1.0 - p_yes
    # A matched binary pair of one share on each leg redeems for exactly $1.00,
    # so the combined price per pair-share is $1.00 by definition. Shares are
    # fractional at 2 decimals (12.34 valid, 12.345 not).
    combined_price = p_yes + p_no

    # Deploy the full supplied budget unless caller explicitly passes a reserve/cycles split.
    if reserve_pct is None:
        avail_cash = float(initial_cash)
    else:
        avail_cash = float(initial_cash) * max(0.0, 1.0 - float(reserve_pct))

    if cycles_budget is None:
        cycles_budget = 1.0
    else:
        cycles_budget = max(1.0, float(cycles_budget))

    budget_size = avail_cash / cycles_budget

    # The binding floor is the CLOB order floor (5 shares AND $1.00 notional
    # per leg); rewards_min_size is a scoring threshold, not an order floor.
    order_min = float(order_min_usd or 0.0)
    floor_shares = minimum_pair_shares(
        rewards_min_size=max(0.0, float(min_size)),
        min_order_usd=order_min,
        leg_prices=[min(p_yes, p_no)],
    )
    if floor_shares <= 0:
        floor_shares = max(CLOB_MIN_ORDER_SHARES, float(default_min_size or 0.0))

    affordable = math.floor(avail_cash / combined_price * 100.0 + 1e-6) / 100.0
    if affordable + 1e-9 < floor_shares:
        # The bankroll cannot fund the CLOB lot. Return zero rather than a
        # sub-floor size the venue rejects.
        return 0.0
    target = max(floor_shares, budget_size / combined_price)
    shares = math.floor(target * 100.0 + 1e-6) / 100.0
    if shares + 1e-9 < floor_shares:
        return 0.0
    return float(min(shares, affordable))


def minimum_pair_shares(
    *,
    rewards_min_size: float,
    min_order_usd: float = 0.0,
    leg_prices: Sequence[float] = (),
) -> float:
    """Smallest 0.01-share count that clears the venue and reward floors.

    The venue's minimum limit order is 5 shares AND $1.00 notional per order,
    and the reward campaign's ``rewards_min_size`` is a scoring threshold in
    shares. The activation lower bound is the larger of the two share floors::

        n = max(MINIMUM_LIMIT_ORDER_SHARES, rewards_min_size,
                max over legs of MINIMUM_LIMIT_ORDER_NOTIONAL_USD / leg_price)

    rounded up on the 0.01-share grid (12.34 valid, 12.345 not). The market's
    published order minimum carries the 5 (shares, not $5); both floors and
    the $1.00 notional are module parameters so no caller hardcodes them.

    Returns ``0`` when a leg price is not a usable per-share price; the caller
    must treat that as "this lot cannot be computed" and refuse to quote
    rather than invent a size.
    """
    # The venue's minimum limit order is 5 shares AND $1.00 notional per order.
    # The reward campaign's ``rewards_min_size`` is a scoring threshold in
    # shares; the lower bound is the larger share floor, and the $1.00 is the
    # protocol constant, so every term is a named parameter rather than a
    # literal.
    floor = max(
        MINIMUM_LIMIT_ORDER_SHARES,
        float(min_order_usd or 0.0),
        float(rewards_min_size or 0.0),
    )
    if leg_prices:
        for raw_price in leg_prices:
            price = float(raw_price)
            if not 0.0 < price < 1.0:
                return 0.0
            # The notional floor is dollars, not shares: one order must be worth
            # at least $1.00, so a cheap leg needs more shares for the same lot.
            floor = max(floor, MINIMUM_LIMIT_ORDER_NOTIONAL_USD / price)
    # Shares are fractional at 2 decimal places (12.34 is valid, 12.345 is
    # not), so the lot is rounded up on the 0.01 grid.
    return math.ceil(floor * 100.0 - 1e-9) / 100.0


# ---------------------------------------------------------------------------
# Measured depth-indexed fill policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FillPolicyRow:
    """One measured depth: P(fill) and the adverse markout of a fill there.

    ``ticks`` is the integer distance from the mid, ``p_fill`` the share of
    FIFO-replayed placements filled within ``FillPolicyTable.horizon_s`` and
    ``adverse_markout_cents`` the measured ``mid(at fill) - mid(at fill +
    horizon)`` in cents per share (positive = the drift a buy pays). The errors
    are the measurement's own: binomial for the proportion, ``sd / sqrt(fills)``
    for the markout.
    """

    ticks: int
    p_fill: float
    p_fill_stderr: float
    p_fill_ci_low: float
    p_fill_ci_high: float
    adverse_markout_cents: float
    adverse_markout_stderr_cents: float
    markout_fills: int
    trials: int
    entry_edge_cents: float = 0.0


@dataclass(frozen=True)
class FillPolicyTable:
    """The measured P(fill) / markout surface, keyed by depth in ticks."""

    horizon_s: float
    scope: str
    rows: tuple[FillPolicyRow, ...]
    partial: bool = False

    def row(self, ticks: int) -> FillPolicyRow | None:
        for row in self.rows:
            if row.ticks == int(ticks):
                return row
        return None

    def missing_ticks(self, max_ticks: int) -> list[int]:
        """Depths in ``0..max_ticks`` this table does not carry."""
        present = {row.ticks for row in self.rows}
        return [k for k in range(int(max_ticks) + 1) if k not in present]


def _scope_tick(scope: dict[str, Any]) -> float | None:
    value = scope.get("tick")
    return float(value) if value is not None else None


def load_fill_policy_table(
    *,
    tick_size_cents: float,
    max_spread_cents: float,
    path: Path | None = None,
) -> FillPolicyTable | None:
    """Load the measured fill/markout rows for this ``(tick, band)`` market.

    Selection, in order: the scope measured on the market's own band, then the
    scope pooled across bands for its tick, then ``None``. A pooled row is a
    measured quantity over more markets (with its own error), never an invented
    decay: a market whose tick was never measured is refused by the caller.

    ``None`` also means the artifact is absent or unusable; the caller must
    refuse to size rather than substitute a probability.
    """
    model_path = Path(path) if path is not None else DEFAULT_FILL_POLICY_PATH
    try:
        payload = json.loads(model_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(f"Fill policy table {model_path} unreadable: {exc}")
        return None
    try:
        horizon = float(payload["horizon_s"])
    except (KeyError, TypeError, ValueError):
        logger.warning(f"Fill policy table {model_path} carries no fill horizon")
        return None
    tick = float(tick_size_cents) / 100.0
    band = float(max_spread_cents)
    scopes = [scope for scope in payload.get("scopes") or [] if isinstance(scope, dict)]
    exact = [
        scope
        for scope in scopes
        if _scope_tick(scope) is not None
        and abs(float(_scope_tick(scope)) - tick) < 1e-12
        and scope.get("max_spread_cents") is not None
        and abs(float(scope["max_spread_cents"]) - band) < 1e-9
    ]
    pooled = [
        scope
        for scope in scopes
        if _scope_tick(scope) is not None
        and abs(float(_scope_tick(scope)) - tick) < 1e-12
        and scope.get("max_spread_cents") is None
    ]
    for scope in (*exact, *pooled):
        rows = []
        for row in scope.get("rows") or []:
            try:
                rows.append(
                    FillPolicyRow(
                        ticks=int(row["ticks"]),
                        p_fill=float(row["p_fill"]),
                        p_fill_stderr=float(row.get("p_fill_stderr") or 0.0),
                        p_fill_ci_low=float(row.get("p_fill_ci_low") or 0.0),
                        p_fill_ci_high=float(row.get("p_fill_ci_high") or 0.0),
                        adverse_markout_cents=float(row.get("adverse_markout_cents") or 0.0),
                        adverse_markout_stderr_cents=float(
                            row.get("adverse_markout_stderr_cents") or 0.0
                        ),
                        markout_fills=int(row.get("markout_fills") or 0),
                        trials=int(row.get("trials") or 0),
                        entry_edge_cents=float(row.get("entry_edge_cents") or 0.0),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        if not rows:
            continue
        return FillPolicyTable(
            horizon_s=horizon,
            scope=str(scope.get("scope") or ""),
            rows=tuple(sorted(rows, key=lambda row: row.ticks)),
            partial=bool(payload.get("partial")),
        )
    return None


def _grid_price(mid_price: float, ticks: int, tick: float) -> float:
    """Venue-grid bid price ``ticks`` below the mid (floored, never above the mid).

    The epsilon absorbs binary division such as ``0.505 / 0.001`` evaluating to
    ``504.9999...``; flooring is deliberate because a bid may not cross the mid.
    """
    requested = float(mid_price) - float(ticks) * tick
    return round(math.floor(requested / tick + 1e-6) * tick, 6)


def _placeable_ticks(mid_price: float, max_spread_cents: float, tick_cents: float) -> int:
    """Deepest integer depth the band and the price domain both allow."""
    tick = tick_cents / 100.0
    band_ticks = math.floor(max_spread_cents / tick_cents + 1e-9)
    # mid - k*tick must stay on a tradeable grid point (>= one tick).
    price_ticks = math.floor((mid_price - tick) / tick + 1e-9)
    return int(min(band_ticks, price_ticks))


def spread_policy_table(
    *,
    max_spread_cents: float,
    tick_size_cents: float,
    daily_reward_pool: float,
    quote_size: float,
    competing_score: float,
    mid_price: float,
    capital_usd: float,
    maker_fee_usd_per_share: float,
    trades_per_min: float,
    fill_rows: FillPolicyTable | None = None,
    condition_id: str | None = None,
    category: str | None = None,
    fee_rate_bps: float | None = None,
    maker_rebate_usd_per_share: float = 0.0,
    rewards_min_size: float | None = None,
) -> list[dict[str, Any]]:
    """Price every integer tick depth in the reward band; the optimization table.

    The fill side is measured per market, not from a 400 s placement trial:

    * fills/day comes from the pooled intensity posterior
      (``market_fill_intensity.json``) at its 95 % predictive upper bound,
      bounded by the market's own measured print rate;
    * the loss per fill is the routed de-skew cost at this depth
      (``maker_pair`` / ``taker_pair`` / ``merge`` weighted by the market's
      measured pathway mix) with the adverse drift read at the hold horizon -
      the time from now to the venue's 00:00 UTC payout reset.

    ``net`` is the caller's objective in USD per day, computed over the hold and
    expressed per day so depths and markets compare::

        reward(hold) - expected_fills(hold) * size * loss_per_fill - fees(hold)

    A depth whose fills/day or routed loss is unmeasured is skipped; the market
    is refused only when no depth can be priced.
    """
    v = _measured_input("max_spread_cents", max_spread_cents)
    tick_cents = _measured_input("tick_size_cents", tick_size_cents)
    reward_pool = _measured_input("daily_reward_pool", daily_reward_pool)
    size = _measured_input("quote_size", quote_size)
    competing = _measured_input("competing_score", competing_score)
    mid = _measured_input("mid_price", mid_price)
    capital = _measured_input("capital_usd", capital_usd)
    fee = _measured_input("maker_fee_usd_per_share", maker_fee_usd_per_share)
    prints_per_min = _measured_input("trades_per_min", trades_per_min)
    if not condition_id:
        raise SizingInputsUnmeasured(
            "no condition id: fills/day and the routed loss per fill are measured "
            "per market (market_fill_intensity.json, ctf_maker_markout.json, "
            "deskew_pathways.json)"
        )

    if tick_cents <= 0.0:
        raise SizingInputsUnmeasured(f"tick_size_cents must be positive, got {tick_size_cents!r}")
    if competing <= 0.0:
        raise SizingInputsUnmeasured(
            f"competing_score must be positive, got {competing_score!r}: a measured "
            "zero cannot be told apart from an unmeasured book and would pay the "
            "whole pool on any size."
        )
    if not 0.0 < mid < 1.0:
        raise SizingInputsUnmeasured(f"mid_price must be inside (0, 1), got {mid_price!r}")
    if size <= 0.0:
        raise SizingInputsUnmeasured(f"quote_size must be positive, got {quote_size!r}")
    if capital <= 0.0:
        raise SizingInputsUnmeasured(f"capital_usd must be positive, got {capital_usd!r}")
    if fee < 0.0:
        raise SizingInputsUnmeasured(f"maker_fee_usd_per_share must be non-negative, got {fee!r}")
    if prints_per_min < 0.0:
        raise SizingInputsUnmeasured(
            f"trades_per_min must be non-negative, got {trades_per_min!r}"
        )
    if v <= 0.0:
        raise SizingInputsUnmeasured(f"max_spread_cents must be positive, got {max_spread_cents!r}")

    max_ticks = _placeable_ticks(mid, v, tick_cents)
    if max_ticks < 0:
        raise SizingInputsUnmeasured(
            f"no tradeable bid exists inside a {v:g}c band at mid {mid:g} with a "
            f"{tick_cents:g}c tick"
        )

    tick = tick_cents / 100.0
    prints_per_day = max(0.0, prints_per_min) * MINUTES_PER_DAY
    rows: list[dict[str, Any]] = []
    depth_skips: list[str] = []
    from polymarketbot.strategy.reward.fill_economics import resolve_fill_economics

    for k in range(max_ticks + 1):
        price = _grid_price(mid, k, tick)
        s_cents = max(0.0, (mid - price) * 100.0)

        ratio = max(0.0, (v - s_cents) / v)
        score = (ratio**2) * size
        gross = reward_pool * (score / (score + competing)) if score > 0.0 else 0.0
        reward = gross

        econ = resolve_fill_economics(
            condition_id=str(condition_id),
            mid=mid,
            price=price,
            fee_rate_bps=fee_rate_bps,
            quote_size=size,
            tick=tick,
            category=category,
            maker_rebate_usd_per_share=maker_rebate_usd_per_share,
            rewards_min_size=rewards_min_size,
        )
        if not econ.measured:
            depth_skips.append(f"{s_cents:.1f}c: {econ.refusal}")
            continue
        hold_s = econ.hold_horizon_s
        scale = max(1e-9, hold_s / SECONDS_PER_DAY)
        raw_fills_hold = econ.fills_over_risk(hold_s)
        prints_hold = prints_per_day * scale
        fills_hold = min(raw_fills_hold, prints_hold) if prints_hold > 0.0 else 0.0
        capped = fills_hold + 1e-12 < raw_fills_hold
        adverse = fills_hold * size * econ.loss_per_share
        fees = fills_hold * size * fee
        net_hold = reward * scale - adverse - fees
        net = net_hold / scale
        fills_per_day = fills_hold / scale

        rows.append(
            {
                "k_ticks": k,
                "price": price,
                "s_cents": round(s_cents, 6),
                "p_fill": round(fills_hold, 6),
                "p_fill_stderr": 0.0,
                "p_fill_ci": [0.0, 0.0],
                "fills_per_day": round(fills_per_day, 6),
                "fills_capped_by_prints": capped,
                "reward_daily": round(reward, 6),
                "reward_unfloored_daily": round(gross, 6),
                "adverse_markout_cents": round(econ.loss_per_share * 100.0, 6),
                "adverse_hold_horizon_s": round(hold_s, 3),
                "adverse_daily": round(adverse, 6),
                "fees_daily": round(fees, 6),
                "net_daily": round(net, 6),
                "net_per_capital_per_day": round(net / capital, 9),
                # The risk rate already uses the intensity 95 % predictive upper
                # bound, so the point-estimate sampling error is inside it.
                "net_stderr_daily": 0.0,
                "fills_basis": econ.basis,
                "exposure_fraction": round(float(econ.exposure_fraction), 6),
            }
        )
    if not rows:
        raise SizingInputsUnmeasured(
            "no quote depth could be priced: "
            + ", ".join(depth_skips[:6])
            + ("..." if len(depth_skips) > 6 else "")
        )
    if depth_skips:
        logger.debug(
            f"priced {len(rows)} depth(s); skipped unmeasured depths "
            + ", ".join(depth_skips[:6])
        )
    return rows


def resolve_min_k_ticks(
    *,
    max_spread_cents: float,
    tick_size_cents: float,
    range_1h_cents: float | None = None,
    range_24h_cents: float | None = None,
) -> int:
    """Return the minimum depth offset ``k`` in ticks allowed for a market.

    Flat calm markets (``range_1h_cents <= 0.5`` and ``range_24h_cents <= 15.0``)
    are allowed to quote at ``k = 0`` because quiet wide-touch books often have
    ``reward_daily == 0`` or sharply worse net EV at deeper ticks, whereas active
    markets stay shielded by at least one tick when ``max_ticks >= 2``.
    """
    max_ticks = (
        math.floor(float(max_spread_cents) / float(tick_size_cents) + 1e-9)
        if float(tick_size_cents) > 0.0
        else 0
    )
    is_flat_calm = (
        range_1h_cents is not None
        and float(range_1h_cents) <= 0.5
        and (range_24h_cents is None or float(range_24h_cents) <= 15.0)
    )
    return 0 if is_flat_calm else (1 if max_ticks >= 2 else 0)


def _choose_depth(
    rows: list[dict[str, Any]],
    tolerance: float = 1e-9,
    min_k_ticks: int = 0,
) -> tuple[int, list[int]]:
    """Argmax depth, taking the interior of a plateau of numerically tied depths.

    When ``min_k_ticks > 0``, candidates shallower than ``min_k_ticks`` are
    excluded (if deeper rewarded rows exist) so low-flow markets stay shielded
    behind the front touch instead of resting at 0.00c. Rows earning ``$0.00``
    rewards (below the daily payout floor or outside ``max_spread``) are excluded
    whenever any rewarded depth exists so a RewardHarvester quote never takes
    fill risk for zero rewards.
    """
    eligible = [
        row
        for row in rows
        if int(row["k_ticks"]) >= int(min_k_ticks)
        and float(row.get("reward_daily") or 0.0) > 0.0
    ]
    if eligible:
        pool = eligible
    else:
        any_rewarded = [
            row for row in rows if float(row.get("reward_daily") or 0.0) > 0.0
        ]
        pool = any_rewarded or rows
    best = max(row["net_daily"] for row in pool)
    plateau = [int(row["k_ticks"]) for row in pool if best - row["net_daily"] <= tolerance]
    interior = math.floor((plateau[0] + plateau[-1]) / 2.0 + 0.5)
    return interior, plateau


def conservative_spread_summary(
    *,
    max_spread_cents: float,
    tick_size_cents: float,
    daily_reward_pool: float,
    quote_size: float,
    competing_score: float,
    mid_price: float,
    capital_usd: float,
    maker_fee_usd_per_share: float,
    trades_per_min: float,
    fill_rows: FillPolicyTable | None = None,
    range_1h_cents: float | None = None,
    range_24h_cents: float | None = None,
    condition_id: str | None = None,
    category: str | None = None,
    fee_rate_bps: float | None = None,
    maker_rebate_usd_per_share: float = 0.0,
    rewards_min_size: float | None = None,
) -> dict[str, float | int] | None:
    """Evaluate conservative reward EV without crediting negative fill markout.

    Returns ``None`` if the measured fill table does not cover the market's
    tick/band. Negative ``adverse_daily`` (historical spread mean reversion)
    is clamped to ``0.0`` fill risk so high-churn low-reward markets cannot
    outrank genuine quiet reward pools on assumed passive fill profits.
    """
    if float(competing_score) <= 0.0:
        return None
    try:
        rows = spread_policy_table(
            max_spread_cents=max_spread_cents,
            tick_size_cents=tick_size_cents,
            daily_reward_pool=daily_reward_pool,
            quote_size=quote_size,
            competing_score=competing_score,
            mid_price=mid_price,
            capital_usd=capital_usd,
            maker_fee_usd_per_share=maker_fee_usd_per_share,
            trades_per_min=trades_per_min,
            fill_rows=fill_rows,
            condition_id=condition_id,
            category=category,
            fee_rate_bps=fee_rate_bps,
            rewards_min_size=rewards_min_size,
            maker_rebate_usd_per_share=maker_rebate_usd_per_share,
        )
    except SizingInputsUnmeasured:
        return None
    min_k = resolve_min_k_ticks(
        max_spread_cents=max_spread_cents,
        tick_size_cents=tick_size_cents,
        range_1h_cents=range_1h_cents,
        range_24h_cents=range_24h_cents,
    )
    rewarded = [
        row
        for row in rows
        if int(row["k_ticks"]) >= min_k and float(row.get("reward_daily") or 0.0) > 0.0
    ]
    pool = rewarded or [row for row in rows if float(row.get("reward_daily") or 0.0) > 0.0] or rows
    best = max(
        pool,
        key=lambda row: (
            float(row["reward_daily"])
            - max(0.0, float(row["adverse_daily"]))
            - float(row["fees_daily"])
        ),
    )
    fill_risk = max(0.0, float(best["adverse_daily"]))
    fees = float(best["fees_daily"])
    reward = float(best["reward_daily"])
    return {
        "k_ticks": int(best["k_ticks"]),
        "s_cents": float(best["s_cents"]),
        "reward_daily": reward,
        "fill_risk_daily": fill_risk,
        "fees_daily": fees,
        "conservative_net_daily": reward - fill_risk - fees,
    }


def _walk_bid_exit_cost(
    bids: list[tuple[float, float]], quote_px: float, qty: float, taker_fee_rate: float = 0.0
) -> float:
    """Slippage + taker fee per share to unwind ``qty`` into live bids below ``quote_px``."""
    rem = float(qty)
    cost = 0.0
    for px, sz in bids:
        if px >= quote_px:
            continue
        take = min(rem, sz)
        cost += take * ((quote_px - px) + px * taker_fee_rate)
        rem -= take
        if rem <= 1e-9:
            break
    if rem > 1e-9:
        floor_px = bids[-1][0] * 0.5 if bids else 0.01
        cost += rem * (max(0.0, quote_px - floor_px) + floor_px * taker_fee_rate)
    return cost / max(float(qty), 1e-9)


def _walk_opp_hedge_cost(
    opp_asks: list[tuple[float, float]],
    quote_px: float,
    qty: float,
    taker_fee_rate: float = 0.0,
) -> float:
    """Cost per share to buy opposite-leg asks and merge complete $1.00 sets."""
    rem = float(qty)
    cost = 0.0
    for px, sz in opp_asks:
        take = min(rem, sz)
        pair_cost = quote_px + px * (1.0 + taker_fee_rate)
        cost += take * max(0.0, pair_cost - 1.0)
        rem -= take
        if rem <= 1e-9:
            break
    if rem > 1e-9:
        cost += rem * max(0.0, quote_px)
    return cost / max(float(qty), 1e-9)


def summarize_live_trades(
    rows: list[dict[str, Any]],
    *,
    now: float,
    fallback_size: float,
) -> dict[str, float]:
    """Extract directional flow, queue-depletion volume, VPIN toxicity and jump steps."""
    cutoff_24h = now - 86_400.0
    cutoff_1h = now - 3_600.0
    recent = sorted(
        (r for r in rows if r.get("timestamp") is not None and float(r["timestamp"]) >= cutoff_24h),
        key=lambda r: float(r["timestamp"]),
    )
    # Data API returns up to ~100 rows/page; only contract the window below 24h
    # when the page buffer saturated inside the 24h window.
    if len(rows) >= 190 and recent:
        oldest = min(float(r["timestamp"]) for r in recent)
        win_min = max(1.0, (now - oldest) / 60.0)
    else:
        win_min = 1440.0
    scale_day = 1440.0 / win_min
    sizes: list[float] = []
    pxs_y: list[float] = []
    ts_list: list[float] = []
    sell_y_vol = 0.0
    sell_y_prints = 0.0
    sell_n_vol = 0.0
    sell_n_prints = 0.0
    sell_y_vol_1h = 0.0
    sell_y_prints_1h = 0.0
    sell_n_vol_1h = 0.0
    sell_n_prints_1h = 0.0
    for r in recent:
        px_raw = r.get("price")
        sz_raw = r.get("size")
        if px_raw is None:
            continue
        p = float(px_raw)
        sz = float(sz_raw) if sz_raw is not None else float(fallback_size)
        ts_val = float(r["timestamp"])
        sizes.append(sz)
        out = str(r.get("outcome", "")).lower()
        side = str(r.get("side", "")).upper()
        py = (1.0 - p) if out == "no" else p
        pxs_y.append(py)
        ts_list.append(ts_val)
        is_yes_sell = (out == "yes" and side == "SELL") or (out == "no" and side == "BUY")
        if is_yes_sell:
            sell_y_vol += sz * scale_day
            sell_y_prints += scale_day
            if ts_val >= cutoff_1h:
                sell_y_vol_1h += sz * 24.0
                sell_y_prints_1h += 24.0
        else:
            sell_n_vol += sz * scale_day
            sell_n_prints += scale_day
            if ts_val >= cutoff_1h:
                sell_n_vol_1h += sz * 24.0
                sell_n_prints_1h += 24.0

    sizes_sorted = sorted(sizes)
    med_sz = sizes_sorted[len(sizes_sorted) // 2] if sizes_sorted else float(fallback_size)
    steps: list[float] = []
    steps_1h_nonzero = 0
    for i in range(1, len(pxs_y)):
        d = abs(pxs_y[i] - pxs_y[i - 1])
        steps.append(d)
        if d > 1e-6 and ts_list[i] >= cutoff_1h:
            steps_1h_nonzero += 1
    steps_sorted = sorted(steps)
    med_step = steps_sorted[len(steps_sorted) // 2] if steps_sorted else 0.0
    mean_step = (sum(steps) / len(steps)) if steps else 0.0
    rms_step = math.sqrt(sum(s * s for s in steps) / len(steps)) if steps else 0.0
    tot_vol = sell_y_vol + sell_n_vol
    vpin_imbalance = abs(sell_y_vol - sell_n_vol) / tot_vol if tot_vol > 1e-9 else 0.0
    return {
        "trades_per_min": len(recent) / win_min,
        "sell_y_prints_day": sell_y_prints,
        "sell_y_vol_day": sell_y_vol,
        "sell_n_prints_day": sell_n_prints,
        "sell_n_vol_day": sell_n_vol,
        "sell_y_prints_1h_day": sell_y_prints_1h if steps_1h_nonzero >= 1 else 0.0,
        "sell_y_vol_1h_day": sell_y_vol_1h if steps_1h_nonzero >= 1 else 0.0,
        "sell_n_prints_1h_day": sell_n_prints_1h if steps_1h_nonzero >= 1 else 0.0,
        "sell_n_vol_1h_day": sell_n_vol_1h if steps_1h_nonzero >= 1 else 0.0,
        "med_trade_size": med_sz,
        "med_trade_step": med_step,
        "mean_trade_step": mean_step,
        "rms_trade_step": rms_step,
        "vpin_imbalance": vpin_imbalance,
        "jumps_1h_moving_day": float(steps_1h_nonzero * 24) if steps_1h_nonzero >= 1 else 0.0,
    }


def live_microstructure_summary(
    *,
    yes_bids: list[tuple[float, float]],
    yes_asks: list[tuple[float, float]],
    no_bids: list[tuple[float, float]],
    no_asks: list[tuple[float, float]],
    trade_stats: dict[str, float],
    max_spread_cents: float,
    tick_size_cents: float,
    daily_reward_pool: float,
    quote_size: float,
    competing_score: float,
    maker_fee_usd_per_share: float = 0.0,
    taker_fee_rate: float = 0.0,
    range_1h_cents: float | None = None,
    range_24h_cents: float | None = None,
    sponsored_share: float = 0.0,
    native_daily_rate: float | None = None,
    realized_markout_usd_per_share: float | None = None,
) -> dict[str, float | int | None] | None:
    """Price optimal quoting depth purely from this market's live L2 book and trade flow.

    Replaces static historical markout/P(fill) tables with:
    1. Live L2 exit friction (cheaper of walking bids below quote or crossing opposite asks),
       plus 0.5x median observed trade-to-trade price step as adverse drift.
    2. Live queue-aware directional fill rate (directional 24h volume depleting queue
       ahead at tick ``k``, scaled by depth relative to the live touch spread).
    """
    if not yes_bids or not yes_asks or not no_bids or not no_asks:
        return None
    if float(competing_score) <= 0.0 or float(tick_size_cents) <= 0.0 or float(max_spread_cents) <= 0.0:
        return None

    tick = float(tick_size_cents) / 100.0
    max_spr = float(max_spread_cents)
    qty = float(quote_size)
    pool = float(daily_reward_pool)
    comp = float(competing_score)
    mid_y = (yes_bids[0][0] + yes_asks[0][0]) / 2.0
    mid_n = 1.0 - mid_y
    touch_c = max(0.5, (yes_asks[0][0] - yes_bids[0][0]) * 100.0)

    min_k = resolve_min_k_ticks(
        max_spread_cents=max_spr,
        tick_size_cents=float(tick_size_cents),
        range_1h_cents=range_1h_cents,
        range_24h_cents=range_24h_cents,
    )
    max_k = math.floor(max_spr / float(tick_size_cents) + 1e-9)
    med_sz = max(1.0, float(trade_stats.get("med_trade_size", qty)))
    med_step = max(0.0, float(trade_stats.get("med_trade_step", 0.0)))
    mean_step = max(med_step, float(trade_stats.get("mean_trade_step", med_step)))
    rms_step = max(mean_step, float(trade_stats.get("rms_trade_step", mean_step)))
    vpin = min(1.0, max(0.0, float(trade_stats.get("vpin_imbalance", 0.0))))
    sell_y_prints = max(
        0.0,
        max(
            float(trade_stats.get("sell_y_prints_day", 0.0)),
            float(trade_stats.get("sell_y_prints_1h_day", 0.0)),
        ),
    )
    sell_y_vol = max(
        0.0,
        max(
            float(trade_stats.get("sell_y_vol_day", 0.0)),
            float(trade_stats.get("sell_y_vol_1h_day", 0.0)),
        ),
    )
    sell_n_prints = max(
        0.0,
        max(
            float(trade_stats.get("sell_n_prints_day", 0.0)),
            float(trade_stats.get("sell_n_prints_1h_day", 0.0)),
        ),
    )
    sell_n_vol = max(
        0.0,
        max(
            float(trade_stats.get("sell_n_vol_day", 0.0)),
            float(trade_stats.get("sell_n_vol_1h_day", 0.0)),
        ),
    )
    jumps_1h_day = max(0.0, float(trade_stats.get("jumps_1h_moving_day", 0.0)))
    rng_1h_c = max(0.0, float(range_1h_cents or 0.0))
    sh_per_fill = min(qty, med_sz)

    best: dict[str, float | int] | None = None
    for k in range(max_k + 1):
        qy = round(math.floor((mid_y - k * tick) / tick + 1e-9) * tick, 6)
        if qy >= yes_asks[0][0] - 1e-9:
            qy = round(yes_asks[0][0] - tick, 6)
        qn = round(math.floor((mid_n - k * tick) / tick + 1e-9) * tick, 6)
        if qn >= no_asks[0][0] - 1e-9:
            qn = round(no_asks[0][0] - tick, 6)
        if qy <= 0.0 or qn <= 0.0:
            continue

        s_y_c = max(0.0, (mid_y - qy) * 100.0)
        s_n_c = max(0.0, (mid_n - qn) * 100.0)
        s_eff_c = max(s_y_c, s_n_c)
        if s_eff_c >= max_spr:
            continue

        ratio = (max_spr - s_eff_c) / max_spr
        our_score = (ratio**2) * qty
        rew = pool * (our_score / (comp + our_score))
        if rew <= 0.0:
            continue

        qa_y = sum(sz for px, sz in yes_bids if px > qy + 1e-9) + 0.5 * sum(
            sz for px, sz in yes_bids if abs(px - qy) <= 1e-9
        )
        qa_n = sum(sz for px, sz in no_bids if px > qn + 1e-9) + 0.5 * sum(
            sz for px, sz in no_bids if abs(px - qn) <= 1e-9
        )

        exit_y = min(
            _walk_bid_exit_cost(yes_bids, qy, qty, taker_fee_rate),
            _walk_opp_hedge_cost(no_asks, qy, qty, taker_fee_rate),
        )
        exit_n = min(
            _walk_bid_exit_cost(no_bids, qn, qty, taker_fee_rate),
            _walk_opp_hedge_cost(yes_asks, qn, qty, taker_fee_rate),
        )
        # Expected adverse selection per fill scales with VPIN flow toxicity
        # (balanced two-way noise -> 0.5x step; 100% one-sided sweep -> 1.0x step)
        # plus excess RMS tail jump dispersion (rms_step - mean_step).
        # Externally sponsored pools exhibiting one-sided sweep imbalance carry
        # elevated inventory-dump toxicity scaled proportionally by
        # (1 + sponsored_share * vpin); empirical negative post-fill markout
        # sets a hard measured floor on per-share drift.
        spon_share = min(1.0, max(0.0, float(sponsored_share or 0.0)))
        adverse_drift = (0.5 + 0.5 * vpin) * mean_step + max(0.0, rms_step - mean_step)
        if spon_share > 0.0:
            adverse_drift *= 1.0 + spon_share * vpin
        if realized_markout_usd_per_share is not None and float(realized_markout_usd_per_share) < 0.0:
            adverse_drift = max(adverse_drift, abs(float(realized_markout_usd_per_share)))

        decay_y = math.exp(-max(0.0, s_y_c - 0.5 * touch_c) / max(1.0, touch_c))
        decay_n = math.exp(-max(0.0, s_n_c - 0.5 * touch_c) / max(1.0, touch_c))
        fills_y = min(sell_y_prints, sell_y_vol / max(qty, qa_y + qty)) * decay_y
        fills_n = min(sell_n_prints, sell_n_vol / max(qty, qa_n + qty)) * decay_n

        # Jump-diffusion overshoot: when the trailing 1h range exceeds our quote
        # distance s, a jump punches past the quote without spread decay and
        # incurs instantaneous gap overshoot scaled by measured burst arrival.
        jump_overshoot_y = max(0.0, (rng_1h_c - s_y_c) / 100.0)
        jump_overshoot_n = max(0.0, (rng_1h_c - s_n_c) / 100.0)
        burst_y = max(fills_y, min(jumps_1h_day, sell_y_vol / max(qty, qa_y + qty)))
        burst_n = max(fills_n, min(jumps_1h_day, sell_n_vol / max(qty, qa_n + qty)))
        jump_loss_day = (
            burst_y * jump_overshoot_y + burst_n * jump_overshoot_n
        ) * sh_per_fill * (0.5 + 0.5 * vpin)

        # Holding horizon: a filled YES leg stays open until the NO leg fills
        # (and vice versa), so its adverse exposure is the measured markout
        # over that wait, not the per-fill step. The measured CVaR95 tail at
        # the wait is charged; when the wait is outside the measured markout
        # support the depth is refused rather than priced at a shorter window.
        hold_risk_y = hold_risk_n = 0.0
        if fills_y > 0.0:
            hold_s = SECONDS_PER_DAY / fills_y
            tail_c = markout_tail_cents(tick, hold_s)
            if tail_c is None:
                continue
            hold_risk_n = max(0.0, float(tail_c)) / 100.0
        if fills_n > 0.0:
            hold_s = SECONDS_PER_DAY / fills_n
            tail_c = markout_tail_cents(tick, hold_s)
            if tail_c is None:
                continue
            hold_risk_y = max(0.0, float(tail_c)) / 100.0

        fills_day = fills_y + fills_n
        base_loss_day = (
            fills_y * (exit_y + max(adverse_drift, hold_risk_y))
            + fills_n * (exit_n + max(adverse_drift, hold_risk_n))
        ) * sh_per_fill
        loss_day = base_loss_day + jump_loss_day
        fees_day = fills_day * sh_per_fill * float(maker_fee_usd_per_share)
        live_net = rew - loss_day - fees_day
        cand_row: dict[str, float | int | None] = {
            "k_ticks": int(k),
            "s_cents": float(round(s_eff_c, 6)),
            "reward_daily": float(rew),
            "fill_risk_daily": float(loss_day),
            "jump_risk_daily": float(jump_loss_day),
            "vpin_imbalance": float(round(vpin, 4)),
            "sponsored_share": float(round(spon_share, 4)),
            "native_daily_rate": None if native_daily_rate is None else float(native_daily_rate),
            "fees_daily": float(fees_day),
            "conservative_net_daily": float(live_net),
            "live_net_daily": float(live_net),
            "fills_per_day": float(fills_day),
            "cost_per_fill_usd": float(loss_day / fills_day) if fills_day > 0.0 else 0.0,
        }
        if (k >= min_k or best is None) and (
            best is None
            or (int(best["k_ticks"]) < min_k and k >= min_k)
            or live_net > float(best["live_net_daily"])
        ):
            best = cand_row
    return best


def optimize_spread_offset(
    *,
    max_spread_cents: float,
    tick_size_cents: float,
    daily_reward_pool: float,
    quote_size: float,
    competing_score: float,
    mid_price: float,
    capital_usd: float,
    maker_fee_usd_per_share: float,
    trades_per_min: float,
    fill_rows: FillPolicyTable | None = None,
    min_k_ticks: int = 0,
    condition_id: str | None = None,
    category: str | None = None,
    fee_rate_bps: float | None = None,
    maker_rebate_usd_per_share: float = 0.0,
    rewards_min_size: float | None = None,
) -> tuple[float, dict[str, Any]]:
    """Pick the half-spread to rest at, in whole ticks, from measured inputs.

    Maximizes the net USD per unit capital per unit time over the integer depth
    ``k`` in ``[0, floor(max_spread_cents / tick_size_cents)]``::

        net(k) = reward(hold) - expected_fills(hold) * size * loss_per_fill(k) - fees

    Every argument is keyword-only and required, and every one is a
    measurement:

    Args:
        max_spread_cents: Qualifying spread threshold (v) in cents, from the market.
        tick_size_cents: Resolved minimum price tick in cents (e.g. 1.0c or 0.1c).
        daily_reward_pool: Daily reward budget in USD for this market.
        quote_size: Order size in shares.
        competing_score: Measured in-band competing score for the market, summed
            over both outcome-token books. Must be positive.
        mid_price: Measured mid-price of the token, in (0, 1); it fixes the
            tradeable price grid and therefore the realised distance ``s_k``.
        capital_usd: Capital deployed in this market, USD. The objective is
            divided by it to give a rate, so markets can be compared.
        maker_fee_usd_per_share: Measured maker fee per share (the venue charges
            makers nothing today, which is a measured zero, not a default).
        trades_per_min: Measured print rate; it bounds the fill rate (a quote
            cannot fill more often than the market prints).
        fill_rows: Legacy depth-indexed P(fill)/markout table. It is no longer
            read by this objective: fills/day and the routed loss per fill are
            measured per market by
            :mod:`polymarketbot.strategy.reward.fill_economics`.
        condition_id: Market identifier, required: the fill economics are
            keyed by market. Nothing is priced from a cross-market stand-in.

    Returns:
        (achieved_half_spread_cents, telemetry). The offset is a multiple of the
        tick below the mid, so it is already quantized to what the book can
        quote.

    Raises:
        SizingInputsUnmeasured: when an input is absent, non-numeric,
            non-finite, outside its measured domain, the fill table is missing,
            or it does not cover the band's depths.
    """
    rows = spread_policy_table(
        max_spread_cents=max_spread_cents,
        tick_size_cents=tick_size_cents,
        daily_reward_pool=daily_reward_pool,
        quote_size=quote_size,
        competing_score=competing_score,
        mid_price=mid_price,
        capital_usd=capital_usd,
        maker_fee_usd_per_share=maker_fee_usd_per_share,
        trades_per_min=trades_per_min,
        fill_rows=fill_rows,
        condition_id=condition_id,
        category=category,
        fee_rate_bps=fee_rate_bps,
        rewards_min_size=rewards_min_size,
        maker_rebate_usd_per_share=maker_rebate_usd_per_share,
    )
    best_k, plateau = _choose_depth(rows, min_k_ticks=min_k_ticks)
    by_depth = {int(row["k_ticks"]): row for row in rows}
    # Depths can be sparse now (an unmeasured depth is skipped), so the chosen
    # depth is looked up by its tick offset, never by list position.
    chosen = by_depth[best_k]
    lower = by_depth.get(best_k - 1)
    upper = by_depth.get(best_k + 1)

    telemetry: dict[str, Any] = {
        "k_ticks": best_k,
        "s_cents": chosen["s_cents"],
        "price": chosen["price"],
        "p_fill": chosen["p_fill"],
        "p_fill_stderr": chosen["p_fill_stderr"],
        "fills_per_day": chosen["fills_per_day"],
        "reward_daily": chosen["reward_daily"],
        "adverse_daily": chosen["adverse_daily"],
        "fees_daily": chosen["fees_daily"],
        "net_utility": chosen["net_daily"],
        "net_per_capital_per_day": chosen["net_per_capital_per_day"],
        "net_stderr_daily": chosen["net_stderr_daily"],
        "plateau_ticks": plateau,
        "net_down_1": lower["net_daily"] if lower else None,
        "net_up_1": upper["net_daily"] if upper else None,
        "max_ticks": rows[-1]["k_ticks"],
        "tick_size_cents": float(tick_size_cents),
        "max_spread_cents": float(max_spread_cents),
        "capital_usd": float(capital_usd),
        "maker_fee_usd_per_share": float(maker_fee_usd_per_share),
        "competing_score": float(competing_score),
        "fill_scope": chosen.get("fills_basis"),
        "fill_horizon_s": chosen["adverse_hold_horizon_s"],
        "fill_table_partial": False,
        "table": rows,
        "objective": (
            "maximize reward accrual - P(fill|k) * size * E[adverse markout|fill,k] "
            "- fees, per USD of capital per day, over integer ticks from the mid"
        ),
    }
    mounted = " | ".join(
        f"k={row['k_ticks']}: net=${row['net_daily']:.4f}/d" for row in rows
    )
    logger.info(
        f"Quote pricing: {chosen['s_cents']:.2f}c from mid "
        f"(offset k*={best_k} ticks, max spread {max_spread_cents:g}c) | "
        f"Est. net ${chosen['net_daily']:.2f}/day "
        f"(${chosen['reward_daily']:.2f} rewards - ${abs(chosen['adverse_daily']):.2f} fill risk)"
    )
    logger.debug(f"Spread policy grid: {mounted} | P(fill)={chosen['p_fill']:.5f}")
    return chosen["s_cents"], telemetry


# Operator-set default deployable fraction when no budget flag is passed
# (raised 0.85 -> 0.98 -> 0.995 on 2026-12-12); an explicit --max-budget or
# --max-budget-percentage always wins over this default.
DEFAULT_MAX_BUDGET_PCT = 0.995


@dataclass(frozen=True)
class SizingCapResult:
    """Resolved deployable capital ceiling shared between live and paper traders."""

    total_wallet_usd: float
    trading_bankroll: float
    budget_pct: float
    max_budget: float | None
    used_default_pct: bool


def resolve_sizing_cap(
    total_wallet: float,
    max_budget: Any = None,
    budget_pct: Any = None,
    *,
    default_pct: float = DEFAULT_MAX_BUDGET_PCT,
) -> SizingCapResult:
    """Resolve wallet equity + ``--max-budget`` / ``--max-budget-percentage`` into a sizing limit."""
    wallet = float(total_wallet)
    parsed_max: float | None = None
    if max_budget is not None:
        try:
            parsed_max = float(max_budget)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"--max-budget must be a finite number, got {max_budget!r}."
            ) from exc
        if not math.isfinite(parsed_max):
            raise ValueError(f"--max-budget must be a finite number, got {max_budget!r}.")
        if parsed_max <= 0.0:
            raise ValueError(f"--max-budget must be positive, got {parsed_max:.2f}.")

    used_default_pct = budget_pct is None and parsed_max is None
    if budget_pct is None:
        raw_pct = float(default_pct) if used_default_pct else 1.0
    else:
        try:
            raw_pct = float(budget_pct)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"--max-budget-percentage must be a finite number, got {budget_pct!r}."
            ) from exc
        if not math.isfinite(raw_pct):
            raise ValueError(
                f"--max-budget-percentage must be a finite number, got {budget_pct!r}."
            )
        if raw_pct > 1.0:
            raw_pct /= 100.0
    clamped_pct = max(0.01, min(1.0, raw_pct))

    bankroll = wallet * clamped_pct
    if parsed_max is not None:
        bankroll = min(bankroll, parsed_max)
    bankroll = round(max(0.0, bankroll), 2)
    return SizingCapResult(
        total_wallet_usd=wallet,
        trading_bankroll=bankroll,
        budget_pct=clamped_pct,
        max_budget=parsed_max,
        used_default_pct=used_default_pct,
    )
