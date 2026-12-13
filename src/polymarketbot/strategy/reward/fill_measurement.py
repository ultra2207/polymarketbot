"""Measured fill side of a reward quote: horizon fill probability and markout.

Both tables are the same measurements the CTF maker gate prices against
(``polymarketbot.strategy.reward.measurement``), so the two pillars cannot
disagree about how often a resting bid at the touch is filled. Every function
here is a pure function of those tables; the only state is the one-shot load
cache, which lives here and nowhere else.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass
from typing import Any

from polymarketbot.logs import get_logger

log = get_logger("polymarketbot.strategy.reward.decision")

_SECONDS_PER_DAY = 86_400.0


def seconds_to_reward_reset(now_ts: float | None = None) -> float:
    """Seconds from ``now_ts`` to the venue's daily reward reset (00:00 UTC).

    Polymarket settles the day's reward pools at 00:00 UTC (05:30 IST). A filled
    leg is carried until that reset: the position earns nothing further, and the
    markout that prices the fill is the price drift across the whole hold, not
    across the quote's resting lifetime. The reset instant is a protocol
    constant; the distance to it is computed from the clock, never fixed.
    """
    now = time.time() if now_ts is None else float(now_ts)
    return max(1.0, (math.floor(now / _SECONDS_PER_DAY) + 1) * _SECONDS_PER_DAY - now)


def hold_horizon_s(now_ts: float | None = None) -> float:
    """The holding horizon a filled leg is priced with: now to the day reset."""
    return seconds_to_reward_reset(now_ts)


@dataclass(frozen=True)
class MarketFillYield:
    """The fill side of a reward quote's yield, from the measured L2 tape.

    A reward bid earns its share of the daily pool only while it is **in-band
    and unfilled**: a fill converts the resting capital into inventory, stops
    the accrual on the filled part, and pays the measured adverse drift. Both
    halves are measured, never assumed.
    """

    p_fill: float
    """P(filled within ``horizon_s``), from ``ctf_quote_fill_horizon.json``."""
    horizon_s: float
    """The horizon the probability was measured at (pinned to support)."""
    markout_usd_per_share: float
    """Measured adverse drift of a filled leg, ``ctf_maker_markout.json``."""
    fill_edge_per_usd: float
    """``(leg_mid - quote - markout) / quote``: what one fill earns per dollar."""
    fill_yield_usd_per_usd_per_day: float
    """``p_fill * (86400 / horizon_s) * fill_edge_per_usd``: expected fill yield."""

    @property
    def stay_fraction(self) -> float:
        """Share of one horizon the bid is expected to rest unfilled."""
        return max(0.0, 1.0 - self.p_fill)


def markout_tail_cents(tick: float, horizon_s: float | None = None) -> float | None:
    """Worst measured adverse markout (cents/share) for this tick.

    Reads the same artifact as ``_markout_table``. When ``horizon_s`` is
    supplied, the **nearest measured cell at that horizon** is used (never a
    pool of shorter cells, which let a 400 s call return the 30 s bound); when
    it is omitted every cell for the tick is pooled. The tail is the cell's
    **CVaR95** expected shortfall, not the sample max (which grows with more
    data and is not a tail estimate); a cell that predates it falls back to
    ``max`` and then ``p99``, and finally to ``mean + 1.96*stderr``. The
    estimator and horizon actually used are logged once per call key. No value
    is invented when the artifact is absent.
    """
    key = (float(tick), None if horizon_s is None else float(horizon_s))
    cached = _MARKOUT_TAIL_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        from polymarketbot.strategy.reward.measurement import DEFAULT_MAKER_MARKOUT_PATH

        payload = json.loads(DEFAULT_MAKER_MARKOUT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    cells: list[tuple[float, float, str]] = []
    for cell in payload.get("cells") or []:
        try:
            if abs(float(cell["tick"]) - float(tick)) > 1e-12:
                continue
            horizon = float(cell["horizon_s"])
            estimator = ""
            value: float | None = None
            for field in (
                "cvar95_markout_usd_per_share",
                "max_markout_usd_per_share",
                "p99_markout_usd_per_share",
            ):
                candidate = cell.get(field)
                if candidate is not None:
                    value = float(candidate)
                    estimator = field
                    break
            if value is None:
                mean = cell.get("mean_markout_usd_per_share")
                if mean is not None:
                    value = float(mean) + 1.96 * float(cell.get("stderr") or 0.0)
                    estimator = "mean+1.96*stderr"
            if value is not None:
                cells.append((horizon, value, estimator))
        except (TypeError, ValueError, KeyError):
            continue
    if not cells:
        return None
    if horizon_s is None:
        candidates = cells
    else:
        requested = float(horizon_s)
        exact = [cell for cell in cells if abs(cell[0] - requested) <= 1e-9]
        if exact:
            candidates = exact
        else:
            lower = [cell for cell in cells if cell[0] < requested]
            upper = [cell for cell in cells if cell[0] > requested]
            bracket = (lower[-1:] if lower else []) + (upper[:1] if upper else [])
            if len(bracket) < 2:
                # The requested hold is outside the measured horizon support.
                # Substituting the nearest (shorter) cell here is how a 5s
                # markout bounded a minutes-long hold at 0.19c/share against a
                # realised 5.7c move: the tape cannot price this horizon, so
                # return unmeasured instead of inventing a bound.
                return None
            candidates = bracket
    chosen_horizon, value, estimator = max(candidates, key=lambda cell: cell[1])
    tail = value * 100.0
    _MARKOUT_TAIL_CACHE[key] = tail
    # Dedup per measured cell, not per requested horizon: the requested
    # value is continuous per candidate and made every line unique
    # (8,882 lines/day, measured 2026-12-13).
    log_key = (float(tick), chosen_horizon, estimator)
    if log_key not in _MARKOUT_TAIL_LOGGED:
        _MARKOUT_TAIL_LOGGED.add(log_key)
        log.debug(
            f"markout tail: tick={float(tick):g} requested_horizon="
            f"{'pooled' if horizon_s is None else f'{float(horizon_s):g}s'} "
            f"cell_horizon={chosen_horizon:g}s estimator={estimator} "
            f"tail={tail:.3f}c/share"
        )
    return tail


def markout_worst_case_cents(tick: float, horizon_s: float | None = None) -> float | None:
    """Measured **worst-case** adverse markout (cents/share) for this tick.

    ``markout_tail_cents`` returns the cell's CVaR95 expected shortfall, which
    is the right bound for the *average* tail loss but not for deciding
    whether to expose a quote at the **front of the queue**: the 2026-12-10
    paper run priced a fill at CVaR95 2.53c and then unwound it at a 10.5c
    cross. A front-of-queue quote has no measured queue shield, so its fill is
    exactly the worst prints the CVaR95 averages over. This function therefore
    reads the measured **high quantile** (``p99``) and falls back to the sample
    ``max`` - never to CVaR95, which is the estimate that failed to bound the
    realised loss. When the cell carries neither, the tape cannot support a
    worst-case estimate and ``None`` is returned, so the caller backs the quote
    away instead of inventing a tail.

    The nearest measured cell at ``horizon_s`` is used (the same selection as
    ``markout_tail_cents``); with no horizon every cell for the tick is pooled.
    The estimator and horizon actually used are logged once per call key.
    """
    key = (float(tick), None if horizon_s is None else float(horizon_s))
    cached = _MARKOUT_WORST_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        from polymarketbot.strategy.reward.measurement import DEFAULT_MAKER_MARKOUT_PATH

        payload = json.loads(DEFAULT_MAKER_MARKOUT_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    cells: list[tuple[float, float, str]] = []
    for cell in payload.get("cells") or []:
        try:
            if abs(float(cell["tick"]) - float(tick)) > 1e-12:
                continue
            horizon = float(cell["horizon_s"])
            estimator = ""
            value: float | None = None
            for field in ("p99_markout_usd_per_share", "max_markout_usd_per_share"):
                candidate = cell.get(field)
                if candidate is not None:
                    value = float(candidate)
                    estimator = field
                    break
            if value is not None:
                cells.append((horizon, value, estimator))
        except (TypeError, ValueError, KeyError):
            continue
    if not cells:
        return None
    if horizon_s is None:
        candidates = cells
    else:
        requested = float(horizon_s)
        exact = [cell for cell in cells if abs(cell[0] - requested) <= 1e-9]
        if exact:
            candidates = exact
        else:
            lower = [cell for cell in cells if cell[0] < requested]
            upper = [cell for cell in cells if cell[0] > requested]
            bracket = (lower[-1:] if lower else []) + (upper[:1] if upper else [])
            if len(bracket) < 2:
                # Outside the measured horizon support: an unmeasured hold is
                # refused, never bounded by a shorter window's tail.
                return None
            candidates = bracket
    chosen_horizon, value, estimator = max(candidates, key=lambda cell: cell[1])
    worst = value * 100.0
    _MARKOUT_WORST_CACHE[key] = worst
    # Dedup per measured cell, not per requested horizon: the requested
    # value is continuous per candidate and made every line unique
    # (8,882 lines/day, measured 2026-12-13).
    log_key = (float(tick), chosen_horizon, estimator)
    if log_key not in _MARKOUT_WORST_LOGGED:
        _MARKOUT_WORST_LOGGED.add(log_key)
        log.info(
            f"markout worst case: tick={float(tick):g} requested_horizon="
            f"{'pooled' if horizon_s is None else f'{float(horizon_s):g}s'} "
            f"cell_horizon={chosen_horizon:g}s estimator={estimator} "
            f"worst={worst:.3f}c/share"
        )
    return worst


_QUOTE_FILL_HORIZON: Any = None
_MARKOUT_TAIL_CACHE: dict[tuple[float, float | None], float] = {}
_MARKOUT_TAIL_LOGGED: set[tuple[float, float | None, float, str]] = set()
_MARKOUT_WORST_CACHE: dict[tuple[float, float | None], float] = {}
_MARKOUT_WORST_LOGGED: set[tuple[float, float | None, float, str]] = set()
_QUOTE_FILL_HORIZON_TRIED = False
_MAKER_MARKOUT: Any = None
_MAKER_MARKOUT_TRIED = False

# The loaders are called from the scanner's thread pool. Setting the tried flag
# before the load returns meant a thread entering during the load window read
# TRIED=True, skipped the load and got None - which the caller reads as
# "fill side unmeasured" and prices with stay_fraction=1.0 (fill yield 0.0).
# Measured consequence: 6 of the first 24 markets of a cold scan priced on a
# missing measurement. The lock serialises the load and the flag flips only
# after the table is assigned.
_TABLE_LOCK = threading.Lock()


def _fill_table() -> Any:
    """The measured horizon fill table, or ``None`` when it is unusable.

    Loaded from the same artifacts the CTF maker gate prices against
    (``polymarketbot.strategy.reward.measurement``), so the two pillars cannot disagree
    about how often a resting bid at the touch is filled.
    """
    global _QUOTE_FILL_HORIZON, _QUOTE_FILL_HORIZON_TRIED
    if _QUOTE_FILL_HORIZON_TRIED:
        return _QUOTE_FILL_HORIZON
    with _TABLE_LOCK:
        if not _QUOTE_FILL_HORIZON_TRIED:
            try:
                from polymarketbot.strategy.reward.measurement import (
                    load_quote_fill_horizon,
                )

                _QUOTE_FILL_HORIZON = load_quote_fill_horizon()
            except Exception as exc:  # noqa: BLE001 - a missing measurement is data, not a crash
                log.warning(
                    f"reward fill side unpriced: horizon fill measurement unavailable ({exc})"
                )
                _QUOTE_FILL_HORIZON = None
            _QUOTE_FILL_HORIZON_TRIED = True
    return _QUOTE_FILL_HORIZON


def _markout_table() -> Any:
    """The measured single-leg markout, or ``None`` when it is unusable."""
    global _MAKER_MARKOUT, _MAKER_MARKOUT_TRIED
    if _MAKER_MARKOUT_TRIED:
        return _MAKER_MARKOUT
    with _TABLE_LOCK:
        if not _MAKER_MARKOUT_TRIED:
            try:
                from polymarketbot.strategy.reward.measurement import load_maker_markout

                _MAKER_MARKOUT = load_maker_markout()
            except Exception as exc:  # noqa: BLE001
                log.warning(
                    f"reward fill side unpriced: single-leg markout unavailable ({exc})"
                )
                _MAKER_MARKOUT = None
            _MAKER_MARKOUT_TRIED = True
    return _MAKER_MARKOUT


def expected_fill_yield(
    *,
    tick: float,
    min_flow_shares: float,
    horizon_s: float,
    quote_price: float,
    leg_mid: float,
) -> MarketFillYield | None:
    """Expected fill yield of one reward bid, from the two measured tape tables.

    ``min_flow_shares`` is the size our own bid must be met with - the venue's
    reward minimum in shares, which is also the smallest order that can rest
    there - so the probability is read at the flow bucket that covers *our*
    order, not at a threshold.

    Returns ``None`` - and the caller must refuse the market rather than price
    the quote on half a measurement - when either table has no measured cell
    for this ``(horizon, tick)`` or for this required flow.
    """
    if not 0.0 < quote_price < 1.0 or not 0.0 < leg_mid < 1.0:
        return None
    fills = _fill_table()
    if fills is None:
        return None
    pinned = fills.clamped_p_fill(float(horizon_s), float(tick), float(min_flow_shares))
    if pinned is None:
        return None
    p_fill, priced_horizon = pinned
    markouts = _markout_table()
    if markouts is None:
        return None
    # A fill is held until the venue's day resets, so its adverse drift is the
    # markout across that whole hold -- not across the quote's resting lifetime
    # (a 5-minute quote was priced with a 5-minute move for a multi-hour hold).
    hold = hold_horizon_s()
    adverse = markouts.markout(hold, float(tick))
    if adverse is None:
        return None
    edge_per_usd = (float(leg_mid) - float(quote_price) - float(adverse)) / float(quote_price)
    per_day = p_fill * (_SECONDS_PER_DAY / max(1e-9, float(priced_horizon))) * edge_per_usd
    return MarketFillYield(
        p_fill=float(p_fill),
        horizon_s=float(priced_horizon),
        markout_usd_per_share=float(adverse),
        fill_edge_per_usd=float(edge_per_usd),
        fill_yield_usd_per_usd_per_day=float(per_day),
    )




def markout_cost_usd(
    shares: float, markout_cents_per_share: float | None
) -> float | None:
    """Adverse-move cost of ``shares`` filled at the quote, in USDC.

    The paper engine already books the *realised* adverse move: a fill enters
    ``Ledger`` at the quote price and :meth:`Engine._mark` re-values every lot
    at the live best bid on each tick, so a drop after the fill lands in equity
    immediately. A booking-side markout term on top of that would count the
    same move twice, and this window produced no fill to book either way.

    What is missing is the *ex-ante* term: the quote-selection rule prices a
    fill at the touch and ignores that the touching taker is informed. That
    term needs a measured markout, and there is no defensible constant for it
    here: cycle 2 measured -0.209 c/share (-0.585 %) over **2** fills. On a
    prediction market the per-fill dispersion is the same order as the mean, so
    the standard error at n=2 is of the same size as the estimate and no fit is
    possible.

    The 2026-11-10 12:24 tape can now supply the *sample* - 258 SELL prints at
    the price the pillar would rest at across 40 live reward candidates, 246 of
    them with a later print to mark against - but not the *horizon*: marking
    each fill with the next print of the same token realises a median gap of
    1,710 s against a nominal 60 s, and the estimate it produces is +0.311 c
    +/- 0.133 c (t = +2.33), the opposite sign to the earlier 2-fill reading.
    The missing input is therefore not prints but a persisted best-bid/mid
    series at a fixed offset from the fill: the paper trader writes equity snapshots
    only, so a fixed-Delta markout cannot be computed from it. The parameter
    stays ``None`` until that series exists.

    An unmeasured markout returns ``None``, never ``0.0``: zero is the measured
    value of *no adverse move*, so a numeric fallback would state that a
    missing measurement is a benign one. A caller that needs a number must
    refuse the quote (or price it without the term and say so) rather than add
    a fabricated zero.

    Units: ``shares`` is shares, ``markout_cents_per_share`` is USDC cents per
    share (negative for an adverse move the pillar pays), result is USDC.
    """
    if shares <= 0.0:
        return 0.0
    if markout_cents_per_share is None:
        return None
    return float(shares) * float(markout_cents_per_share) / 100.0


