"""The pull/widen replay against the measured maker markout table.

Both decision multipliers are priced as the per-event regret of the action
taken against the measured outcome of the resting quote, so the search range
and the corner test live together with the arithmetic that reads them.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from polymarketbot.strategy.reward.measurement import MakerMarkout

from .config import PULL_MULTIPLIER_GRID, WIDEN_MULTIPLIER_GRID


def _deepest_horizon(markout: MakerMarkout) -> float:
    """The horizon with the most measured fills, i.e. the best-priced drift.

    The pull/widen replay charges the adverse drift a filled leg actually pays
    over the life of the position, not over one reprice.  The horizon with the
    largest measured fill sample is the one whose drift is measured most
    precisely; the whole grid is also reported at the shortest horizon so the
    sensitivity is visible.
    """
    totals: dict[float, int] = {}
    for horizon, _tick, _value, fills in markout.cells:
        totals[float(horizon)] = totals.get(float(horizon), 0) + int(fills)
    return max(totals, key=totals.get)


def _nearest_horizon(markout: MakerMarkout) -> float:
    """Smallest horizon the markout table measured for every quoted tick."""
    ticks = sorted({float(cell[1]) for cell in markout.cells if cell[3] > 0})
    if not ticks:
        raise ValueError("markout table carries no measured cell")
    horizons = []
    for tick in ticks:
        supported = markout.supported_horizons(tick)
        if not supported:
            raise ValueError(f"markout table has no measured fill for tick {tick}")
        horizons.append(float(supported[0]))
    return max(horizons)


def _fill_flow(
    frame: pd.DataFrame,
    prints: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    quotes: np.ndarray,
    horizon_s: float,
    min_flow: float,
) -> np.ndarray:
    """Whether a resting buy quote filled within the horizon.

    A buy at ``quote`` is price priority over every bid at or below it, so a
    SELL print at or below ``quote + half tick`` would have traded with it; the
    cumulative printed size inside the horizon must reach the minimum order
    size.  This is the standard price-priority fill rule; the exact-price
    variant in ``ctf_quote_fill_horizon`` is deliberately more conservative.
    Rows are grouped by ``(quote, tick)`` so the half-tick tolerance is the
    row's own tick.
    """
    filled = np.zeros(frame.shape[0], dtype=bool)
    times = frame["ts_ns"].to_numpy().astype(np.float64) * 1e-9
    assets = frame["asset"].to_numpy()
    ticks = frame["tick"].to_numpy()
    for asset in np.unique(assets):
        rows = np.flatnonzero(assets == asset)
        series = prints.get(str(asset))
        if series is None:
            continue
        sell_ts, sell_price, sell_size = series
        if sell_ts.size == 0:
            continue
        keys = {
            (round(float(quotes[i]), 9), float(ticks[i])) for i in rows
        }
        for (quote, tick) in keys:
            selected = rows[
                np.isclose(quotes[rows], quote, atol=1e-12)
                & np.isclose(ticks[rows], tick, atol=1e-12)
            ]
            if selected.size == 0:
                continue
            exact = sell_price <= quote + 0.5 * tick
            et, es = sell_ts[exact], sell_size[exact]
            if et.size == 0:
                continue
            cumulative = np.concatenate(([0.0], np.cumsum(es)))
            lo = np.searchsorted(et, times[selected], side="right")
            hi = np.searchsorted(et, times[selected] + horizon_s, side="right")
            flow = cumulative[hi] - cumulative[lo]
            filled[selected] = flow >= min_flow
    return filled


def replay_actions(
    frame: pd.DataFrame,
    prints: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    markout: MakerMarkout,
    horizon_s: float,
    min_flow: float,
    threshold: np.ndarray,
    accrual_per_share_sec: float = 0.0,
) -> dict[str, Any]:
    """Grid-search ``(pull_multiplier, widen_offset_multiplier)`` on the tape.

    Both actions are priced per decision event as the *regret* against the
    measured outcome of the resting quote (minimised, so negative is profit):

    * the fill the quote would have taken pays ``markout - capture`` per share,
      with ``capture = mid0 - quote`` and ``markout`` the measured adverse drift
      of that tick and horizon from ``ctf_maker_markout.json``;
    * **widen** by ``k`` x the measured micro-price drift: the quote moves down
      to ``bid0 + tick - k*drift``, so a fill earns ``k*drift`` more capture and
      pays the same measured markout - a deeper quote is not credited with a
      smaller drift, because that reduction was never measured;
    * **pull**: the quote takes no fill and pays no markout, but it forgoes the
      net it would have earned, pays the re-entry slippage
      ``max(0, bid_best(t+h) - bid_best(t))`` it must cross to regain the
      position, and forgoes ``accrual_per_share_sec * horizon_s`` of reward
      accrual while it is out of the book. The accrual rate is the measured
      queue-value accrual (``queue_fit.json``); with no measured rate the pull
      branch understates its own cost and the artifact says so.

    The reported ``pull_minus_widen`` is the paired per-event difference with a
    market-clustered interval: it is the test of whether the corner is a
    preference or noise.
    """
    threshold = np.asarray(threshold, dtype=np.float64)
    measured_markout = _markout_by_tick(
        markout, horizon_s, frame["tick"].to_numpy()
    )
    keep = np.isfinite(measured_markout)
    frame = frame[keep].reset_index(drop=True)
    threshold = threshold[keep]
    measured_markout = measured_markout[keep]
    drift = np.abs(frame["micro0"].to_numpy() - frame["mid0"].to_numpy())
    ticks = frame["tick"].to_numpy()
    capture = frame["mid0"].to_numpy() - frame["bid0"].to_numpy() - ticks
    slip = np.maximum(0.0, frame["bid1"].to_numpy() - frame["bid0"].to_numpy())
    ofi = np.abs(frame["ofi_sum"].to_numpy())
    forgone_accrual = max(0.0, float(accrual_per_share_sec)) * float(horizon_s)

    base_fill = _fill_flow(
        frame, prints, frame["bid0"].to_numpy() + ticks, horizon_s, min_flow
    )
    net_if_filled = measured_markout - capture
    pull_regret = base_fill * net_if_filled + slip + forgone_accrual

    grid_rows = []
    widen_regrets: dict[float, np.ndarray] = {}
    for widen_multiplier in WIDEN_MULTIPLIER_GRID:
        offset = widen_multiplier * drift
        quote = frame["bid0"].to_numpy() + ticks - offset
        fill = _fill_flow(frame, prints, quote, horizon_s, min_flow)
        widen_regret = fill * (measured_markout - (capture + offset))
        widen_regrets[widen_multiplier] = widen_regret
        for pull_multiplier in PULL_MULTIPLIER_GRID:
            extreme = ofi >= threshold * pull_multiplier
            cost = np.where(extreme, pull_regret, widen_regret)
            grid_rows.append(
                {
                    "pull_multiplier": float(pull_multiplier),
                    "widen_offset_multiplier": float(widen_multiplier),
                    "objective": float(np.mean(cost)),
                    "pull_share": float(np.mean(extreme)),
                    "widen_fill_rate": float(np.mean(fill[~extreme])) if np.any(~extreme) else None,
                    "pull_fill_rate": float(np.mean(base_fill[extreme])) if np.any(extreme) else None,
                }
            )
    best = min(grid_rows, key=lambda row: row["objective"])
    pull_at_edge = best["pull_multiplier"] in (PULL_MULTIPLIER_GRID[0], PULL_MULTIPLIER_GRID[-1])
    widen_at_edge = best["widen_offset_multiplier"] == WIDEN_MULTIPLIER_GRID[0]
    curve = sorted(
        (
            row["pull_multiplier"],
            row["objective"],
        )
        for row in grid_rows
        if row["widen_offset_multiplier"] == best["widen_offset_multiplier"]
    )
    # Both corners are tested: the objective rising with the multiplier is the
    # "pull on everything" corner and falling is the "never pull" corner.  A
    # one-sided test reported only the first, so a monotone decrease toward
    # "never pull" was labelled an interior optimum.
    rises = all(
        curve[index][1] <= curve[index + 1][1] + 1e-12
        for index in range(len(curve) - 1)
    )
    falls = all(
        curve[index][1] >= curve[index + 1][1] - 1e-12
        for index in range(len(curve) - 1)
    )
    monotone = bool(rises or falls)
    direction = "rising" if rises else "falling" if falls else "mixed"
    # The search cannot go past an edge, so an edge minimum *is* the corner: the
    # grid value only implements a policy, it is not a fitted optimum.  The
    # monotone test is evidence that the corner is the tape's answer rather than
    # a coarse grid's, and it is reported beside it.
    corner = None
    corner_objective = None
    if pull_at_edge:
        corner = (
            "pull_all"
            if best["pull_multiplier"] <= PULL_MULTIPLIER_GRID[0]
            else "never_pull"
        )
        corner_objective = float(curve[0][1] if corner == "pull_all" else curve[-1][1])

    delta = pull_regret - widen_regrets[0.0]
    cluster = np.unique(frame["asset"].to_numpy(), return_inverse=True)[1]
    counts = np.bincount(cluster)
    sums = np.bincount(cluster, weights=delta)
    clusters = int(counts.size)
    scale = clusters / max(clusters - 1, 1)
    se = math.sqrt(float(sums @ sums) / delta.size**2 * scale) if clusters > 1 else float("nan")
    mean_delta = float(np.mean(delta))
    return {
        "events": int(frame.shape[0]),
        # Whether the replay has any measured fill to price the two actions on.
        # With no fill, both branches cost the same objective and the "optimum"
        # is a grid edge driven by slippage/accrual, not a measured preference.
        "filled_events": int(base_fill.sum()),
        "base_fill_rate": float(np.mean(base_fill)),
        "horizon_s": float(horizon_s),
        "min_flow_shares": float(min_flow),
        "accrual_per_share_sec": float(accrual_per_share_sec),
        "forgone_accrual_per_share": forgone_accrual,
        "grid": grid_rows,
        "best_grid_point": best,
        "corner": corner,
        "at_corner": corner is not None,
        "corner_objective": corner_objective,
        "pull_curve": [
            {"pull_multiplier": float(multiplier), "objective": float(value)}
            for multiplier, value in curve
        ],
        "pull_at_edge": bool(pull_at_edge),
        "widen_at_boundary": bool(widen_at_edge),
        "monotone_in_pull": bool(monotone),
        "pull_curve_direction": direction,
        "accrual_included": bool(accrual_per_share_sec > 0.0),
        "pull_always": float(np.mean(pull_regret)),
        "widen_always": float(np.mean(widen_regrets[0.0])),
        "pull_minus_widen": {
            "mean": mean_delta,
            "se": se,
            "ci95": [mean_delta - 1.96 * se, mean_delta + 1.96 * se]
            if math.isfinite(se) and se > 0.0
            else None,
            "clusters": clusters,
            "n": int(delta.size),
            "definition": (
                "per-event mean of (pull regret - never-widen regret); negative "
                "means pulling on every triggered event beats widening"
            ),
        },
        "objective": (
            "mean over decision events of the regret of the chosen action: "
            "fill*(markout - capture) for a fill, plus re-entry slippage and "
            "forgone reward accrual when the quote is pulled"
        ),
    }


def _markout_by_tick(
    markout: MakerMarkout, horizon_s: float, ticks: np.ndarray
) -> np.ndarray:
    """Measured adverse markout per share at the horizon, NaN where unmeasured."""
    out = np.full(ticks.shape, np.nan)
    for tick in np.unique(ticks):
        value = markout.markout(horizon_s, float(tick))
        if value is not None:
            out[ticks == tick] = float(value)
    return out
