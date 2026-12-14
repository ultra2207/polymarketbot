"""Stage 1: vectorized per-market (offset x capital) grid + Pareto pruning.

For each market independently: build the discrete grid of tick-multiple
spread offsets inside the qualifying band crossed with log-spaced capital
tiers, price every cell with the exact non-linear Polymarket LR formula
minus a deskew-loss estimate, drop non-positive or sub-minimum-size
cells, then extract the strictly Pareto-optimal frontier in
(capital, EV) by one linear scan.

Capital conversion: a two-sided matched pair (bid YES at p-s, bid NO at
(1-p)-s) costs ``1 - 2s`` per share; a single-sided buy costs ``p - s``
per share and scores at the venue's 1/3 multiplier inside [0.10, 0.90]
and zero outside it.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from polymarketbot.strategy.reward.optimizer.models import (
    CandidateConfig,
    GlobalConstraints,
    MarketInput,
)

# estimate_deskew_loss(market, offsets_2d, shares_2d) -> loss_2d (USDC/day),
# same broadcast shape as its inputs. The default hook is zero: callers with
# a measured fill-cost model pass their own estimator here.
DeskewEstimator = Callable[
    [MarketInput, "np.ndarray[Any, Any]", "np.ndarray[Any, Any]"], "np.ndarray[Any, Any]"
]


def _zero_loss(
    market: MarketInput, offsets: np.ndarray, shares: np.ndarray
) -> np.ndarray:
    del market
    return np.zeros(np.broadcast(offsets, shares).shape, dtype=float)


def build_pareto_candidates(
    market: MarketInput,
    constraints: GlobalConstraints,
    *,
    n_capital_tiers: int = 25,
    estimate_deskew_loss: DeskewEstimator | None = None,
) -> list[CandidateConfig]:
    """Pareto-optimal (capital, EV) candidates for one market, capital-ascending."""
    if n_capital_tiers < 1:
        raise ValueError("n_capital_tiers must be >= 1")
    tick = float(market.tick_size)
    p = float(market.mid_price)
    v = float(market.max_spread)
    n_ticks = int(v // tick)
    if n_ticks < 1 or constraints.total_capital <= 0.0:
        return []
    offsets = tick * np.arange(1, n_ticks + 1, dtype=float)
    cap_hi = min(
        float(constraints.total_capital),
        float(market.max_capital)
        if market.max_capital is not None
        else float(constraints.total_capital),
    )
    if cap_hi <= 0.0:
        return []

    # (mode, score multiplier, cost per share over the offset grid)
    modes: list[tuple[str, float, np.ndarray]] = []
    cost_two = 1.0 - 2.0 * offsets
    modes.append(("two_sided", 1.0, cost_two))
    if not market.require_two_sided and 0.10 <= p <= 0.90:
        modes.append(("single", 1.0 / 3.0, p - offsets))
    # Smallest positive per-share cost bounds the lowest sensible tier.
    positive_costs = [float(np.min(c[c > 0.0])) for _m, _k, c in modes if np.any(c > 0.0)]
    if not positive_costs:
        return []
    cap_lo = float(market.min_shares) * min(positive_costs)
    if cap_lo <= 0.0:
        cap_lo = cap_hi * 1e-6
    if cap_lo > cap_hi:
        return []
    if cap_hi > cap_lo and n_capital_tiers > 1:
        capitals = np.geomspace(cap_lo, cap_hi, n_capital_tiers)
    else:
        capitals = np.array([cap_hi], dtype=float)

    loss_fn = estimate_deskew_loss or _zero_loss
    alpha = ((v - offsets) / v) ** 2  # (n_offsets,)
    _caps: list[np.ndarray] = []
    _evs: list[np.ndarray] = []
    _rews: list[np.ndarray] = []
    _losses: list[np.ndarray] = []
    _offs: list[np.ndarray] = []
    _shares_a: list[np.ndarray] = []
    _modes_a: list[np.ndarray] = []
    for mode_idx, (_mode_name, mult, cost_per_share) in enumerate(modes):
        valid_cost = cost_per_share > 0.0
        if not np.any(valid_cost):
            continue
        shares = np.where(
            valid_cost[:, None],
            capitals[None, :] / np.where(valid_cost[:, None], cost_per_share[:, None], 1.0),
            0.0,
        )
        score = alpha[:, None] * shares * mult
        denom = float(market.competitor_score) + score
        reward = np.where(
            denom > 0.0,
            float(market.daily_reward_pool) * score / np.where(denom > 0.0, denom, 1.0),
            0.0,
        )
        off_grid = np.broadcast_to(offsets[:, None], shares.shape)
        loss = np.asarray(loss_fn(market, off_grid, shares), dtype=float)
        if loss.shape != shares.shape:
            loss = np.broadcast_to(loss, shares.shape).copy()
        ev = reward - loss
        valid = (
            valid_cost[:, None]
            & (shares >= float(market.min_shares))
            & (score > 0.0)
            & (ev > 0.0)
        )
        if not np.any(valid):
            continue
        cap_grid = np.broadcast_to(capitals[None, :], shares.shape)
        _caps.append(cap_grid[valid])
        _evs.append(ev[valid])
        _rews.append(reward[valid])
        _losses.append(loss[valid])
        _offs.append(off_grid[valid])
        _shares_a.append(shares[valid])
        _modes_a.append(np.full(int(np.sum(valid)), mode_idx, dtype=int))
    if not _caps:
        return []
    capital_all = np.concatenate(_caps)
    ev_all = np.concatenate(_evs)
    reward_all = np.concatenate(_rews)
    loss_all = np.concatenate(_losses)
    off_all = np.concatenate(_offs)
    shares_all = np.concatenate(_shares_a)
    mode_all = np.concatenate(_modes_a)
    # Strict Pareto scan, vectorized: capital ascending, EV descending
    # tie-break (lexsort keys are last-primary), keep points whose EV
    # exceeds the running maximum of all cheaper points.
    order = np.lexsort((-ev_all, capital_all))
    ev_sorted = ev_all[order]
    run_max = np.maximum.accumulate(ev_sorted)
    keep = np.empty(len(order), dtype=bool)
    keep[0] = True
    if len(order) > 1:
        keep[1:] = ev_sorted[1:] > run_max[:-1]
    surv = order[keep]
    mode_names = [m[0] for m in modes]
    out = [
        CandidateConfig(
            market_id=market.market_id,
            offset=float(off_all[s]),
            offset_ticks=int(round(float(off_all[s]) / tick)),
            shares=float(shares_all[s]),
            capital=float(capital_all[s]),
            expected_reward=float(reward_all[s]),
            expected_deskew_loss=float(loss_all[s]),
            ev=float(ev_all[s]),
            side_mode=mode_names[int(mode_all[s])],
        )
        for s in surv
    ]
    return out


def build_all_candidates(
    markets: list[MarketInput],
    constraints: GlobalConstraints,
    *,
    n_capital_tiers: int = 25,
    estimate_deskew_loss: DeskewEstimator | None = None,
) -> dict[str, list[CandidateConfig]]:
    """Stage 1 for every market: ``{market_id: Pareto candidates}``."""
    return {
        m.market_id: build_pareto_candidates(
            m,
            constraints,
            n_capital_tiers=n_capital_tiers,
            estimate_deskew_loss=estimate_deskew_loss,
        )
        for m in markets
    }
