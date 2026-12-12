"""Exact, lot-aware KKT water-filling: the production reward solve.

The payout ``R_i(c) = P_i * alpha_i * c / (D_i + alpha_i * c)`` is concave and
increasing, so for a budget ``B`` the budget-constrained optimum equalises the
*total* marginal yield of every funded market::

    dE_i/dc = R_i'(c) * stay_i + fill_i = lambda,    sum_i c_i = B

``R_i'`` is closed form, so this inverts to::

    c_i(lambda) = (sqrt(P_i alpha_i D_i stay_i / (lambda - fill_i)) - D_i) / alpha_i

and ``lambda`` is found by bisection on the marginal condition alone - no
linearisation, no segment grid, no integer programme. The queue shield and the
fill tail are already inside ``(stay_i, fill_i)``: the measured queue
multiplier scales the fill probability (and therefore ``1 - stay``), and the
measured tail markout is charged against the fill side, so both price the
slice the solver chooses rather than a cap applied afterwards.

Three things make the result the venue's, not the algebra's:

* **Active set.** A market whose exact allocation falls below its activation
  lot cannot take the divisible slice the water level describes; it is removed
  and ``lambda`` is re-solved for the rest, which is the KKT condition for a
  lot barrier.
* **0.01-share lots.** Every slice is floored onto the venue's share grid and
  never below the market's measured integer lot. Flooring only ever frees
  capital, so ``sum(c) <= B`` holds by construction.
* **Bounded residual pass.** The lattice remainder is spent on the
  highest-marginal notch that fits, because flooring a slice can leave up to
  one notch per market undeployed. It never exceeds one step per slice, so the
  pass is bounded and ``sum(c) <= B`` still holds.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, NamedTuple

import numpy as np

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.allocator_candidates import (
    SHARE_GRID,
    integer_slice_capital,
    pair_capital_per_share,
)
from polymarketbot.strategy.reward.marginal import (
    VENUE_MIN_DAILY_PAYOUT_USD,
    _fill_side_of,
    allocation_for_capital,
    marginal_total_yield_concave,
)
from polymarketbot.strategy.reward.models import (
    MarketAllocation,
    PortfolioAllocationResult,
)

log = get_logger("rewards_allocator")

_LAMBDA_BISECTIONS = 120
"""Bisection steps on the marginal condition. Each step halves the bracket, so
this drives double-precision ``lambda`` to the representable limit; the loop
exits earlier once the bracket is at ``_LAMBDA_REL_TOL``."""

_LAMBDA_REL_TOL = 1e-12
"""Relative width at which the ``lambda`` bracket is resolved."""


class _MarketArrays(NamedTuple):
    """The solver's market records as contiguous arrays.

    The KKT hot loop evaluates ``c_i(lambda)`` for every market at every
    bisection step. Doing that through dict lookups costs ~1.6 s for the
    ~8k-market universe; the same arithmetic on float64 arrays is two orders
    of magnitude cheaper. The lot/active-set pass still walks the funded
    markets individually - it is small by construction.
    """

    P: np.ndarray
    D: np.ndarray
    alpha: np.ndarray
    stay: np.ndarray
    fill: np.ndarray
    c_min: np.ndarray
    c_max: np.ndarray
    pair_sum: np.ndarray
    existing: np.ndarray
    lot_shares: np.ndarray


def _market_arrays(markets: list[dict[str, Any]]) -> _MarketArrays:
    n = len(markets)
    if n == 0:
        empty = np.empty(0, dtype=np.float64)
        return _MarketArrays(*(empty,) * 10)
    sides = [_fill_side_of(market) for market in markets]
    return _MarketArrays(
        P=np.fromiter((float(m["P"]) for m in markets), dtype=np.float64, count=n),
        D=np.fromiter((float(m["D"]) for m in markets), dtype=np.float64, count=n),
        alpha=np.fromiter(
            (float(m["alpha"]) for m in markets), dtype=np.float64, count=n
        ),
        stay=np.fromiter((side[0] for side in sides), dtype=np.float64, count=n),
        fill=np.fromiter(
            (float(m.get("fill_flow") or 0.0) for m in markets),
            dtype=np.float64,
            count=n,
        ),
        c_min=np.fromiter(
            (float(m["c_min"]) for m in markets), dtype=np.float64, count=n
        ),
        c_max=np.fromiter(
            (
                float(m["c_max"]) if m.get("c_max") is not None else math.inf
                for m in markets
            ),
            dtype=np.float64,
            count=n,
        ),
        pair_sum=np.fromiter(
            (pair_capital_per_share(m) for m in markets), dtype=np.float64, count=n
        ),
        existing=np.fromiter(
            (
                max(0.0, float(m.get("existing_capital_usd") or 0.0))
                for m in markets
            ),
            dtype=np.float64,
            count=n,
        ),
        lot_shares=np.fromiter(
            (float(m.get("lot_shares") or 0.0) for m in markets),
            dtype=np.float64,
            count=n,
        ),
    )


def _take(a: _MarketArrays, index: np.ndarray) -> _MarketArrays:
    return _MarketArrays(
        a.P[index],
        a.D[index],
        a.alpha[index],
        a.stay[index],
        a.fill[index],
        a.c_min[index],
        a.c_max[index],
        a.pair_sum[index],
        a.existing[index],
        a.lot_shares[index],
    )


def _caps_at(a: _MarketArrays, lam: float) -> np.ndarray:
    """``c_i(lambda)`` for every market, vectorised.

    ``lambda <= fill_i`` means the accrual cannot beat the market's own fill
    yield, so the marginal condition is satisfied by the market's largest
    admissible slice rather than by an interior point. A bid that is always
    filled (``stay <= 0``) accrues nothing and is funded only when its fill
    yield is positive.
    """
    p_eff = a.P * a.stay + a.fill
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        base = p_eff * a.alpha * a.D / lam
        cap = (np.sqrt(np.maximum(base, 0.0)) - a.D) / a.alpha
    cap = cap.clip(0.0, a.c_max)
    return np.where(p_eff > 0.0, cap, 0.0)


def _demand_at(a: _MarketArrays, lam: float) -> float:
    return float(_caps_at(a, lam).sum())


def _lambda_ceiling_at(a: _MarketArrays) -> float:
    """``lambda`` above which no market wants any capital.

    ``dR/dc`` at zero capital is ``P alpha stay / D`` (the fill term is the
    constant offset), so the highest such value empties every demand.
    """
    if a.P.size == 0:
        return 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        at_zero = (a.P * a.stay + a.fill) * a.alpha / a.D
    return float(np.max(at_zero))


def _solve_lambda_at(
    a: _MarketArrays, budget: float
) -> tuple[float, np.ndarray]:
    """``(lambda, c_i(lambda))``: the marginal condition solved for ``budget``.

    The bracket runs from ``lambda = 0`` - where demand is largest and every
    market sits at its own yield maximum - up to the ceiling that empties the
    demand. Demand is strictly decreasing in ``lambda`` on that bracket, so a
    plain bisection solves the marginal condition.
    """
    if a.P.size == 0:
        return 0.0, np.empty(0, dtype=np.float64)
    lam_hi = _lambda_ceiling_at(a)
    if _demand_at(a, 0.0) <= budget:
        # The budget cannot be fully placed at a positive marginal yield:
        # every market is already at (or past) its own yield maximum.
        return 0.0, _caps_at(a, 0.0)
    lam_lo = 0.0
    for _ in range(_LAMBDA_BISECTIONS):
        mid = 0.5 * (lam_lo + lam_hi)
        if _demand_at(a, mid) > budget:
            lam_lo = mid
        else:
            lam_hi = mid
        if lam_hi - lam_lo <= _LAMBDA_REL_TOL * max(lam_hi, 1e-18):
            break
    return lam_hi, _caps_at(a, lam_hi)


def water_level_caps(
    markets: list[dict[str, Any]], budget: float
) -> list[float]:
    """``c_i(lambda)`` for every market, with ``lambda`` solved for ``budget``."""
    return _solve_lambda_at(_market_arrays(markets), budget)[1].tolist()


_REFINE_POOL = 24
_REFINE_MAX_EVALS = 2000
_TRIAL_BISECTIONS = 24
"""Bisection steps for trial scoring inside local search. Lattice flooring
absorbs ~$0.01, so trial lambda precision beyond this cannot change an
acceptance decision except at exact ties; the winning subset is re-topped
at full ``_LAMBDA_BISECTIONS`` precision before it competes (see
``_refine_funded_set``)."""
# Proven-regret tolerance. ``gap = dual_bound - lattice_reward(chosen)``
# bounds the reward this solve provably leaves on the table ($/day):
# weak duality makes the bound valid for ANY feasible allocation, and it
# is minimized over the water level (see ``_dual_bound``). Search effort
# (MILP seed, pair moves, extra seeds) is spent only while that proven
# gap exceeds ``_gap_tol(bound)`` — the larger of an absolute floor
# ($0.05/day ≈ $18/yr) and 0.1% of the bound. The gap is logged on every
# solve, so the switch point is auditable, never a market count.
# (_REFINE_POOL only bounds search breadth per round; the certificate
# itself is computed independently of it.)
_GAP_TOL_ABS_USD_DAY = 0.05
_GAP_TOL_REL = 0.001


def _gap_tol(bound: float) -> float:
    return max(_GAP_TOL_ABS_USD_DAY, _GAP_TOL_REL * max(0.0, bound))


def _topped_pairs(
    subset: list[dict[str, Any]], budget: float
) -> list[tuple[dict[str, Any], float]] | None:
    """Topped-up allocation for a market subset, or None if its lots bust."""
    if sum(float(m["c_min"]) for m in subset) > budget + 1e-9:
        return None
    return _top_up_funded([(m, float(m["c_min"])) for m in subset], float(budget))


def _dual_bound(a: _MarketArrays, budget: float) -> float:
    """Lagrangian dual bound on the lot-feasible optimum ($/day).

    For any ``lambda``, ``lambda*B + sum_i max(0, max_{c in [lot_i, c_max_i]}
    (R_i(c) - lambda*c))`` upper-bounds every feasible allocation's reward
    (weak duality; the semicontinuous choice is per-market separable and
    concave, so the inner max is the clipped water-level cap). The bound
    is minimized over lambda by bisection on the dual subgradient
    ``B - sum c_i(lambda)``. Unlike the barrier-free relaxation it prices
    the activation lots, so the residual gap to a chosen allocation is a
    tight proven bound on reward left on the table.
    """
    p_eff = a.P * a.stay + a.fill

    def semi_caps(lam: float) -> tuple[np.ndarray, float]:
        caps = _caps_at(a, lam).clip(a.c_min, a.c_max)
        gains = p_eff * a.alpha * caps / (a.D + a.alpha * caps) - lam * caps
        chosen = np.where(gains > 0.0, caps, 0.0)
        return chosen, float(lam * budget + np.maximum(gains, 0.0).sum())

    lam_lo, lam_hi = 0.0, _lambda_ceiling_at(a)
    best = min(semi_caps(lam_lo)[1], semi_caps(lam_hi)[1])
    for _ in range(_LAMBDA_BISECTIONS):
        mid = 0.5 * (lam_lo + lam_hi)
        chosen, bound = semi_caps(mid)
        best = min(best, bound)
        if float(chosen.sum()) > budget:
            lam_lo = mid
        else:
            lam_hi = mid
        if lam_hi - lam_lo <= _LAMBDA_REL_TOL * max(lam_hi, 1e-18):
            break
    return best


def _tier_dual_bound(a: _MarketArrays, markets: list[dict[str, Any]], budget: float) -> float | None:
    """Lagrangian dual bound over the joint (market, tightness, activation) set.

    Per market the inner max runs over the semicontinuous choice the
    primal actually faces once tightness is a decision: inactive (0),
    or any measured tier resting at ``[tier_lot, c_max]``. Weak duality
    bounds every feasible joint allocation regardless of the tier
    functions' non-concavity (a max of concave curves), and the inner
    max is exact: finite tiers, concave in capital within each tier.
    The dual ``g(lambda)`` is convex in ``lambda`` (a max of linear
    functions), minimized here by golden-section search. ``None`` when
    no candidate carries tiers (the fixed-tier bound already applies).
    Already-active slots rest at a fixed distance, so they enter as
    their single array row. The gap to the chosen allocation bounds
    everything the collapse + lot repair left on the table jointly
    over allocation, tightness, and market count.
    """
    rows_a: list[float] = []
    rows_alpha: list[float] = []
    rows_d: list[float] = []
    rows_lot: list[float] = []
    rows_cmax: list[float] = []
    seg_starts: list[int] = []
    any_tiers = False
    for i, m in enumerate(markets):
        p_i = float(a.P[i])
        d_i = float(a.D[i])
        cmax_i = min(float(a.c_max[i]), float(budget))
        tiers = None
        if float(m.get("existing_capital_usd") or 0.0) <= 0.0:
            cand = m.get("cand") if isinstance(m.get("cand"), dict) else None
            tiers = cand.get("tightness_tiers") if cand else None
        start = len(rows_a)
        added = False
        if tiers:
            any_tiers = True
            for t in tiers:
                a_k = p_i * float(t.get("stay_fraction") or 0.0) + float(
                    t.get("fill_flow_usd_per_day") or 0.0
                )
                alpha_k = float(t.get("alpha") or 0.0)
                lot_k = float(t.get("lot_capital_usd") or 0.0)
                if a_k <= 0.0 or alpha_k <= 0.0 or lot_k <= 0.0 or lot_k > cmax_i:
                    continue
                rows_a.append(a_k)
                rows_alpha.append(alpha_k)
                rows_d.append(d_i)
                rows_lot.append(lot_k)
                rows_cmax.append(cmax_i)
                added = True
        if not added:
            a_fixed = p_i * float(a.stay[i]) + float(a.fill[i])
            alpha_fixed = float(a.alpha[i])
            lot_fixed = float(a.c_min[i])
            if a_fixed > 0.0 and alpha_fixed > 0.0 and 0.0 < lot_fixed <= cmax_i:
                rows_a.append(a_fixed)
                rows_alpha.append(alpha_fixed)
                rows_d.append(d_i)
                rows_lot.append(lot_fixed)
                rows_cmax.append(cmax_i)
                added = True
        if added:
            seg_starts.append(start)
    if not any_tiers or not rows_a:
        return None

    big_a = np.asarray(rows_a, dtype=np.float64)
    big_alpha = np.asarray(rows_alpha, dtype=np.float64)
    big_d = np.asarray(rows_d, dtype=np.float64)
    big_lot = np.asarray(rows_lot, dtype=np.float64)
    big_cmax = np.asarray(rows_cmax, dtype=np.float64)
    starts = np.asarray(seg_starts, dtype=np.int64)

    def _g(lam: float) -> float:
        if lam <= 0.0:
            x = big_cmax.copy()
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                x = (np.sqrt(np.maximum(big_a * big_alpha * big_d / lam, 0.0)) - big_d) / big_alpha
            x = np.clip(x, big_lot, big_cmax)
        gains = big_a * big_alpha * x / (big_d + big_alpha * x) - lam * x
        seg_max = np.maximum.reduceat(gains, starts) if starts.size else gains[:0]
        return float(lam * budget + np.maximum(seg_max, 0.0).sum())

    ceiling = float(np.max(big_a * big_alpha / np.maximum(big_d, 1e-300)))
    lo, hi = 0.0, max(ceiling, 1e-300)
    best = min(_g(lo), _g(hi))
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c_pt = hi - inv_phi * (hi - lo)
    d_pt = lo + inv_phi * (hi - lo)
    f_c, f_d = _g(c_pt), _g(d_pt)
    for _ in range(80):
        best = min(best, f_c, f_d)
        if f_c < f_d:
            hi, d_pt, f_d = d_pt, c_pt, f_c
            c_pt = hi - inv_phi * (hi - lo)
            f_c = _g(c_pt)
        else:
            lo, c_pt, f_c = c_pt, d_pt, f_d
            d_pt = lo + inv_phi * (hi - lo)
            f_d = _g(d_pt)
        if hi - lo <= _LAMBDA_REL_TOL * max(hi, 1e-18):
            break
    return best


def _tier_model_value(
    a: _MarketArrays,
    markets: list[dict[str, Any]],
    pairs: list[tuple[dict[str, Any], float]],
) -> float:
    """Chosen allocation valued under the tier model (same basis as the tier dual).

    The production ``chosen`` reward prices the enriched measured fill
    side; comparing it against the tier dual bound mixes objectives
    (tier bound can sit below production chosen legitimately). The
    tier gap is therefore measured bound-vs-this-value: both sides
    price (P, D, tier alpha/stay/fill) identically, so the gap bounds
    exactly what collapse + repair left on the joint table.
    """
    index_by_id = {id(m): i for i, m in enumerate(markets)}
    total = 0.0
    for m, x in pairs:
        i = index_by_id.get(id(m))
        if i is None or x <= 0.0:
            continue
        cand = m.get("cand") if isinstance(m.get("cand"), dict) else None
        tiers = cand.get("tightness_tiers") if cand else None
        chosen_k = cand.get("tightness_k_ticks") if cand else None
        tier = None
        if tiers and float(m.get("existing_capital_usd") or 0.0) <= 0.0:
            if chosen_k is not None:
                tier = next(
                    (t for t in tiers if int(t.get("k_ticks", -1)) == int(chosen_k)), None
                )
            if tier is None:
                tick_v = float(cand.get("tick_size") or 0.0) if cand else 0.0
                off_v = float(cand.get("spread_offset_cents") or 0.0) if cand else 0.0
                if tick_v > 0.0:
                    k_ref = int(round(off_v / (tick_v * 100.0) - 0.5))
                    tier = next(
                        (t for t in tiers if int(t.get("k_ticks", -1)) == k_ref), None
                    )
        if tier is not None:
            a_k = float(a.P[i]) * float(tier.get("stay_fraction") or 0.0) + float(
                tier.get("fill_flow_usd_per_day") or 0.0
            )
            alpha_k = float(tier.get("alpha") or 0.0)
        else:
            a_k = float(a.P[i]) * float(a.stay[i]) + float(a.fill[i])
            alpha_k = float(a.alpha[i])
        denom = float(a.D[i]) + alpha_k * x
        if denom > 0.0 and alpha_k > 0.0:
            total += a_k * alpha_k * x / denom
    return total


def _topped_scored(
    subset: list[dict[str, Any]], budget: float
) -> tuple[list[tuple[dict[str, Any], float]], float] | None:
    """Topped-up pairs for a subset plus their exact lattice reward.

    One ``_market_arrays`` build serves both the top-up bisection and the
    vectorized lattice scoring (the hot path's per-trial cost).
    """
    if sum(float(m["c_min"]) for m in subset) > budget + 1e-9:
        return None
    arrays = _market_arrays(subset)
    lots = [(m, float(m["c_min"])) for m in subset]
    pairs = _top_up_funded(lots, float(budget), arrays)
    return pairs, _lattice_reward(pairs, float(budget), arrays)


def _topped_scored_idx(
    full: _MarketArrays,
    index: np.ndarray,
    subset: list[dict[str, Any]],
    budget: float,
) -> tuple[list[tuple[dict[str, Any], float]], float] | None:
    """Trial scoring via index-taken arrays (no per-trial dict rebuild)."""
    if float(full.c_min[index].sum()) > budget + 1e-9:
        return None
    arrays = _take(full, index)
    lots = [(m, float(m["c_min"])) for m in subset]
    pairs = _top_up_funded(lots, float(budget), arrays, _TRIAL_BISECTIONS)
    return pairs, _lattice_reward(pairs, float(budget), arrays)


def _trial_subsets(
    subset: list[dict[str, Any]], pool: list[dict[str, Any]], deep: bool
) -> Any:
    """Yield swap-neighbourhood subsets lazily, in first-improvement order.

    Drop-one/add-one and 1-for-1 swaps first; when ``deep`` (the proven
    dual gap exceeds tolerance), drop-two, 2-for-1 and 1-for-2 moves.
    Laziness matters: first-improvement search usually stops after a
    handful of trials, so the full neighbourhood — tens of thousands of
    subset copies at scale — is never materialized.
    """
    for index in range(len(subset)):
        rest = [m for j, m in enumerate(subset) if j != index]
        yield rest
        for cand in pool:
            yield [*rest, cand]
    for cand in pool:
        yield [*subset, cand]
    if deep:
        for i, j in itertools.combinations(range(len(subset)), 2):
            rest = [m for k, m in enumerate(subset) if k not in (i, j)]
            yield rest
            for cand in pool:
                yield [*rest, cand]
        for index in range(len(subset)):
            rest = [m for j, m in enumerate(subset) if j != index]
            for a, b in itertools.combinations(pool, 2):
                yield [*rest, a, b]

def _local_search_subset(
    markets: list[dict[str, Any]],
    seed: list[tuple[dict[str, Any], float]],
    budget: float,
    relaxed_value: float,
    evals: list[int],
) -> list[tuple[dict[str, Any], float]]:
    """First-improvement local search over funded-set swaps.

    Moves, in order: drop-one / add-one and 1-for-1 swaps; then, while the
    proven dual gap exceeds ``_gap_tol(bound)``, drop-two,
    2-for-1 and 1-for-2 swaps, which escape the single-swap local optima
    greedy falls into. Every trial is sized by the floored water level and scored
    by total lattice reward; a move is kept only on strict improvement.
    The candidate pool is the 24 unfunded markets whose marginal-at-lot
    beats the current water level (the minimum marginal across funded
    caps) — by concavity the only markets that could possibly improve the
    set. An empty pool certifies local optimality at any scale: at the
    continuous optimum every excluded market's marginal-at-lot is below
    the water level by construction, so refinement exits having spent no
    evaluations. ``evals`` is a shared mutable counter enforcing the
    global evaluation bound, the only size gate: effort, not regime.
    """
    funded = seed
    best = _lattice_reward(funded, budget)
    full_arrays = _market_arrays(markets)
    index_of = {id(m): i for i, m in enumerate(markets)}
    while evals[0] < _REFINE_MAX_EVALS:
        subset = [m for m, _cap in funded]
        if not funded:
            break
        funded_ids = {id(m) for m in subset}
        lam_cur = min(
            marginal_total_yield_concave(
                float(cap),
                m["P"],
                m["D"],
                m["alpha"],
                _fill_side_of(m)[0],
                float(m.get("fill_flow") or 0.0),
            )
            for m, cap in funded
        )
        pool = sorted(
            (
                m
                for m in markets
                if id(m) not in funded_ids and _marginal_at_lot(m) > lam_cur
            ),
            key=_marginal_at_lot,
            reverse=True,
        )[:_REFINE_POOL]
        if not pool:
            break
        deep = relaxed_value - best > _gap_tol(relaxed_value)
        improved = False
        for trial_subset in _trial_subsets(subset, pool, deep):
            if evals[0] >= _REFINE_MAX_EVALS:
                break
            idx = np.fromiter(
                (index_of[id(m)] for m in trial_subset),
                dtype=np.int64,
                count=len(trial_subset),
            )
            scored = _topped_scored_idx(full_arrays, idx, trial_subset, budget)
            if scored is None:
                continue
            evals[0] += 1
            trial, reward = scored
            if reward > best + 1e-9:
                funded = trial
                best = reward
                improved = True
                break
        if not improved:
            break
    return funded


def _milp_seed(
    markets: list[dict[str, Any]], budget: float, pool_n: int = 64
) -> list[tuple[dict[str, Any], float]] | None:
    """Globally-optimal activation set over a bounded pool, via MILP.

    The pool is the ``pool_n`` markets with the highest marginal-at-lot
    (an upper bound on their marginal at any larger size, by concavity).
    SCIP solves the binary-activation + secant-linearised reward MILP to
    proven optimality over that pool; the chosen set is then re-sized
    exactly by the floored water level. Any failure (no ortools, no
    convergence, infeasible) returns None and the local-search seeds
    stand alone. The pool bound affects only this seed's quality — the
    final allocation is chosen by exact lattice reward and certified
    against the dual bound regardless.
    """
    try:
        from polymarketbot.strategy.reward.milp import solve_milp
    except Exception:  # noqa: BLE001 - optional seed; local search stands alone
        return None
    pool = sorted(markets, key=_marginal_at_lot, reverse=True)[:pool_n]
    if not pool:
        return None
    try:
        pairs = solve_milp(pool, float(budget), 12, None)
    except Exception:  # noqa: BLE001 - optional seed; local search stands alone
        return None
    if not pairs:
        return None
    return _topped_pairs([m for m, _cap in pairs], float(budget))


def _refine_funded_set(
    markets: list[dict[str, Any]],
    seeds: list[list[tuple[dict[str, Any], float]]],
    budget: float,
    relaxed_value: float,
) -> list[tuple[dict[str, Any], float]]:
    """Best locally-optimal topped-up allocation over the given seeds.

    Greedy activation ranks by marginal yield *at the lot* (~$20), but the
    optimum is judged at final sizes after the residual top-up, where
    marginals have decayed at market-specific rates. Seeds are the greedy
    whole-lots allocation, (when present) the continuous allocation's
    market set re-sized by the floored water level, and the MILP's
    globally-optimal set over the top-64 pool (see ``_milp_seed``); each is
    swap-refined and the best exact lattice reward wins, so the MILP's
    linearisation error can never make the result worse. Every effort
    gate is the proven dual gap against ``relaxed_value``: the MILP
    seed is generated only while the best seed's gap exceeds
    ``_gap_tol(bound)``, seed processing stops once the incumbent
    is certified within tolerance, and the shared evaluation budget bounds
    total work. No market-count thresholds anywhere.
    """
    seeds = list(seeds)
    seed_gap = relaxed_value - max(
        (_lattice_reward(s, budget) for s in seeds if s), default=0.0
    )
    max_seed_len = max((len(s) for s in seeds), default=0)
    if seeds and seed_gap > _gap_tol(relaxed_value) and max_seed_len <= 256:
        pool_n = min(512, max(64, 2 * max_seed_len))
        milp_pairs = _milp_seed(markets, float(budget), pool_n)
        if milp_pairs:
            seeds.append(milp_pairs)
    evals = [0]
    best_pairs: list[tuple[dict[str, Any], float]] | None = None
    best_reward = float("-inf")
    for seed in sorted(seeds, key=len):
        if not seed:
            continue
        if best_pairs is not None and relaxed_value - best_reward <= _gap_tol(relaxed_value):
            break
        refined = _local_search_subset(markets, seed, budget, relaxed_value, evals)
        reward = _lattice_reward(refined, budget)
        if reward > best_reward:
            best_reward = reward
            best_pairs = refined
    if best_pairs:
        # Trial scoring used coarse bisection; re-top the winning subset at
        # full precision and keep whichever scores better exactly.
        exact = _top_up_funded(
            [(m, float(m["c_min"])) for m, _cap in best_pairs], float(budget)
        )
        if _lattice_reward(exact, budget) >= best_reward:
            best_pairs = exact
    return best_pairs if best_pairs is not None else (seeds[0] if seeds else [])


def _active_set_at(
    a: _MarketArrays, markets: list[dict[str, Any]], budget: float
) -> tuple[float, list[tuple[dict[str, Any], float]]]:
    """Exact KKT allocation with the activation lot as a barrier.

    Returns the shadow price ``lambda`` and the funded ``(market, capital)``
    pairs. In the mixed regime a market whose continuous cap is below its lot
    is refused (its marginal at the lot is already under the water level) and
    ``lambda`` is re-solved for the remainder. When **every** market is
    starved the budget is below the lots and no funded market can set
    ``lambda``; then the budget is spent on whole lots in marginal-at-lot
    order. That is what lets a $40 budget fund two 20-share units instead of
    funding nothing.
    """
    index = np.arange(len(markets))
    continuous: list[tuple[dict[str, Any], float]] = []
    lam = 0.0
    while index.size:
        sub = _take(a, index)
        lam, caps = _solve_lambda_at(sub, budget)
        starved = caps + 1e-9 < sub.c_min
        if starved.all():
            # No market can take its continuous cap: fall through to the
            # whole-lot comparison over the **full** universe, not this subset.
            break
        for pos in np.flatnonzero(~starved):
            continuous.append((markets[int(index[pos])], float(caps[pos])))
        index = index[starved]
    # The barrier's mixed allocation can still be worse than whole lots when
    # the budget sits between two lot counts; compare the lattice-achievable
    # rewards and take the better.
    lot_lam, lot_pairs = _fund_whole_lots(markets, budget)
    seeds = [lot_pairs]
    if continuous:
        seeds.append(continuous)
    relaxed = _dual_bound(a, float(budget))
    refined = _refine_funded_set(markets, seeds, float(budget), relaxed)
    refined_reward = _lattice_reward(refined, budget)
    cont_reward = _lattice_reward(continuous, budget)
    if refined_reward > cont_reward:
        lam_out, pairs_out, reward_out = lot_lam, refined, refined_reward
    else:
        lam_out, pairs_out, reward_out = lam, continuous, cont_reward
    gap = max(0.0, relaxed - reward_out)
    tier_relaxed = _tier_dual_bound(a, markets, float(budget))
    tier_tail = ""
    if tier_relaxed is not None:
        tier_chosen = _tier_model_value(a, markets, pairs_out)
        tier_gap = max(0.0, tier_relaxed - tier_chosen)
        tier_tail = (
            f" tier_dual=${tier_relaxed:,.2f}/day tier_chosen=${tier_chosen:,.2f}/day "
            f"tier_gap=${tier_gap:.4f}/day "
            f"({100.0 * tier_gap / tier_relaxed if tier_relaxed > 0 else 0.0:.3f}% of tier bound)"
        )
    log.info(
        f"[KKT CERT] dual_bound=${relaxed:,.2f}/day chosen=${reward_out:,.2f}/day "
        f"proven_gap=${gap:.4f}/day ({100.0 * gap / relaxed if relaxed > 0 else 0.0:.3f}% of bound)"
        f"{tier_tail} funded={len(pairs_out)}"
    )
    return lam_out, pairs_out


def _top_up_funded(
    funded: list[tuple[dict[str, Any], float]],
    budget: float,
    arrays: _MarketArrays | None = None,
    bisections: int = _LAMBDA_BISECTIONS,
) -> list[tuple[dict[str, Any], float]]:
    """Water-fill the post-lot residual over already-funded markets.

    Floors are the activation lots just bought; caps are each market's
    ``c_max``. The same closed-form ``c_i(lambda)`` as the continuous solve,
    bisected so total deployed equals ``budget`` unless every funded market
    is exhausted (at ``c_max`` or non-positive marginal), in which case the
    unplaceable remainder stays idle by construction. ``arrays`` (aligned
    with ``funded``) may be supplied by callers that already built them;
    ``bisections`` may be lowered for trial scoring (the winner is
    re-topped at full precision by the caller).
    """
    markets = [m for m, _cap in funded]
    if arrays is None:
        arrays = _market_arrays(markets)
    floors = arrays.c_min

    def caps_at(lam: float) -> np.ndarray:
        return np.maximum(_caps_at(arrays, lam), floors).clip(floors, arrays.c_max)

    total = float(budget)
    if float(caps_at(0.0).sum()) <= total + 1e-9:
        caps = caps_at(0.0)
    else:
        lam_lo, lam_hi = 0.0, _lambda_ceiling_at(arrays)
        for _ in range(bisections):
            mid = 0.5 * (lam_lo + lam_hi)
            if float(caps_at(mid).sum()) > total:
                lam_lo = mid
            else:
                lam_hi = mid
            if lam_hi - lam_lo <= _LAMBDA_REL_TOL * max(lam_hi, 1e-18):
                break
        caps = caps_at(lam_hi)
    return [(m, float(c)) for m, c in zip(markets, caps, strict=True)]


def _fund_whole_lots(
    markets: list[dict[str, Any]], budget: float
) -> tuple[float, list[tuple[dict[str, Any], float]]]:
    """Spend a below-lot budget on whole activation lots, best marginal first.

    Residual below the next activation lot is NOT stranded: it tops up the
    funded set by the same water level (floors at the lots just bought), so a
    $35 budget that clears one $19.61 lot deploys the other ~$15 into that
    market while its marginal yield is still positive. Capital stays idle
    only when every funded market is at ``c_max`` / non-positive marginal.
    """
    ranked = sorted(markets, key=_marginal_at_lot, reverse=True)
    funded: list[tuple[dict[str, Any], float]] = []
    remaining = float(budget)
    for market in ranked:
        lot = float(market["c_min"])
        if lot <= remaining + 1e-9:
            funded.append((market, lot))
            remaining -= lot
    if funded and remaining > 1e-9:
        funded = _top_up_funded(funded, float(budget))
    lam = _marginal_at_lot(funded[-1][0]) if funded else 0.0
    return lam, funded


def _reward_at(market: dict[str, Any], capital: float) -> float:
    """Total daily yield of ``capital`` in ``market`` (the concave reward term)."""
    p_eff = float(market["P"]) * _fill_side_of(market)[0] + float(
        market.get("fill_flow") or 0.0
    )
    alpha = float(market["alpha"])
    d = float(market["D"])
    c = max(0.0, float(capital))
    return p_eff * alpha * c / (d + alpha * c)


def _total_reward(pairs: list[tuple[dict[str, Any], float]]) -> float:
    return sum(_reward_at(market, cap) for market, cap in pairs)


def _lattice_reward(
    pairs: list[tuple[dict[str, Any], float]],
    budget: float,
    arrays: _MarketArrays | None = None,
) -> float:
    """Reward of the 0.01-share slices these caps actually buy.

    A tiny continuous cap still locks a whole lot, so an allocation whose
    quantized capital exceeds the budget is infeasible; return ``-inf``.
    Vectorized form of the per-market ``integer_slice_capital`` semantics:
    shares floored on the 0.01 grid (existing capital counted), raised to
    the measured lot, capital = shares x pair_sum - existing.
    """
    if not pairs:
        return 0.0
    if arrays is None:
        arrays = _market_arrays([m for m, _cap in pairs])
    caps = np.fromiter(
        (float(c) for _m, c in pairs), dtype=np.float64, count=len(pairs)
    )
    pair = arrays.pair_sum
    usable = pair > 0.0
    safe_pair = np.where(usable, pair, 1.0)
    shares = np.maximum(
        np.floor(
            (np.maximum(caps, 0.0) + arrays.existing) / safe_pair * 100.0 + 1e-6
        )
        / 100.0,
        arrays.lot_shares,
    )
    value = np.maximum(shares * pair - arrays.existing, 0.0)
    valid = usable & (shares > 0.0) & (value > 0.0)
    if float(value[valid].sum()) > budget + 1e-6:
        return float("-inf")
    p_eff = arrays.P * arrays.stay + arrays.fill
    reward = p_eff * arrays.alpha * value / (arrays.D + arrays.alpha * value)
    return float(reward[valid].sum())


def _spend_lattice_residual(
    slices: list[list[Any]], budget: float
) -> tuple[list[list[Any]], float]:
    """Give the flooring remainder to the highest-marginal notch that fits.

    Flooring onto the share grid frees less than one notch per funded market,
    but a whole-lot allocation can also strand a sub-lot residual; either way
    each slice absorbs notches repeatedly, best marginal first, while its
    marginal stays positive and under ``c_max``. Anything the notches cannot
    absorb stays undeployed rather than being pushed into a slice at a
    non-positive marginal.
    """
    remaining = budget - sum(float(entry[1]) for entry in slices)
    if remaining <= 0.0 or not slices:
        return slices, max(0.0, remaining)
    # Invariant: total absorption is at most one notch per slice (the most
    # flooring can free). A larger leftover is solver-intentional idle
    # (caps exhausted), never something to absorb notch-by-notch.
    absorb_cap = sum(
        SHARE_GRID * pair_capital_per_share(entry[0]) for entry in slices
    )
    absorbed = 0.0
    order = sorted(
        range(len(slices)),
        key=lambda index: marginal_total_yield_concave(
            float(slices[index][1]),
            slices[index][0]["P"],
            slices[index][0]["D"],
            slices[index][0]["alpha"],
            _fill_side_of(slices[index][0])[0],
            float(slices[index][0].get("fill_flow") or 0.0),
        ),
        reverse=True,
    )
    for index in order:
        market = slices[index][0]
        notch = SHARE_GRID * pair_capital_per_share(market)
        if notch <= 0.0:
            continue
        stay, _fill_yield = _fill_side_of(market)
        c_max = market.get("c_max")
        while notch <= remaining + 1e-9:
            capital = float(slices[index][1])
            if c_max is not None and capital + notch > float(c_max) + 1e-9:
                break
            if (
                marginal_total_yield_concave(
                    capital + notch,
                    market["P"],
                    market["D"],
                    market["alpha"],
                    stay,
                    float(market.get("fill_flow") or 0.0),
                )
                <= 0.0
            ):
                break
            value, shares = integer_slice_capital(market, capital + notch)
            if shares <= 0.0 or value <= 0.0:
                break
            spent = value - capital
            if spent <= 0.0:
                break
            if absorbed + spent > absorb_cap + 1e-9:
                break
            absorbed += spent
            slices[index] = [market, value, shares]
            remaining -= spent
            if remaining <= 1e-9:
                break
        if remaining <= 1e-9:
            break
    return slices, max(0.0, remaining)


def solve_water_filling(
    parsed_candidates: list[dict[str, Any]],
    bankroll_usd: float,
    usable_capital: float,
    cash_reserve: float,
    *,
    max_active_markets: int | None = None,
    trace: list[dict[str, Any]] | None = None,
) -> PortfolioAllocationResult:
    """Exact KKT water-filling for the separable concave allocation.

    This is the production solve: the marginal condition is inverted in closed
    form and solved by bisection, so a dollar lands where its marginal yield is
    highest instead of in a linearisation block. Every emitted slice is a
    quotable 0.01-share lot and the slices sum to at most ``usable_capital``.
    """
    budget = max(0.0, float(usable_capital))
    free, _refused = _viable_markets(parsed_candidates, budget)
    if max_active_markets is not None and 0 < int(max_active_markets) < len(free):
        # A cardinality cap is a selection, not a water level: the K markets
        # with the highest marginal yield at their activation lot are the ones
        # the optimum can carry, and lambda is then solved on that set.
        ranked = sorted(free, key=_marginal_at_lot, reverse=True)
        free = ranked[: int(max_active_markets)]

    arrays = _market_arrays(free)
    lam, pairs = _active_set_at(arrays, free, budget)
    if trace is not None:
        trace.append(
            {
                "budget": round(budget, 6),
                "free": len(free),
                "lambda": lam,
                "demand_at_lambda": _demand_at(arrays, lam),
                "funded_at_lambda": len(pairs),
            }
        )
    slices: list[list[Any]] = []
    for market, cap in pairs:
        value, shares = integer_slice_capital(market, cap)
        if shares <= 0.0 or value <= 0.0:
            continue
        slices.append([market, value, shares])
    slices, idle = _spend_lattice_residual(slices, budget)

    if not slices:
        return PortfolioAllocationResult(
            bankroll_usd=bankroll_usd,
            usable_capital=usable_capital,
            cash_reserve=cash_reserve,
            total_allocated=0.0,
            total_daily_payout=0.0,
            total_monthly_payout=0.0,
            portfolio_daily_roi_pct=0.0,
            portfolio_monthly_roi_pct=0.0,
            active_markets_count=0,
            allocations=[],
            solver_name="KKT_WATER_FILLING",
        )

    if idle > SHARE_GRID:
        # Sub-cent remainders are the grid's own quantisation, not idle
        # capital; anything above a share is capital no lot asked for.
        log.info(
            f"allocator: KKT left ${idle:.2f} of the ${budget:.2f} budget "
            "undeployed: no activation lot or share notch fits the remainder"
        )

    allocations: list[MarketAllocation] = []
    total_allocated = 0.0
    total_payout = 0.0
    for market, value, shares in slices:
        # The exact slice capital is the binding quantity and it never exceeds
        # the budget; the statement carries it at the cent the slot cap is
        # quoted in, rounded to the nearest so a slice is never reported below
        # the notional it rests.
        cap = round(float(value), 2)
        if cap <= 0.0:
            continue
        priced = allocation_for_capital(market, cap)
        if priced is None:
            continue
        allocation, payout = priced
        allocation.quote_size = float(shares)
        allocations.append(allocation)
        total_allocated += cap
        total_payout += payout

    allocations.sort(key=lambda a: a.expected_total_yield_usd_per_day, reverse=True)
    daily_roi = (total_payout / total_allocated) * 100.0 if total_allocated > 0 else 0.0
    return PortfolioAllocationResult(
        bankroll_usd=round(bankroll_usd, 2),
        usable_capital=round(usable_capital, 2),
        cash_reserve=round(cash_reserve, 2),
        total_allocated=round(total_allocated, 2),
        total_daily_payout=round(total_payout, 2),
        total_monthly_payout=round(total_payout * 30.0, 2),
        portfolio_daily_roi_pct=round(daily_roi, 2),
        portfolio_monthly_roi_pct=round(daily_roi * 30.0, 2),
        active_markets_count=len(allocations),
        allocations=allocations,
        solver_name="KKT_WATER_FILLING",
        shadow_yield_floor_usd_per_usd_per_day=lam,
    )


def _marginal_at_lot(market: dict[str, Any]) -> float:
    stay, _fill_yield = _fill_side_of(market)
    return marginal_total_yield_concave(
        float(market["c_min"]),
        market["P"],
        market["D"],
        market["alpha"],
        stay,
        float(market.get("fill_flow") or 0.0),
    )


def _viable_markets(
    parsed_candidates: list[dict[str, Any]], budget: float
) -> tuple[list[dict[str, Any]], int]:
    """The markets that can pay for their own activation at this budget.

    A market is funded only when its activation lot both pays for itself and
    earns a **positive marginal yield at the lot**: a slice whose next dollar
    loses money is past its own optimum, and giving it capital would buy
    negative expected value. The scanner no longer drops such candidates
    beforehand, so the refusal belongs here - with the count stated once.

    The fill term makes the distinction reachable: a book whose measured
    markout exceeds its spread can have a positive accrual and still lose
    money on every fill.
    """
    if not parsed_candidates:
        return [], 0
    a = _market_arrays(parsed_candidates)
    c = a.c_min
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = a.D + a.alpha * c
        p_eff = a.P * a.stay + a.fill
        at_lot = p_eff * a.alpha * a.D / (denom * denom)
        at_zero = p_eff * a.alpha / a.D
        total_at_lot = p_eff * a.alpha * c / denom
    entry = np.fromiter(
        (float(m.get("amortized_entry_cost_usd") or 0.0) for m in parsed_candidates),
        dtype=np.float64,
        count=len(parsed_candidates),
    )
    marginal = np.where(c > 0.0, at_lot, at_zero)
    base = (c <= budget) & (a.P > 0.0) & (a.D > 0.0) & (a.alpha > 0.0)
    positive = base & (marginal > 0.0)
    # Venue floor: a market whose calibrated REWARD payout at its
    # largest admissible slice (full budget, own c_max) cannot reach
    # the $1/day minimum settles nothing at rollover, however positive
    # its marginal. The floor applies to rewards paid, so fill PnL is
    # excluded here (mixing it in let a $1/day-pool market clear the
    # floor on modelled spread capture and settle $0 live).
    cap_budget = np.minimum(float(budget), a.c_max)
    with np.errstate(divide="ignore", invalid="ignore"):
        cap_denom = a.D + a.alpha * cap_budget
        cap_payout = np.where(
            cap_denom > 0.0,
            (a.P * a.stay) * a.alpha * cap_budget / np.where(cap_denom > 0.0, cap_denom, 1.0),
            0.0,
        )
    clears_floor = cap_payout >= VENUE_MIN_DAILY_PAYOUT_USD
    # A zero activation lot is an incremental slice above existing capital:
    # the scalar path admitted it on its marginal alone, without the lot-level
    # total-yield test (its total is zero by construction).
    viable_mask = np.where(
        c <= 0.0, positive, positive & ((total_at_lot - entry) > 0.0)
    ) & clears_floor
    non_positive_marginal = int((base & (marginal <= 0.0)).sum())
    viable = [m for m, keep in zip(parsed_candidates, viable_mask) if keep]
    if non_positive_marginal:
        log.info(
            f"allocator: refused {non_positive_marginal}/"
            f"{len(parsed_candidates)} candidate(s) whose marginal total yield at "
            "their activation lot is not positive (the measured fill side exceeds "
            "the accrual there); no slice is funded at a negative expected value"
        )
    floor_refused = int((base & positive & ~clears_floor).sum())
    if floor_refused:
        log.info(
            f"allocator: refused {floor_refused} candidate(s) whose calibrated "
            f"payout at full budget cannot clear the venue "
            f"${VENUE_MIN_DAILY_PAYOUT_USD:.2f}/day minimum; the venue settles "
            "nothing below the floor at rollover"
        )
    return viable, non_positive_marginal
