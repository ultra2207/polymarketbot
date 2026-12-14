"""Joint (market x tightness x activation) allocation — the production KKT allocator solve.

The single coupling constraint (the budget) makes the dual
one-dimensional, so the joint allocation is solved by Lagrangian/KKT
decomposition — per-market best responses at the dual-optimal lambda,
made budget-feasible, then exactly polished and locally improved
(additions, tier switches, activation swaps) — instead of MILP
branch-and-bound over tens of thousands of binaries, whose builds and
proofs dominated every allocation pass (measured 2026-12-13). Binaries
in the old model chose activation and tightness tier jointly; so
market count, capital, and quote distance are decided in one solve
against the same objective the venue pays: per-book calibrated pool,
per-book competing denominator, quadratic score in distance, and the
measured fill side per tier (cohort distance response x intensity
posterior, see :mod:`polymarketbot.strategy.reward.tightness`).

Certificate, logged every solve: the tier Lagrangian dual bound
on the exact concave model
(``g(lambda) = lambda*B + sum_i max(0, max_k gains_ik(lambda))``,
minimized over lambda by golden-section search — weak duality makes
it valid for every feasible joint allocation, lots and tier choice
included). ``tier_gap`` is that bound minus the chosen allocation
valued under the same tier model: the proven regret of the returned
book against the joint optimum of the modeled problem.
"""

from __future__ import annotations

import math
import time
from typing import Any, NamedTuple

import numpy as np

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.marginal import (
    VENUE_MIN_DAILY_PAYOUT_USD,
    _fill_side_of,
)

log = get_logger("rewards_allocator")

#: Cids already warned as chosen on accrual-only pricing (once per process).
_ACCRUAL_ONLY_WARNED: set[str] = set()


class KktSolution(NamedTuple):
    pairs: list[tuple[dict[str, Any], float, dict[str, Any] | None]]
    pwl_objective: float
    best_bound: float | None
    lam: float
    tier_bound: float
    tier_chosen: float


# Backwards-compatible alias (the MILP-era name external callers used).
MilpSolution = KktSolution


def _market_options(
    market: dict[str, Any], usable: float, diag: dict[str, int] | None = None
) -> list[dict[str, Any]]:
    """Per-market KKT options: measured tiers, else the parsed point as one option.

    ``diag`` (when given) counts why markets produced no option, so a
    zero-feasible solve names its cause instead of failing silently
    (measured 2026-12-13: 3,439 parsed candidates, funded=0, no reason).
    """

    def _skip(reason: str) -> None:
        if diag is not None:
            diag[reason] = diag.get(reason, 0) + 1

    pool = float(market["P"])
    denom = float(market["D"])
    if denom <= 0.0:
        # Pricing (evaluate_market_payout) treats a non-positive competing
        # score as unmeasured and returns None, so a D=0 option the solver
        # valued at the whole pool would be dropped at conversion — the
        # silent empty-primary failure measured 2026-12-13. Prune here.
        _skip("nonpositive_denom")
        return []
    cmax = min(float(usable), float(market.get("c_max") or usable))
    cand = market.get("cand") if isinstance(market.get("cand"), dict) else {}
    tiers = cand.get("tightness_tiers") if float(market.get("existing_capital_usd") or 0.0) <= 0.0 else None
    opts: list[dict[str, Any]] = []
    if tiers:
        lot_shares = float(market.get("lot_shares") or 0.0)
        for t in tiers:
            pair_cost = float(t.get("pair_cost") or 0.0)
            lot = max(float(t.get("lot_capital_usd") or 0.0), lot_shares * pair_cost)
            stay = float(t.get("stay_fraction") or 0.0)
            a_k = pool * stay + float(t.get("fill_flow_usd_per_day") or 0.0)
            alpha_k = float(t.get("alpha") or 0.0)
            if a_k <= 0.0 or alpha_k <= 0.0:
                _skip("tier_nonpositive_value")
                continue
            if lot <= 0.0 or lot > cmax:
                _skip("tier_lot_above_cmax")
                continue
            opts.append(
                {"A": a_k, "alpha": alpha_k, "lot": lot, "cmax": cmax, "D": denom,
                 "P": pool, "stay": stay, "tier": t}
            )
    if not opts:
        stay, _fy = _fill_side_of(market)
        a_fixed = pool * float(stay) + float(market.get("fill_flow") or 0.0)
        lot = float(market["c_min"])
        alpha = float(market["alpha"])
        if a_fixed <= 0.0:
            _skip("fallback_nonpositive_value")
        elif alpha <= 0.0:
            _skip("fallback_nonpositive_alpha")
        elif not (0.0 < lot <= cmax):
            _skip("fallback_lot_above_cmax")
        else:
            opts.append(
                {"A": a_fixed, "alpha": alpha, "lot": lot, "cmax": cmax, "D": denom,
                 "P": pool, "stay": float(stay), "tier": None}
            )
    if len(opts) > 1:
        # Exact tier-dominance prune (inside the optimizer, economic proof):
        # value A*alpha*x/(D+alpha*x) and reward R0*alpha*x/(D+alpha*x)
        # cross-multiply to linear forms in x, so tier a dominates b at
        # every capital iff A_a>=A_b, A_a*alpha_a>=A_b*alpha_b, and the same
        # pair for R0=P*stay, with lot_a<=lot_b widening the feasible range.
        # Measured 2026-12-13: 27k tier options made SCIP time out with a
        # trivial incumbent; dominated tiers are dead model weight, not
        # universe shrinkage.
        def _dominates(a: dict[str, Any], b: dict[str, Any]) -> bool:
            # Exact range dominance: value/reward differences cross-multiply
            # to forms linear in x, so checking both endpoints of b's
            # feasible range [lot_b, cmax] decides dominance there (weaker
            # and sharper than the all-x>=0 conditions).
            if a["lot"] > b["lot"]:
                return False
            _dem = a["D"]

            def _lin(c1coef: float, al1: float, c2coef: float, al2: float) -> tuple[float, float]:
                # numerator diff = _dem*(c1*al1 - c2*al2) + x*al1*al2*(c1-c2)
                return (
                    _dem * (c1coef * al1 - c2coef * al2),
                    al1 * al2 * (c1coef - c2coef),
                )

            _strict = a["lot"] < b["lot"]
            for _ca, _cb in (
                (a["A"], b["A"]),
                (a["P"] * a["stay"], b["P"] * b["stay"]),
            ):
                _c0, _c1 = _lin(_ca, a["alpha"], _cb, b["alpha"])
                if _c0 + _c1 * b["lot"] < 0.0 or _c0 + _c1 * a["cmax"] < 0.0:
                    return False
                if _c0 + _c1 * b["lot"] > 0.0 or _c0 + _c1 * a["cmax"] > 0.0:
                    _strict = True
            return _strict

        kept = [
            o
            for i, o in enumerate(opts)
            if not any(_dominates(p, o) for j, p in enumerate(opts) if j != i)
        ]
        if diag is not None and len(kept) < len(opts):
            diag["tier_dominated_pruned"] = (
                diag.get("tier_dominated_pruned", 0) + (len(opts) - len(kept))
            )
        opts = kept
    return opts


def _opt_value(opt: dict[str, Any], x: float) -> float:
    denom = opt["D"] + opt["alpha"] * x
    return opt["A"] * opt["alpha"] * x / denom if denom > 0.0 and x > 0.0 else 0.0


def _opt_reward(opt: dict[str, Any], x: float) -> float:
    denom = opt["D"] + opt["alpha"] * x
    return opt["P"] * opt["stay"] * opt["alpha"] * x / denom if denom > 0.0 and x > 0.0 else 0.0



def _flatten_options(
    per_market: list[list[dict[str, Any]]], entry_costs: list[float]
) -> dict[str, Any]:
    """Flatten per-market tier options into NumPy arrays for best responses.

    ``lo`` folds the lot and the analytic payout-floor capital into one
    semi-continuous lower bound (reward is increasing in x, so the floor
    is exactly x >= x_floor). ``valid`` marks options that can clear the
    floor at cmax at all.
    """
    a_l: list[float] = []
    alpha_l: list[float] = []
    d_l: list[float] = []
    r0_l: list[float] = []
    lot_l: list[float] = []
    cmax_l: list[float] = []
    entry_l: list[float] = []
    flat_ris: list[int] = []
    flat_ois: list[int] = []
    seg_ris: list[int] = []
    starts: list[int] = []
    groups: dict[int, list[int]] = {}
    idx = 0
    for ri, opts in enumerate(per_market):
        if not opts:
            continue
        starts.append(idx)
        seg_ris.append(ri)
        groups[ri] = []
        for oi, o in enumerate(opts):
            a_l.append(float(o["A"]))
            alpha_l.append(float(o["alpha"]))
            d_l.append(float(o["D"]))
            r0_l.append(float(o["P"]) * float(o["stay"]))
            lot_l.append(float(o["lot"]))
            cmax_l.append(float(o["cmax"]))
            entry_l.append(float(entry_costs[ri]))
            flat_ris.append(ri)
            flat_ois.append(oi)
            groups[ri].append(idx)
            idx += 1

    def _arr(vals: list[float]) -> np.ndarray:
        return np.asarray(vals, dtype=float)

    alpha = _arr(alpha_l)
    r0 = _arr(r0_l)
    denom_floor = alpha * (r0 - VENUE_MIN_DAILY_PAYOUT_USD)
    xf = np.where(
        denom_floor > 0.0,
        VENUE_MIN_DAILY_PAYOUT_USD
        * _arr(d_l)
        / np.where(denom_floor > 0.0, denom_floor, 1.0),
        _arr(lot_l),
    )
    lo = np.minimum(np.maximum(_arr(lot_l), xf), _arr(cmax_l))
    cmax = _arr(cmax_l)
    d = _arr(d_l)
    denom_cmax = d + alpha * cmax
    reward_cmax = np.where(
        denom_cmax > 0.0, r0 * alpha * cmax / np.where(denom_cmax > 0.0, denom_cmax, 1.0), 0.0
    )
    counts = np.diff(np.asarray(starts + [idx], dtype=int)) if starts else np.zeros(0, dtype=int)
    return {
        "A": _arr(a_l),
        "alpha": alpha,
        "D": d,
        "R0": r0,
        "lo": lo,
        "cmax": cmax,
        "entry": _arr(entry_l),
        "valid": reward_cmax >= VENUE_MIN_DAILY_PAYOUT_USD,
        "flat_ris": np.asarray(flat_ris, dtype=int),
        "flat_ois": np.asarray(flat_ois, dtype=int),
        "seg_ris": seg_ris,
        "starts": np.asarray(starts, dtype=int),
        "seg_id": np.repeat(np.arange(len(starts), dtype=int), counts) if starts else np.zeros(0, dtype=int),
        "groups": groups,
    }


def _value_arr(arr: dict[str, Any], x: np.ndarray) -> np.ndarray:
    denom = arr["D"] + arr["alpha"] * x
    return np.where(
        denom > 0.0,
        arr["A"] * arr["alpha"] * x / np.where(denom > 0.0, denom, 1.0),
        0.0,
    )


def _best_x(arr: dict[str, Any], lam: float) -> np.ndarray:
    """Per-option capital maximising f(x) - lam*x over [lo, cmax]."""
    if lam <= 0.0:
        return arr["cmax"].copy()
    x_hat = (
        np.sqrt(np.maximum(arr["A"] * arr["alpha"] * arr["D"] / lam, 0.0)) - arr["D"]
    ) / arr["alpha"]
    return np.clip(x_hat, arr["lo"], arr["cmax"])


def _seg_best(arr: dict[str, Any], gain: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(per-segment max gain, flat argmax index per segment)."""
    if len(arr["starts"]) == 0:
        return np.zeros(0), np.zeros(0, dtype=int)
    seg_max = np.maximum.reduceat(gain, arr["starts"])
    cand = np.flatnonzero(gain >= seg_max[arr["seg_id"]] - 1e-12)
    chosen = np.full(len(arr["starts"]), -1, dtype=int)
    np.minimum.at(chosen, arr["seg_id"][cand], cand)
    return seg_max, chosen


def tier_dual_bound_parsed(
    parsed: list[dict[str, Any]],
    usable: float,
    *,
    per_market: list[list[dict[str, Any]]] | None = None,
    entry_costs: list[float] | None = None,
) -> tuple[float, float]:
    """(exact-concave dual bound, argmin lambda) over the joint tier/lot set.

    ``per_market``/``entry_costs`` let the caller pass the options it just
    built instead of re-deriving them. The dual function is convex in
    lambda (a max of linear functions plus lam*B), so golden-section
    search on the vectorised best responses finds its minimum.
    """
    if per_market is None:
        per_market = [_market_options(m, usable) for m in parsed]
    if entry_costs is None:
        entry_costs = [
            float(m.get("amortized_entry_cost_usd") or 0.0) for m in parsed
        ]
    arr = _flatten_options(per_market, entry_costs)
    if len(arr["starts"]) == 0:
        return 0.0, 0.0
    valid = arr["valid"]

    def _g(lam: float) -> float:
        x = _best_x(arr, lam)
        gain = _value_arr(arr, x) - arr["entry"] - lam * x
        gain = np.where(valid, gain, -np.inf)
        seg_max, _chosen = _seg_best(arr, gain)
        return float(lam * usable + np.sum(np.maximum(seg_max, 0.0)))

    mask = (arr["D"] > 1e-12) & valid
    if not np.any(mask):
        return _g(0.0), 0.0
    lo_l, hi_l = 0.0, float(np.max(arr["A"][mask] * arr["alpha"][mask] / arr["D"][mask]))
    if hi_l <= 0.0:
        return _g(0.0), 0.0
    best = min(_g(lo_l), _g(hi_l))
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    c_pt = hi_l - inv_phi * (hi_l - lo_l)
    d_pt = lo_l + inv_phi * (hi_l - lo_l)
    f_c, f_d = _g(c_pt), _g(d_pt)
    for _ in range(80):
        best = min(best, f_c, f_d)
        if f_c < f_d:
            hi_l, d_pt, f_d = d_pt, c_pt, f_c
            c_pt = hi_l - inv_phi * (hi_l - lo_l)
            f_c = _g(c_pt)
        else:
            lo_l, c_pt, f_c = c_pt, d_pt, f_d
            d_pt = lo_l + inv_phi * (hi_l - lo_l)
            f_d = _g(d_pt)
        if hi_l - lo_l <= 1e-12 * max(hi_l, 1e-18):
            break
    return best, 0.5 * (lo_l + hi_l)


def solve_kkt_joint(
    parsed_candidates: list[dict[str, Any]],
    usable_capital: float,
    max_active_markets: int | None = None,
    *,
    num_segments: int = 10,
    time_limit_ms: int = 60_000,
) -> KktSolution | None:
    """Joint allocation by Lagrangian/KKT decomposition (not branch-and-bound).

    The problem has a single coupling constraint (the budget) over
    separable concave per-market curves, so its dual is one-dimensional
    and certifies the optimum via the tier dual bound at the dual-optimal
    lambda. The primal is built by marginal greedy (activate the best
    net-density lot or expand the best marginal tranche, chunked), then
    improved exactly by (a) KKT polish over the active set, (b)
    best-additions from idle capital, (c) tier switches at current
    capital, and (d) whole-activation swaps — every accepted move is a
    strictly improving feasible allocation under the exact curves, so the
    sequence is monotone. The tier dual bound certifies the remaining
    regret. ``num_segments``/``time_limit_ms`` are accepted for call-site
    compatibility; the algorithm is deterministic and bounded (fixed
    iteration caps), measured at production scale in well under a second.
    """
    del num_segments, time_limit_ms
    _pass_t0 = time.perf_counter()
    usable = float(usable_capital)
    _option_diag: dict[str, int] = {}
    per_market = [
        _market_options(m, usable, _option_diag) for m in parsed_candidates
    ]
    entry_costs = [
        float(m.get("amortized_entry_cost_usd") or 0.0) for m in parsed_candidates
    ]
    # Exact never-feasible prune (inside the optimizer, economic proof):
    # value and reward increase in x for every option (A, alpha > 0), so an
    # option missing the payout floor at cmax, or not covering its entry
    # cost at cmax, is in no feasible improving solution.
    _never_feasible = 0
    _kept_market: list[list[dict[str, Any]]] = []
    for _ri, _opts in enumerate(per_market):
        _kept: list[dict[str, Any]] = []
        for _o in _opts:
            if (
                _opt_reward(_o, _o["cmax"]) < VENUE_MIN_DAILY_PAYOUT_USD
                or _opt_value(_o, _o["cmax"]) - entry_costs[_ri] <= 0.0
            ):
                _never_feasible += 1
                continue
            _kept.append(_o)
        _kept_market.append(_kept)
    if _never_feasible:
        per_market = _kept_market
        _option_diag["never_feasible_pruned"] = (
            _option_diag.get("never_feasible_pruned", 0) + _never_feasible
        )
    if not parsed_candidates or not any(per_market):
        log.warning(
            f"allocator: zero feasible options across {len(parsed_candidates)} "
            f"parsed markets: {_option_diag}"
        )
        return KktSolution(
            pairs=[], pwl_objective=0.0, best_bound=0.0, lam=0.0,
            tier_bound=0.0, tier_chosen=0.0,
        )

    arr = _flatten_options(per_market, entry_costs)
    tier_bound, lam_star = tier_dual_bound_parsed(
        parsed_candidates, usable, per_market=per_market, entry_costs=entry_costs
    )
    _t_dual = time.perf_counter()

    # Primal construction by marginal greedy. (Recovering the primal from
    # the lambda best responses instead was measured broken: raising lambda
    # until the budget fits drops whole markets, and the KKT polish then
    # pours the entire budget into the survivors — $190 chosen vs a $476
    # dual bound on a 3,400-market synthetic. Greedy tranche allocation
    # diversifies by construction; polish/swaps below refine it exactly.)
    # Internal chosen-set representation: [market_idx, tier_idx, capital].
    _net_lo = _value_arr(arr, arr["lo"]) - arr["entry"]
    _act_density = np.where(
        arr["valid"] & (_net_lo > 0.0) & (arr["lo"] > 0.0),
        _net_lo / np.where(arr["lo"] > 0.0, arr["lo"], 1.0),
        -np.inf,
    )
    _seg_of_ri = {ri: pos for pos, ri in enumerate(arr["seg_ris"])}
    chosen: list[list[float]] = []
    _active_ris: set[int] = set()
    _remaining = usable
    for _step in range(10_000):
        if _remaining <= 1e-9:
            break
        _act_flat, _act_best = -1, -math.inf
        if max_active_markets is None or max_active_markets <= 0 or len(chosen) < int(max_active_markets):
            _inactive_seg = np.ones(len(arr["starts"]), dtype=bool)
            for _ari in _active_ris:
                _inactive_seg[_seg_of_ri[_ari]] = False
            _score = np.where(
                _inactive_seg[arr["seg_id"]] & (arr["lo"] <= _remaining),
                _act_density,
                -np.inf,
            )
            if len(_score):
                _act_flat = int(np.argmax(_score))
                _act_best = float(_score[_act_flat])
        _chunk = min(_remaining, max(1.0, _remaining / 100.0))
        _exp_best, _exp_pos, _exp_take = -math.inf, -1, 0.0
        for _pos, _it in enumerate(chosen):
            _o = per_market[int(_it[0])][int(_it[1])]
            _x = float(_it[2])
            _room = float(_o["cmax"]) - _x
            if _room <= 1e-12:
                continue
            _take = min(_chunk, _room, _remaining)
            if _take <= 0.0:
                continue
            _dens = (_opt_value(_o, _x + _take) - _opt_value(_o, _x)) / _take
            if _dens > _exp_best:
                _exp_best, _exp_pos, _exp_take = _dens, _pos, _take
        if not math.isfinite(_act_best) and _exp_pos < 0:
            break
        if _act_best >= _exp_best:
            _ri = int(arr["flat_ris"][_act_flat])
            _lo_flat = float(arr["lo"][_act_flat])
            chosen.append(
                [float(_ri), float(arr["flat_ois"][_act_flat]), _lo_flat]
            )
            _active_ris.add(_ri)
            _remaining -= _lo_flat
        else:
            chosen[_exp_pos][2] = float(chosen[_exp_pos][2]) + _exp_take
            _remaining -= _exp_take

    def _net_of(item: list[float]) -> float:
        ri, oi, x = int(item[0]), int(item[1]), float(item[2])
        return _opt_value(per_market[ri][oi], x) - entry_costs[ri]

    def _polish(items: list[list[float]]) -> list[list[float]]:
        if not items:
            return items
        los: list[float] = []
        for ri_f, oi_f, _x0 in items:
            o = per_market[int(ri_f)][int(oi_f)]
            r0 = float(o["P"]) * float(o["stay"])
            al = float(o["alpha"])
            if r0 <= VENUE_MIN_DAILY_PAYOUT_USD or al <= 0.0 or float(o["A"]) <= 0.0:
                return items
            xf = VENUE_MIN_DAILY_PAYOUT_USD * float(o["D"]) / (
                al * (r0 - VENUE_MIN_DAILY_PAYOUT_USD)
            )
            lo_i = max(float(o["lot"]), xf)
            if lo_i > float(o["cmax"]):
                return items
            los.append(lo_i)
        if sum(los) > usable + 1e-9:
            return items

        def _x_at(lam: float, o: dict[str, Any], lo_i: float) -> float:
            if lam <= 0.0:
                return float(o["cmax"])
            xv = (math.sqrt(max(float(o["A"]) * float(o["alpha"]) * float(o["D"]) / lam, 0.0)) - float(o["D"])) / float(o["alpha"])
            return min(max(xv, lo_i), float(o["cmax"]))

        hi_lam = max(
            float(per_market[int(r)][int(o_i)]["A"]) * float(per_market[int(r)][int(o_i)]["alpha"]) * float(per_market[int(r)][int(o_i)]["D"])
            / (float(per_market[int(r)][int(o_i)]["D"]) + float(per_market[int(r)][int(o_i)]["alpha"]) * lo_i) ** 2
            for (r, o_i, _x0), lo_i in zip(items, los)
        )
        lo_lam = 0.0
        for _ in range(80):
            mid = 0.5 * (lo_lam + hi_lam)
            tot = sum(
                _x_at(mid, per_market[int(r)][int(o_i)], lo_i)
                for (r, o_i, _x0), lo_i in zip(items, los)
            )
            if tot > usable:
                lo_lam = mid
            else:
                hi_lam = mid
        lam_s = 0.5 * (lo_lam + hi_lam)
        polished = [
            [r, o_i, _x_at(lam_s, per_market[int(r)][int(o_i)], lo_i)]
            for (r, o_i, _x0), lo_i in zip(items, los)
        ]
        if sum(_net_of(it) for it in polished) >= sum(_net_of(it) for it in items) - 1e-9:
            return polished
        return items

    if max_active_markets is not None and max_active_markets > 0:
        while len(chosen) > int(max_active_markets):
            densities = [
                (_net_of(it) / it[2]) if it[2] > 0 else -math.inf for it in chosen
            ]
            chosen.pop(int(np.argmin(densities)))

    chosen = _polish(chosen)

    def _active_seg_mask() -> np.ndarray:
        mask = np.zeros(len(arr["starts"]), dtype=bool)
        seg_of_ri = {ri: pos for pos, ri in enumerate(arr["seg_ris"])}
        for it in chosen:
            pos = seg_of_ri.get(int(it[0]))
            if pos is not None:
                mask[pos] = True
        return mask

    # Best additions from idle capital.
    for _add_round in range(len(arr["starts"]) + 1):
        idle = usable - sum(it[2] for it in chosen)
        if idle <= 1e-9:
            break
        if max_active_markets is not None and max_active_markets > 0 and len(chosen) >= int(max_active_markets):
            break
        xc = np.minimum(arr["cmax"], idle)
        net = _value_arr(arr, xc) - arr["entry"]
        inactive = ~_active_seg_mask()[arr["seg_id"]]
        score = np.where(arr["valid"] & inactive & (arr["lo"] <= xc) & (net > 0.0), net, -np.inf)
        flat = int(np.argmax(score))
        if not np.isfinite(score[flat]):
            break
        chosen.append(
            [float(arr["flat_ris"][flat]), float(arr["flat_ois"][flat]), float(xc[flat])]
        )
        chosen = _polish(chosen)

    # Tier switches at current capital (entry cost is per-market: cancels).
    for _round in range(20):
        changed = False
        for pos, it in enumerate(chosen):
            ri, oi, x = int(it[0]), int(it[1]), float(it[2])
            cur = _opt_value(per_market[ri][oi], x)
            best_gain, best_oi = 1e-9, oi
            for gj in arr["groups"].get(ri, []):
                oi2 = int(arr["flat_ois"][gj])
                if oi2 == oi or not (arr["lo"][gj] <= x <= arr["cmax"][gj]):
                    continue
                denom = arr["D"][gj] + arr["alpha"][gj] * x
                if denom <= 0.0:
                    continue
                gain = arr["A"][gj] * arr["alpha"][gj] * x / denom - cur
                if gain > best_gain:
                    best_gain, best_oi = float(gain), oi2
            if best_oi != oi:
                chosen[pos][1] = float(best_oi)
                changed = True
        if not changed:
            break
        chosen = _polish(chosen)

    # Whole-activation swaps: drop the weakest-density active market to
    # fund the best inactive one. Screened on an exactly feasible
    # allocation, then polished; objective strictly increases per swap.
    for _swap_round in range(50):
        if not chosen:
            break
        idle = usable - sum(it[2] for it in chosen)
        densities = [
            (_net_of(it) / it[2]) if it[2] > 0 else -math.inf for it in chosen
        ]
        wi = int(np.argmin(densities))
        w_ri, _w_oi, w_x = int(chosen[wi][0]), int(chosen[wi][1]), float(chosen[wi][2])
        w_net = _net_of(chosen[wi])
        freed = w_x + max(idle, 0.0)
        xc = np.minimum(arr["cmax"], freed)
        net = _value_arr(arr, xc) - arr["entry"]
        inactive = ~_active_seg_mask()[arr["seg_id"]]
        delta = net - w_net
        score = np.where(arr["valid"] & inactive & (arr["lo"] <= xc), delta, -np.inf)
        flat = int(np.argmax(score))
        if not np.isfinite(score[flat]) or score[flat] <= 1e-9:
            break
        chosen[wi] = [
            float(arr["flat_ris"][flat]),
            float(arr["flat_ois"][flat]),
            float(xc[flat]),
        ]
        chosen = _polish(chosen)

    chosen = _polish(chosen)
    pairs: list[tuple[dict[str, Any], float, dict[str, Any] | None]] = []
    tier_chosen = 0.0
    for ri_f, oi_f, x in chosen:
        ri, oi = int(ri_f), int(oi_f)
        o = per_market[ri][oi]
        tier_chosen += _opt_value(o, float(x)) - entry_costs[ri]
        # Accrual-only selection warning: a fallback option (no measured
        # tightness tier) on a candidate with no measured fill side was
        # priced with fill_flow=0 / stay=1, i.e. expected losses excluded
        # from EV. That must be loud at selection time, once per cid —
        # the aggregate unpriced count in parse_candidates does not say
        # that THIS allocation ignored its losses.
        if o.get("tier") is None and parsed_candidates[ri].get("fill_side") is None:
            _mkt = parsed_candidates[ri]
            _cid_acc = str(
                _mkt.get("condition_id")
                or (_mkt.get("cand") or {}).get("condition_id")
                or ""
            )
            if _cid_acc not in _ACCRUAL_ONLY_WARNED:
                _ACCRUAL_ONLY_WARNED.add(_cid_acc)
                log.warning(
                    f"[ACCRUAL-ONLY] {_cid_acc[:12]} chosen with no measured fill "
                    "side: expected losses excluded from EV (fill_flow=0, "
                    "stay=1); allocation priced on accrual only"
                )
        pairs.append((parsed_candidates[ri], float(x), o.get("tier")))
    if not pairs:
        net_lo = _value_arr(arr, arr["lo"]) - arr["entry"]
        net_lo = np.where(arr["valid"], net_lo, -np.inf)
        top = np.argsort(-net_lo)[:5]
        log.warning(
            "allocator: Lagrangian/KKT funded 0; top activation values "
            f"(net@lo): {[(round(float(net_lo[t]), 4) if np.isfinite(net_lo[t]) else None) for t in top]} "
            f"usable={usable:.2f} options={int(np.sum(arr['valid']))} "
            f"skip_reasons={_option_diag}"
        )
    tier_gap = max(0.0, tier_bound - tier_chosen)
    _elapsed = time.perf_counter() - _pass_t0
    _build_ms = (_t_dual - _pass_t0) * 1000.0
    _solve_ms = max(0.0, _elapsed * 1000.0 - _build_ms)
    _funded_ids = ",".join(
        str(
            m.get("condition_id")
            or (m.get("cand") or {}).get("condition_id")
            or ""
        )[:12]
        for m, _x, _t in pairs
    )
    # Always INFO: the dual bound is a relaxation, so gap>1% is the routine
    # case on small budgets — NOTIFY fired on every solve (multiple per
    # allocation pass) and trained the operator to ignore the console.
    log.info(
        f"[OPT CERT] dual_bound=${tier_bound:,.2f}/day chosen=${tier_chosen:,.2f}/day "
        f"gap=${tier_gap:.4f}/day ({100.0 * tier_gap / tier_bound if tier_bound > 0 else 0.0:.3f}% of dual bound) "
        f"funded={len(pairs)} markets=[{_funded_ids}] usable=${usable:.2f} lambda={lam_star:.6f}/$/day "
        f"build={_build_ms:.0f}ms solve={_solve_ms:.0f}ms solver=LAGRANGIAN_KKT"
    )
    if (
        _option_diag.get("tier_dominated_pruned")
        or _option_diag.get("never_feasible_pruned")
    ):
        log.info(
            f"allocator: options={len(arr['flat_ris'])} dominated tiers pruned="
            f"{_option_diag.get('tier_dominated_pruned', 0)} never-feasible pruned="
            f"{_option_diag.get('never_feasible_pruned', 0)}"
        )
    return KktSolution(
        pairs=pairs,
        pwl_objective=tier_chosen,
        best_bound=tier_bound,
        lam=lam_star,
        tier_bound=tier_bound,
        tier_chosen=tier_chosen,
    )


# Compatibility alias: the allocator's entry point keeps its historical name.
solve_joint_allocation = solve_kkt_joint
# Backwards-compatible alias (the MILP-era name external callers used).
solve_milp_joint = solve_kkt_joint
