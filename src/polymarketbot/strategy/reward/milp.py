"""Joint (market x tightness x activation) MILP — the production allocator solve.

Each market's concave tier curves are secant-linearised over
log-spaced segments (dense near the lot, where marginal yield moves
fastest); binaries choose activation and tightness tier jointly, so
market count, capital, and quote distance are decided in one solve
against the same objective the venue pays: per-book calibrated pool,
per-book competing denominator, quadratic score in distance, and the
measured fill side per tier (cohort distance response x intensity
posterior, see :mod:`polymarketbot.strategy.reward.tightness`).

Certificate, logged every solve: SCIP's best bound on the PWL model
plus the tier Lagrangian dual bound on the exact concave model
(``g(lambda) = lambda*B + sum_i max(0, max_k gains_ik(lambda))``,
minimized over lambda by golden-section search — weak duality makes
it valid for every feasible joint allocation, lots and tier choice
included). ``tier_gap`` is that bound minus the chosen allocation
valued under the same tier model: the proven regret of the returned
book against the joint optimum of the modeled problem.
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, NamedTuple

from ortools.linear_solver import pywraplp

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.marginal import (
    VENUE_MIN_DAILY_PAYOUT_USD,
    _fill_side_of,
)

log = get_logger("rewards_allocator")


class MilpSolution(NamedTuple):
    pairs: list[tuple[dict[str, Any], float, dict[str, Any] | None]]
    pwl_objective: float
    best_bound: float | None
    lam: float
    tier_bound: float
    tier_chosen: float


def _market_options(
    market: dict[str, Any], usable: float, diag: dict[str, int] | None = None
) -> list[dict[str, Any]]:
    """Per-market MILP options: measured tiers, else the parsed point as one option.

    ``diag`` (when given) counts why markets produced no option, so a
    zero-feasible solve names its cause instead of failing silently
    (measured 2026-12-13: 3,439 parsed candidates, funded=0, no reason).
    """

    def _skip(reason: str) -> None:
        if diag is not None:
            diag[reason] = diag.get(reason, 0) + 1

    pool = float(market["P"])
    denom = float(market["D"])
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


def tier_dual_bound_parsed(
    parsed: list[dict[str, Any]], usable: float
) -> tuple[float, float]:
    """(exact-concave dual bound, argmin lambda) over the joint tier/lot set."""
    per_market = [_market_options(m, usable) for m in parsed]
    options = [o for opts in per_market for o in opts]
    if not options:
        return 0.0, 0.0

    # Tightened relaxation: the per-market subproblem keeps the entry cost
    # and the $1/day payout floor (x at least the floor-clearing capital),
    # so the bound reflects the actual primal constraints instead of
    # crediting activations the floor would forbid.
    _entries = [
        float(m.get("amortized_entry_cost_usd") or 0.0) for m in parsed
    ]
    _floors: list[list[float | None]] = []
    for opts in per_market:
        _fl: list[float | None] = []
        for o in opts:
            _r0 = o["P"] * o["stay"]
            _al = o["alpha"]
            if _r0 <= VENUE_MIN_DAILY_PAYOUT_USD or _al <= 0.0:
                _fl.append(None)
                continue
            _xf = VENUE_MIN_DAILY_PAYOUT_USD * o["D"] / (_al * (_r0 - VENUE_MIN_DAILY_PAYOUT_USD))
            _lo = max(o["lot"], _xf)
            _fl.append(_lo if _lo <= o["cmax"] else None)
        _floors.append(_fl)

    def _g(lam: float) -> float:
        total = lam * usable
        for ri, opts in enumerate(per_market):
            best_gain = 0.0
            for oi, o in enumerate(opts):
                _lo = _floors[ri][oi]
                if _lo is None:
                    continue
                if lam <= 0.0:
                    x = o["cmax"]
                else:
                    x = (math.sqrt(max(o["A"] * o["alpha"] * o["D"] / lam, 0.0)) - o["D"]) / o["alpha"]
                    x = min(max(x, _lo), o["cmax"])
                gain = _opt_value(o, x) - _entries[ri] - lam * x
                if gain > best_gain:
                    best_gain = gain
            total += best_gain
        return total

    ceilings = [o["A"] * o["alpha"] / o["D"] for o in options if o["D"] > 1e-12]
    if not ceilings:
        return _g(0.0), 0.0
    lo, hi = 0.0, max(max(ceilings), 1e-300)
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
        if hi - lo <= 1e-12 * max(hi, 1e-18):
            break
    return best, 0.5 * (lo + hi)


def solve_milp_joint(
    parsed_candidates: list[dict[str, Any]],
    usable_capital: float,
    max_active_markets: int | None = None,
    *,
    num_segments: int = 10,
    time_limit_ms: int = 60_000,
) -> MilpSolution | None:
    """Solve the joint allocation MILP; ``None`` when no solver answered."""
    _pass_t0 = time.perf_counter()
    # HiGHS first: on this LP-heavy secant model it consistently beats SCIP
    # to incumbents (measured 2026-12-13: SCIP timed out at 125s with a
    # 9%-gap incumbent where the dual bound was already in hand). Threads
    # are not raised: this host has one CPU (repository rule).
    solver = None
    _solver_name = None
    for _candidate in ("HIGHS", "SCIP", "CBC"):
        solver = pywraplp.Solver.CreateSolver(_candidate)
        if solver:
            _solver_name = _candidate
            break
    if not solver:
        log.error("allocator: no MILP solver available (HiGHS/SCIP/CBC missing)")
        return None
    if _solver_name != "HIGHS":
        log.warning(f"allocator: HiGHS unavailable, using {_solver_name}")
    _solver_threads = 1
    if _solver_name == "HIGHS":
        # Parallel MIP threads = measured logical CPUs on this host
        # (operator-confirmed 24-thread laptop, 2026-12-13; the one-CPU
        # note in AGENTS.md describes the t3.micro deployment target).
        _solver_threads = int(os.cpu_count() or 1)
        try:
            solver.SetSolverSpecificParametersAsString(
                f"threads = {_solver_threads}"
            )
        except Exception as _thr_exc:  # noqa: BLE001 - serial fallback is fine
            log.debug(f"allocator: HiGHS threads param rejected: {_thr_exc}")
            _solver_threads = 1

    _option_diag: dict[str, int] = {}
    per_market = [
        _market_options(m, usable_capital, _option_diag) for m in parsed_candidates
    ]
    if parsed_candidates and not any(per_market):
        log.warning(
            f"allocator: MILP zero feasible options across {len(parsed_candidates)} "
            f"parsed markets: {_option_diag}"
        )
        # No variables to build: return the empty solution directly instead
        # of handing SCIP/HiGHS an empty model (backend status 99 noise).
        return MilpSolution(
            pairs=[],
            pwl_objective=0.0,
            best_bound=0.0,
            lam=0.0,
            tier_bound=0.0,
            tier_chosen=0.0,
        )
    entry_costs = [float(m.get("amortized_entry_cost_usd") or 0.0) for m in parsed_candidates]
    # Measured compute budget: secant segments per option scale the model
    # (27k options x 10 segments timed SCIP out with a trivial incumbent,
    # 2026-12-13). Fewer segments widen the PWL approximation; the tier
    # dual bound still certifies regret against the exact concave model.
    _total_opts = sum(len(o) for o in per_market)
    _eff_segments = int(num_segments)
    if _total_opts > 8000:
        _eff_segments = 40
    elif _total_opts > 2500:
        _eff_segments = min(_eff_segments, 10)
    if _eff_segments != int(num_segments) or _option_diag.get(
        "tier_dominated_pruned"
    ):
        log.info(
            f"allocator: MILP secant segments={_eff_segments} "
            f"(options={_total_opts}, dominated tiers pruned="
            f"{_option_diag.get('tier_dominated_pruned', 0)}); "
            "tier dual bound certifies regret"
        )
    y_vars: dict[tuple[int, int], Any] = {}
    w_vars: dict[tuple[int, int, int], Any] = {}
    seg_points: dict[tuple[int, int], list[float]] = {}
    for ri, opts in enumerate(per_market):
        for oi, o in enumerate(opts):
            y_vars[(ri, oi)] = solver.IntVar(0, 1, f"y_{ri}_{oi}")
            lot, cmax = o["lot"], o["cmax"]
            if cmax > lot:
                ratio = cmax / lot
                xs = [lot * ratio ** (j / _eff_segments) for j in range(_eff_segments + 1)]
                xs[0], xs[-1] = lot, cmax
                xs = sorted(set(xs))
            else:
                xs = [lot, cmax]
            seg_points[(ri, oi)] = xs
            for j in range(len(xs) - 1):
                if xs[j + 1] - xs[j] > 0.0:
                    w_vars[(ri, oi, j)] = solver.NumVar(0.0, xs[j + 1] - xs[j], f"w_{ri}_{oi}_{j}")

    objective = solver.Objective()
    for (ri, oi), yv in y_vars.items():
        o = per_market[ri][oi]
        objective.SetCoefficient(yv, _opt_value(o, o["lot"]) - entry_costs[ri])
        xs = seg_points[(ri, oi)]
        for j in range(len(xs) - 1):
            w = w_vars.get((ri, oi, j))
            if w is not None:
                objective.SetCoefficient(
                    w, (_opt_value(o, xs[j + 1]) - _opt_value(o, xs[j])) / (xs[j + 1] - xs[j])
                )
    objective.SetMaximization()

    for ri, opts in enumerate(per_market):
        terms = [y_vars[(ri, oi)] for oi in range(len(opts)) if (ri, oi) in y_vars]
        if terms:
            solver.Add(sum(terms) <= 1)
    if max_active_markets is not None and max_active_markets > 0:
        solver.Add(sum(y_vars.values()) <= int(max_active_markets))
    budget_terms: list[Any] = []
    for (ri, oi), yv in y_vars.items():
        o = per_market[ri][oi]
        xs = seg_points[(ri, oi)]
        budget_terms.append(o["lot"] * yv)
        floor_expr = (_opt_reward(o, o["lot"]) - VENUE_MIN_DAILY_PAYOUT_USD) * yv
        for j in range(len(xs) - 1):
            w = w_vars.get((ri, oi, j))
            if w is None:
                continue
            budget_terms.append(w)
            solver.Add(w <= (xs[j + 1] - xs[j]) * yv)
            rslope = (_opt_reward(o, xs[j + 1]) - _opt_reward(o, xs[j])) / (xs[j + 1] - xs[j])
            floor_expr = floor_expr + rslope * w
        solver.Add(floor_expr >= 0)
    solver.Add(sum(budget_terms) <= usable_capital)
    # Greedy warm-start hint: a density-ordered feasible activation so a
    # time-limited solve returns a real incumbent instead of the trivial
    # zero (measured 2026-12-13: status=FEASIBLE objective=0 with +$42/day
    # activations available). Hints never constrain the optimum.
    try:
        _ranked = sorted(
            (
                (
                    (_opt_value(o, o["lot"]) - entry_costs[ri]) / o["lot"],
                    ri,
                    oi,
                )
                for ri, opts in enumerate(per_market)
                for oi, o in enumerate(opts)
                if o["lot"] > 0
                and _opt_value(o, o["lot"]) - entry_costs[ri] > 0.0
            ),
            reverse=True,
        )
        _remaining = float(usable_capital)
        _used: set[int] = set()
        for _density, _ri, _oi in _ranked:
            if _ri in _used:
                continue
            _o = per_market[_ri][_oi]
            _x = min(float(_o["cmax"]), _remaining)
            if _x < _o["lot"]:
                continue
            if _opt_reward(_o, _x) < VENUE_MIN_DAILY_PAYOUT_USD:
                continue
            if _opt_value(_o, _x) - entry_costs[_ri] <= 0.0:
                continue
            solver.SetHint(y_vars[(_ri, _oi)], 1)
            _rem = _x - _o["lot"]
            _xs = seg_points[(_ri, _oi)]
            for _j in range(len(_xs) - 1):
                _w = w_vars.get((_ri, _oi, _j))
                if _w is None:
                    continue
                _take = min(max(_rem, 0.0), _xs[_j + 1] - _xs[_j])
                solver.SetHint(_w, _take)
                _rem -= _take
            _remaining -= _x
            _used.add(_ri)
            if _remaining <= 0.0:
                break
    except Exception as _hint_exc:  # noqa: BLE001 - hint is advisory only
        log.debug(f"allocator: MILP warm-start hint skipped: {_hint_exc}")
    # The budget covers model BUILD + solve: SCIP's clock starts at Solve(),
    # but building ~500k vars/constraints in Python took 134s of a 120s
    # budget on 2026-12-13 (segments log -> cert), so the limit never fired
    # during the phase that actually consumed the time.
    _build_ms = (time.perf_counter() - _pass_t0) * 1000.0
    _remaining_ms = int(time_limit_ms) - int(_build_ms)
    if _remaining_ms < int(time_limit_ms) * 0.5:
        log.warning(
            f"allocator: MILP model build consumed {_build_ms:.0f}ms of the "
            f"{int(time_limit_ms)}ms pass budget (options={_total_opts}, "
            f"segments={_eff_segments}); solve gets {max(1000, _remaining_ms)}ms"
        )
    solver.SetTimeLimit(max(1000, _remaining_ms))
    _solve_t0 = time.perf_counter()

    status = solver.Solve()
    _solve_ms = (time.perf_counter() - _solve_t0) * 1000.0
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        _floor_clearing = sum(
            1
            for opts in per_market
            for o in opts
            if _opt_reward(o, o["cmax"]) >= VENUE_MIN_DAILY_PAYOUT_USD
        )
        log.warning(
            f"allocator: MILP solve infeasible (status={status}); "
            f"options clearing the ${VENUE_MIN_DAILY_PAYOUT_USD:.2f}/day payout "
            f"floor at cmax: {_floor_clearing} (skip reasons: {_option_diag})"
        )
        return None

    _chosen_idx: list[tuple[int, dict[str, Any], float]] = []
    for (ri, oi), yv in y_vars.items():
        if yv.solution_value() <= 0.5:
            continue
        o = per_market[ri][oi]
        x = o["lot"] + sum(
            wv.solution_value()
            for (r2, o2, _j), wv in w_vars.items()
            if r2 == ri and o2 == oi
        )
        _chosen_idx.append((ri, o, x))
    # Exact polish: re-allocate capital continuously over the MILP-chosen
    # activation set under the exact concave curves (KKT lambda bisection,
    # lot/floor lower bounds clamped). The secant PWL model only approximates
    # the curves between breakpoints; the polish removes that regret for the
    # chosen set, leaving tier_gap = activation-set regret only. Adopted
    # only when its exact value is at least the PWL point's exact value.
    if _chosen_idx:
        _los: list[float] = []
        _polish_ok = True
        for _ri, _o, _x0 in _chosen_idx:
            _r0 = _o["P"] * _o["stay"]
            _al = _o["alpha"]
            if _r0 <= VENUE_MIN_DAILY_PAYOUT_USD or _al <= 0.0 or _o["A"] <= 0.0:
                _polish_ok = False
                break
            _xf = VENUE_MIN_DAILY_PAYOUT_USD * _o["D"] / (_al * (_r0 - VENUE_MIN_DAILY_PAYOUT_USD))
            _lo = max(_o["lot"], _xf)
            if _lo > _o["cmax"]:
                _polish_ok = False
                break
            _los.append(_lo)
        if _polish_ok and sum(_los) <= usable_capital + 1e-9:
            def _x_at(_lam: float, _o: dict[str, Any], _lo: float) -> float:
                if _lam <= 0.0:
                    return float(_o["cmax"])
                _x = (math.sqrt(max(_o["A"] * _o["alpha"] * _o["D"] / _lam, 0.0)) - _o["D"]) / _o["alpha"]
                return min(max(_x, _lo), float(_o["cmax"]))

            _hi = max(
                _o["A"] * _o["alpha"] * _o["D"] / (_o["D"] + _o["alpha"] * _lo) ** 2
                for (_ri, _o, _x0), _lo in zip(_chosen_idx, _los)
            )
            _lo_lam = 0.0
            for _ in range(80):
                _mid = 0.5 * (_lo_lam + _hi)
                _tot = sum(
                    _x_at(_mid, _o, _lo) for (_ri, _o, _x0), _lo in zip(_chosen_idx, _los)
                )
                if _tot > usable_capital:
                    _lo_lam = _mid
                else:
                    _hi = _mid
            _lam_star = 0.5 * (_lo_lam + _hi)
            _polished = [
                (_ri, _o, _x_at(_lam_star, _o, _lo))
                for (_ri, _o, _x0), _lo in zip(_chosen_idx, _los)
            ]
            _orig_net = sum(
                _opt_value(_o, _x0) - entry_costs[_ri] for _ri, _o, _x0 in _chosen_idx
            )
            _pol_net = sum(
                _opt_value(_o, _x) - entry_costs[_ri] for _ri, _o, _x in _polished
            )
            if _pol_net >= _orig_net - 1e-9:
                _chosen_idx = _polished
    pairs: list[tuple[dict[str, Any], float, dict[str, Any] | None]] = []
    tier_chosen = 0.0
    for ri, o, x in _chosen_idx:
        tier_chosen += _opt_value(o, x) - entry_costs[ri]
        pairs.append((parsed_candidates[ri], x, o.get("tier")))
    if not pairs:
        _acts = sorted(
            (
                (
                    _opt_value(o, o["lot"]) - entry_costs[ri],
                    _opt_reward(o, o["cmax"]),
                )
                for ri, opts in enumerate(per_market)
                for o in opts
            ),
            reverse=True,
        )
        log.warning(
            "allocator: MILP optimal but funded 0; top activation values "
            f"(net@lot, reward@cmax): {[(round(v, 4), round(r, 4)) for v, r in _acts[:5]]} "
            f"status={status} objective={float(solver.Objective().Value()):.4f} "
            f"usable={usable_capital:.2f} "
            f"options={sum(len(o) for o in per_market)} skip_reasons={_option_diag}"
        )
    pwl_objective = float(solver.Objective().Value())
    try:
        best_bound = float(solver.Objective().BestBound())
    except Exception:  # noqa: BLE001 - bound reporting must never fail a solve
        best_bound = None
    tier_bound, lam = tier_dual_bound_parsed(parsed_candidates, usable_capital)
    tier_gap = max(0.0, tier_bound - tier_chosen)
    # Console (NOTIFY) only when the solve did NOT prove optimality: SCIP
    # stopped feasible (time limit) or the dual bound does not meet the
    # objective. Proven-optimal solves stay INFO (file detail).
    _optimal = (
        status == pywraplp.Solver.OPTIMAL
        and best_bound is not None
        and abs(best_bound - pwl_objective) <= 1e-6 * max(1.0, abs(pwl_objective))
    )
    _bound_s = (
        "inf (no feasible activation)"
        if best_bound is None or best_bound >= 1e19
        else f"${best_bound:,.2f}"
    )
    log.log(
        "INFO" if _optimal else "NOTIFY",
        f"[MILP CERT] dual_bound={_bound_s}/day "
        f"objective=${pwl_objective:,.2f}/day tier_dual=${tier_bound:,.2f}/day "
        f"tier_chosen=${tier_chosen:,.2f}/day tier_gap=${tier_gap:.4f}/day "
        f"({100.0 * tier_gap / tier_bound if tier_bound > 0 else 0.0:.3f}% of tier bound) "
        f"funded={len(pairs)} lambda={lam:.6f}/$/day "
        f"build={_build_ms:.0f}ms solve={_solve_ms:.0f}ms status={status} "
        f"solver={_solver_name} threads={_solver_threads}"
    )
    return MilpSolution(
        pairs=pairs,
        pwl_objective=pwl_objective,
        best_bound=best_bound,
        lam=lam,
        tier_bound=tier_bound,
        tier_chosen=tier_chosen,
    )
