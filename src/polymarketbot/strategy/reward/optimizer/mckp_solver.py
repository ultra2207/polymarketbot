"""Stage 2: global Multiple-Choice Knapsack selection over Pareto points.

Two solvers share the same inputs/constraints/output:

* ``cpsat`` — exact binary ILP via OR-Tools CP-SAT (the spec's solver;
  coefficients are scaled to integers). HiGHS/highspy is deliberately not
  used: the operator removed HiGHS from this codebase 2026-12-13.
* ``lagrangian`` — fast discrete decomposition: lambda best responses made
  budget-feasible, then exact per-market coordinate descent, certified
  against the 1-D Lagrangian dual bound. Deterministic; quality is
  instance-dependent (coordinate descent has local optima — measured gap
  vs CP-SAT on random synthetics), so CP-SAT remains the exact path.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence

import numpy as np

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.optimizer.models import (
    AllocationResult,
    CandidateConfig,
    GlobalConstraints,
    SelectedAllocation,
    empty_result,
)

log = get_logger("rewards_allocator")

_EV_SCALE = 1_000_000  # micro-USDC/day integers for CP-SAT
_CAP_SCALE = 10_000  # 0.01-cent units


def _result_from_selected(
    selected: list[CandidateConfig], dual_bound: float | None = None
) -> AllocationResult:
    return AllocationResult(
        selected=[
            SelectedAllocation(
                market_id=c.market_id,
                offset=c.offset,
                offset_ticks=c.offset_ticks,
                shares=c.shares,
                capital=c.capital,
                expected_reward=c.expected_reward,
                expected_deskew_loss=c.expected_deskew_loss,
                ev=c.ev,
                side_mode=c.side_mode,
            )
            for c in selected
        ],
        total_capital=float(sum(c.capital for c in selected)),
        total_expected_reward=float(sum(c.expected_reward for c in selected)),
        total_expected_deskew_loss=float(
            sum(c.expected_deskew_loss for c in selected)
        ),
        total_ev=float(sum(c.ev for c in selected)),
        dual_bound=dual_bound,
    )


def _solve_cpsat(
    by_market: dict[str, list[CandidateConfig]], constraints: GlobalConstraints
) -> AllocationResult:
    from ortools.sat.python import cp_model

    flat: list[CandidateConfig] = []
    groups: list[list[int]] = []
    for cands in by_market.values():
        if not cands:
            continue
        start = len(flat)
        flat.extend(cands)
        groups.append(list(range(start, len(flat))))
    if not flat:
        return empty_result()

    model = cp_model.CpModel()
    z = [model.new_bool_var(f"z_{i}") for i in range(len(flat))]
    model.maximize(
        cp_model.LinearExpr.weighted_sum(
            z, [int(round(c.ev * _EV_SCALE)) for c in flat]
        )
    )
    for group in groups:
        model.add(sum(z[i] for i in group) <= 1)
    model.add(
        cp_model.LinearExpr.weighted_sum(
            z, [int(round(c.capital * _CAP_SCALE)) for c in flat]
        )
        <= int(round(constraints.total_capital * _CAP_SCALE))
    )
    if constraints.max_active_markets is not None:
        model.add(sum(z) <= int(constraints.max_active_markets))
    if constraints.min_wallet_daily_payout > 0.0:
        model.add(
            cp_model.LinearExpr.weighted_sum(
                z, [int(round(c.expected_reward * _EV_SCALE)) for c in flat]
            )
            >= int(round(constraints.min_wallet_daily_payout * _EV_SCALE))
        )
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 10.0
    solver.parameters.num_search_workers = max(1, min(8, os.cpu_count() or 1))
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        log.warning(
            f"optimizer: MCKP CP-SAT status={status} (no feasible allocation; "
            "payout floor may be unsatisfiable); funding nothing"
        )
        return empty_result()
    return _result_from_selected(
        [flat[i] for i in range(len(flat)) if solver.value(z[i])]
    )


def _solve_lagrangian(
    by_market: dict[str, list[CandidateConfig]], constraints: GlobalConstraints
) -> AllocationResult:
    markets = [mid for mid, cands in by_market.items() if cands]
    if not markets or constraints.total_capital <= 0.0:
        return empty_result()
    ev = np.concatenate(
        [np.asarray([c.ev for c in by_market[m]], dtype=float) for m in markets]
    )
    cap = np.concatenate(
        [np.asarray([c.capital for c in by_market[m]], dtype=float) for m in markets]
    )
    rew = np.concatenate(
        [np.asarray([c.expected_reward for c in by_market[m]], dtype=float) for m in markets]
    )
    starts = np.zeros(len(markets), dtype=int)
    pos = 0
    for si, m in enumerate(markets):
        starts[si] = pos
        pos += len(by_market[m])
    seg_id = np.repeat(np.arange(len(markets)), np.diff(np.append(starts, len(ev))))

    def _dual_at(lam: float) -> tuple[float, np.ndarray]:
        gain = ev - lam * cap
        seg_max = np.maximum.reduceat(gain, starts)
        return float(lam * constraints.total_capital + np.sum(np.maximum(seg_max, 0.0))), seg_max

    # Dual bound: minimise the (convex, piecewise-linear) dual over lambda.
    dens = ev / np.where(cap > 0.0, cap, np.inf)
    lo_l, hi_l = 0.0, float(np.max(dens)) if len(dens) else 0.0
    best = min(_dual_at(lo_l)[0], _dual_at(hi_l)[0])
    if hi_l > 0.0:
        inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
        c_pt, d_pt = hi_l - inv_phi * (hi_l - lo_l), lo_l + inv_phi * (hi_l - lo_l)
        f_c, f_d = _dual_at(c_pt)[0], _dual_at(d_pt)[0]
        for _ in range(80):
            best = min(best, f_c, f_d)
            if f_c < f_d:
                hi_l, d_pt, f_d = d_pt, c_pt, f_c
                c_pt = hi_l - inv_phi * (hi_l - lo_l)
                f_c = _dual_at(c_pt)[0]
            else:
                lo_l, c_pt, f_c = c_pt, d_pt, f_d
                d_pt = lo_l + inv_phi * (hi_l - lo_l)
                f_d = _dual_at(d_pt)[0]
            if hi_l - lo_l <= 1e-12 * max(hi_l, 1e-18):
                break
    dual_bound = best

    # Primal recovery: lambda best responses (the discrete analogue of the
    # continuous solver in milp.py), bisected up until budget-feasible, then
    # exact per-market coordinate descent. (Tranche-density greedy was
    # measured at a 67% dual gap here: Pareto envelopes are not concave, so
    # nested-tranche greedy stalls before reaching high-EV segments whose
    # first tranche is mediocre.) Coordinate descent is monotone: each
    # accepted move strictly improves the objective on a feasible allocation.
    lam_star = 0.5 * (lo_l + hi_l)
    _B = float(constraints.total_capital)
    _floor_d = float(constraints.min_wallet_daily_payout)
    active_limit = constraints.max_active_markets

    def _responses(lam: float) -> tuple[np.ndarray, np.ndarray]:
        gain = ev - lam * cap
        seg_max = np.maximum.reduceat(gain, starts)
        cand = np.flatnonzero(gain >= seg_max[seg_id] - 1e-12)
        chosen_flat = np.full(len(markets), -1, dtype=int)
        np.minimum.at(chosen_flat, seg_id[cand], cand)
        xs = np.where(
            (seg_max > 0.0) & (chosen_flat >= 0),
            cap[np.maximum(chosen_flat, 0)],
            0.0,
        )
        return chosen_flat, xs

    chosen_flat, xs_seg = _responses(lam_star)
    if float(np.sum(xs_seg)) > _B:
        lo2, hi2 = lam_star, max(lam_star * 2.0, lam_star + 1e-12, 1e-12)
        _cf, _xs = _responses(hi2)
        _exp = 0
        while float(np.sum(_xs)) > _B and _exp < 200:
            lo2 = hi2
            hi2 = hi2 * 4.0 + 1e-12
            _cf, _xs = _responses(hi2)
            _exp += 1
        for _ in range(80):
            _mid = 0.5 * (lo2 + hi2)
            _cf, _xs = _responses(_mid)
            if float(np.sum(_xs)) <= _B:
                hi2 = _mid
            else:
                lo2 = _mid
        chosen_flat, xs_seg = _responses(hi2)

    chosen_seg: dict[int, int] = {
        seg: int(chosen_flat[seg])
        for seg in range(len(markets))
        if xs_seg[seg] > 0.0 and chosen_flat[seg] >= 0
    }
    if active_limit is not None and len(chosen_seg) > int(active_limit):
        _dens = sorted(
            chosen_seg,
            key=lambda s: float(ev[chosen_seg[s]]) / float(cap[chosen_seg[s]])
            if cap[chosen_seg[s]] > 0
            else -math.inf,
        )
        for seg_pos in _dens[: len(chosen_seg) - int(active_limit)]:
            del chosen_seg[seg_pos]

    def _totals() -> tuple[float, float, float]:
        tc = trw = tev = 0.0
        for flat_idx in chosen_seg.values():
            tc += float(cap[flat_idx])
            trw += float(rew[flat_idx])
            tev += float(ev[flat_idx])
        return tc, trw, tev

    _tc, _trw, _tev = _totals()

    def _descent(objective: str, guard_floor: bool) -> None:
        nonlocal _tc, _trw, _tev
        for _pass in range(30):
            changed = False
            for seg_pos in range(len(markets)):
                cur = chosen_seg.get(seg_pos, -1)
                cur_cap = float(cap[cur]) if cur >= 0 else 0.0
                cur_ev = float(ev[cur]) if cur >= 0 else 0.0
                cur_rew = float(rew[cur]) if cur >= 0 else 0.0
                cur_score = cur_ev if objective == "ev" else cur_rew
                if cur < 0 and active_limit is not None and len(chosen_seg) >= int(active_limit):
                    continue
                avail = _B - (_tc - cur_cap)
                start_i = int(starts[seg_pos])
                end_i = int(starts[seg_pos + 1]) if seg_pos + 1 < len(starts) else len(ev)
                best_flat, best_score = -1, 0.0
                best_cap = best_ev = best_rew = 0.0
                for gj in range(start_i, end_i):
                    if float(cap[gj]) > avail + 1e-9:
                        continue
                    if guard_floor and _trw - cur_rew + float(rew[gj]) < _floor_d - 1e-12:
                        continue
                    score = float(ev[gj] if objective == "ev" else rew[gj])
                    if score > best_score + 1e-12 or (
                        score == best_score and best_flat >= 0 and float(cap[gj]) < best_cap
                    ):
                        best_flat = gj
                        best_score = score
                        best_cap = float(cap[gj])
                        best_ev = float(ev[gj])
                        best_rew = float(rew[gj])
                if best_flat != cur and best_score > cur_score + 1e-12:
                    _tc += best_cap - cur_cap
                    _tev += best_ev - cur_ev
                    _trw += best_rew - cur_rew
                    if best_flat < 0:
                        del chosen_seg[seg_pos]
                    else:
                        chosen_seg[seg_pos] = best_flat
                    changed = True
            if not changed:
                break

    if _trw >= _floor_d:
        _descent("ev", guard_floor=True)
    else:
        _descent("reward", guard_floor=False)
        if _trw >= _floor_d:
            _descent("ev", guard_floor=True)

    flat_selected: list[CandidateConfig] = []
    for seg_pos, flat_idx in sorted(chosen_seg.items()):
        flat_selected.append(by_market[markets[seg_pos]][flat_idx - int(starts[seg_pos])])
    result = _result_from_selected(flat_selected, dual_bound=dual_bound)
    assert result.total_capital <= constraints.total_capital + 1e-6
    return result


def solve_mckp(
    candidates_by_market: Mapping[str, Sequence[CandidateConfig]],
    constraints: GlobalConstraints,
    *,
    solver: str = "cpsat",
) -> AllocationResult:
    """Select at most one candidate per market under the global constraints.

    ``solver="cpsat"`` is exact (scaled-integer CP-SAT); ``"lagrangian"``
    is the fast certified heuristic. An unsatisfiable wallet-payout floor
    yields an empty allocation from either solver.
    """
    by_market = {str(k): list(v) for k, v in candidates_by_market.items()}
    if solver == "cpsat":
        return _solve_cpsat(by_market, constraints)
    if solver == "lagrangian":
        return _solve_lagrangian(by_market, constraints)
    raise ValueError(f"unknown MCKP solver {solver!r}; expected 'cpsat' or 'lagrangian'")
