"""The OR-Tools MILP cross-check for the reward allocator.

The production solve is :func:`polymarketbot.strategy.reward.waterfill.solve_water_filling`,
which inverts the marginal condition exactly. This linearisation is kept only as
an optional cross-check on that result (:class:`LiquidityRewardsAllocator`
``cross_check_milp``): the payout is concave, so each market's curve is
approximated by ``num_segments`` secant segments above its activation lot, the
binary activates the market and the budget is the single coupling constraint.

Each market's segment width is derived from **its own** economic range - the
capital at which its marginal yield has decayed to
``_ECONOMIC_RANGE_DECAY`` of its value at the activation lot - never from a
shared ``usable_capital / num_segments`` grid. A coarse shared grid prices every
dollar in a block at the block's *average* marginal, which is what made an
$85k solve return ~$8.5k allocations.
"""

from __future__ import annotations

import math
from typing import Any

from ortools.linear_solver import pywraplp

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.marginal import _fill_side_of

log = get_logger("rewards_allocator")

_ECONOMIC_RANGE_DECAY = 1e-4
"""Share of a market's activation-lot marginal yield at which its economic
range ends. ``dR/dc`` falls like ``(D + alpha c)**-2``, so this caps how far
the top segment can reach into the flat tail; it is a property of the
linearisation, not a capital policy, and it only bounds the cross-check."""


def economic_capital_range(market: dict[str, Any], c_upper: float) -> float:
    """Capital at which this market's marginal yield has decayed to the tail.

    ``D_eff + alpha c`` grows to ``(D_eff + alpha c_min) / sqrt(DECAY)``, which
    is where ``dR/dc`` keeps ``DECAY`` of its activation-lot value. The result
    is clamped to the activation lot and to ``c_upper``.
    """
    d_eff = float(market["D"])
    alpha = float(market["alpha"])
    c_min = float(market["c_min"])
    if alpha <= 0.0 or d_eff <= 0.0:
        return c_upper
    horizon = (d_eff + alpha * c_min) / math.sqrt(_ECONOMIC_RANGE_DECAY)
    return max(c_min, min(c_upper, (horizon - d_eff) / alpha))


def solve_milp(
    parsed_candidates: list[dict[str, Any]],
    usable_capital: float,
    num_segments: int,
    max_active_markets: int | None,
) -> list[tuple[dict[str, Any], float]] | None:
    """Solve the allocation MILP; ``None`` when no solver answered.

    Only used as a cross-check of the exact KKT solve, so a failure is a
    missing comparison, never a missing allocation.
    """
    solver = pywraplp.Solver.CreateSolver("SCIP")
    if not solver:
        log.warning("SCIP solver unavailable, falling back to CBC.")
        solver = pywraplp.Solver.CreateSolver("CBC")
    if not solver:
        return None

    n = len(parsed_candidates)
    x_vars = {}  # Binary: market active
    c_vars = {}  # Continuous: total capital
    seg_vars = {}  # Continuous: capital in piecewise segment k
    segment_steps: dict[int, float] = {}

    for i, m in enumerate(parsed_candidates):
        c_upper = min(usable_capital, float(m.get("c_max") or usable_capital))
        x_vars[i] = solver.BoolVar(f"x_{i}")
        c_vars[i] = solver.NumVar(0.0, c_upper, f"c_{i}")

        # Link capital to binary activation
        solver.Add(c_vars[i] >= m["c_min"] * x_vars[i])
        solver.Add(c_vars[i] <= c_upper * x_vars[i])

        # Piecewise linear discretisation of this market's own economic range:
        # R(c) = P * (alpha * c) / (D + alpha * c), which is flat well before
        # the whole budget, so the segments belong over [c_min, econ] only.
        economic = economic_capital_range(m, c_upper)
        c_step = max(0.0, economic - float(m["c_min"])) / max(1, num_segments)
        segment_steps[i] = c_step

        seg_vars[i] = []
        for k in range(num_segments):
            seg_vars[i].append(solver.NumVar(0.0, c_step, f"seg_{i}_{k}"))

        # Sum of segment capitals plus base must equal c_vars[i] when active
        solver.Add(c_vars[i] == m["c_min"] * x_vars[i] + sum(seg_vars[i]))

    # Budget constraint
    solver.Add(sum(c_vars[i] for i in range(n)) <= usable_capital)

    # Cardinality constraint
    if max_active_markets is not None and max_active_markets > 0:
        solver.Add(sum(x_vars[i] for i in range(n)) <= max_active_markets)

    # Objective Function: Maximize sum of piecewise linear payouts
    objective = solver.Objective()
    objective.SetMaximization()

    for i, m in enumerate(parsed_candidates):
        P = m["P"]
        D = m["D"]
        alpha = m["alpha"]
        # Expected total yield: the pool share is earned only while the bid
        # rests in-band and unfilled, so it is discounted by the measured
        # ``stay_fraction``; the filled part earns the measured fill yield,
        # which is linear in capital and enters the base and every slope.
        stay, fill = _fill_side_of(m)

        # Base payout at c_min minus any fixed amortized entry friction
        base_payout = P * (alpha * m["c_min"]) / (D + alpha * m["c_min"])
        entry_cost = float(m.get("amortized_entry_cost_usd") or 0.0)
        objective.SetCoefficient(
            x_vars[i], base_payout * stay + fill * m["c_min"] - entry_cost
        )

        c_step = segment_steps[i]
        for k in range(num_segments):
            c_start = m["c_min"] + k * c_step
            c_end = c_start + c_step
            r_start = P * (alpha * c_start) / (D + alpha * c_start)
            r_end = P * (alpha * c_end) / (D + alpha * c_end)
            slope = (r_end - r_start) / c_step if c_step > 0.0 else 0.0
            objective.SetCoefficient(seg_vars[i][k], slope * stay + fill)

    status = solver.Solve()

    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        log.warning("MILP cross-check did not converge; the exact KKT solve stands.")
        return None

    return [
        (m, c_vars[i].solution_value())
        for i, m in enumerate(parsed_candidates)
        if x_vars[i].solution_value() > 0.5
    ]
