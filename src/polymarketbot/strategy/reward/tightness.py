"""Tightness tiers: the per-market (distance, reward, fill-risk) frontier.

A candidate is not one point but a frontier over quote distance ``s``
from the mid. The venue score multiplier is exactly quadratic in ``s``
(:func:`polymarketbot.strategy.reward.marginal.calculate_alpha`), so
tightening raises reward share quadratically. The fill side is the
measured cohort distance response (``spread_policy_fill_by_ticks``:
FIFO replays of resting buys at mid minus k ticks, reporting
``p_fill``, ``entry_edge_cents`` and ``adverse_markout_cents`` per k):
per-fill PnL at distance k is ``entry_edge - adverse_markout`` cents
per share, and fill probability scales with the cohort ratio
``p(k)/p(k_ref)`` anchored at the market's own intensity posterior
fill probability at the reference distance (the scanner's
``_apply_intensity_fill_side`` level, made distance-aware by the
measured ratio). Fill flow at a tier's reference lot is
``p(s) * markout(k) * shares * (86400 / horizon)`` — the same
per-horizon-to-per-day conversion the scanner's fill yield uses.

Unmeasured tiers are refused, never extrapolated: a tier whose cohort
cell has too few marked fills is omitted, and a market with no measured
reference cell (or no intensity row and no candidate p_fill) yields no
frontier at all — callers fall back to the single-point candidate.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.marginal import calculate_alpha

log = get_logger("rewards_allocator")

POLICY_PATH = Path("data/derived/spread_policy_fill_by_ticks.json")
# A cohort cell needs marked fills before its markout is a measurement
# rather than a single print (the table estimates dispersion only from
# >= 2 fills; 10 keeps tier ratios off single-print noise).
MIN_MARKOUT_FILLS = 10


def load_spread_policy(
    path: Path = POLICY_PATH,
) -> tuple[float, dict[tuple[float, float | None], dict[int, dict[str, Any]]]]:
    """(horizon_s, {(tick, max_spread_cents|None): {k_ticks: row}})."""
    data = json.loads(path.read_text(encoding="utf-8"))
    index: dict[tuple[float, float | None], dict[int, dict[str, Any]]] = {}
    for scope in data.get("scopes") or []:
        tick = scope.get("tick")
        if tick is None:
            continue
        v = scope.get("max_spread_cents")
        index[(round(float(tick), 6), None if v is None else round(float(v), 4))] = {
            int(r["ticks"]): r for r in scope.get("rows") or []
        }
    return float(data.get("horizon_s") or 0.0), index


def _pick_scope(
    index: dict[tuple[float, float | None], dict[int, dict[str, Any]]],
    *,
    tick: float,
    max_spread_cents: float,
    k_ref: int,
) -> dict[int, dict[str, Any]] | None:
    """Exact-band scope when its reference cell is measured, else pooled tick scope."""
    exact = index.get((round(float(tick), 6), round(float(max_spread_cents), 4)))
    if exact is not None:
        ref = exact.get(k_ref)
        if ref is not None and int(ref.get("markout_fills") or 0) >= MIN_MARKOUT_FILLS:
            return exact
    return index.get((round(float(tick), 6), None))


def _markout_cents(row: dict[str, Any]) -> float:
    """Per-fill PnL cents/share at this distance: entry edge minus adverse drift."""
    return float(row.get("entry_edge_cents") or 0.0) - float(
        row.get("adverse_markout_cents") or 0.0
    )


def build_tightness_tiers(
    candidate: dict[str, Any],
    *,
    intensity_row: dict[str, Any] | None,
    policy: tuple[float, dict[tuple[float, float | None], dict[int, dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """Measured (distance -> reward/fill) tiers for one candidate.

    ``candidate`` is a scanner-shaped dict (``max_spread``, ``tick_size``,
    ``min_size``, ``spread_offset_cents``, ``p_fill`` as the fallback
    reference level). Returns tiers ordered tightest first, each with
    the concave-form parameters the KKT solver consumes: ``alpha``
    (score per USDC), ``stay_fraction``, ``fill_flow_usd_per_day`` at
    the tier's reference lot, ``pair_cost``, ``lot_capital_usd``.
    Empty when the distance response is unmeasured for this market.
    """
    cid = str(candidate.get("condition_id") or "")
    v = float(candidate.get("max_spread") or 0.0)
    tick = float(candidate.get("tick_size") or 0.0)
    min_size = float(candidate.get("min_size") or 0.0)
    if v <= 0.0 or tick <= 0.0 or min_size <= 0.0:
        return []
    horizon_s, index = policy
    if horizon_s <= 0.0:
        return []
    tick_c = tick * 100.0
    s_ref = float(candidate.get("spread_offset_cents") or tick_c / 2.0)
    k_ref = int(round(s_ref / tick_c - 0.5))
    if k_ref < 0:
        return []
    rows = _pick_scope(index, tick=tick, max_spread_cents=v, k_ref=k_ref)
    if not rows:
        log.debug("tightness tiers refused for %s: no cohort scope for tick=%g", cid[:12], tick)
        return []
    ref_row = rows.get(k_ref)
    if ref_row is None or int(ref_row.get("markout_fills") or 0) < MIN_MARKOUT_FILLS:
        log.debug("tightness tiers refused for %s: reference cell k=%d unmeasured", cid[:12], k_ref)
        return []
    p_cohort_ref = float(ref_row.get("p_fill") or 0.0)
    if p_cohort_ref <= 0.0:
        log.debug("tightness tiers refused for %s: reference p_fill is 0", cid[:12])
        return []

    # Reference fill probability at k_ref: the market's intensity
    # posterior (EV mean lambda) when measured — the scanner's level —
    # else the candidate's own measured p_fill.
    p_ref = float(candidate.get("p_fill") or 0.0)
    if intensity_row and not intensity_row.get("insufficient_data"):
        lam = intensity_row.get("lambda_day")
        lam_f = float(lam) if lam is not None else float(intensity_row.get("ci95_hi") or 0.0)
        if lam_f > 0.0:
            p_ref = 1.0 - math.exp(-lam_f * horizon_s / 86_400.0)
    if p_ref <= 0.0:
        return []

    tiers: list[dict[str, Any]] = []
    for k in sorted(rows):
        s_cents = tick_c * (k + 0.5)
        if s_cents >= v:
            continue
        row = rows[k]
        if int(row.get("markout_fills") or 0) < MIN_MARKOUT_FILLS:
            continue
        p_fill = min(1.0, max(0.0, p_ref * float(row.get("p_fill") or 0.0) / p_cohort_ref))
        alpha_mult = calculate_alpha(v, s_cents)
        if alpha_mult <= 0.0:
            continue
        pair_cost = 1.0 - 2.0 * (s_cents / 100.0)
        if pair_cost <= 0.0:
            continue
        fill_flow = (
            p_fill
            * (_markout_cents(row) / 100.0)
            * min_size
            * (86_400.0 / horizon_s)
        )
        tiers.append(
            {
                "condition_id": cid,
                "k_ticks": k,
                "spread_offset_cents": s_cents,
                "alpha_mult": alpha_mult,
                "alpha": alpha_mult / pair_cost,
                "pair_cost": pair_cost,
                "p_fill": p_fill,
                "stay_fraction": 1.0 - p_fill,
                "fill_flow_usd_per_day": fill_flow,
                "lot_capital_usd": min_size * pair_cost,
            }
        )
    return tiers


def best_tier_at_capital(
    tiers: list[dict[str, Any]],
    *,
    calibrated_pool_usd: float,
    competing_score: float,
    reference_offset_cents: float | None = None,
    tick_size: float | None = None,
) -> dict[str, Any] | None:
    """Argmax tier by concave EV at each tier's own lot capital.

    Returns ``None`` when the best tier is the reference tier the
    candidate was already priced at (no collapse needed — the existing
    scanner fill side, possibly tape-measured downstream, stands), or
    when no tier has positive EV at its lot.
    """

    def _ev(t: dict[str, Any]) -> float:
        x = float(t.get("lot_capital_usd") or 0.0)
        if x <= 0.0:
            return 0.0
        a = calibrated_pool_usd * float(t.get("stay_fraction") or 0.0) + float(
            t.get("fill_flow_usd_per_day") or 0.0
        )
        alpha = float(t.get("alpha") or 0.0)
        return a * alpha * x / (competing_score + alpha * x)

    if not tiers or calibrated_pool_usd <= 0.0 or competing_score <= 0.0:
        return None
    best = max(tiers, key=_ev)
    if reference_offset_cents is not None and tick_size:
        k_ref = int(round(float(reference_offset_cents) / (float(tick_size) * 100.0) - 0.5))
        ref = next((t for t in tiers if int(t.get("k_ticks", -1)) == k_ref), None)
        if ref is not None and _ev(best) <= _ev(ref):
            return None
    return best if _ev(best) > 0.0 else None
