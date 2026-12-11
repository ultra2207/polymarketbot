"""Measured fill economics for the reward EV: fills/day and routed loss/fill.

Why this module exists
----------------------
The quote EV used to be priced from a 400-second placement trial
(``spread_policy_fill_by_ticks.json``): ``p_fill`` within the trial scaled to a
day, and a markout measured 400 s after the fill. That trial length is a fitter
default, not a market property, and the EV then had to divide the day back down
into a holding time (``400 / p_fill``), which nothing measured per market.

This module reads the two artifacts that *are* long-window measurements:

* ``market_fill_intensity.json`` - per-market posterior fills/day (pooled
  negative-binomial fit over every market-day, updated with the market's own
  counts) including its 95 % predictive upper bound.
* ``ctf_maker_markout.json`` - the measured adverse drift per (quote distance,
  hold horizon), with print-replay cells out to 24 h.

The hold horizon is the time left until the venue's payout reset (00:00 UTC),
because a filled leg is carried until it is flattened or the day rolls.

The per-fill loss is the *routed* de-skew cost, not a bare markout:

* ``maker_pair``  - rest the completing leg: measured drift + half-spread - rebate
* ``taker_pair``  - cross both legs: (mid-bid) + (opp ask - opp mid) + fee
* ``merge``       - measured gas per merge / shares in the batch
* ``hold_to_resolution`` - only priced when the market's pathway mix says it is
  taken (the pooled mixes carry zero weight for it).

The route mix is the market's own fitted mix when it has matched round trips;
otherwise the measured cohort mix is used and the basis says so. Nothing here
is invented: a missing input refuses the depth with the reason.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.accrual import SECONDS_PER_DAY
from polymarketbot.strategy.reward.deskew_cost import (
    PATHWAYS,
    expected_loss_per_share,
    load_deskew_diagnostics,
    load_pathway_artifact,
    maker_pair_cost_per_share,
    merge_cost_per_share,
    taker_pair_cost_per_share,
)
from polymarketbot.strategy.reward.fill_measurement import seconds_to_reward_reset
from polymarketbot.strategy.reward.intensity_model import load_market_intensity
from polymarketbot.strategy.reward.measurement import (
    DEFAULT_MAKER_MARKOUT_PATH,
    load_maker_markout,
)

log = get_logger("strategy.fill_economics")

ROOT = Path(__file__).resolve().parents[4]
LOSS_24H_ARTIFACT = ROOT / "data" / "derived" / "market_fill_loss_24h.json"

_LOCK = threading.Lock()
_LOSS_24H: dict[str, dict[str, Any]] | None = None
_LOSS_24H_MTIME: float | None = None


def _load_loss_24h() -> dict[str, dict[str, Any]]:
    """Per-market long-window fill/loss rows; empty when the fit has not run."""
    global _LOSS_24H, _LOSS_24H_MTIME
    try:
        mtime = LOSS_24H_ARTIFACT.stat().st_mtime
    except OSError:
        return {}
    with _LOCK:
        if _LOSS_24H is not None and _LOSS_24H_MTIME == mtime:
            return _LOSS_24H
    try:
        payload = json.loads(LOSS_24H_ARTIFACT.read_text(encoding="utf-8"))
        rows = payload.get("markets") or {}
        table = {str(k): v for k, v in rows.items() if isinstance(v, dict)}
    except (OSError, ValueError):
        table = {}
    with _LOCK:
        _LOSS_24H = table
        _LOSS_24H_MTIME = mtime
    return table


_MARKOUT = None
_MARKOUT_MTIME: float | None = None


def _maker_markout():
    """The measured markout table, cached by file mtime (it is read per depth)."""
    global _MARKOUT, _MARKOUT_MTIME
    try:
        mtime = DEFAULT_MAKER_MARKOUT_PATH.stat().st_mtime
    except OSError:
        return None
    with _LOCK:
        if _MARKOUT is not None and _MARKOUT_MTIME == mtime:
            return _MARKOUT
    table = load_maker_markout()
    with _LOCK:
        _MARKOUT = table
        _MARKOUT_MTIME = mtime
    return table


def _finite_positive(value: Any) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0.0
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class FillEconomics:
    """One market's measured fills/day and routed per-fill loss at one depth."""

    condition_id: str
    fills_per_day: float
    fills_per_day_risk: float
    hold_horizon_s: float
    loss_per_share: float
    routes: Mapping[str, float]
    basis: str
    adverse_drift_usd: float
    refusal: str | None = None

    @property
    def measured(self) -> bool:
        return self.refusal is None and math.isfinite(self.loss_per_share)

    def fills_over(self, seconds: float) -> float:
        """Expected fills in ``seconds`` at the measured daily rate (mean)."""
        return max(0.0, self.fills_per_day) * max(0.0, float(seconds)) / SECONDS_PER_DAY

    def fills_over_risk(self, seconds: float) -> float:
        """Upper-bound expected fills in ``seconds`` used to price risk."""
        return (
            max(0.0, self.fills_per_day_risk)
            * max(0.0, float(seconds))
            / SECONDS_PER_DAY
        )


def _category_cohort(category: str | None) -> str:
    name = str(category or "").strip().lower()
    if not name:
        return "default"
    if name in {"crypto", "politics", "geopolitics"}:
        return name
    return "default"


def resolve_fill_economics(
    *,
    condition_id: str,
    mid: float,
    price: float,
    fee_rate_bps: float | None,
    quote_size: float,
    tick: float,
    category: str | None = None,
    maker_rebate_usd_per_share: float = 0.0,
    now_ts: float | None = None,
) -> FillEconomics:
    """Resolve the measured fills/day and routed loss for one quote depth.

    ``price`` is the depth being priced, so the taker cost is the measured
    distance to the mid on both legs and the maker cost uses the half-spread at
    that same distance. A missing artifact, mix or route cost returns a refusal
    naming the term; it is never replaced by the 400 s trial table.
    """
    cid = str(condition_id or "")
    hold_s = float(seconds_to_reward_reset(now_ts))
    d = max(0.0, float(mid) - float(price))
    if not cid or not 0.0 < float(mid) < 1.0 or not 0.0 < float(price) < 1.0:
        return FillEconomics(
            condition_id=cid,
            fills_per_day=0.0,
            fills_per_day_risk=0.0,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={},
            basis="unmeasured",
            adverse_drift_usd=float("nan"),
            refusal="no measured mid/price",
        )

    # ---- fills/day: long-window posterior, else the 24 h measure ----
    intensity = load_market_intensity().get(cid) or {}
    lambda_day = intensity.get("lambda_day")
    lambda_hi = intensity.get("ci95_hi")
    fills_day = float(lambda_day) if _finite_positive(lambda_day) else None
    fills_risk = (
        float(lambda_hi)
        if lambda_hi is not None and _finite_positive(lambda_hi)
        else None
    )
    basis = "intensity"
    if fills_day is None:
        row24 = _load_loss_24h().get(cid) or {}
        f24 = row24.get("fills_day")
        if _finite_positive(f24):
            fills_day = float(f24)
            fills_risk = float(f24)
            basis = "market_fill_loss_24h"
    if fills_day is None:
        return FillEconomics(
            condition_id=cid,
            fills_per_day=0.0,
            fills_per_day_risk=0.0,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={},
            basis="unmeasured",
            adverse_drift_usd=float("nan"),
            refusal="no measured fills/day (intensity or 24 h artifact)",
        )

    # ---- adverse drift at the hold horizon for this quote distance ----
    try:
        markout = _maker_markout()
        if markout is None:
            raise FileNotFoundError("markout artifact missing")
    except Exception as exc:  # noqa: BLE001 - a stale/missing table is a refusal
        return FillEconomics(
            condition_id=cid,
            fills_per_day=fills_day,
            fills_per_day_risk=fills_risk or fills_day,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={},
            basis=basis,
            adverse_drift_usd=float("nan"),
            refusal=f"markout table unusable: {exc}",
        )
    drift = markout.markout(hold_s, d)
    if drift is None:
        return FillEconomics(
            condition_id=cid,
            fills_per_day=fills_day,
            fills_per_day_risk=fills_risk or fills_day,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={},
            basis=basis,
            adverse_drift_usd=float("nan"),
            refusal=(
                f"no measured markout at {d * 100:g}c depth and "
                f"{hold_s / 3600.0:.2f}h hold"
            ),
        )
    adverse_drift = max(0.0, float(drift))

    # ---- the market's measured route mix (per market, else its cohort) ----
    artifact = load_pathway_artifact()
    weights: Mapping[str, float] | None = None
    mix_basis = "unmeasured"
    if artifact is not None:
        own = artifact.markets.get(cid)
        # A market's own mix is used only once its matched round trips clear the
        # fit's minimum; below it the artifact stores the pooled cohort weights
        # with a small sample stamp, and labelling those as the market's own
        # would claim a per-market measurement that does not exist.
        min_sample = max(1, int(artifact.min_matched_round_trips or 0))
        if own is not None and own.sample >= min_sample and own.complete():
            weights = own.weights
            mix_basis = f"market(sample {own.sample})"
        else:
            cohort = _category_cohort(category)
            pooled = artifact.cohorts.get(cohort) or artifact.cohorts.get("default")
            if pooled is not None:
                weights = pooled
                mix_basis = f"pooled:{cohort}"
    if weights is None:
        return FillEconomics(
            condition_id=cid,
            fills_per_day=fills_day,
            fills_per_day_risk=fills_risk or fills_day,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={},
            basis=f"{basis}+no-mix",
            adverse_drift_usd=adverse_drift,
            refusal="no measured de-skew pathway mix",
        )

    # ---- routed per-share costs at this depth ----
    taker = taker_pair_cost_per_share(
        mid_held=mid,
        bid_held=price,
        mid_opp=1.0 - mid,
        ask_opp=1.0 - price,
        fee_rate_bps=fee_rate_bps,
    )
    maker = maker_pair_cost_per_share(
        adverse_drift_usd_per_share=adverse_drift,
        half_spread_usd_per_share=d,
        maker_rebate_usd_per_share=maker_rebate_usd_per_share,
    )
    diagnostics = load_deskew_diagnostics()
    merge = merge_cost_per_share(
        gas_cost_usd_per_merge=(
            diagnostics.gas_cost_usd_per_merge if diagnostics is not None else None
        ),
        merge_shares=max(float(quote_size), 1e-9),
    )
    costs: dict[str, float | None] = {
        "maker_pair": maker,
        "taker_pair": taker,
        "merge": merge,
        "hold_to_resolution": None,
    }
    loss, reason = expected_loss_per_share(weights, costs)
    if loss is None or not math.isfinite(float(loss)):
        return FillEconomics(
            condition_id=cid,
            fills_per_day=fills_day,
            fills_per_day_risk=fills_risk or fills_day,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={p: float(costs[p]) if costs.get(p) is not None else float("nan") for p in PATHWAYS},
            basis=f"{basis}+{mix_basis}",
            adverse_drift_usd=adverse_drift,
            refusal=reason or "routed cost unmeasured",
        )
    return FillEconomics(
        condition_id=cid,
        fills_per_day=fills_day,
        fills_per_day_risk=fills_risk or fills_day,
        hold_horizon_s=hold_s,
        loss_per_share=max(0.0, float(loss)),
        routes={p: float(weights.get(p, 0.0)) for p in PATHWAYS},
        basis=f"{basis}+{mix_basis}",
        adverse_drift_usd=adverse_drift,
    )
