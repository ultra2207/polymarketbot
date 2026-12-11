"""The published artifact: the measured coefficients and the evidence beside them.

Every number under ``ofi`` is one field of the gate; the ``fields`` block
carries the definition, the sample size and the per-partition intervals that
the refit combiner merges.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from polymarketbot.strategy.reward.measurement import DEFAULT_MAKER_MARKOUT_PATH
from polymarketbot.tools.pooling_stats import SCHEMA, linear_histogram

from .artifact import _interval_text
from .config import (
    MIN_STREAK_SAMPLES,
    OFI_WINDOW_EVENTS,
    PULL_MULTIPLIER_GRID,
    TRIGGER_BUDGET,
    WIDEN_MULTIPLIER_GRID,
    Z_SCORE_HISTOGRAM,
)


@dataclass(frozen=True)
class ArtifactInputs:
    """Everything one fitted artifact reports, measured by the pipeline."""

    args: argparse.Namespace
    started: float
    panel: pd.DataFrame
    standardised: Sequence[float]
    hours: Sequence[tuple[str, str]]
    streak_hours: Sequence[tuple[str, str]]
    records: Sequence[dict[str, Any]]
    streak: dict[str, Any]
    ofi_fit: dict[str, Any]
    action_fit: dict[str, Any]
    sketch: dict[str, Any]
    drift: dict[str, Any]
    coefficients: tuple[float, float, float]
    z_score: float
    pull_multiplier: float
    widen_multiplier: float
    measured_pull: float
    measured_widen: float
    corner: str | None
    policy: str
    widen_at_boundary: bool
    accrual_source: str
    accrual_rate: float
    markout_horizon: float
    action_horizon: float
    streak_grid: float
    streak_horizon: float
    min_flow: float
    consecutive: int


def build_artifact(inputs: ArtifactInputs) -> dict[str, Any]:
    """The fitted artifact for one completed invocation."""
    args = inputs.args
    panel = inputs.panel
    hours = inputs.hours
    streak_hours = inputs.streak_hours
    records = inputs.records
    streak = inputs.streak
    ofi_fit = inputs.ofi_fit
    action_fit = inputs.action_fit
    c_depth, v_ref, beta_vol = inputs.coefficients
    pull_at_corner = inputs.corner is not None
    consecutive = inputs.consecutive
    window_start = pd.Timestamp(int(panel["ts_ns"].min()), unit="ns", tz="UTC")
    window_end = pd.Timestamp(
        int(panel["ts_ns"].max()) + int(args.horizon * 1e9), unit="ns", tz="UTC"
    )
    sample = {
        "windows": int(panel.shape[0]),
        "tokens": int(panel["asset"].nunique()),
        "events": int(action_fit.get("events", 0)),
        # `fills` is deliberately not here: the streak replay is measured over
        # `streak_hours`, which is the same sample in every partial, and the
        # refit combiner sums every leaf under `sample_size`.  The count travels
        # in fields.consecutive_fills_threshold instead.
        "hours": [f"{d}T{h}" for d, h in hours],
        "streak_hours": [f"{d}T{h}" for d, h in streak_hours],
        "volume_windows": ofi_fit.get("volume_windows"),
        "trigger_windows": ofi_fit.get("windows"),
    }

    artifact = {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - inputs.started, 1),
        "window": {"start": window_start.isoformat(), "end": window_end.isoformat()},
        "sample_size": sample,
        "source": {
            "events": str(args.events_root),
            "trades": str(args.trades_root),
            "panel": str(args.panel),
            "markout": str(DEFAULT_MAKER_MARKOUT_PATH),
            "horizon_s": args.horizon,
            "markout_horizon_s": inputs.markout_horizon,
            "action_horizon_s": inputs.action_horizon,
            "streak_grid_s": inputs.streak_grid,
            "streak_horizon_s": inputs.streak_horizon,
            "ofi_window_events": OFI_WINDOW_EVENTS,
            "trigger_budget": TRIGGER_BUDGET,
            "min_flow_shares": inputs.min_flow,
            "accrual_per_share_sec": inputs.accrual_rate,
            "accrual_rate_source": inputs.accrual_source,
            "pull_grid": list(PULL_MULTIPLIER_GRID),
            "widen_grid": list(WIDEN_MULTIPLIER_GRID),
        },
        "definition": {
            "ofi": "Cont-Kukanov-Stoikov level-1 order flow imbalance on the top of book, "
            "computed exactly as MicrostructureEngine.update: dQb adjusted for a bid "
            "price increase (new size) or decrease (-previous size), minus the mirror "
            "dQa for the ask.",
            "trigger": "logistic regression of the measured directional one-tick move "
            "(sign(dmid) == sign(OFI), |dmid| >= one tick) on log(|OFI|/d_harm) and "
            "log(trailing-24h volume) over non-overlapping reprice-horizon windows; "
            "c_depth and beta_vol are the coefficients that put the trigger at P(hit)="
            "0.5. This is the object the gate compares flow against; the linear "
            "impulse regression is reported as evidence and is not identified.",
            "aggregation": "the fit sums OFI over the reprice horizon (the decision "
            "interval the mid move is measured over); the engine compares its own "
            "10-event sum to the resulting threshold, so on a token whose events do "
            "not span exactly one horizon the two windows differ in length.",
            "v_ref": "geometric mean of the measured trailing-24h traded volume over the "
            "impact sample; the gauge that makes psi = 1 for the median-scale market.",
            "beta_vol": "-coef(log volume)/coef(log x): the multiple of the "
            "depth-normalised trigger added per e-fold of trailing-24h volume.",
            "z_score": "empirical (1 - trigger_budget) quantile of "
            "|sum of 10 event OFI| / pstdev(10 event OFI), the exact quantity the "
            "engine's statistical branch compares z_score against.",
            "pull_widen": action_fit.get("objective"),
            "pull_branch": "a pulled quote forgoes the net (capture - markout) of the "
            "fill it would have taken, pays the re-entry slippage max(0, bid(t+h) - "
            "bid(t)) it must cross to regain the position, and forgoes the measured "
            "reward accrual for the time it is out of the book",
            "widen_branch": "a widened quote keeps the measured markout of its tick "
            "and gains k x the measured micro-price drift of capture; the drift is "
            "not assumed to fall with the offset because that reduction is unmeasured",
            "streak": "conditional mean net (capture - markout) of the fill following a "
            "run of n consecutive losing fills, pooled over every hour in "
            "sample_size.streak_hours (one run-length distribution, not a mean of "
            "per-hour thresholds); the threshold is the shortest run at which that "
            "conditional mean is negative with a 95% interval excluding zero and "
            f"at least {MIN_STREAK_SAMPLES} fills.",
        },
        "ofi": {
            "c_depth": c_depth,
            "z_score": inputs.z_score,
            "v_ref": v_ref,
            "beta_vol": beta_vol,
            "pull_multiplier": inputs.pull_multiplier,
            "widen_offset_multiplier": inputs.widen_multiplier,
            "consecutive_fills_threshold": int(consecutive),
        },
        "fields": {
            "c_depth": {
                "value": c_depth,
                "window": {"start": window_start.isoformat(), "end": window_end.isoformat()},
                "sample_size": ofi_fit.get("windows"),
                "definition": "depth-normalised OFI at which P(one-tick move in the "
                "flow direction) reaches one half, times the volume scale at v_ref",
                "estimator": "logistic trigger fit, delta-method interval",
                # The interval is measured per partition. The refit combiner
                # writes a sample-weighted mean of the values and would carry
                # the first partial's interval beside it, so the intervals
                # travel as per-partition labels and no combined value is
                # published with an interval measured on one partition.
                "ci_by_partition": [
                    f"{date}T{hour}: {_interval_text(ofi_fit.get('c_depth_ci'))}"
                    for date, hour in hours
                ],
                "pseudo_r2": ofi_fit.get("trigger_pseudo_r2"),
                "sign_agreement_moving": ofi_fit.get("sign_agreement_moving"),
                "source": "clob_events price_change top-of-book deltas",
            },
            "v_ref": {
                "value": v_ref,
                "window": {"start": window_start.isoformat(), "end": window_end.isoformat()},
                "sample_size": ofi_fit.get("volume_windows"),
                "definition": "trailing-24h traded shares at which psi = 1",
                "estimator": "geometric mean of the sample's trailing-24h volume",
                "source": "clob_trades; hourly buckets covering the trailing 24h",
            },
            "beta_vol": {
                "value": beta_vol,
                "window": {"start": window_start.isoformat(), "end": window_end.isoformat()},
                "sample_size": ofi_fit.get("volume_windows"),
                "definition": "elasticity of the depth-normalised impact to 24h volume",
                "estimator": "ratio of the logistic volume and flow coefficients, delta-method interval",
                "ci_by_partition": [
                    f"{date}T{hour}: {_interval_text(ofi_fit.get('beta_vol_ci'))}"
                    for date, hour in hours
                ],
                "pseudo_r2": ofi_fit.get("trigger_pseudo_r2"),
                "source": "clob_events + clob_trades",
            },
            "z_score": {
                "value": inputs.z_score,
                "window": {"start": window_start.isoformat(), "end": window_end.isoformat()},
                "sample_size": len(inputs.standardised),
                "definition": f"standardised OFI quantile at the {TRIGGER_BUDGET:.0%} trigger budget",
                "estimator": "empirical quantile of |10-event OFI sum| / pstdev",
                "trigger_budget": TRIGGER_BUDGET,
                "source": "clob_events top-of-book deltas",
            },
            "pull_multiplier": {
                "value": inputs.pull_multiplier,
                "window": {"start": window_start.isoformat(), "end": window_end.isoformat()},
                "sample_size": action_fit.get("events"),
                "definition": "multiple of the OFI threshold above which the quote is pulled",
                "at_corner": pull_at_corner,
                "corner": inputs.corner,
                "measured_grid_point": inputs.measured_pull,
                "policy": inputs.policy,
                "monotone_in_pull": action_fit.get("monotone_in_pull"),
                "pull_curve_direction": action_fit.get("pull_curve_direction"),
                # Lists of strings are unioned by the refit combiner while
                # booleans and numbers are taken from the first partial, so the
                # per-partition agreement on the corner travels as labels.
                "corner_partitions": [f"{date}T{hour}" for date, hour in hours]
                if pull_at_corner
                else [],
                "monotone_partitions": [f"{date}T{hour}" for date, hour in hours]
                if action_fit.get("monotone_in_pull")
                else [],
                "policy_by_partition": [f"{date}T{hour}: {inputs.policy}" for date, hour in hours],
                "note": (
                    "corner solution, not an optimum: the best point of the replay "
                    "is on the pull grid edge, so the measured rule is "
                    f"{inputs.policy!r} and the written value is the grid end that "
                    "implements it. No grid-edge value is reported as an optimum; "
                    "monotone_in_pull is the evidence that the corner is the "
                    "tape's answer rather than a coarse grid's."
                )
                if pull_at_corner
                else "interior optimum: the objective has an interior minimum",
                "estimator": "grid search minimising the per-event replay regret",
                "grid": list(PULL_MULTIPLIER_GRID),
                "best_grid_point": action_fit.get("best_grid_point"),
                "objective_at_corner": action_fit.get("corner_objective"),
                "pull_curve": action_fit.get("pull_curve"),
                "pull_cost": (
                    "forgone net of the fill it would have taken "
                    "(capture - measured per-event markout) + re-entry slippage "
                    "max(0, bid(t+h) - bid(t)) + forgone reward accrual "
                    f"{action_fit.get('forgone_accrual_per_share')!r} per share"
                ),
                "accrual_per_share_sec": action_fit.get("accrual_per_share_sec"),
                "accrual_included": action_fit.get("accrual_included"),
                "pull_minus_widen": action_fit.get("pull_minus_widen"),
                "source": "clob_events + clob_trades + ctf_maker_markout.json",
            },
            "widen_offset_multiplier": {
                "value": inputs.widen_multiplier,
                "window": {"start": window_start.isoformat(), "end": window_end.isoformat()},
                "sample_size": action_fit.get("events"),
                "definition": "widening offset in multiples of the measured micro-price drift",
                "estimator": "grid search minimizing the same replay objective",
                "grid": list(WIDEN_MULTIPLIER_GRID),
                "at_boundary": inputs.widen_at_boundary,
                "measured_grid_point": inputs.measured_widen,
                "boundary_partitions": [f"{date}T{hour}" for date, hour in hours]
                if inputs.widen_at_boundary
                else [],
                "grid_point_by_partition": [
                    f"{date}T{hour}: {inputs.measured_widen:g}" for date, hour in hours
                ],
                "pooling": (
                    "the refit combiner writes the sample-weighted mean of the "
                    "per-partition measured grid points; the combined number is a "
                    "pooled policy parameter, not a single measured optimum, and "
                    "the per-partition values are in grid_point_by_partition"
                ),
                "note": (
                    "never widen: the measured optimum is the physical boundary 0 "
                    "(a quote at the touch cannot be widened further). The engine "
                    "requires a positive multiple, and under the pull-everything "
                    "corner this branch is never reached, so the smallest positive "
                    "offset is written and is behaviourally inert"
                )
                if inputs.widen_at_boundary
                else "interior optimum: the objective has an interior minimum",
                "best_grid_point": action_fit.get("best_grid_point"),
                "source": "clob_events + clob_trades + ctf_maker_markout.json",
            },
            "consecutive_fills_threshold": {
                "value": int(consecutive),
                "window": {
                    "start": pd.Timestamp(
                        int(min((r["ts_ns"] for r in records), default=0)), unit="ns", tz="UTC"
                    ).isoformat(),
                    "end": pd.Timestamp(
                        int(max((r["ts_ns"] for r in records), default=0)), unit="ns", tz="UTC"
                    ).isoformat(),
                },
                # The fill sample is pooled over `streak_hours` and identical in
                # every partial, so it is not named `sample_size` (which the
                # combiner sums) and carries its own hours beside it.
                "fills": streak.get("fills"),
                "streak_hours": [f"{d}T{h}" for d, h in streak_hours],
                "run_length": streak.get("run_length"),
                "min_cell": streak.get("min_cell"),
                "definition": "length of a losing-fill run after which the next "
                "fill's measured net (capture - markout) is negative with a 95% "
                "interval excluding zero",
                "estimator": "run-length distribution of (capture - markout) per fill",
                "source": "clob_events + clob_trades",
            },
        },
        "ofi_model": ofi_fit,
        "action_replay": action_fit,
        "adverse_streak": streak,
        # The measured distribution of the model inputs this fit read, and the
        # measured null envelope a live window's sketch is compared against.
        # ``drift.threshold_curve`` is by live sample size because a smaller
        # window's statistic is noisier; the monitor reads it at its own n.
        "sketch": inputs.sketch,
        "drift": inputs.drift,
        # Raw sufficient statistics for the two quantiles the artifact's
        # fields are.  ``z_score`` is read off this histogram's merged CDF
        # (0.05 per bin) and the streak threshold off the additive sums in
        # ``adverse_streak.run_length``; neither is a per-partition quantile.
        "sufficient_statistics": {
            "schema": SCHEMA,
            "ofi_abs": linear_histogram(inputs.standardised, **Z_SCORE_HISTOGRAM),
            "streak_hours": [f"{d}T{h}" for d, h in streak_hours],
            "streak_fills": streak.get("fills"),
            "streak_min_cell": streak.get("min_cell"),
        },
    }
    return artifact
