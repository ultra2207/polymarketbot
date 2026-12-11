"""The startup measurement behind ``live.base.measure_risk_calibration``.

The numbers the gate trades on are measured here from the rolling tape, never
read from an artifact; a tape that cannot support the gate is refused rather
than quoted on.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from polymarketbot.strategy.reward.measurement import (
    DEFAULT_MAKER_MARKOUT_PATH,
    load_maker_markout,
)
from polymarketbot.tools.ctf_quote_fill_horizon import DEFAULT_MIN_FLOWS

from .artifact import read_accrual_rate
from .config import (
    DEFAULT_HORIZON_S,
    MEASUREMENT_WINDOW_HOURS,
    TRIGGER_BUDGET,
)
from .fits import (
    decision_events,
    fit_ofi,
    identified_coefficients,
    standardised_quantile,
    with_trigger,
)
from .panel import measure_panel
from .replay import _deepest_horizon, _nearest_horizon, replay_actions
from .streaks import fill_sequences, streak_analysis
from .tape import _discover_hours, _print_series


class CalibrationRefusal(RuntimeError):
    """The measured tape cannot support the risk gate.

    The live engine refuses to start rather than quoting on a gate it could not
    measure.  The message names the stage and the measured sample so the
    operator can see which part of the tape is missing.
    """


def _trailing_hours(
    hours: Sequence[tuple[str, str]],
    window_hours: float = MEASUREMENT_WINDOW_HOURS,
) -> list[tuple[str, str]]:
    """The newest ``window_hours`` of ``hours``, on the partition clock."""
    stamps: list[tuple[pd.Timestamp, tuple[str, str]]] = []
    for date, hour in hours:
        try:
            stamps.append((pd.Timestamp(f"{date}T{hour}:00:00", tz="UTC"), (date, hour)))
        except ValueError:
            continue
    if not stamps:
        return []
    newest = max(stamp for stamp, _ in stamps)
    cutoff = newest - pd.Timedelta(hours=float(window_hours))
    return [partition for stamp, partition in stamps if stamp >= cutoff]


def measure_calibration(
    events_root: str | Path,
    trades_root: str | Path | None = None,
    hours: Sequence[tuple[str, str]] | None = None,
    *,
    horizon_s: float = DEFAULT_HORIZON_S,
    min_flow: float | None = None,
    workers: int = 1,
    deadline: float | None = None,
    streak_cache: str | Path | None = None,
    panel_cache: str | Path | None = None,
) -> dict[str, Any]:
    """Measure every coefficient the quote-level risk gate needs from a tape.

    This is the startup path behind ``live.base.measure_risk_calibration``: the
    numbers the gate trades on are measured here from the rolling tape, never
    read from an artifact.  The estimator for each is the fitter's:

    * ``c_depth`` / ``beta_vol`` / ``v_ref`` - :func:`fit_ofi`, logistic trigger
      fit over non-overlapping reprice-horizon windows (must be identified at
      5 % or the gate refuses);
    * ``z_score`` - empirical ``1 - TRIGGER_BUDGET`` quantile of the
      standardised 10-event OFI (measured, not assumed to be 3 sigma);
    * ``pull_multiplier`` / ``widen_offset_multiplier`` - :func:`replay_actions`
      grid search against the measured markout table.  When the replay has no
      measured fill (``filled_events == 0``) the two actions are indistinguishable
      there, so the gate acts at its measured OFI trigger (multiplier 1, the
      multiplicative identity of the fit's own threshold) and the basis says so;
    * ``consecutive_fills_threshold`` - the run length from
      :func:`streak_analysis`, or ``None`` when the tape's losing-fill runs
      never predict a further loss (the streak sub-breaker then has a measured
      empty support).

    ``hours`` defaults to every partition under ``events_root`` narrowed to the
    trailing :data:`MEASUREMENT_WINDOW_HOURS`, the same lookback the trailing
    24 h volume variable is defined over.
    """
    events = Path(events_root)
    trades = Path(trades_root) if trades_root is not None else events.parent / "clob_trades"
    selected = list(hours) if hours is not None else _discover_hours(events)
    selected = _trailing_hours(selected)
    if not selected:
        raise CalibrationRefusal(
            f"no event partitions in the trailing {MEASUREMENT_WINDOW_HOURS:g} h "
            f"of {events}; the OFI gate has no tape to measure from"
        )

    try:
        markout = load_maker_markout(DEFAULT_MAKER_MARKOUT_PATH)
    except (OSError, ValueError) as exc:
        raise CalibrationRefusal(
            f"the measured maker markout table cannot be loaded ({exc}); the "
            "pull/widen policy has no measured fill economics"
        ) from exc
    markout_horizon = _nearest_horizon(markout)
    action_horizon = _deepest_horizon(markout)
    min_flow = (
        float(min_flow) if min_flow is not None else float(DEFAULT_MIN_FLOWS[0])
    )

    accrual_rate = read_accrual_rate()
    accrual_rate = float(accrual_rate) if accrual_rate is not None else 0.0

    cache_root = (
        Path(streak_cache)
        if streak_cache is not None
        else events.parent / "risk_streak"
    )
    records, complete = fill_sequences(
        selected,
        grid_s=markout_horizon,
        horizon_s=action_horizon,
        min_flow=min_flow,
        workers=workers,
        deadline=deadline,
        events_root=events,
        trades_root=trades,
        streak_cache=cache_root,
    )
    if not complete:
        raise CalibrationRefusal(
            "the fill replay did not finish every partition inside the "
            f"measurement budget; {len(records)} fills measured"
        )
    streak = streak_analysis(records)

    try:
        panel, standardised = measure_panel(
            events,
            trades,
            selected,
            horizon_s=horizon_s,
            workers=workers,
            panel_cache=panel_cache,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise CalibrationRefusal(
            f"the OFI window panel could not be measured from {events} ({exc})"
        ) from exc
    if panel.empty:
        raise CalibrationRefusal(
            f"the OFI window panel is empty over {len(selected)} partition(s) "
            f"of {events}; the gate has no measured flow distribution"
        )

    z_score = standardised_quantile(standardised, TRIGGER_BUDGET)
    if z_score is None:
        raise CalibrationRefusal(
            "the standardised 10-event OFI sample is empty, so the statistical "
            "trigger quantile is unmeasured"
        )
    ofi_fit = fit_ofi(panel)
    coefficients = identified_coefficients(ofi_fit)
    if coefficients is None:
        raise CalibrationRefusal(
            "the OFI trigger fit is not identified on the measured tape "
            f"(c_depth={ofi_fit.get('c_depth')}, v_ref={ofi_fit.get('v_ref')}, "
            f"beta_vol={ofi_fit.get('beta_vol')}, "
            f"volume_windows={ofi_fit.get('volume_windows')}, "
            f"windows={panel.shape[0]})"
        )
    c_depth, v_ref, beta_vol = coefficients

    panel = with_trigger(panel, coefficients)
    events_frame = decision_events(panel)

    action_fit: dict[str, Any] = {"events": 0}
    if not events_frame.empty and accrual_rate > 0.0:
        prints = _print_series(selected, trades)
        action_fit = replay_actions(
            events_frame,
            prints,
            markout=markout,
            horizon_s=action_horizon,
            min_flow=min_flow,
            threshold=events_frame["threshold"].to_numpy(),
            accrual_per_share_sec=accrual_rate,
        )

    filled = int(action_fit.get("filled_events") or 0)
    optimum = action_fit.get("best_grid_point") or {}
    if filled > 0:
        pull_multiplier = float(optimum["pull_multiplier"])
        widen_multiplier = float(optimum["widen_offset_multiplier"])
        action_basis = (
            "grid-search minimum of the measured per-event replay regret over "
            f"{filled} measured fill(s)"
        )
    else:
        # No fill in the replay sample: pull and widen cost the same objective,
        # so any grid point is an artefact of slippage/accrual and cannot set
        # the action.  The gate then acts on the trigger the OFI model itself
        # measured - multiplier 1.0 is the identity of that threshold, not a
        # tuned number - and the widen branch is unreachable on a toxic event.
        pull_multiplier = 1.0
        widen_multiplier = 0.0
        action_basis = (
            "replay has no measured fill, so the pull/widen optimum is not "
            "identified; the gate acts at its measured OFI trigger "
            "(multiplier 1) and maintains on the widen branch"
        )

    window_start = pd.Timestamp(int(panel["ts_ns"].min()), unit="ns", tz="UTC")
    window_end = pd.Timestamp(
        int(panel["ts_ns"].max()) + int(horizon_s * 1e9), unit="ns", tz="UTC"
    )
    consecutive = streak.get("threshold")
    return {
        "c_depth": float(c_depth),
        "z_score": float(z_score),
        "v_ref": float(v_ref),
        "beta_vol": float(beta_vol),
        "pull_multiplier": pull_multiplier,
        "widen_offset_multiplier": widen_multiplier,
        "consecutive_fills_threshold": None if consecutive is None else int(consecutive),
        "basis": {
            "window": {"start": window_start.isoformat(), "end": window_end.isoformat()},
            "hours": [f"{date}T{hour}" for date, hour in selected],
            "windows": int(panel.shape[0]),
            "tokens": int(panel["asset"].nunique()),
            "standardised_events": int(len(standardised)),
            "trigger_budget": TRIGGER_BUDGET,
            "quantile": 1.0 - TRIGGER_BUDGET,
            "volume_windows": ofi_fit.get("volume_windows"),
            "identified": bool(ofi_fit.get("identified")),
            "fills": streak.get("fills"),
            "adverse_fills": streak.get("adverse_fills"),
            "action_events": int(action_fit.get("events") or 0),
            "action_fills": filled,
            "action_basis": action_basis,
            "accrual_rate_source": (
                "queue_fit.json measured accrual" if accrual_rate > 0.0 else "absent"
            ),
            "estimator": {
                "c_depth": "logistic trigger fit (fit_ofi)",
                "beta_vol": "ratio of the logistic volume and flow coefficients",
                "v_ref": "geometric mean of trailing-24h traded volume",
                "z_score": "empirical standardised-OFI quantile",
                "pull_widen": "per-event replay regret grid search",
                "streak": "losing-fill run-length distribution (Student t, 95%)",
            },
            "source": {"events": str(events), "trades": str(trades)},
        },
    }
