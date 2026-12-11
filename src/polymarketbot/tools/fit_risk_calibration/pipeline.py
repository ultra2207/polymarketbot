"""The driver: measure the panel, replay the decisions, publish the fit.

Both bounded-invocation branches live here so a budget stop always writes a
partial artifact and never a guessed coefficient.
"""

from __future__ import annotations

import argparse
import math
import time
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

from .artifact import _read_json, _write_json, _write_partial, read_accrual_rate
from .config import (
    OFI_WINDOW_EVENTS,
    PULL_MULTIPLIER_GRID,
    TRIGGER_BUDGET,
    WIDEN_MULTIPLIER_GRID,
    _parse_hours,
    log,
)
from .fits import (
    decision_events,
    fit_ofi,
    identified_coefficients,
    standardised_quantile,
    with_trigger,
)
from .panel import (
    _collect_panel,
    _hourly_volume,
    _panel_frame,
    _panel_sketch,
    _window_rows,
)
from .payload import ArtifactInputs, build_artifact
from .replay import _deepest_horizon, _nearest_horizon, replay_actions
from .streaks import _streak_cache_path, fill_sequences, streak_analysis
from .tape import _event_parts, _ofi_events, _print_series, _tob_states


def _load_panel(
    args: argparse.Namespace,
    hours: Sequence[tuple[str, str]],
    deadline: float | None,
) -> tuple[pd.DataFrame | None, list[float], list[dict[str, Any]]]:
    """The cached panel when it is current, else measure it from the roots.

    ``None`` panel means the invocation budget ended inside the measurement;
    the caller writes its partial artifact and the finished hours are cached.
    """
    std_path = args.panel.with_suffix(".std.parquet")
    if (
        args.panel.exists()
        and std_path.exists()
        and not args.rebuild
        and args.max_files is None
    ):
        panel = pd.read_parquet(args.panel)
        standardised = pd.read_parquet(std_path)["value"].to_numpy().tolist()
        log.info(
            f"panel: {panel.shape[0]:,} cached windows, "
            f"{len(standardised):,} standardised events from {args.panel}"
        )
        return panel, standardised, []
    standardised = []
    rows, complete = _collect_panel(
        hours,
        horizon_s=args.horizon,
        stale_s=args.horizon,
        max_files=args.max_files,
        standardised=standardised,
        workers=args.workers,
        deadline=deadline,
        events_root=args.events_root,
        panel_cache=args.panel_cache,
    )
    if not complete:
        return None, standardised, rows
    hourly = _hourly_volume(args.trades_root)
    panel = _panel_frame(rows, hourly, hours)
    if args.max_files is None:
        args.panel.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(args.panel, index=False)
        pd.DataFrame({"value": standardised}).to_parquet(std_path, index=False)
    log.info(f"panel: {panel.shape[0]:,} windows -> {args.panel}")
    return panel, standardised, []


def _panel_only_payload(
    panel: pd.DataFrame,
    hours: Sequence[tuple[str, str]],
    args: argparse.Namespace,
    started: float,
) -> dict[str, Any]:
    """The sketch artifact: the panel's measured distribution and drift envelope."""
    sketch, drift = _panel_sketch(panel)
    window_start = pd.Timestamp(int(panel["ts_ns"].min()), unit="ns", tz="UTC")
    window_end = pd.Timestamp(
        int(panel["ts_ns"].max()) + int(args.horizon * 1e9), unit="ns", tz="UTC"
    )
    return {
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "elapsed_s": round(time.time() - started, 1),
        "panel_only": True,
        "window": {"start": window_start.isoformat(), "end": window_end.isoformat()},
        "sample_size": {
            "windows": int(panel.shape[0]),
            "tokens": int(panel["asset"].nunique()),
            "hours": [f"{date}T{hour}" for date, hour in hours],
        },
        "source": {
            "events": str(args.events_root),
            "trades": str(args.trades_root),
            "panel": str(args.panel),
            "horizon_s": args.horizon,
            "ofi_window_events": OFI_WINDOW_EVENTS,
            "trigger_budget": TRIGGER_BUDGET,
        },
        "sketch": sketch,
        "drift": drift,
    }


def run_panel_only(
    args: argparse.Namespace,
    hours: Sequence[tuple[str, str]],
    output: Path,
    started: float,
) -> int:
    """Measure the panel and write its sketch, without the fill replay."""
    deadline = started + args.max_seconds if args.max_seconds > 0.0 else None
    panel, _standardised, _rows = _load_panel(args, hours, deadline)
    if panel is None:
        print(
            "panel-only: the invocation budget ended before the panel was "
            "measured; the finished hours are cached"
        )
        return 1
    payload = _panel_only_payload(panel, hours, args, started)
    existing = _read_json(output)
    if existing and existing.get("ofi") and not existing.get("partial"):
        # A published artifact keeps its coefficients and measured window;
        # the sketch is attached beside them so a panel-only run cannot
        # launder a stale fit into a fresh one.
        existing["sketch"] = payload["sketch"]
        existing["drift"] = payload["drift"]
        existing["panel_measurement"] = {
            key: payload[key]
            for key in ("generated_at", "window", "sample_size", "source")
        }
        payload = existing
    _write_json(output, payload)
    print(
        f"sketch n={payload['sketch']['n']} drift threshold="
        f"{payload['drift']['threshold']:.4g} -> {output} in "
        f"{time.time() - started:.1f}s"
    )
    return 0


def run_fit(
    args: argparse.Namespace,
    hours: Sequence[tuple[str, str]],
    output: Path,
    started: float,
) -> int:
    """Fit every gate coefficient and publish the artifact."""
    deadline = started + args.max_seconds if args.max_seconds > 0.0 else None
    markout = load_maker_markout(DEFAULT_MAKER_MARKOUT_PATH)
    markout_horizon = _nearest_horizon(markout)
    action_horizon = _deepest_horizon(markout)
    # The fill model's minimum order size: the smallest flow the repo's
    # measured fill table prices, so the replay uses the same execution.
    min_flow = float(args.min_flow) if args.min_flow is not None else float(DEFAULT_MIN_FLOWS[0])
    # Reward accrual a resting bid earns per share per second, measured by the
    # queue-value replay in queue_fit.json. A pull forgoes it while it is out
    # of the book; with no measured rate the pull branch is missing that cost
    # and the artifact records `accrual_source: absent` rather than a number.
    accrual_rate = read_accrual_rate()
    accrual_source = (
        "queue_fit.json measured accrual" if accrual_rate is not None else "absent"
    )
    accrual_rate = float(accrual_rate) if accrual_rate is not None else 0.0
    if not args.probe and accrual_rate <= 0.0:
        # Pulling is only comparable to widening when the pull pays the reward
        # it forgoes while out of the book.  Without a measured rate the pull
        # branch is missing a cost, so the corner decision would be biased
        # toward pulling: refuse to publish either multiplier.
        print(
            "not identified: queue_fit.json carries no measured "
            "reward_accrual_usd_per_share_sec, so the pull branch cannot be "
            "priced; run the queue fit first"
        )
        return 1

    if args.probe:
        date, hour = hours[0]
        part = _event_parts(date, hour, args.events_root)[0]
        probe_started = time.time()
        states = _ofi_events(_tob_states(part))
        known = np.isfinite(states["qb"]) & np.isfinite(states["qa"])
        standardised: list[float] = []
        rows = _window_rows(
            states,
            horizon_s=args.horizon,
            stale_s=args.horizon,
            standardised=standardised,
        )
        moves = [r for r in rows if math.isfinite(r["mid1"]) and r["mid1"] != r["mid0"]]
        print(
            f"probe {part.name}: {states['ts'].size:,} states "
            f"({int(known.sum()):,} with both best sizes), {len(rows):,} windows "
            f"({len(moves):,} with a measured move), "
            f"{len(standardised):,} standardised events, "
            f"{time.time() - probe_started:.1f}s"
        )
        return 0

    streak_hours = _parse_hours(args.streak_hours) if args.streak_hours else hours
    # One placement per horizon: the grid is the shortest measured markout
    # horizon, so a print cannot fill two placements of the same token.
    streak_grid = float(args.streak_grid or markout_horizon)
    streak_horizon = float(args.streak_horizon or streak_grid)
    if args.rebuild:
        for date, hour in streak_hours:
            _streak_cache_path(
                date, hour, streak_grid, streak_horizon, args.streak_cache
            ).unlink(missing_ok=True)
    # The fill replay runs first: it is the other full read of the hour, it is
    # cached per hour, and running it before the panel means a bounded
    # invocation always advances the measurement instead of repeating the
    # replay after a panel-only run.
    records, streak_complete = fill_sequences(
        streak_hours,
        grid_s=streak_grid,
        horizon_s=streak_horizon,
        min_flow=min_flow,
        workers=args.workers,
        deadline=deadline,
        events_root=args.events_root,
        trades_root=args.trades_root,
        streak_cache=args.streak_cache,
    )
    if not streak_complete:
        return _write_partial(
            output,
            started=started,
            stage="streak",
            hours=hours,
            detail=(
                "the invocation budget ended before every hour's fill replay; "
                f"the finished hours are cached under {args.streak_cache} and "
                "the next invocation resumes from them"
            ),
            windows=len(records),
            events_root=args.events_root,
            trades_root=args.trades_root,
        )
    streak = streak_analysis(records)
    print(f"streak fill sample: {streak.get('fills')}")

    panel, standardised, rows = _load_panel(args, hours, deadline)
    if panel is None:
        cache_note = (
            f"the finished hours are cached under {args.panel_cache}"
            if args.panel_cache is not None
            else "a custom root is not cached and the next invocation rereads it"
        )
        return _write_partial(
            output,
            started=started,
            stage="panel",
            hours=hours,
            detail=(
                "the invocation budget ended before every hour partition was "
                f"measured; {cache_note}"
            ),
            windows=len(rows),
            events_root=args.events_root,
            trades_root=args.trades_root,
        )

    if deadline is not None and time.time() > deadline:
        cache_note = (
            f"the panel is cached under {args.panel_cache}"
            if args.panel_cache is not None
            else "a custom root is not cached"
        )
        return _write_partial(
            output,
            started=started,
            stage="fit",
            hours=hours,
            detail=(
                "the invocation budget ended once the window panel was measured; "
                f"{cache_note} and the next invocation fits and replays from it"
            ),
            windows=int(panel.shape[0]),
            events_root=args.events_root,
            trades_root=args.trades_root,
        )

    sketch, drift = _panel_sketch(panel)

    z_score = standardised_quantile(standardised, TRIGGER_BUDGET)
    if z_score is None:
        z_score = float(panel["ofi_sum"].abs().max() or float("nan"))
        log.warning("standardised OFI empty; z_score falls back to the max window sum")

    ofi_fit = fit_ofi(panel)
    coefficients = identified_coefficients(ofi_fit)
    if coefficients is None:
        print(
            "not identified: impact/volume coefficients are missing -> "
            f"c_depth={ofi_fit.get('c_depth')} v_ref={ofi_fit.get('v_ref')} "
            f"beta_vol={ofi_fit.get('beta_vol')}"
        )
        return 1

    # Decision events: the gate's window where the flow is toxic on the bid.
    panel = with_trigger(panel, coefficients)
    # The gate only acts on a triggered window, so the replay prices the rule
    # on exactly the events where it chooses between pulling and widening.
    events = decision_events(panel)
    print(f"triggered decision events: {events.shape[0]:,}")

    if deadline is not None and time.time() > deadline:
        return _write_partial(
            output,
            started=started,
            stage="replay",
            hours=hours,
            detail=(
                "the invocation budget ended before the pull/widen replay; the "
                "window panel and the OFI fit are reproducible from the cached "
                "panel, so the next invocation starts at the replay"
            ),
            windows=int(panel.shape[0]),
            events_root=args.events_root,
            trades_root=args.trades_root,
        )

    action_fit: dict[str, Any] = {"events": 0}
    if not events.empty:
        prints = _print_series(hours, args.trades_root)
        event_threshold = events["threshold"].to_numpy()
        action_fit = replay_actions(
            events,
            prints,
            markout=markout,
            horizon_s=action_horizon,
            min_flow=min_flow,
            threshold=event_threshold,
            accrual_per_share_sec=accrual_rate,
        )
        print(f"action replay best grid point: {action_fit['best_grid_point']}")
        action_fit["accrual_rate_source"] = accrual_source
        sensitivity = replay_actions(
            events,
            prints,
            markout=markout,
            horizon_s=markout_horizon,
            min_flow=min_flow,
            threshold=event_threshold,
            accrual_per_share_sec=accrual_rate,
        )
        # The established control: the same replay with the share price only.
        action_fit["sensitivity"] = {
            "horizon_s": sensitivity["horizon_s"],
            "best_grid_point": sensitivity["best_grid_point"],
            "corner": sensitivity["corner"],
            "pull_at_edge": sensitivity["pull_at_edge"],
            "monotone_in_pull": sensitivity["monotone_in_pull"],
            "pull_minus_widen": sensitivity["pull_minus_widen"],
        }

    optimum = action_fit.get("best_grid_point") or {}
    measured_pull = float(optimum.get("pull_multiplier", PULL_MULTIPLIER_GRID[-1]))
    measured_widen = float(optimum.get("widen_offset_multiplier", 0.0))
    corner = action_fit.get("corner")
    widen_at_boundary = bool(action_fit.get("widen_at_boundary"))
    # The corner is a policy, not a number to read off: at the low pull edge the
    # measured rule is "pull on every triggered event, never widen", and at the
    # high edge it is "never pull, widen by the measured offset". Reporting the
    # grid value alone let a boundary look like an interior optimum.
    if corner == "pull_all":
        pull_multiplier = float(PULL_MULTIPLIER_GRID[0])
        policy = "pull on every triggered event; never widen"
    elif corner == "never_pull":
        pull_multiplier = float(PULL_MULTIPLIER_GRID[-1])
        policy = "never pull; widen by the measured offset"
    else:
        pull_multiplier = measured_pull
        policy = "interior optimum: pull only on the most extreme flow"
    # The engine refuses a non-positive widen offset, and 0 is the measured
    # boundary (a quote at the touch cannot be widened by less than nothing).
    # Under a pull-everything corner the widen branch is unreachable, so the
    # closest deployable offset is reported and the measured boundary travels
    # in the field beside it.
    positive_widen = [value for value in WIDEN_MULTIPLIER_GRID if value > 0.0]
    widen_multiplier = (
        measured_widen if measured_widen > 0.0 else float(min(positive_widen))
    )
    consecutive = streak.get("threshold")
    if consecutive is None:
        print("not identified: the adverse-fill run length never turns negative")
        return 1

    artifact = build_artifact(
        ArtifactInputs(
            args=args,
            started=started,
            panel=panel,
            standardised=standardised,
            hours=hours,
            streak_hours=streak_hours,
            records=records,
            streak=streak,
            ofi_fit=ofi_fit,
            action_fit=action_fit,
            sketch=sketch,
            drift=drift,
            coefficients=coefficients,
            z_score=z_score,
            pull_multiplier=pull_multiplier,
            widen_multiplier=widen_multiplier,
            measured_pull=measured_pull,
            measured_widen=measured_widen,
            corner=corner,
            policy=policy,
            widen_at_boundary=widen_at_boundary,
            accrual_source=accrual_source,
            accrual_rate=accrual_rate,
            markout_horizon=markout_horizon,
            action_horizon=action_horizon,
            streak_grid=streak_grid,
            streak_horizon=streak_horizon,
            min_flow=min_flow,
            consecutive=consecutive,
        )
    )
    _write_json(output, artifact)
    print(f"wrote {output} in {time.time() - started:.1f}s")
    return 0
