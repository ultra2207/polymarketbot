"""Fit the volatility-breaker cooldown from measured post-jump recovery.

The breaker's hold was a structural prior (base 120s x severity**1.25,
clamped 15-900s). This fitter measures the quantity the hold exists for:
after a 60s mid-range jump beyond the dynamic breaker threshold, how
long until the trailing 60s range is back inside the threshold (a calm
window)? Events are detected on tape with the SAME threshold/window the
engine breaker uses; recovery time vs severity is fit log-log
(``recovery = base * severity**exponent``, OLS on uncensored events).

Publishes ``data/derived/volatility_cooldown.json`` atomically (complete
artifact only; a budget stop with too few events exits non-zero and the
previous artifact stays). Run by the measurement daemon; read by
``live.base`` through ``microstructure.load_cooldown_params``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.microstructure import (
    compute_dynamic_volatility_breaker_threshold,
)

log = get_logger("tools.fit_volatility_cooldown")

_REPO_ROOT = Path(__file__).resolve().parents[3]
OUT = _REPO_ROOT / "data" / "derived" / "volatility_cooldown.json"
WINDOW_S = 60.0
RECOVERY_CAP_S = 3600.0
MIN_EVENTS = 30


def _asset_events(ts_s: np.ndarray, mid: np.ndarray, spread_c: np.ndarray) -> list[tuple[float, float]]:
    """(severity, recovery_s) uncensored jump events for one token series."""
    events: list[tuple[float, float]] = []
    n = ts_s.size
    if n < 2:
        return events
    thresholds = np.array(
        [
            compute_dynamic_volatility_breaker_threshold(float(m), float(s))
            for m, s in zip(mid, spread_c)
        ]
    )
    ranges = np.full(n, np.nan)
    min_d: deque[int] = deque()
    max_d: deque[int] = deque()
    left = 0
    for i in range(n):
        cutoff = ts_s[i] - WINDOW_S
        while left < i and ts_s[left] < cutoff:
            left += 1
        while min_d and min_d[0] < left:
            min_d.popleft()
        while max_d and max_d[0] < left:
            max_d.popleft()
        while min_d and mid[min_d[-1]] >= mid[i]:
            min_d.pop()
        while max_d and mid[max_d[-1]] <= mid[i]:
            max_d.pop()
        min_d.append(i)
        max_d.append(i)
        if min_d and max_d:
            ranges[i] = (mid[max_d[0]] - mid[min_d[0]]) * 100.0

    i = 0
    while i < n:
        if not (np.isfinite(ranges[i]) and ranges[i] > thresholds[i]):
            i += 1
            continue
        severity = float(ranges[i] / thresholds[i])
        t0 = float(ts_s[i])
        j = i + 1
        recovered: float | None = None
        while j < n and float(ts_s[j]) - t0 <= RECOVERY_CAP_S:
            if np.isfinite(ranges[j]) and ranges[j] <= thresholds[j]:
                recovered = float(ts_s[j]) - t0
                break
            j += 1
        if recovered is not None and recovered > 0.0:
            events.append((severity, recovered))
            i = j
        else:
            # Censored (no calm window within cap or series end): skip the
            # search span so one long storm cannot spawn overlapping events.
            i = max(j, i + 1)
    return events


def _collect_events(roots: list[Path], budget_s: float, started: float) -> tuple[list[tuple[float, float]], int, int]:
    """Jump-recovery events per token, stitching each hour's minute parts.

    Tape layout is ``clob_events/date=*/hour=*/minute=*.parquet``; a token's
    series is continuous only across the concatenated hour (the same
    stitching ``fit_exit_microstructure`` uses), so recovery windows that
    cross a minute boundary still measure.
    """
    from polymarketbot.tools.fit_risk_calibration import _tob_states

    hour_dirs: list[Path] = []
    for root in roots:
        hour_dirs.extend(sorted(root.glob("clob_events/date=*/hour=*"), reverse=True))
        hour_dirs.extend(sorted(root.glob("date=*/hour=*"), reverse=True))
    events: list[tuple[float, float]] = []
    files_done = 0
    for hour_dir in hour_dirs:
        if time.monotonic() - started >= budget_s:
            break
        ts_parts: list[np.ndarray] = []
        asset_parts: list[np.ndarray] = []
        bid_parts: list[np.ndarray] = []
        ask_parts: list[np.ndarray] = []
        for path in sorted(hour_dir.glob("*.parquet")):
            if time.monotonic() - started >= budget_s:
                break
            try:
                states = _tob_states(path)
            except Exception as exc:  # noqa: BLE001 - one bad part must not kill the fit
                log.debug(f"skip {path}: {exc}")
                continue
            files_done += 1
            if states["ts"].size == 0:
                continue
            ts_parts.append(np.asarray(states["ts"], dtype=np.float64))
            asset_parts.append(np.asarray(states["asset"], dtype=object))
            bid_parts.append(np.asarray(states["bid"], dtype=np.float64))
            ask_parts.append(np.asarray(states["ask"], dtype=np.float64))
            del states
        if not ts_parts:
            continue
        ts_all = np.concatenate(ts_parts)
        asset_all = np.concatenate(asset_parts)
        mid_all = (np.concatenate(bid_parts) + np.concatenate(ask_parts)) / 2.0
        spread_all = (np.concatenate(ask_parts) - np.concatenate(bid_parts)) * 100.0
        ts_s_all = ts_all * 1e-9
        # One factorize+sort pass groups every token's series (a per-token
        # rescan of the hour array is quadratic and was the first run's
        # multi-minute stall).
        codes, _uniques = _factorize(asset_all)
        order = np.lexsort((ts_s_all, codes))
        codes_sorted = codes[order]
        starts = np.flatnonzero(np.diff(codes_sorted) != 0) + 1
        bounds = np.concatenate(([0], starts, [codes_sorted.size]))
        before = len(events)
        for k in range(len(bounds) - 1):
            lo, hi = int(bounds[k]), int(bounds[k + 1])
            if hi - lo < 2:
                continue
            sel = order[lo:hi]
            events.extend(
                _asset_events(
                    ts_s_all[sel],
                    mid_all[sel],
                    spread_all[sel],
                )
            )
        log.info(
            f"cooldown fit: {hour_dir} -> {len(events) - before} events "
            f"(total {len(events)}, {time.monotonic() - started:.0f}s elapsed)"
        )
    return events, files_done, len(hour_dirs)


def _factorize(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import pandas as pd

    codes, uniques = pd.factorize(values)
    return np.asarray(codes, dtype=np.int64), np.asarray(uniques, dtype=object)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds", type=float, default=240.0, help="tape-walk budget")
    ap.add_argument("--tape-root", default=None, help="override tape root (default: data/tape + data/tape_live)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    started = time.monotonic()
    roots = (
        [Path(args.tape_root)]
        if args.tape_root
        else [_REPO_ROOT / "data" / "tape_live", _REPO_ROOT / "data" / "tape"]
    )
    events, files_done, files_total = _collect_events(roots, float(args.seconds), started)
    elapsed = time.monotonic() - started
    log.info(
        f"cooldown fit: {len(events)} uncensored jump events from "
        f"{files_done}/{files_total} tape parts in {elapsed:.1f}s"
    )
    if len(events) < MIN_EVENTS:
        log.error(
            f"only {len(events)} events (< {MIN_EVENTS} minimum); not publishing, "
            "previous artifact (if any) stays in place"
        )
        return 1
    sev = np.array([e[0] for e in events], dtype=np.float64)
    rec = np.array([e[1] for e in events], dtype=np.float64)
    x = np.log(np.maximum(sev, 1e-9))
    y = np.log(np.maximum(rec, 1.0))
    slope, intercept = np.polyfit(x, y, 1)
    # The hold means "wait until calm": target the conditional p90 of
    # measured recoveries (residual quantile shift), not the median law —
    # a median hold requotes into a still-jumping book ~half the time.
    resid = y - (intercept + slope * x)
    shift = float(np.percentile(resid, 90))
    base = float(math.exp(intercept + shift))
    exponent = float(slope)
    if not (5.0 <= base <= 3600.0 and 0.1 <= exponent <= 4.0 and math.isfinite(base)):
        log.error(f"degenerate fit base={base:.1f}s exponent={exponent:.3f}; not publishing")
        return 1
    artifact = {
        "generated_at": time.time(),
        "base_cooldown_s": round(base, 3),
        "severity_exponent": round(exponent, 4),
        "p50_recovery_s": round(float(np.median(rec)), 3),
        "p90_recovery_s": round(float(np.percentile(rec, 90)), 3),
        "n_events": len(events),
        "n_files": files_done,
        "window_s": WINDOW_S,
        "definition": (
            "recovery = seconds from a trailing-60s mid-range jump beyond the "
            "dynamic breaker threshold until a trailing-60s range back inside "
            "the threshold; law = base * severity**exponent fit by OLS on "
            "log-log recovery, shifted to the conditional p90 residual so "
            "the hold covers measured recoveries at that severity"
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    tmp.replace(out)
    log.info(
        f"wrote {out}: base={base:.1f}s exponent={exponent:.3f} "
        f"p50={artifact['p50_recovery_s']}s p90={artifact['p90_recovery_s']}s "
        f"n={len(events)} (structural prior was base=120s exponent=1.25)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
