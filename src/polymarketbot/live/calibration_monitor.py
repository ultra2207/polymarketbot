"""Validate the loaded risk calibration against the live rolling tape.

The microstructure gate is fitted offline from all-market tape, while the live
bot quotes a yield-selected universe (~180 tokens).  A pooled distribution
sketch therefore drifts on token selection alone: ``mid0``, ``d_harm`` and
``n_events`` move when the universe changes, with no regime change at all.  A
raw sketch breach must not pull the book.

Three measurements decide what the loaded coefficients deserve:

1. **OFI consistency.**  The live window panel is refitted with the fitter's
   own ``fit_ofi`` and its measured standardised-OFI quantile.  The live and
   reference HC1 intervals must overlap for both ``c_depth`` and ``beta_vol``;
   that means the old gate still prices the regime, so the coefficients stay
   and nothing is pulled.  ``z_score`` and ``v_ref`` are logged only.
2. **Structural drift.**  Only if the OFI check cannot vouch for the gate is
   the live sketch compared with the artifact's reference sketch, excluding
   ``mid0`` (the price level).  The threshold is the artifact's measured null
   envelope at the live ``n``; the log names the breaching feature and
   quantile.  The published threshold was calibrated on the full feature set,
   so the comparison is conservative and says so.
3. **Rolling refit.**  An inconsistent OFI or a structural breach triggers the
   fitter on the live tape's last ``refit_hours``.  Only a complete artifact
   measured solely on the dedicated live root, with an advanced and not
   narrower measured window, is published.  The previous artifact and a backup
   are kept on any failure, and a failed or partial refit pulls every quote
   instead.

The monitor reads one dedicated live tape root (``<tape_root>/clob_events``
and ``<tape_root>/clob_trades``) and spawns the refit subprocess only.  It
never mutates an engine; the supervisor applies
:meth:`CalibrationMonitor.snapshot` at the tick boundary.  It also never
rewrites the artifact from a one-hour window: a panel-only rewrite would keep
the old measured ``window`` while changing its coefficients, which is exactly
the provenance laundering the loader refuses.  Coefficients are validated in
place and replaced only by a complete rolling refit.

No poll raises into the loop: every failure becomes ``last_error`` plus the
state the loop should apply.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.risk_calibration_sketch import (
    DRIFT_MIN_SAMPLE,
    QUANTILE_GRID,
    drift_statistic,
    drift_threshold,
)

log = get_logger("calibration_monitor")

_REPO_ROOT = Path(__file__).resolve().parents[3]

#: Model inputs compared for regime drift.  ``mid0`` is deliberately absent:
#: the live universe is selected for reward yield, so its price level differs
#: from the all-market research panel without any change in toxicity.  The
#: artifact's threshold curve was bootstrapped on all five features; excluding
#: the price level makes the test conservative and the log states it.
STRUCTURAL_FEATURES: tuple[str, ...] = ("abs_ofi_sum", "n_events", "d_harm", "micro0")
EXCLUDED_FEATURE = "mid0"

#: The published artifact's ``consecutive_fills_threshold`` was measured with
#: this deepest markout horizon; the documented exact refit uses it.
REFIT_STREAK_HORIZON_S = 225.0

#: Wall-clock budget for one rolling refit, and the minimum spacing between
#: refit attempts (a failed refit must not spawn a process every poll).
REFIT_MAX_SECONDS = 240.0
REFIT_RETRY_S = 1800.0

#: Provisional-budget log throttle.
BUDGET_LOG_INTERVAL_S = 1800.0


@dataclass(frozen=True)
class MonitorState:
    """What the supervisor needs to apply at the next tick boundary."""

    pull: bool = False
    validated: bool = False
    statistic: float | None = None
    threshold: float | None = None
    live_n: int = 0
    last_error: str | None = None
    last_check_ts: float | None = None


@dataclass(frozen=True)
class OfiVerdict:
    """Whether the live OFI fit agrees with the artifact's coefficients."""

    consistent: bool
    detail: str


@dataclass(frozen=True)
class LiveMeasurement:
    """One measured live window: sketch, row count and live OFI fit."""

    sketch: dict[str, Any]
    n: int
    ofi: dict[str, Any] | None
    z_score: float | None
    #: Observed span of the panel's rows, not the requested window: a partition
    #: that has only been recording for a minute must not look like a quiet hour.
    span_hours: float = 1.0


def _read_json(path: Path) -> dict[str, Any]:
    """The artifact's object, or an empty one when absent or unreadable."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}


def _finish(value: Any) -> float | None:
    """``value`` as a finite float, else ``None``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _window_end(payload: Mapping[str, Any]) -> float | None:
    """Epoch seconds of the artifact's measured ``window.end``, if readable."""
    window = payload.get("window") if isinstance(payload, Mapping) else None
    if not isinstance(window, Mapping):
        return None
    text = window.get("end") or window.get("end_utc")
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        parsed = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def _smallest_curve_n(curve: Any) -> int | None:
    """The drift curve's smallest measured sample size, if available."""
    if not isinstance(curve, Mapping):
        return None
    curve = curve.get("threshold_curve", curve)
    sizes = curve.get("sizes") if isinstance(curve, Mapping) else None
    if not isinstance(sizes, Sequence) or isinstance(sizes, (str, bytes)):
        return None
    values = [_finish(size) for size in sizes]
    positive = [value for value in values if value is not None and value > 0.0]
    return int(min(positive)) if positive else None


def _reduced_sketch(sketch: Mapping[str, Any]) -> dict[str, Any]:
    """The structural part of a sketch, excluding the price-level feature."""
    grid = [float(level) for level in sketch.get("quantiles") or QUANTILE_GRID]
    values = sketch.get("values") or {}
    scales = sketch.get("scales") or {}
    features = [
        feature
        for feature in STRUCTURAL_FEATURES
        if isinstance(values.get(feature), Sequence)
    ]
    return {
        "features": features,
        "quantiles": grid,
        "n": int(sketch.get("n") or 0),
        "values": {
            feature: list(values[feature])
            for feature in features
            if isinstance(values.get(feature), Sequence)
        },
        "scales": {
            feature: float(scales[feature])
            for feature in features
            if _finish(scales.get(feature)) is not None
        },
    }


def _largest_breach(
    live_sketch: Mapping[str, Any], reference_sketch: Mapping[str, Any]
) -> str:
    """The feature/quantile contributing the largest standardised distance."""
    grid = [float(level) for level in reference_sketch.get("quantiles") or QUANTILE_GRID]
    live_values = live_sketch.get("values") or {}
    reference_values = reference_sketch.get("values") or {}
    reference_scales = reference_sketch.get("scales") or {}
    best: tuple[float, str, float, float, float] | None = None
    for feature in reference_sketch.get("features", ()):
        reference_row = reference_values.get(feature)
        live_row = live_values.get(feature)
        if not reference_row or not live_row:
            continue
        scale = _finish(reference_scales.get(feature)) or 1.0
        if scale <= 0.0:
            scale = 1.0
        for index, (live_value, reference_value) in enumerate(
            zip(live_row, reference_row)
        ):
            live_f = _finish(live_value)
            reference_f = _finish(reference_value)
            if live_f is None or reference_f is None:
                continue
            distance = ((live_f - reference_f) / scale) ** 2
            if best is None or distance > best[0]:
                level = grid[index] if index < len(grid) else float(index)
                best = (distance, feature, level, live_f, reference_f)
    if best is None:
        return "no shared feature value can be compared"
    distance, feature, level, live_f, reference_f = best
    return (
        f"{feature} at q={level:g}: live={live_f:.6g} reference={reference_f:.6g} "
        f"(standardised squared distance {distance:.4g})"
    )


def structural_drift(
    live_sketch: Mapping[str, Any],
    reference_sketch: Mapping[str, Any],
    curve: Any,
    n: int,
) -> tuple[float, float, str]:
    """``(statistic, threshold, breach_detail)`` on the structural features.

    ``breach_detail`` names the largest breaching feature/quantile.  It is an
    empty string when the statistic does not exceed the threshold.
    """
    reduced_live = _reduced_sketch(live_sketch)
    reduced_reference = _reduced_sketch(reference_sketch)
    if not reduced_reference["features"]:
        raise ValueError("the reference sketch carries no structural feature")
    statistic = drift_statistic(reduced_live, reduced_reference)
    threshold = drift_threshold(curve, n)
    detail = "" if statistic <= threshold else _largest_breach(reduced_live, reduced_reference)
    return statistic, threshold, detail


def _interval_bounds(interval: Any) -> tuple[float, float] | None:
    """Finite ``(low, high)`` bounds of a measured interval, else ``None``."""
    if (
        not isinstance(interval, Sequence)
        or isinstance(interval, (str, bytes))
        or len(interval) < 2
    ):
        return None
    first = _finish(interval[0])
    second = _finish(interval[1])
    if first is None or second is None:
        return None
    return (min(first, second), max(first, second))


def _intervals_overlap(live: Any, reference: Any) -> bool | None:
    """Whether two measured intervals share any value; ``None`` if either is absent."""
    live_bounds = _interval_bounds(live)
    reference_bounds = _interval_bounds(reference)
    if live_bounds is None or reference_bounds is None:
        return None
    return live_bounds[0] <= reference_bounds[1] and reference_bounds[0] <= live_bounds[1]


def _ratio_note(live_value: float | None, reference_value: float | None) -> str:
    """Informational live/reference value and ratio; never a verdict."""
    if live_value is None or reference_value is None:
        return "unmeasured"
    ratio = live_value / reference_value if reference_value != 0.0 else math.inf
    return f"live={live_value:.4g} artifact={reference_value:.4g} ratio={ratio:.3g}"


def _overlap_note(
    overlap: bool | None,
    live_value: float | None,
    live_interval: Any,
    reference_value: float | None,
    reference_interval: Any,
) -> str:
    """Readable decision line for one coefficient comparison."""
    state = "overlap" if overlap else "no overlap" if overlap is False else "unmeasurable"
    live_text = "unmeasured" if live_value is None else f"{live_value:.4g}"
    reference_text = (
        "unmeasured" if reference_value is None else f"{reference_value:.4g}"
    )
    return (
        f"live={live_text} CI={live_interval} artifact={reference_text} "
        f"CI={reference_interval} ({state})"
    )


def live_ofi_consistency(
    live_ofi: Mapping[str, Any],
    live_z_score: float | None,
    artifact: Mapping[str, Any],
) -> OfiVerdict:
    """Whether the live and reference HC1 intervals overlap for the two slopes.

    ``c_depth`` and ``beta_vol`` are the identified coefficients: the live
    ``fit_ofi`` returns their HC1 intervals and the artifact stores the
    intervals measured on its own panel.  Two measured sampling intervals that
    do not overlap are evidence the live regime differs.  A missing interval on
    either side cannot vouch for the gate, so it is not consistent.

    ``z_score`` and ``v_ref`` are logged with their ratios for the operator but
    never decide: the artifact stores no interval for either, and an invented
    relative band would be a calibration default, not a measurement.
    """
    model = artifact.get("ofi_model")
    reference_model: Mapping[str, Any] = model if isinstance(model, Mapping) else {}
    reference = artifact.get("ofi") if isinstance(artifact.get("ofi"), Mapping) else artifact

    live_c_depth = _finish(live_ofi.get("c_depth"))
    live_beta = _finish(live_ofi.get("beta_vol"))
    art_c_depth = _finish(reference.get("c_depth")) or _finish(reference_model.get("c_depth"))
    art_beta = _finish(reference.get("beta_vol")) or _finish(reference_model.get("beta_vol"))

    depth_overlap = _intervals_overlap(
        live_ofi.get("c_depth_ci"), reference_model.get("c_depth_ci")
    )
    beta_overlap = _intervals_overlap(
        live_ofi.get("beta_vol_ci"), reference_model.get("beta_vol_ci")
    )
    missing = [
        name
        for name, value in (
            ("live c_depth_ci", live_ofi.get("c_depth_ci")),
            ("reference c_depth_ci", reference_model.get("c_depth_ci")),
            ("live beta_vol_ci", live_ofi.get("beta_vol_ci")),
            ("reference beta_vol_ci", reference_model.get("beta_vol_ci")),
        )
        if _interval_bounds(value) is None
    ]

    z_note = _ratio_note(live_z_score, _finish(reference.get("z_score")))
    v_ref_note = _ratio_note(
        _finish(live_ofi.get("v_ref")),
        _finish(reference.get("v_ref")) or _finish(reference_model.get("v_ref")),
    )
    detail = (
        "c_depth "
        + _overlap_note(
            depth_overlap,
            live_c_depth,
            live_ofi.get("c_depth_ci"),
            art_c_depth,
            reference_model.get("c_depth_ci"),
        )
        + "; beta_vol "
        + _overlap_note(
            beta_overlap,
            live_beta,
            live_ofi.get("beta_vol_ci"),
            art_beta,
            reference_model.get("beta_vol_ci"),
        )
        + f"; z_score informational ({z_note}); v_ref informational ({v_ref_note})"
    )
    if missing:
        return OfiVerdict(False, f"missing measured interval(s) {missing}; {detail}")
    return OfiVerdict(bool(depth_overlap and beta_overlap), detail)


def provisional_deadline(
    now: float, live_n: int, need: int, observed_hours: float
) -> float | None:
    """When the measured rows/hour will reach ``need`` windows, or ``None``.

    ``observed_hours`` is the span the panel's rows actually cover, so a
    partition that has only been recording for a minute is not mistaken for a
    quiet hour.  A window with no rows yields no measured rate and no deadline.
    """
    if live_n <= 0 or need <= 0:
        return None
    span_hours = max(float(observed_hours), 1.0 / 3600.0)
    rows_per_hour = live_n / span_hours
    if rows_per_hour <= 0.0:
        return None
    return now + max(0, need - live_n) / rows_per_hour * 3600.0


def _discover_partitions(root: Path) -> list[tuple[str, str]]:
    """Every ``date=/hour=`` partition with at least one part under ``root``."""
    out: list[tuple[str, str]] = []
    for date_dir in sorted(Path(root).glob("date=*")):
        date = date_dir.name.split("=", 1)[1]
        for hour_dir in sorted(date_dir.glob("hour=*")):
            hour = hour_dir.name.split("=", 1)[1]
            if any(hour_dir.glob("*.parquet")):
                out.append((date, hour))
    return out


def _partition_start(partition: tuple[str, str]) -> datetime | None:
    """UTC hour start of a ``(date, hour)`` partition label, or ``None``."""
    date, hour = partition
    try:
        return datetime.strptime(f"{date} {hour}", "%Y-%m-%d %H").replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return None


def live_partitions(
    root: Path,
    hours_back: float,
    now: datetime | None = None,
) -> list[tuple[str, str]]:
    """Partitions inside the real lookback, as one contiguous hourly run.

    Partition names are wall-clock labels, not a recency ordering: a root may
    hold days-old historical tape beside a short current tape.  Only partitions
    whose hour interval intersects ``[now - hours_back, now]`` are eligible,
    and the returned run must be contiguous (no missing hour) so a historical
    partition can never inflate the measured span or join a refit.
    """
    moment = now or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    start = moment - timedelta(hours=float(hours_back))
    candidates: list[tuple[datetime, tuple[str, str]]] = []
    for partition in _discover_partitions(root):
        stamp = _partition_start(partition)
        if stamp is None:
            continue
        if stamp + timedelta(hours=1) <= start or stamp > moment:
            continue
        candidates.append((stamp, partition))
    if not candidates:
        return []
    candidates.sort(key=lambda item: item[0])
    run: list[tuple[datetime, tuple[str, str]]] = [candidates[-1]]
    for stamp, partition in reversed(candidates[:-1]):
        if run[0][0] - stamp != timedelta(hours=1):
            break
        run.insert(0, (stamp, partition))
    return [partition for _, partition in run]


def _artifact_hours(payload: Mapping[str, Any]) -> list[str] | None:
    """The hour labels an artifact says it was measured over, if present."""
    for key in ("sample_size", "source", "window"):
        block = payload.get(key)
        if not isinstance(block, Mapping):
            continue
        hours = block.get("hours")
        if (
            isinstance(hours, Sequence)
            and not isinstance(hours, (str, bytes))
            and len(hours) > 0
        ):
            return [str(hour) for hour in hours]
    return None


def _window_span_hours(payload: Mapping[str, Any]) -> float | None:
    """Measured ``window.end - window.start`` in hours, or ``None``."""
    window = payload.get("window")
    if not isinstance(window, Mapping):
        return None
    start = _finish(_timestamp(window.get("start") or window.get("start_utc")))
    end = _finish(_timestamp(window.get("end") or window.get("end_utc")))
    if start is None or end is None or end <= start:
        return None
    return (end - start) / 3600.0


def _timestamp(value: Any) -> float | None:
    """Epoch seconds of an ISO-8601 timestamp, or ``None``."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


class CalibrationMonitor:
    """Continuously validate the loaded risk calibration against live tape."""

    def __init__(
        self,
        artifact_path: str | Path,
        tape_root: str | Path,
        window_hours: float,
        refit_hours: float,
        poll_interval_s: float,
    ) -> None:
        if float(window_hours) <= 0.0:
            raise ValueError("window_hours must be positive")
        if float(refit_hours) <= 0.0:
            raise ValueError("refit_hours must be positive")
        if float(poll_interval_s) <= 0.0:
            raise ValueError("poll_interval_s must be positive")
        self.artifact_path = Path(artifact_path)
        # The live writer owns one dedicated root; the monitor derives the two
        # tape tables from it.  A historical fit root must never be readable
        # through this constructor.
        self.tape_root = Path(tape_root)
        self.events_root = self.tape_root / "clob_events"
        self.trades_root = self.tape_root / "clob_trades"
        self.window_hours = float(window_hours)
        self.refit_hours = float(refit_hours)
        self.poll_interval_s = float(poll_interval_s)

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._polling = False
        self._state = MonitorState()
        self._budget_deadline: float | None = None
        self._last_budget_log = 0.0
        self._last_span_log = 0.0
        self._validated_once = False
        self._next_refit_ts = 0.0
        self._last_transition: tuple[bool, bool] | None = None

        # A partial or failed refit must never overwrite the published artifact;
        # the fitter writes a ``partial`` payload on a bounded timeout.
        self._staging_path = self.artifact_path.with_name(
            f"{self.artifact_path.stem}.refit{self.artifact_path.suffix}"
        )
        self._backup_path = self.artifact_path.with_name(
            f"{self.artifact_path.stem}.backup{self.artifact_path.suffix}"
        )

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Start the background poller; idempotent and non-blocking."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop.clear()
            thread = threading.Thread(
                target=self._run, name="calibration-monitor", daemon=True
            )
            self._thread = thread
            thread.start()

    def stop(self) -> None:
        """Stop the poller and wait for an in-flight poll to finish."""
        self._stop.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            if self._stop.wait(self.poll_interval_s):
                break

    def snapshot(self) -> MonitorState:
        """The latest decision; never blocks on a poll and never raises."""
        with self._lock:
            return self._state

    # -- one poll ----------------------------------------------------------

    def poll_once(self) -> MonitorState:
        """Measure, decide, store.  Never raises into the caller."""
        with self._lock:
            if self._polling:
                return self._state
            self._polling = True
        try:
            now = time.time()
            state = self._evaluate(now)
        except Exception as exc:  # noqa: BLE001 - the loop must keep ticking
            now = time.time()
            with self._lock:
                previous = self._state
                state = MonitorState(
                    pull=previous.pull,
                    validated=previous.validated,
                    statistic=previous.statistic,
                    threshold=previous.threshold,
                    live_n=previous.live_n,
                    last_error=f"{type(exc).__name__}: {exc}",
                    last_check_ts=now,
                )
            log.warning(f"[CALIBRATION] poll failed: {type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                self._polling = False
        self._publish(state)
        return state

    def _publish(self, state: MonitorState) -> None:
        with self._lock:
            self._state = state
            if state.validated:
                self._validated_once = True
        transition = (state.pull, state.validated)
        if self._last_transition != transition:
            self._last_transition = transition
            if state.pull:
                log.error(
                    "[CALIBRATION] PULL ALL: the loaded gate could not be validated "
                    "against the live tape and the rolling refit failed; every quote "
                    f"is refused until a valid artifact is published ({state.last_error})"
                )
            elif state.validated:
                log.info(
                    "[CALIBRATION] coefficients VALIDATED against the live tape; "
                    f"gate stays on (n={state.live_n})"
                )
            else:
                log.info(
                    "[CALIBRATION] provisional: keeping the loaded coefficients while "
                    f"the live window grows (n={state.live_n}, {state.last_error})"
                )

    # -- evaluation --------------------------------------------------------

    def _evaluate(self, now: float) -> MonitorState:
        artifact = _read_json(self.artifact_path)
        reference = artifact.get("sketch")
        curve = artifact.get("drift")
        previous_end = _window_end(artifact)
        need = _smallest_curve_n(curve) or DRIFT_MIN_SAMPLE

        parts = self._live_partitions(now, self.window_hours)
        if not parts:
            return self._provisional(
                now,
                live_n=0,
                need=need,
                error=(
                    "no live tape partitions inside the last "
                    f"{self.window_hours * 60.0:.0f} min under {self.events_root}; "
                    "historical partitions outside the lookback do not count"
                ),
                allow_pull=False,
            )

        try:
            measurement = self._measure_live(parts)
        except Exception as exc:  # noqa: BLE001 - a transient read is not evidence
            return self._provisional(
                now,
                live_n=0,
                need=need,
                error=f"live panel measurement failed: {type(exc).__name__}: {exc}",
            )

        if measurement.span_hours < self.window_hours:
            # A current, partial hour is not a complete measurement window.
            # Nothing below may decide on it: no OFI verdict, no structural
            # comparison, no refit and no pull.
            self._log_span(now, measurement)
            return self._provisional(
                now,
                live_n=measurement.n,
                need=need,
                error=(
                    f"live panel covers {measurement.span_hours * 60.0:.0f} min of "
                    f"the configured {self.window_hours * 60.0:.0f} min window; "
                    f"ETA {max(0.0, self.window_hours - measurement.span_hours) * 60.0:.0f} "
                    "min of tape before it is evaluated"
                ),
                observed_hours=measurement.span_hours,
                allow_pull=False,
            )

        statistic = threshold = None
        breach = ""
        drift_error: str | None = None
        if reference and measurement.sketch:
            try:
                statistic, threshold, breach = structural_drift(
                    measurement.sketch, reference, curve, measurement.n
                )
            except Exception as exc:  # noqa: BLE001 - the OFI check still speaks
                drift_error = f"drift comparison failed: {type(exc).__name__}: {exc}"

        verdict: OfiVerdict | None = None
        if measurement.ofi is not None:
            try:
                verdict = live_ofi_consistency(
                    measurement.ofi, measurement.z_score, artifact
                )
            except Exception as exc:  # noqa: BLE001 - fall back to structural drift
                verdict = OfiVerdict(
                    False,
                    f"OFI comparison failed: {type(exc).__name__}: {exc}",
                )

        if verdict is not None and verdict.consistent:
            log.info(f"[CALIBRATION] live OFI fit is consistent: {verdict.detail}")
            return MonitorState(
                pull=False,
                validated=True,
                statistic=statistic,
                threshold=threshold,
                live_n=measurement.n,
                last_error=None,
                last_check_ts=now,
            )

        if measurement.n < need:
            return self._provisional(
                now,
                live_n=measurement.n,
                need=need,
                statistic=statistic,
                threshold=threshold,
                observed_hours=measurement.span_hours,
                error=(
                    f"live panel has {measurement.n} windows; the drift curve's "
                    f"smallest measured n is {need}"
                ),
            )

        if breach:
            log.warning(
                f"[CALIBRATION] structural drift {statistic:.4g} > measured "
                f"threshold {threshold:.4g} at n={measurement.n}; reference "
                f"threshold was calibrated on the full feature set and this "
                f"comparison excludes {EXCLUDED_FEATURE}. Largest breach: {breach}"
            )
        elif verdict is None and statistic is not None:
            # No usable OFI fit but the structural sketch matches: the only
            # measured evidence available agrees with the artifact.
            log.info(
                "[CALIBRATION] live OFI fit unavailable; structural sketch matches "
                f"the reference (statistic={statistic:.4g} <= threshold={threshold:.4g})"
            )
            return MonitorState(
                pull=False,
                validated=True,
                statistic=statistic,
                threshold=threshold,
                live_n=measurement.n,
                last_error=None,
                last_check_ts=now,
            )

        if verdict is not None:
            reason = verdict.detail
        elif breach:
            reason = f"structural drift breach: {breach}"
        else:
            reason = drift_error or (
                "the artifact carries no comparable sketch and the live OFI fit "
                "is unavailable"
            )
        return self._refit(
            now,
            measurement,
            reason=reason,
            statistic=statistic,
            threshold=threshold,
            previous_end=previous_end,
            need=need,
        )

    def _provisional(
        self,
        now: float,
        *,
        live_n: int,
        need: int,
        error: str | None,
        statistic: float | None = None,
        threshold: float | None = None,
        observed_hours: float | None = None,
        allow_pull: bool = True,
    ) -> MonitorState:
        """Stay on the loaded gate while the live window grows to ``need``."""
        previous = self.snapshot()
        if previous.pull:
            # Once pulling, only a validated artifact may restore the gate.
            return MonitorState(
                pull=True,
                validated=False,
                statistic=statistic,
                threshold=threshold,
                live_n=live_n,
                last_error=error,
                last_check_ts=now,
            )
        if self._validated_once:
            # A later quiet window is not evidence against an already validated
            # calibration, and the provisional budget was already spent.
            return MonitorState(
                pull=False,
                validated=True,
                statistic=statistic,
                threshold=threshold,
                live_n=live_n,
                last_error=error,
                last_check_ts=now,
            )
        if not allow_pull:
            # The window is not yet a complete measurement; its row rate cannot
            # create a budget and no decision may pull the book.
            return MonitorState(
                pull=False,
                validated=False,
                statistic=statistic,
                threshold=threshold,
                live_n=live_n,
                last_error=error,
                last_check_ts=now,
            )
        span = observed_hours if observed_hours and observed_hours > 0.0 else self.window_hours
        deadline = provisional_deadline(now, live_n, need, span)
        if deadline is not None:
            if self._budget_deadline is None:
                self._budget_deadline = deadline
            else:
                # Rates may look better on a later poll; the budget must not
                # slide forward and never expire.
                self._budget_deadline = min(self._budget_deadline, deadline)
            self._log_budget(now, live_n, need, span)
            if now >= self._budget_deadline:
                return MonitorState(
                    pull=True,
                    validated=False,
                    statistic=statistic,
                    threshold=threshold,
                    live_n=live_n,
                    last_error=(
                        f"provisional budget expired: the live window carries "
                        f"{live_n} windows over {span:g} h but the drift "
                        f"curve's smallest measured n is {need}, so the loaded "
                        "coefficients cannot be validated"
                    ),
                    last_check_ts=now,
                )
        return MonitorState(
            pull=False,
            validated=False,
            statistic=statistic,
            threshold=threshold,
            live_n=live_n,
            last_error=error,
            last_check_ts=now,
        )

    def _log_budget(
        self, now: float, live_n: int, need: int, observed_hours: float
    ) -> None:
        if self._budget_deadline is None:
            return
        if now - self._last_budget_log < BUDGET_LOG_INTERVAL_S and self._last_budget_log:
            return
        self._last_budget_log = now
        remaining = max(0.0, self._budget_deadline - now)
        log.info(
            "[CALIBRATION] provisional budget: the live panel measured "
            f"{live_n} windows over {observed_hours:g} h, the drift curve's "
            f"smallest measured n is {need}; ETA {remaining / 60.0:.0f} min"
        )

    def _refit(
        self,
        now: float,
        measurement: LiveMeasurement,
        *,
        reason: str,
        statistic: float | None,
        threshold: float | None,
        previous_end: float | None,
        need: int,
    ) -> MonitorState:
        if now < self._next_refit_ts:
            # A recent attempt failed; keep its verdict without re-spawning.
            previous = self.snapshot()
            return MonitorState(
                pull=previous.pull,
                validated=False,
                statistic=statistic,
                threshold=threshold,
                live_n=measurement.n,
                last_error=previous.last_error,
                last_check_ts=now,
            )
        self._next_refit_ts = now + REFIT_RETRY_S
        ok, error = self._run_refit(previous_end=previous_end, need=need)
        if ok:
            log.info(
                "[CALIBRATION] rolling refit published a fresh artifact "
                f"({reason}); gate stays on"
            )
            return MonitorState(
                pull=False,
                validated=True,
                statistic=statistic,
                threshold=threshold,
                live_n=measurement.n,
                last_error=None,
                last_check_ts=now,
            )
        return MonitorState(
            pull=True,
            validated=False,
            statistic=statistic,
            threshold=threshold,
            live_n=measurement.n,
            last_error=f"{reason}; rolling refit failed: {error}",
            last_check_ts=now,
        )

    # -- live measurement --------------------------------------------------

    def _live_partitions(
        self, now: float, hours_back: float
    ) -> list[tuple[str, str]]:
        moment = datetime.fromtimestamp(now, UTC)
        return live_partitions(self.events_root, hours_back, moment)

    def _log_span(self, now: float, measurement: LiveMeasurement) -> None:
        if now - self._last_span_log < BUDGET_LOG_INTERVAL_S and self._last_span_log:
            return
        self._last_span_log = now
        remaining_min = max(
            0.0, self.window_hours - measurement.span_hours
        ) * 60.0
        log.info(
            "[CALIBRATION] provisional window: the live panel covers "
            f"{measurement.span_hours * 60.0:.0f} min of the configured "
            f"{self.window_hours * 60.0:.0f} min; ETA {remaining_min:.0f} min of "
            "tape before the calibration is evaluated"
        )

    def _refit_partitions(self, now: float) -> list[tuple[str, str]]:
        return self._live_partitions(now, self.refit_hours)

    def _measure_live(self, hours: Sequence[tuple[str, str]]) -> LiveMeasurement:
        """Measure one live window panel with the fitter's own estimators."""
        from polymarketbot.strategy.reward.risk_calibration_sketch import (
            feature_sketch,
        )
        from polymarketbot.tools.fit_risk_calibration import (
            TRIGGER_BUDGET,
            fit_ofi,
            measure_panel,
            standardised_quantile,
        )

        panel, standardised = measure_panel(
            self.events_root, self.trades_root, hours
        )
        sketch = feature_sketch(panel)
        z_score = standardised_quantile(standardised, TRIGGER_BUDGET)
        ofi: dict[str, Any] | None
        try:
            ofi = fit_ofi(panel) if int(panel.shape[0]) > 1 else None
        except Exception as exc:  # noqa: BLE001 - the sketch still validates
            log.warning(
                f"[CALIBRATION] live OFI fit failed ({type(exc).__name__}: {exc}); "
                "falling back to the structural sketch comparison"
            )
            ofi = None
        span_hours = 0.0
        if int(panel.shape[0]) > 0 and "ts_ns" in panel.columns:
            span_hours = (
                int(panel["ts_ns"].max()) - int(panel["ts_ns"].min())
            ) / 3.6e12
        return LiveMeasurement(
            sketch=sketch,
            n=int(sketch.get("n") or 0),
            ofi=ofi,
            z_score=z_score,
            span_hours=span_hours,
        )

    # -- rolling refit -----------------------------------------------------

    def _run_refit(
        self,
        *,
        previous_end: float | None,
        need: int,
        now: float | None = None,
    ) -> tuple[bool, str | None]:
        """Run the full fitter on the live lookback and publish only if valid."""
        moment = time.time() if now is None else float(now)
        hours = self._refit_partitions(moment)
        if not hours:
            return False, (
                "no live tape partitions inside the last "
                f"{self.refit_hours:g} h under {self.events_root}"
            )
        requested = {f"{date}T{hour}" for date, hour in hours}
        previous_span = _window_span_hours(_read_json(self.artifact_path))
        self._write_backup()
        staging = self._staging_path
        try:
            staging.unlink(missing_ok=True)
        except OSError:
            pass
        cache_root = self.artifact_path.parent / "calibration_monitor"
        panel_path = cache_root / "risk_calibration_panel.parquet"
        # The fitter reuses a panel file whenever it exists, which would freeze
        # the rolling refit at the first window it ever measured.  Drop it so
        # every refit re-reads the tape's last ``refit_hours`` (the per-hour
        # streak cache remains valid and resumable).
        for stale in (panel_path, panel_path.with_suffix(".std.parquet")):
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass
        command = [
            sys.executable,
            "-m",
            "polymarketbot.tools.fit_risk_calibration",
            "--events-root",
            str(self.events_root),
            "--trades-root",
            str(self.trades_root),
            "--hours",
            *[f"{date}T{hour}" for date, hour in hours],
            "--output",
            str(staging),
            "--panel",
            str(cache_root / "risk_calibration_panel.parquet"),
            "--streak-cache",
            str(cache_root / "risk_streak"),
            "--streak-horizon",
            f"{REFIT_STREAK_HORIZON_S:g}",
            "--max-seconds",
            f"{REFIT_MAX_SECONDS:g}",
        ]
        env = os.environ.copy()
        source = str(_REPO_ROOT / "src")
        existing = env.get("PYTHONPATH")
        env["PYTHONPATH"] = source if not existing else source + os.pathsep + existing
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=REFIT_MAX_SECONDS + 60.0,
                check=False,
                cwd=str(_REPO_ROOT),
                env=env,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, f"fitter could not run: {type(exc).__name__}: {exc}"
        if completed.returncode != 0:
            output = (completed.stdout or completed.stderr or "").strip()
            return False, (
                f"fitter exit {completed.returncode}: {output[-500:] or 'no output'}"
            )
        payload = _read_json(staging)
        error = self._validate_refit(
            payload,
            previous_end=previous_end,
            previous_span_hours=previous_span,
            need=need,
            live_hours=requested,
        )
        if error is not None:
            return False, error
        try:
            os.replace(staging, self.artifact_path)
        except OSError as exc:
            return False, f"could not publish the refit: {exc}"
        return True, None

    def _write_backup(self) -> None:
        """Keep the published artifact as the pre-refit backup."""
        try:
            data = self.artifact_path.read_bytes()
        except OSError:
            return
        temporary = self._backup_path.with_name(self._backup_path.name + ".tmp")
        try:
            temporary.write_bytes(data)
            os.replace(temporary, self._backup_path)
        except OSError as exc:
            log.warning(f"[CALIBRATION] could not write the calibration backup: {exc}")

    def _validate_refit(
        self,
        payload: Mapping[str, Any],
        *,
        previous_end: float | None,
        previous_span_hours: float | None,
        need: int,
        live_hours: Sequence[str],
    ) -> str | None:
        """Reject partial, mixed/stale-hour, narrower or coefficient-less refits."""
        if not payload:
            return "the fitter wrote no artifact"
        if payload.get("partial"):
            return f"the fitter wrote a partial artifact at stage {payload.get('stage')!r}"
        ofi = payload.get("ofi")
        if not isinstance(ofi, Mapping):
            return "the refit artifact carries no ofi block"
        missing = [
            key
            for key in ("c_depth", "z_score", "v_ref", "beta_vol")
            if _finish(ofi.get(key)) is None
        ]
        if missing:
            return f"the refit artifact is missing measured OFI fields {missing}"
        sketch = payload.get("sketch")
        if not isinstance(sketch, Mapping) or not sketch.get("values"):
            return "the refit artifact carries no sketch"
        windows = int(sketch.get("n") or 0)
        floor = max(DRIFT_MIN_SAMPLE, int(need))
        if windows < floor:
            return (
                f"the refit sketch has {windows} windows, below the {floor} "
                "needed to validate a calibration"
            )
        end = _window_end(payload)
        if end is None:
            return "the refit artifact has no readable measured window"
        if previous_end is not None and end <= previous_end:
            return (
                "the refit window did not advance "
                f"({end:.0f} <= {previous_end:.0f})"
            )
        measured_hours = _artifact_hours(payload)
        if not measured_hours:
            return (
                "the refit artifact carries no measured hour list, so it cannot "
                "be proven to come from the live root alone"
            )
        requested = set(live_hours)
        extra = [hour for hour in measured_hours if hour not in requested]
        if extra:
            return (
                "the refit artifact mixes hours outside the live lookback "
                f"({extra[:4]}{'...' if len(extra) > 4 else ''})"
            )
        span = _window_span_hours(payload)
        if span is None:
            return "the refit artifact has no readable measured window span"
        if previous_span_hours is not None and span < previous_span_hours:
            return (
                f"the refit window spans {span:.2f} h, smaller than the published "
                f"{previous_span_hours:.2f} h; keeping the previous artifact"
            )
        return None
