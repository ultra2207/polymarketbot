"""The monitor: lifecycle, one poll, and the decision it publishes."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from polymarketbot.strategy.reward.risk_calibration_sketch import DRIFT_MIN_SAMPLE

from .artifact import _read_json, _smallest_curve_n, _window_end
from .budget import row_budget_eta
from .measurement import MeasurementMixin
from .models import LiveMeasurement, MonitorState, OfiVerdict
from .ofi import live_ofi_consistency
from .publication import REFIT_RETRY_S, PublicationMixin
from .reporting import log
from .sketch import EXCLUDED_FEATURE, structural_drift
from .tape import live_partitions

#: Throttle for repeated provisional/health log lines.
LOG_THROTTLE_S = 1800.0


class CalibrationMonitor(MeasurementMixin, PublicationMixin):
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
        self._last_row_log = 0.0
        self._last_span_log = 0.0
        self._last_health_at = 0.0
        self._last_health_text = ""
        self._validated_once = False
        self._next_refit_ts = 0.0
        self._last_transition: tuple[bool, bool] | None = None
        self._last_live_ofi: dict[str, Any] | None = None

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
                    "against the live tape and neither a live refit nor a "
                    "live-scoped publication succeeded; every quote is refused "
                    f"until a valid artifact is published ({state.last_error})"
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
            self._reset_live_stability()
            return self._provisional(
                now,
                live_n=0,
                need=need,
                error=(
                    "no live tape partitions inside the last "
                    f"{self.window_hours * 60.0:.0f} min under {self.events_root}; "
                    "historical partitions outside the lookback do not count"
                ),
            )

        try:
            measurement = self._measure_live(parts)
        except Exception as exc:  # noqa: BLE001 - a failed fit is not inconsistency
            log.warning(
                "[CALIBRATION] OFI fit INCONCLUSIVE (measurement failed; gate "
                f"kept, no refit or pull): {type(exc).__name__}: {exc}"
            )
            self._reset_live_stability()
            return self._provisional(
                now,
                live_n=0,
                need=need,
                error=f"live panel measurement failed (inconclusive): {type(exc).__name__}: {exc}",
            )

        if measurement.span_hours < self.window_hours:
            # A current, partial hour is not a complete measurement window.
            # Nothing below may decide on it: no OFI verdict, no structural
            # comparison, no refit and no pull.
            self._log_span(now, measurement)
            self._reset_live_stability()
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
            )

        if measurement.ofi is None:
            verdict = OfiVerdict(
                "inconclusive",
                "live OFI fit unavailable (the fit failed or the panel is too small)",
            )
        else:
            try:
                verdict = live_ofi_consistency(
                    measurement.ofi, measurement.z_score, artifact
                )
            except Exception as exc:  # noqa: BLE001 - a comparison failure is not evidence
                verdict = OfiVerdict(
                    "inconclusive",
                    f"OFI comparison failed: {type(exc).__name__}: {exc}",
                )

        if verdict.consistent:
            self._reset_live_stability()
            self._log_health("consistent", verdict.detail)
            return MonitorState(
                pull=False,
                validated=True,
                statistic=None,
                threshold=None,
                live_n=measurement.n,
                last_error=None,
                last_check_ts=now,
            )

        if measurement.n < need:
            self._reset_live_stability()
            return self._provisional(
                now,
                live_n=measurement.n,
                need=need,
                error=(
                    f"live panel has {measurement.n} windows; the drift curve's "
                    f"smallest measured n is {need}"
                ),
                observed_hours=measurement.span_hours,
            )

        if verdict.inconclusive:
            self._reset_live_stability()
            self._log_health("inconclusive", verdict.detail)
            return self._provisional(
                now,
                live_n=measurement.n,
                need=need,
                error=f"OFI fit inconclusive: {verdict.detail}",
                observed_hours=measurement.span_hours,
            )

        # Only a well-identified, sane, disjoint OFI fit may move the gate.
        # The structural sketch is context for the operator after that verdict;
        # a structural-only breach never refits or pulls.
        statistic = threshold = None
        breach = ""
        if reference and measurement.sketch:
            try:
                statistic, threshold, breach = structural_drift(
                    measurement.sketch, reference, curve, measurement.n
                )
            except Exception as exc:  # noqa: BLE001 - the OFI verdict stands
                log.warning(
                    f"[CALIBRATION] structural context unavailable: "
                    f"{type(exc).__name__}: {exc}"
                )
        self._log_health("inconsistent", verdict.detail)
        if breach:
            log.warning(
                f"[CALIBRATION] structural context: drift {statistic:.4g} > "
                f"threshold {threshold:.4g} at n={measurement.n}; reference "
                f"threshold was calibrated on the full feature set and this "
                f"comparison excludes {EXCLUDED_FEATURE}. Largest breach: {breach}"
            )

        # A sane, identified difference from the research artifact is expected
        # on the selected live universe.  Before adopting it, require the live
        # fit to agree with the immediately previous live fit under its own
        # measured uncertainty: one noisy poll is not a universe difference.
        if not self._record_live_fit(measurement.ofi):
            detail = (
                f"{verdict.detail}; the live fit differs but has not yet been "
                "reproduced by the previous poll, so the current gate is kept "
                "and no refit or pull is made"
            )
            log.warning(f"[CALIBRATION] live reference pending: {detail}")
            return self._provisional(
                now,
                live_n=measurement.n,
                need=need,
                error=detail,
                observed_hours=measurement.span_hours,
            )

        return self._adapt(
            now,
            measurement,
            artifact,
            reason=verdict.detail,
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
    ) -> MonitorState:
        """Stay on the loaded gate while the live window grows to ``need``.

        A complete but quiet window is not evidence the gate is wrong: the row
        budget is logged for the operator and never pulls.  Even a sane,
        inconsistent fit keeps the gate while its live replacement is being
        measured; only a failure of both publication routes may pull.
        """
        if self._validated_once:
            # A later quiet/inconclusive window is not evidence against an
            # already validated calibration.
            return MonitorState(
                pull=False,
                validated=True,
                statistic=statistic,
                threshold=threshold,
                live_n=live_n,
                last_error=error,
                last_check_ts=now,
            )
        if live_n < need and live_n > 0 and observed_hours and observed_hours > 0.0:
            self._log_row_budget(now, live_n, need, observed_hours)
        return MonitorState(
            pull=False,
            validated=False,
            statistic=statistic,
            threshold=threshold,
            live_n=live_n,
            last_error=error,
            last_check_ts=now,
        )

    def _log_row_budget(
        self, now: float, live_n: int, need: int, observed_hours: float
    ) -> None:
        """Informational row-rate ETA; it never changes the gate."""
        if now - self._last_row_log < LOG_THROTTLE_S and self._last_row_log:
            return
        self._last_row_log = now
        eta_s = row_budget_eta(live_n, need, observed_hours)
        if eta_s is None:
            return
        log.info(
            "[CALIBRATION] row budget (informational, no pull): the live panel "
            f"measured {live_n} windows over {observed_hours:g} h, the drift "
            f"curve's smallest measured n is {need}; ETA "
            f"{eta_s / 60.0:.0f} min"
        )

    def _adapt(
        self,
        now: float,
        measurement: LiveMeasurement,
        artifact: Mapping[str, Any],
        *,
        reason: str,
        statistic: float | None,
        threshold: float | None,
        previous_end: float | None,
        need: int,
    ) -> MonitorState:
        """Replace the research reference with a live-scoped one.

        A full live refit is preferred because it re-measures every policy
        coefficient.  If it cannot run (for example not enough live fills for
        the streak replay), the stable live OFI fit is published with the
        research policy retained as the prior.  Only when both routes fail does
        the monitor pull every quote.
        """
        refit_due = now >= self._next_refit_ts
        refit_error: str | None = None
        if refit_due:
            self._next_refit_ts = now + REFIT_RETRY_S
            ok, refit_error = self._run_refit(
                previous_end=previous_end, need=need
            )
            if ok:
                log.info(
                    "[CALIBRATION] rolling live refit published a fresh "
                    f"live-scoped artifact ({reason}); gate stays on"
                )
                self._reset_live_stability()
                return MonitorState(
                    pull=False,
                    validated=True,
                    statistic=statistic,
                    threshold=threshold,
                    live_n=measurement.n,
                    last_error=None,
                    last_check_ts=now,
                )
        ok, adopt_error = self._publish_live_reference(
            measurement, artifact, now
        )
        if ok:
            log.info(
                "[CALIBRATION] live-scoped OFI reference published from the "
                "selected live window; the research artifact is kept as the "
                f"prior ({reason}); gate stays on"
            )
            self._reset_live_stability()
            return MonitorState(
                pull=False,
                validated=True,
                statistic=statistic,
                threshold=threshold,
                live_n=measurement.n,
                last_error=None,
                last_check_ts=now,
            )
        if not refit_due:
            previous = self.snapshot()
            refit_error = previous.last_error or "a recent live refit failed"
        return MonitorState(
            pull=True,
            validated=False,
            statistic=statistic,
            threshold=threshold,
            live_n=measurement.n,
            last_error=(
                f"{reason}; live refit failed: {refit_error}; "
                f"live-scoped publish failed: {adopt_error}"
            ),
            last_check_ts=now,
        )

    # -- live measurement --------------------------------------------------

    def _live_partitions(
        self, now: float, hours_back: float
    ) -> list[tuple[str, str]]:
        moment = datetime.fromtimestamp(now, UTC)
        return live_partitions(self.events_root, hours_back, moment)

    def _log_health(self, status: str, detail: str) -> None:
        """Log the fit verdict, throttling an unchanged repeated line."""
        now = time.time()
        text = f"{status}: {detail}"
        if text == self._last_health_text and now - self._last_health_at < LOG_THROTTLE_S:
            return
        self._last_health_text = text
        self._last_health_at = now
        if status == "consistent":
            log.info(f"[CALIBRATION] OFI fit consistent: {detail}")
        elif status == "inconclusive":
            log.warning(
                "[CALIBRATION] OFI fit INCONCLUSIVE (gate kept; no structural "
                f"breach, refit or pull on it): {detail}"
            )
        else:
            log.warning(f"[CALIBRATION] OFI fit INCONSISTENT: {detail}")

    def _log_span(self, now: float, measurement: LiveMeasurement) -> None:
        if now - self._last_span_log < LOG_THROTTLE_S and self._last_span_log:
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

