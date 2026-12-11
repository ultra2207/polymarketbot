"""Publishing a live-scoped reference and the rolling live refit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from polymarketbot.strategy.reward.risk_calibration_sketch import DRIFT_MIN_SAMPLE

from .artifact import (
    _artifact_hours,
    _finish,
    _read_json,
    _window_end,
    _window_span_hours,
)
from .intervals import _interval_bounds
from .models import LiveMeasurement
from .reporting import log

_REPO_ROOT = Path(__file__).resolve().parents[4]

#: The published artifact's ``consecutive_fills_threshold`` was measured with
#: this deepest markout horizon; the documented exact refit uses it.
REFIT_STREAK_HORIZON_S = 225.0

#: Wall-clock budget for one rolling refit, and the minimum spacing between
#: refit attempts (a failed refit must not spawn a process every poll).
REFIT_MAX_SECONDS = 240.0
REFIT_RETRY_S = 1800.0


class PublicationMixin:
    def _publish_live_reference(
        self,
        measurement: LiveMeasurement,
        artifact: Mapping[str, Any],
        now: float,
    ) -> tuple[bool, str | None]:
        """Publish the live-selected OFI fit as the monitor's own reference.

        The loaded research artifact stays the prior: its pull/widen/streak
        policy is retained verbatim under ``prior``.  The four OFI
        coefficients, the sketch, the drift envelope and the measured window
        all come from this live panel, so the reference describes the universe
        the bot actually quotes.  A live-scoped reference has its own measured
        window and is therefore not a narrow or mixed historical artifact.
        """
        fit = measurement.ofi
        if not isinstance(fit, Mapping):
            return False, "no live OFI fit to publish"
        prior = artifact.get("ofi")
        if not isinstance(prior, Mapping):
            return False, "the published artifact has no prior ofi block"
        missing = [
            key
            for key in (
                "pull_multiplier",
                "widen_offset_multiplier",
                "consecutive_fills_threshold",
            )
            if _finish(prior.get(key)) is None
        ]
        if missing:
            return False, f"the research prior has no measured policy fields {missing}"
        c_depth = _finish(fit.get("c_depth"))
        beta_vol = _finish(fit.get("beta_vol"))
        v_ref = _finish(fit.get("v_ref"))
        z_score = _finish(measurement.z_score)
        c_depth_ci = _interval_bounds(fit.get("c_depth_ci"))
        beta_vol_ci = _interval_bounds(fit.get("beta_vol_ci"))
        if (
            c_depth is None
            or c_depth <= 0.0
            or beta_vol is None
            or v_ref is None
            or v_ref <= 0.0
            or z_score is None
            or z_score <= 0.0
            or c_depth_ci is None
            or beta_vol_ci is None
        ):
            return False, "the live OFI fit has no publishable coefficients"
        panel = measurement.panel
        if panel is None or "ts_ns" not in getattr(panel, "columns", []):
            return False, "the live panel carries no measured window"
        ts = panel["ts_ns"].dropna()
        if ts.empty:
            return False, "the live panel has no rows"
        start = datetime.fromtimestamp(int(ts.min()) / 1e9, UTC).isoformat()
        end = datetime.fromtimestamp(int(ts.max()) / 1e9, UTC).isoformat()
        # The structural envelope is informational only (the OFI verdict is
        # decisive).  Keep the prior null curve instead of re-bootstrapping on
        # the same live panel: a null measured from the window under test
        # would absorb the very shift it is meant to describe.
        drift = artifact.get("drift")
        hours = [f"{date}T{hour}" for date, hour in measurement.hours]
        tokens = 0
        if "asset" in getattr(panel, "columns", []):
            tokens = int(panel["asset"].nunique())
        payload: dict[str, Any] = {
            "generated_at": datetime.fromtimestamp(now, UTC).isoformat(),
            "window": {"start": start, "end": end},
            "sample_size": {
                "windows": int(measurement.n),
                "tokens": tokens,
                "hours": hours,
            },
            "source": {
                "events": str(self.events_root),
                "trades": str(self.trades_root),
                "tape_root": str(self.tape_root),
                "live_scoped": True,
            },
            "live_scoped": True,
            "prior": {
                "artifact": str(self.artifact_path),
                "generated_at": artifact.get("generated_at"),
                "window": artifact.get("window"),
                "ofi": dict(prior),
                "live_scoped": bool(artifact.get("live_scoped")),
            },
            "ofi": {
                "c_depth": c_depth,
                "z_score": z_score,
                "v_ref": v_ref,
                "beta_vol": beta_vol,
                "pull_multiplier": float(prior["pull_multiplier"]),
                "widen_offset_multiplier": float(prior["widen_offset_multiplier"]),
                "consecutive_fills_threshold": int(
                    prior["consecutive_fills_threshold"]
                ),
                "widen_action_enabled": bool(
                    prior.get("widen_action_enabled", True)
                ),
            },
            "ofi_model": {
                "identified": True,
                "c_depth": c_depth,
                "c_depth_ci": list(c_depth_ci),
                "beta_vol": beta_vol,
                "beta_vol_ci": list(beta_vol_ci),
                "v_ref": v_ref,
                "coef_log_x": _finish(fit.get("coef_log_x")),
                "coef_log_x_se": _finish(fit.get("coef_log_x_se")),
                "windows": int(fit.get("windows") or measurement.n),
                "source": "live panel",
            },
            "sketch": measurement.sketch,
            "drift": drift,
            "definition": {
                "note": (
                    "Live-scoped OFI reference measured on the selected live "
                    "universe; the research artifact is retained as the prior "
                    "for the pull/widen/streak policy and for provenance."
                )
            },
        }
        self._write_backup()
        temporary = self._staging_path.with_name(self._staging_path.name + ".tmp")
        try:
            self.artifact_path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(
                json.dumps(payload, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.artifact_path)
        except (OSError, ValueError) as exc:
            return False, f"could not publish the live reference: {exc}"
        return True, None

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
            live_scoped=True,
        )
        if error is not None:
            return False, error
        # This refit is measured solely on the live rolling root.  Mark its
        # provenance and keep the previous artifact (the research prior, or a
        # previous live reference) verbatim beside it.
        artifact = _read_json(self.artifact_path)
        prior = artifact.get("ofi")
        payload["live_scoped"] = True
        payload["prior"] = {
            "artifact": str(self.artifact_path),
            "generated_at": artifact.get("generated_at"),
            "window": artifact.get("window"),
            "ofi": dict(prior) if isinstance(prior, Mapping) else None,
            "live_scoped": bool(artifact.get("live_scoped")),
        }
        source = payload.get("source")
        if isinstance(source, Mapping):
            source = dict(source)
            source["live_scoped"] = True
            payload["source"] = source
        else:
            payload["source"] = {
                "events": str(self.events_root),
                "trades": str(self.trades_root),
                "live_scoped": True,
            }
        try:
            staging.write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )
        except (OSError, ValueError) as exc:
            return False, f"could not mark the live-scoped refit: {exc}"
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
        live_scoped: bool = False,
    ) -> str | None:
        """Reject partial, mixed/stale-hour or coefficient-less refits.

        A live-scoped refit is allowed to have a smaller measured window than
        the research artifact: the smaller-window rule is for historical
        artifacts, not for the selected live universe's own reference.
        """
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
        if not live_scoped and previous_span_hours is not None and span < previous_span_hours:
            return (
                f"the refit window spans {span:.2f} h, smaller than the published "
                f"{previous_span_hours:.2f} h; keeping the previous artifact"
            )
        return None
