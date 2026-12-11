"""Measuring one live window with the fitter's own estimators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .intervals import _degenerate_interval, _intervals_overlap
from .models import LiveMeasurement
from .reporting import log


class MeasurementMixin:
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
                "treating the fit as INCONCLUSIVE and keeping the current gate"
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
            hours=tuple(hours),
            panel=panel,
        )

    # -- live-scoped reference ---------------------------------------------

    def _reset_live_stability(self) -> None:
        """Forget the previous live fit: only consecutive polls count as stable."""
        self._last_live_ofi = None

    def _live_fits_agree(
        self,
        current: Mapping[str, Any],
        previous: Mapping[str, Any],
    ) -> bool:
        """Whether two consecutive live fits are consistent with each other.

        The test is the fits' own measured uncertainty: both 95 % intervals
        must be usable and must overlap for ``c_depth`` and ``beta_vol``.  It
        is deliberately not a comparison with the research artifact, whose
        token universe is different by construction.
        """
        for key in ("c_depth_ci", "beta_vol_ci"):
            if _degenerate_interval(current.get(key)) is not None:
                return False
            if _degenerate_interval(previous.get(key)) is not None:
                return False
            if _intervals_overlap(current.get(key), previous.get(key)) is not True:
                return False
        return True

    def _record_live_fit(self, fit: Mapping[str, Any]) -> bool:
        """Store this fit and report whether it agrees with the previous poll."""
        previous = self._last_live_ofi
        self._last_live_ofi = dict(fit)
        if previous is None:
            return False
        return self._live_fits_agree(fit, previous)
