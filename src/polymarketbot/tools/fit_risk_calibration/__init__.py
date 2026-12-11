"""Fit the microstructure risk-gate coefficients from the recorded tape.

The fitter is split by capability, one module each:

* :mod:`.config` - paths, grids and the stated measurement preferences;
* :mod:`.tape` - the recorded event/print tape as per-token numpy series;
* :mod:`.panel` - the OFI window panel and the trailing-24 h volume;
* :mod:`.fits` - the risk statistics (trigger and impulse regressions);
* :mod:`.replay` - the pull/widen replay against the measured markout;
* :mod:`.streaks` - the fill replay and the adverse-fill run lengths;
* :mod:`.calibration` - the startup measurement behind ``live/base.py``;
* :mod:`.artifact` - JSON artifact IO, and :mod:`.payload` - the published payload;
* :mod:`.pipeline` - the driver, and :mod:`.cli` - its argument surface.

This module re-exports the names the rest of the bot imports, so
``polymarketbot.tools.fit_risk_calibration`` stays the entry point.
"""

from __future__ import annotations

from .artifact import (
    _interval_text,
    _jsonable,
    _read_json,
    _write_json,
    _write_partial,
    read_accrual_rate,
)
from .calibration import CalibrationRefusal, _trailing_hours, measure_calibration
from .cli import build_parser, main
from .config import (
    _PRICE_CODE_STRIDE,
    _WINDOW_COLUMNS,
    DEFAULT_FIT_HOURS,
    DEFAULT_HORIZON_S,
    EVENTS_ROOT,
    MEASUREMENT_WINDOW_HOURS,
    MIN_STREAK_SAMPLES,
    OFI_WINDOW_EVENTS,
    OUTPUT_PATH,
    PANEL_CACHE,
    PANEL_PATH,
    PULL_MULTIPLIER_GRID,
    QUEUE_FIT_PATH,
    SKETCH_OUTPUT_PATH,
    STREAK_CACHE,
    TRADES_ROOT,
    TRIGGER_BUDGET,
    WIDEN_MULTIPLIER_GRID,
    Z_SCORE_HISTOGRAM,
    _parse_hours,
    log,
)
from .fits import (
    _ci,
    _gradient_ci,
    _logistic,
    _ols,
    decision_events,
    fit_ofi,
    identified_coefficients,
    standardised_quantile,
    with_trigger,
)
from .panel import (
    _append_standardised,
    _collect_panel,
    _hourly_volume,
    _panel_cache_path,
    _panel_frame,
    _panel_hour,
    _panel_sketch,
    _tick_of,
    _trailing_volume,
    _window_rows,
    measure_panel,
)
from .payload import ArtifactInputs, build_artifact
from .pipeline import _load_panel, _panel_only_payload, run_fit, run_panel_only
from .replay import (
    _deepest_horizon,
    _fill_flow,
    _markout_by_tick,
    _nearest_horizon,
    replay_actions,
)
from .streaks import _fill_hour, _streak_cache_path, fill_sequences, streak_analysis
from .tape import (
    _discover_hours,
    _event_parts,
    _flatten_changes,
    _last_change_per_level,
    _ofi_events,
    _part_mid_series,
    _print_series,
    _sell_prints,
    _tob_mid_series,
    _tob_states,
)

__all__ = [
    "DEFAULT_FIT_HOURS",
    "DEFAULT_HORIZON_S",
    "EVENTS_ROOT",
    "MEASUREMENT_WINDOW_HOURS",
    "MIN_STREAK_SAMPLES",
    "OFI_WINDOW_EVENTS",
    "OUTPUT_PATH",
    "PANEL_CACHE",
    "PANEL_PATH",
    "PULL_MULTIPLIER_GRID",
    "QUEUE_FIT_PATH",
    "SKETCH_OUTPUT_PATH",
    "STREAK_CACHE",
    "TRADES_ROOT",
    "TRIGGER_BUDGET",
    "WIDEN_MULTIPLIER_GRID",
    "Z_SCORE_HISTOGRAM",
    "_PRICE_CODE_STRIDE",
    "_WINDOW_COLUMNS",
    "ArtifactInputs",
    "CalibrationRefusal",
    "_append_standardised",
    "_ci",
    "_collect_panel",
    "_deepest_horizon",
    "_discover_hours",
    "_event_parts",
    "_fill_flow",
    "_fill_hour",
    "_flatten_changes",
    "_gradient_ci",
    "_hourly_volume",
    "_interval_text",
    "_jsonable",
    "_last_change_per_level",
    "_load_panel",
    "_logistic",
    "_markout_by_tick",
    "_nearest_horizon",
    "_ofi_events",
    "_ols",
    "_panel_cache_path",
    "_panel_frame",
    "_panel_hour",
    "_panel_only_payload",
    "_panel_sketch",
    "_parse_hours",
    "_part_mid_series",
    "_print_series",
    "_read_json",
    "_sell_prints",
    "_streak_cache_path",
    "_tick_of",
    "_tob_mid_series",
    "_tob_states",
    "_trailing_hours",
    "_trailing_volume",
    "_window_rows",
    "_write_json",
    "_write_partial",
    "build_artifact",
    "build_parser",
    "decision_events",
    "fill_sequences",
    "fit_ofi",
    "identified_coefficients",
    "log",
    "main",
    "measure_calibration",
    "measure_panel",
    "read_accrual_rate",
    "replay_actions",
    "run_fit",
    "run_panel_only",
    "standardised_quantile",
    "streak_analysis",
    "with_trigger",
]
