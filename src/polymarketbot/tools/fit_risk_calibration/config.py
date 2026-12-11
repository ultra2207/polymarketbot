"""Paths, grids and the stated measurement preferences of the risk-gate fitter.

Every value here is either a path to the tape/derived artifacts or a stated
preference (the trigger budget, the search grids).  The fitted coefficients
themselves are never defaults: they are measured from the tape by
:mod:`.fits` and :mod:`.calibration`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from polymarketbot.logs import get_logger

log = get_logger("fit_risk_calibration")

_REPO_ROOT = Path(__file__).resolve().parents[4]
EVENTS_ROOT = _REPO_ROOT / "data" / "tape" / "clob_events"
TRADES_ROOT = _REPO_ROOT / "data" / "tape" / "clob_trades"
PANEL_PATH = _REPO_ROOT / "data" / "derived" / "risk_calibration_panel.parquet"
OUTPUT_PATH = _REPO_ROOT / "data" / "derived" / "risk_calibration.json"
SKETCH_OUTPUT_PATH = _REPO_ROOT / "data" / "derived" / "risk_calibration_sketch.json"
QUEUE_FIT_PATH = _REPO_ROOT / "data" / "derived" / "queue_fit.json"

#: The partitions the published artifact was fitted on.  A custom
#: ``--events-root`` (the rolling tape) discovers its own partitions instead.
DEFAULT_FIT_HOURS = ("2026-11-06T05", "2026-11-06T09", "2026-11-06T13")

# Per-hour measurements, so a bounded invocation resumes from the last finished
# hour instead of re-reading the tape: the OFI window panel and the fill replay
# each cost one full read of the hour's event parts.
PANEL_CACHE = _REPO_ROOT / "data" / "derived" / "risk_panel"
STREAK_CACHE = _REPO_ROOT / "data" / "derived" / "risk_streak"

# The engine evaluates a quote at its reprice cadence (``live/base.py``) and
# compares the OFI summed over the last 10 events to the threshold.  Both are
# properties of the engine, not fitted quantities; they are recorded in the
# artifact's definition so a reader can see which horizon the fit prices.
DEFAULT_HORIZON_S = 2.0
OFI_WINDOW_EVENTS = 10

# The statistical branch fires on the top 5 % of measured events.  This is the
# one preference in the artifact: it is the operator's trigger budget, stated
# once, and ``z_score`` is the measured quantile that implements it.
TRIGGER_BUDGET = 0.05

# Minimum placements for a streak-length cell to be reported.
MIN_STREAK_SAMPLES = 30

#: The measured window a live startup gate is built from.  It is the same
#: trailing 24 h the volume variable (``beta_vol``/``v_ref``) is defined over:
#: a shorter window cannot see that volume, and a longer one measures a regime
#: the quote is not trading in.  This sizes the sample, it is not a threshold.
MEASUREMENT_WINDOW_HOURS = 24.0

# The grid the standardised-OFI histogram is measured on.  The pooled
# ``z_score`` is read off the merged counts, so every partition must use this
# one grid: 0.05 of |sum of 10-event OFI| / pstdev per bin, 0..50.  The
# measured 5 % tail sits near 8, i.e. ~160 bins from the edge, and the tail
# counts above 50 are refused rather than named.
Z_SCORE_HISTOGRAM = {"lo": 0.0, "hi": 50.0, "width": 0.05}

# Prices are quoted on a 0.01 or 0.001 tick, so the integer milli-price of a
# level is exact and 1001 distinct milli-prices cover a binary token's range.
# It is the stride of the (token, price) level key, chosen so two tokens can
# never collide on one level.
_PRICE_CODE_STRIDE = 1001

#: The columns of one window row: what the trigger fit regresses on and what the
#: pull/widen replay prices.  Named once so the per-hour cache writes exactly the
#: rows the fit reads, including for an hour that produced no window at all.
_WINDOW_COLUMNS = (
    "asset",
    "ts_ns",
    "tick",
    "windows",
    "n_events",
    "ofi_sum",
    "d_harm",
    "mid0",
    "mid1",
    "bid0",
    "ask0",
    "bid1",
    "ask1",
    "qb0",
    "qa0",
    "micro0",
)

# Search grid for the pull/widen pair. The grid is a search range, not a
# calibration: the optimum is reported together with the objective value and
# whether it sits on the physical boundary. The pull span is log-spaced 0.1-100
# so that "pull on every triggered event" (0.1) and "never pull" (100) are both
# inside the grid: a one-sided grid turned the old edge value into a false
# interior optimum.
PULL_MULTIPLIER_GRID = tuple(float(value) for value in np.geomspace(0.1, 100.0, 25))
# Widening cannot be negative (a quote at or above the touch is the touch), so
# 0.0 is the physical "never widen" boundary rather than a grid edge.
WIDEN_MULTIPLIER_GRID = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)


def _parse_hours(values: Sequence[str]) -> list[tuple[str, str]]:
    """``("YYYY-MM-DDTHH", ...)`` as ``(date, hour)`` partition pairs."""
    out = []
    for value in values:
        if "T" not in value:
            raise ValueError(f"hour must be YYYY-MM-DDTHH, got {value!r}")
        date, hour = value.split("T")
        out.append((date, hour))
    return out
