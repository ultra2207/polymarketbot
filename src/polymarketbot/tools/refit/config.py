"""Paths, artifact tables and the bounded-work constants of the refit block."""

from __future__ import annotations

from pathlib import Path

from polymarketbot.logs import get_logger
from polymarketbot.tools.pooling_stats import SCHEMA

log = get_logger("refit")

_REPO_ROOT = Path(__file__).resolve().parents[4]
TAPE_ROOT = _REPO_ROOT / "data" / "tape"
DERIVED_DIR = _REPO_ROOT / "data" / "derived"
PARTIALS_ROOT = DERIVED_DIR / "fit_partials"
STATE_PATH = DERIVED_DIR / "refit_state.json"

DEFAULT_MAX_PARTITIONS = 1
DEFAULT_PARTITION_TIMEOUT_S = 60.0
#: A fresh state has no warm panel/caches; the first bounded run may take 300 s.
DEFAULT_FIRST_RUN_TIMEOUT_S = 300.0
#: The whole invocation stops starting new fits past this ceiling.
DEFAULT_INVOCATION_BUDGET_S = 600.0

#: Artifact -> the sample-size cell that weights its combination.  The path is
#: read from each partial; a partial without a positive value on this path is
#: rejected rather than weighted by a guessed 1.0.
ARTIFACTS: dict[str, tuple[str, ...]] = {
    "queue_fit": ("sample_size", "prints"),
    "queue_value": ("sample_size",),
    "risk_calibration": ("sample_size", "windows"),
    "deskew_calibration": ("sample_size", "round_trips"),
    "reserve_calibration": ("sample_size", "horizon_shocks"),
}

#: Artifacts written by one fitter invocation.
_QUEUE_FAMILY = ("queue_fit", "queue_value")

#: Minimum combined sample, in the units of :data:`ARTIFACTS`, before an
#: artifact may be published.  These are the fitters' own floors, not invented
#: statistics: ``fit_queue_model`` refuses a print-level fit below
#: ``KYLE_MIN_EVENTS`` (1000 samples), ``fit_risk_calibration`` refuses a
#: streak cell below ``MIN_STREAK_SAMPLES`` (30 fills/windows), the
#: ``--min-bucket`` default of ``fit_deskew_calibration`` is 50 observations,
#: and the ``--min-obs`` default of ``fit_reserve`` is 3 shocks.  A queue-value
#: trial is a replay of one measured book, so one trial is a measurement.
MIN_SAMPLES: dict[str, float] = {
    "queue_fit": 1000.0,
    "queue_value": 1.0,
    "risk_calibration": 30.0,
    "deskew_calibration": 50.0,
    "reserve_calibration": 3.0,
}

#: Fit order inside one partition.  ``reserve_calibration`` depends on the
#: combined de-skew artifact, so it runs after ``deskew_calibration``.
FIT_ORDER = (
    "queue_fit",
    "queue_value",
    "risk_calibration",
    "deskew_calibration",
    "reserve_calibration",
)

_STATE_VERSION = 1

#: Version of the sufficient-statistics block a partial must carry to feed the
#: pooled quantiles.  A complete partial below this version is re-fit for that
#: partition instead of contributing a per-partition quantile the combiner
#: cannot pool.
POOLING_STATS_VERSION = SCHEMA
