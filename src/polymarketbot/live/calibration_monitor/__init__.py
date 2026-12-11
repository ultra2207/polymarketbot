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
   and nothing is pulled.  A degenerate/unidentified fit (``identified=False``,
   a non-finite/empty/negative-bound interval, a standard error at least the
   coefficient magnitude, an overflow) is INCONCLUSIVE: it keeps the current
   gate and never refits or pulls.  ``z_score`` and ``v_ref`` are logged only.
2. **Structural drift.**  After a well-identified, sane OFI fit is found
   inconsistent, the live sketch is also compared with the artifact's
   reference sketch, excluding ``mid0`` (the price level), as operator
   context.  The threshold is the artifact's measured null envelope at the
   live ``n``; the log names the breaching feature and quantile.  A
   structural-only breach never refits or pulls: selection bias moves the
   pooled sketch without a regime change.
3. **Live-scoped reference.**  The all-market research artifact describes a
   different, broader token universe, so a sane, persistent OFI difference is
   expected on the selected live universe.  A single poll is never enough: two
   consecutive live fits must agree with each other under their own measured
   HC1 intervals.  The monitor then publishes a live-scoped artifact measured
   on the live rolling root, keeping the research artifact verbatim under
   ``prior``.  It first runs the full live refit (advanced live-only hours; its
   own measured window, even when smaller than the research window), and if
   that cannot run publishes the stable live OFI fit with the research
   pull/widen/streak policy.  The previous artifact and a backup are kept on
   failure; only when both routes fail does the monitor pull every quote.

The monitor reads one dedicated live tape root (``<tape_root>/clob_events``
and ``<tape_root>/clob_trades``) and spawns the refit subprocess only.  It
never mutates an engine; the supervisor applies
:meth:`CalibrationMonitor.snapshot` at the tick boundary.  It also never
rewrites the artifact from a one-hour window: a panel-only rewrite would keep
the old measured ``window`` while changing its coefficients, which is exactly
the provenance laundering the loader refuses.  Coefficients are validated in
place and replaced only by a complete rolling refit.

A complete but quiet window stays provisional: the row-rate ETA is logged
for the operator and never pulls.  An inconclusive fit never pulls.  An
inconsistent fit is first required to reproduce itself; a stable difference is
absorbed by a live-scoped reference.  The only pull is a stable inconsistent
fit whose full live refit *and* live-scoped publication both fail.

No poll raises into the loop: every failure becomes ``last_error`` plus the
state the loop should apply.
"""

from __future__ import annotations

from .artifact import (
    _artifact_hours,
    _finish,
    _read_json,
    _smallest_curve_n,
    _timestamp,
    _window_end,
    _window_span_hours,
)
from .budget import row_budget_eta
from .intervals import _degenerate_interval, _interval_bounds, _intervals_overlap
from .models import LiveMeasurement, MonitorState, OfiVerdict
from .monitor import LOG_THROTTLE_S, CalibrationMonitor
from .ofi import STANDARD_95_Z, _overlap_note, _ratio_note, live_ofi_consistency
from .publication import (
    _REPO_ROOT,
    REFIT_MAX_SECONDS,
    REFIT_RETRY_S,
    REFIT_STREAK_HORIZON_S,
)
from .reporting import log
from .sketch import (
    EXCLUDED_FEATURE,
    STRUCTURAL_FEATURES,
    _largest_breach,
    _reduced_sketch,
    structural_drift,
)
from .tape import _discover_partitions, _partition_start, live_partitions

__all__ = [
    "EXCLUDED_FEATURE",
    "LOG_THROTTLE_S",
    "REFIT_MAX_SECONDS",
    "REFIT_RETRY_S",
    "REFIT_STREAK_HORIZON_S",
    "STANDARD_95_Z",
    "STRUCTURAL_FEATURES",
    "_REPO_ROOT",
    "CalibrationMonitor",
    "LiveMeasurement",
    "MonitorState",
    "OfiVerdict",
    "_artifact_hours",
    "_degenerate_interval",
    "_discover_partitions",
    "_finish",
    "_interval_bounds",
    "_intervals_overlap",
    "_largest_breach",
    "_overlap_note",
    "_partition_start",
    "_ratio_note",
    "_read_json",
    "_reduced_sketch",
    "_smallest_curve_n",
    "_timestamp",
    "_window_end",
    "_window_span_hours",
    "live_ofi_consistency",
    "live_partitions",
    "log",
    "row_budget_eta",
    "structural_drift",
]
