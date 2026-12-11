"""Incremental, resumable refit of the tape-fitted live artifacts.

Every fitter under :mod:`polymarketbot.tools` already fits a *window* of the
tape.  The live engine needs the same artifacts updated while it runs, but a
full-tape fit is minutes of CPU and cannot be repeated on a supervision tick.
This tool therefore treats one complete ``date=*/hour=*`` partition as the
unit of work:

* run each fitter once per partition into
  ``data/derived/fit_partials/<artifact>/<partition>.json``;
* skip a partition whose partial is already there and complete;
* remember the next partition in ``data/derived/refit_state.json`` so a killed
  run resumes instead of refitting;
* combine the partials into the artifact the live engine reads, atomically,
  carrying ``window``, ``sample_size``, ``generated_at`` and ``partitions``.

A partition is complete when both ``data/tape/clob_events`` and
``data/tape/clob_trades`` hold a part for the same ``date/hour``: every fitter
below reads at least one of them, and half a partition is not a measurement.

The combination is per-field, because different measured quantities pool
differently and a mean of per-partition fits is not always the pooled fit:

* additive rates (a ratio of two measured totals) are recombined as a
  ratio of summed numerators and denominators — cancellation intensity from
  cancelled shares over depth-seconds, arrival from touch shares over
  active asset-seconds when the partials record those totals;
* realised variance is recombined from the per-partition ``seconds`` and
  annualised values as ``sqrt(sum(value^2 * seconds) / sum(seconds))``;
* coefficients (``c_depth``, ``beta_vol``) are pooled as the median of the
  per-partition fits with the spread recorded, because a pooled-panel refit
  is not derivable from fit outputs;
* grid-search optima (pull/widen multipliers) are re-pooled by the
  event-weighted mean objective on each grid cell and the cell that
  maximises it, not by averaging the per-partition argmins;
* ``v_ref`` is a geometric mean, so it pools as the sample-weighted
  geometric mean of the per-partition geometric means;
* quantiles, percentiles and tail thresholds are read off the *merged*
  per-partition histograms (``sufficient_statistics`` in the partials): the
  counts add on a fixed grid, the quantile is taken on the merged CDF, and the
  bin resolution is published next to the value in ``pooled_quantiles``.  A
  run-length distribution pools from its additive per-cell sums; a grid argmax
  pools from summed objective and fill counts;
* a field whose definition is a quantile, percentile or rejected
  coefficient and whose raw observations are not in the partials is
  **not** overwritten with a mean: the last published artifact value is
  carried forward and the field is stamped ``unreconciled`` with a
  ``pooling`` note (``kyle_lambda`` is forced to exactly ``0.0`` when the
  pooled identification is rejected).  A complete partial from an older
  schema is treated as pending and re-fit for that partition instead.

Everything else keeps the sample-size weighted mean.  The weight is the
artifact's own primary sample count (``prints`` for the queue fit,
``windows`` for the risk fit, ``round_trips`` for the de-skew fit,
``horizon_shocks`` for the reserve fit), and it is recorded in
``combination`` together with the rule used per field.  Windows are unioned
and sample counts are summed; the result is stamped ``partial: false``
because it covers the union of the listed partitions.

Bounded work
------------
``--max-partitions`` (default ``1``) caps the partitions one invocation may
process.  Each fitter subprocess is bounded by ``--partition-timeout``
(default 60 s); a fresh state's first invocation gets ``--first-run-timeout``
(default 300 s) because the interpreter, the panel cache and the measured
inputs are cold.  ``--invocation-budget`` (default 600 s) stops the block from
*starting* another fit past the ceiling, so a supervision block has a known
upper bound.  A timed-out or unidentifiable fit is recorded in the state as
``failed`` and skipped by later runs unless ``--retry-failed`` is given; it
never writes a partial that the combiner would mistake for a finished
measurement.  When the fitter wrote nothing before the timeout the block
leaves a ``partial: true`` diagnostic file at the output path (command,
elapsed and error), so the timeout is inspectable and a retry overwrites it.

Expected cost per one-hour partition, measured on the 2026-11-04 tape with a
warm environment: ``queue_fit``/``queue_value`` 10-70 s depending on the
hour's event-part count (11 s for the 5-part 00 hour, 69 s for the 12-part 02
hour), ``risk_calibration`` 12-42 s with the default ``--risk-max-files 1``
(42 s when the per-hour fill replay is cold).  De-skew and reserve are the
expensive artifacts (de-skew measured 60 s+ on some hours) and are the reason
the default per-fit ceiling is 60 s rather than 5 s.

``queue_value`` is not independent: ``fit_queue_model`` writes it in the same
invocation as ``queue_fit``.  A failed queue fit therefore marks
``queue_value`` as ``blocked`` (not failed) and the other artifacts in the
partition still run.

Risk partials reuse the live artifact's ``sample_size.streak_hours`` (or every
complete partition before an artifact exists) as the fitter's
``--streak-hours``, so a refit-driven partial reproduces the pooled
``consecutive_fills_threshold`` instead of measuring a thin one-partition
streak.

A full refit of the 2026-11-04..10 tape is 63 complete partitions, i.e. 63
one-partition blocks at the default ``--max-partitions 1`` (the supervisor's
default cadence reaches the same count one block per hour).

Usage
-----
    python -m polymarketbot.tools.refit --max-partitions 1
    python -m polymarketbot.tools.refit --max-partitions 2 --artifact queue_fit
    python -m polymarketbot.tools.refit --artifact risk_calibration \
        --partitions 2026-11-04T01,2026-11-04T02
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from polymarketbot.tools.refit.block import run_block
from polymarketbot.tools.refit.combine import combine_artifact
from polymarketbot.tools.refit.config import (
    ARTIFACTS,
    DEFAULT_FIRST_RUN_TIMEOUT_S,
    DEFAULT_INVOCATION_BUDGET_S,
    DEFAULT_MAX_PARTITIONS,
    DEFAULT_PARTITION_TIMEOUT_S,
    DERIVED_DIR,
    STATE_PATH,
    TAPE_ROOT,
)
from polymarketbot.tools.refit.state import _finite


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact",
        action="append",
        choices=sorted(ARTIFACTS),
        default=None,
        help="artifact to refit (repeatable; default: every artifact)",
    )
    parser.add_argument(
        "--max-partitions",
        type=int,
        default=DEFAULT_MAX_PARTITIONS,
        help="partitions this invocation may process (default: 1; 0 = all pending)",
    )
    parser.add_argument(
        "--partitions",
        nargs="+",
        default=None,
        help="restrict work to these date/hour partitions (YYYY-MM-DDTHH)",
    )
    parser.add_argument(
        "--partition-timeout",
        type=float,
        default=DEFAULT_PARTITION_TIMEOUT_S,
        help=(
            "seconds one fitter subprocess may run once the state is warm "
            f"(default: {DEFAULT_PARTITION_TIMEOUT_S:.0f})"
        ),
    )
    parser.add_argument(
        "--first-run-timeout",
        type=float,
        default=DEFAULT_FIRST_RUN_TIMEOUT_S,
        help=(
            "seconds one fitter may run on a fresh state, before any partial "
            f"exists (default: {DEFAULT_FIRST_RUN_TIMEOUT_S:.0f})"
        ),
    )
    parser.add_argument(
        "--invocation-budget",
        type=float,
        default=DEFAULT_INVOCATION_BUDGET_S,
        help=(
            "stop starting new fits after this many seconds; the cursor keeps "
            f"the deferred partition (default: {DEFAULT_INVOCATION_BUDGET_S:.0f})"
        ),
    )
    parser.add_argument(
        "--risk-max-files",
        type=int,
        default=1,
        help=(
            "event parts the risk fit may read per partition (default: 1). "
            "Use -1 for every part; the fitter then has no per-partition cap."
        ),
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="retry partitions recorded as failed by an earlier block",
    )
    parser.add_argument(
        "--reset-state",
        action="store_true",
        help=(
            "delete the recorded cursor/failures before running; completed "
            "partials on disk are kept and still skipped"
        ),
    )
    parser.add_argument(
        "--recombine-only",
        action="store_true",
        help=(
            "skip fitting and re-reduce the existing partials into the live "
            "artifacts; reports every field still carried as unreconciled"
        ),
    )
    parser.add_argument(
        "--state",
        default=str(STATE_PATH),
        help=f"resumable cursor (default: {STATE_PATH})",
    )
    parser.add_argument(
        "--derived-dir",
        default=str(DERIVED_DIR),
        help=f"artifact directory (default: {DERIVED_DIR})",
    )
    parser.add_argument(
        "--tape-dir",
        default=str(TAPE_ROOT),
        help=f"tape root (default: {TAPE_ROOT})",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="interpreter used for fitter subprocesses (default: this one)",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.partition_timeout <= 0.0:
        raise SystemExit("--partition-timeout must be positive")
    if args.first_run_timeout <= 0.0:
        raise SystemExit("--first-run-timeout must be positive")
    if args.invocation_budget <= 0.0:
        raise SystemExit("--invocation-budget must be positive")
    if args.reset_state:
        Path(args.state).unlink(missing_ok=True)
    if args.recombine_only:
        artifacts = args.artifact or sorted(ARTIFACTS)
        summary: dict[str, Any] = {}
        for name in artifacts:
            combined = combine_artifact(
                name,
                partials_root=Path(args.derived_dir) / "fit_partials",
                derived_dir=args.derived_dir,
            )
            if combined is None:
                summary[name] = {"written": False}
                continue
            summary[name] = {
                "written": True,
                "partial": combined.get("partial"),
                "partitions": len(combined.get("partitions") or []),
                "unreconciled": (
                    (combined.get("combination") or {}).get("unreconciled") or {}
                ),
            }
        print(json.dumps(_finite(summary), indent=2))
        return 0
    risk_max_files = None if args.risk_max_files < 0 else int(args.risk_max_files)
    result = run_block(
        max_partitions=args.max_partitions,
        artifacts=args.artifact,
        partition_timeout_s=args.partition_timeout,
        first_run_timeout_s=args.first_run_timeout,
        invocation_budget_s=args.invocation_budget,
        partition_filter=args.partitions,
        retry_failed=args.retry_failed,
        risk_max_files=risk_max_files,
        python=args.python,
        tape_root=args.tape_dir,
        derived_dir=args.derived_dir,
        partials_root=Path(args.derived_dir) / "fit_partials",
        state_path=args.state,
    )
    if result.get("skipped"):
        print("refit: nothing to do")
        return 0
    print(json.dumps(_finite(result), indent=2))
    return 1 if result.get("failed") else 0
