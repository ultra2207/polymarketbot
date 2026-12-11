"""Fit the microstructure risk-gate coefficients from the recorded tape.

The gate (``polymarketbot.risk.unified.UnifiedRiskEngine``) consumes seven
numbers through ``live/base.py::load_risk_calibration``: ``c_depth``,
``z_score``, ``v_ref``, ``beta_vol``, ``pull_multiplier``,
``widen_offset_multiplier`` and ``consecutive_fills_threshold``.  Every one of
them is estimated here from ``data/tape/clob_events`` and
``data/tape/clob_trades``; the module has no calibration default.

Model
-----
``strategy/reward/microstructure.py`` implements the level-1
Cont-Kukanov-Stoikov order-flow imbalance on the top of book::

    dQb = qb - qb_prev        if bid == bid_prev
        = qb                  if bid >  bid_prev
        = -qb_prev            if bid <  bid_prev
    dQa = qa - qa_prev        if ask == ask_prev
        = qa                  if ask <  ask_prev
        = -qa_prev            if ask >  ask_prev
    OFI = dQb - dQa

and gates on the same quantity summed over the engine's window, against::

    threshold = max(c_depth * d_harm, z_score * pstdev(OFI window))
                * min(2.5, max(0.5, (volume_24h / v_ref) ** beta_vol))

with ``d_harm = 2*qb*qa/(qb+qa)`` the harmonic top-of-book depth.  The fit
therefore has to answer three separate questions, each from the tape:

1. **Impact** - how many ticks does the mid move per unit of
   ``|OFI| / d_harm``?  The inverse slope is the fraction of the harmonic depth
   that carries a one-tick move, i.e. ``c_depth``.
2. **Volume** - how does that impact scale with the token's 24 h traded
   volume?  The fitted log-log elasticity is ``beta_vol``; ``v_ref`` is the
   volume at which the elasticity is measured (the sample's geometric mean, the
   gauge that makes ``psi = 1`` for the median-scale market).
3. **Distribution** - at what quantile of the standardised OFI does the
   statistical branch fire?  The trigger budget is stated once (5 % of events)
   and the quantile is measured, never assumed to be 3 sigma.

The two decision multipliers are fitted by replaying both actions on the same
events against the measured markout table: the pull branch pays the net the
quote forgoes, the re-entry slippage and the forgone reward accrual, and the
widen branch keeps the measured markout while gaining ``k`` x the measured
micro-price drift of capture. The grid spans 0.1-100 in log steps so a
one-sided boundary cannot masquerade as an optimum, and the artifact says
explicitly when the answer is the corner. The streak threshold is read off the
measured run-length distribution of losing fills with a Student-t interval.

Usage
-----
    python -m polymarketbot.tools.fit_risk_calibration --probe
    python -m polymarketbot.tools.fit_risk_calibration \
        --hours 2026-11-06T05 2026-11-06T09 2026-11-06T13

Every stage prints the rows it read and wrote, so a run can be costed before it
is started.  The panel of OFI windows is cached at
``data/derived/risk_calibration_panel.parquet``; ``--rebuild`` re-reads the
tape.

``--events-root`` and ``--trades-root`` point the same measurement at another
tape root (the live bot's rolling tape); ``--panel-path`` and ``--streak-cache``
move the derived artifacts with it, and a custom root discovers every
partition present unless ``--hours`` names some.  A custom root never reads or
writes the published per-hour caches.

``--panel-only`` measures the window panel and writes its distribution sketch
and measured drift envelope without the fill replay or the pull/widen replay.
With the cached panel this is a few seconds; pointed at the live artifact, it
attaches ``sketch``/``drift`` beside the published coefficients without
changing them.  The callable behind it, :func:`measure_panel`, is what the live
calibration monitor runs over the rolling root.

The artifact carries a compact sketch of the five model inputs
(``abs(ofi_sum)``, ``n_events``, ``d_harm``, ``micro0``, ``mid0``) and a drift
threshold curve by live sample size, measured by bootstrapping the reference
panel (see ``strategy/reward/risk_calibration_sketch.py``).  The curve is a
measured null envelope, not a wall-clock age: a live window's sketch is
compared against the reference sketch at its own ``n``.

The loader refuses a fit whose measured ``window.end`` is more than
``live.base.RISK_CALIBRATION_STALENESS_SPANS`` (2) times its own window span
old, so rewriting ``generated_at`` without new tape cannot reactivate the live
gate.  The exact refit from the current tape is::

    python -m polymarketbot.tools.fit_risk_calibration \
        --hours 2026-12-06T20 2026-12-06T21 2026-12-06T22 \
                2026-12-06T23 2026-12-07T04 2026-12-07T05 \
        --streak-horizon 225 --max-seconds 300

``--streak-horizon 225`` uses the deepest measured markout horizon for the
adverse-fill streak, which is the definition the published
``consecutive_fills_threshold`` was measured under; the default 5 s grid is too
thin for a run-length distribution (483 fills versus 13,068 over these hours).
The first cold invocation is capped at 300 s and resumes from the per-hour
caches under ``data/derived/risk_panel`` and ``data/derived/risk_streak``.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

from .config import (
    DEFAULT_FIT_HOURS,
    DEFAULT_HORIZON_S,
    EVENTS_ROOT,
    OUTPUT_PATH,
    PANEL_CACHE,
    PANEL_PATH,
    SKETCH_OUTPUT_PATH,
    STREAK_CACHE,
    TRADES_ROOT,
    _parse_hours,
)
from .panel import _panel_cache_path
from .pipeline import run_fit, run_panel_only
from .tape import _discover_hours


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hours",
        nargs="+",
        default=None,
        help=(
            "event partitions (YYYY-MM-DDTHH) to fit from; default is the "
            "published partitions for the default root and every partition "
            "present for a custom --events-root"
        ),
    )
    parser.add_argument(
        "--events-root",
        type=Path,
        default=None,
        help=f"clob_events tape root (default: {EVENTS_ROOT})",
    )
    parser.add_argument(
        "--trades-root",
        type=Path,
        default=None,
        help=f"clob_trades tape root (default: {TRADES_ROOT})",
    )
    parser.add_argument("--horizon", type=float, default=DEFAULT_HORIZON_S)
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument(
        "--min-flow",
        type=float,
        default=None,
        help="minimum trade flow (shares) for fill replay and streak analysis (default: smallest measured table flow)",
    )
    parser.add_argument(
        "--streak-horizon",
        type=float,
        default=None,
        help="horizon (s) for each streak-analysis quote placement (default: --streak-grid)",
    )
    parser.add_argument("--streak-hours", nargs="+", default=None)
    parser.add_argument("--streak-grid", type=float, default=None)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes for the per-hour panel and streak replay",
    )
    parser.add_argument("--probe", action="store_true", help="one part, count only")
    parser.add_argument(
        "--panel",
        "--panel-path",
        dest="panel",
        type=Path,
        default=None,
        help=f"window panel parquet (default: {PANEL_PATH})",
    )
    parser.add_argument(
        "--streak-cache",
        type=Path,
        default=None,
        help=f"per-hour fill replay cache root (default: {STREAK_CACHE})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            f"artifact path (default: {OUTPUT_PATH}, or "
            f"{SKETCH_OUTPUT_PATH} with --panel-only)"
        ),
    )
    parser.add_argument(
        "--panel-only",
        action="store_true",
        help=(
            "measure the window panel and write its sketch and measured drift "
            "envelope without the fill replay; an existing complete artifact at "
            "--output keeps its coefficients and gains the sketch"
        ),
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help=(
            "stop starting new hour work past this budget and write a partial "
            "artifact; 0 means no budget"
        ),
    )
    return parser


def _resolve(args: argparse.Namespace) -> tuple[list[tuple[str, str]], Path]:
    """Fill the path defaults and the partition list the run will measure."""
    default_root = args.events_root is None or (
        Path(args.events_root).resolve() == EVENTS_ROOT.resolve()
    )
    args.events_root = Path(args.events_root or EVENTS_ROOT)
    args.trades_root = Path(args.trades_root or TRADES_ROOT)
    args.panel = Path(
        args.panel
        or (
            PANEL_PATH
            if default_root
            else args.events_root.parent / "risk_calibration_panel.parquet"
        )
    )
    args.streak_cache = Path(
        args.streak_cache
        or (STREAK_CACHE if default_root else args.events_root.parent / "risk_streak")
    )
    # The per-hour panel cache is only safe for the published root and panel:
    # a rolling root or a custom panel path must never inherit it.
    args.panel_cache = (
        PANEL_CACHE
        if default_root and args.panel.resolve() == PANEL_PATH.resolve()
        else None
    )
    output = Path(
        args.output
        or (SKETCH_OUTPUT_PATH if args.panel_only else OUTPUT_PATH)
    )
    if args.hours is None:
        hours = (
            _parse_hours(DEFAULT_FIT_HOURS)
            if default_root
            else _discover_hours(args.events_root)
        )
    else:
        hours = _parse_hours(args.hours)
    return hours, output


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    started = time.time()
    hours, output = _resolve(args)
    if not hours:
        print(f"no event partitions under {args.events_root}")
        return 1
    if args.rebuild and args.panel_cache is not None:
        # `--rebuild` means re-read the tape: drop the per-hour caches this run
        # would otherwise resume from.
        for date, hour in hours:
            for path in _panel_cache_path(
                date, hour, args.horizon, args.panel_cache
            ):
                path.unlink(missing_ok=True)

    if args.panel_only:
        return run_panel_only(args, hours, output, started)
    return run_fit(args, hours, output, started)
