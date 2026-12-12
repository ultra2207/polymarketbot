"""Continuously refresh every measured artifact the live trader reads.

Standing rule: **no static artifact may power live trading.** A file that was
produced once and never updated is a stale measurement; the pricer, the exit
gate and the sizing path must either read a fresh artifact or refuse the market.
This daemon is the thing that keeps them fresh:

* the pooled fill-intensity model (fast, every 30 min);
* the per-market de-skew pathway mix (hourly);
* the fill table and the single-leg markout (from the tape, every 6 h);
* the census exit calibration (incremental pull + build, daily);
* the reward-universe census walk (every 30 min, resumable across runs),
  the cold full-universe scan behind it (every 6 h) and the capital curve built from
  that scan (daily; the sweep is resumable by measurements fingerprint).
  The cold scan is what the steady state's near-set size and water level
  are derived from, so it is a daemon job like every other live artifact.

Each job runs as a bounded subprocess; a failure is logged and retried on its
next due time, never propagated into a trading process. State (last success,
last error, next due) is written atomically to
``data/derived/measurement_daemon.json`` for observability; the artifacts
themselves are written atomically by their fitters.

Every artifact writer replaces its file atomically (tmp + replace), so a reader
never sees a half-written measurement. Freshness thresholds live with each
loader (intensity, de-skew pathways, fill table, markout, exit calibration);
this daemon's job is only to make those thresholds satisfiable.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger

log = get_logger("tools.measurement_daemon")

ROOT = Path(__file__).resolve().parents[3]
STATE_PATH = ROOT / "data" / "derived" / "measurement_daemon.json"
BACKUP_DIR = ROOT / "data" / "derived" / "backups"

_STOP = threading.Event()


def _on_stop(signum: int, _frame: object) -> None:
    if not _STOP.is_set():
        log.info(f"signal {signum}: stopping after the running job")
    _STOP.set()


@dataclass(frozen=True)
class Job:
    name: str
    module: str
    interval_s: float
    timeout_s: float | None
    args: tuple[str, ...] = ()
    failure_retry_s: float = 300.0
    validates_cells: bool = False
    # Inherit the terminal instead of capturing output (the census walk's
    # Rich progress bar is live UI; its log lines still land in its log file).
    inherit_output: bool = False


JOBS: tuple[Job, ...] = (
    # Cold tier first: the census feeds the cold scan, the scan feeds the
    # capital curve, and several fitters below read the scan's output.
    # Each bounded walk persists its cursor/rows, so a timeout mid-job
    # resumes on the next run instead of starting over.
    # Uncapped walk (venue pace varies ~50x between walks) with no subprocess
    # timeout: progress persists every 20 pages inside the walk, so an
    # interruption resumes from the cursor instead of losing the walk.
    Job(
        "reward_universe_census",
        "polymarketbot.tools.reward_universe_daemon",
        3600,
        None,
        ("--once",),
        failure_retry_s=300.0,
        inherit_output=True,
    ),
    Job(
        "capital_curve_scan",
        "polymarketbot.strategy.reward.capital_curve",
        21600,
        280,
        ("--scan",),
        failure_retry_s=1800.0,
    ),
    # Measured 2026-12-12: a full 160-level sweep over ~6k candidates took
    # 170 s; 280 s leaves headroom and the fingerprint resume covers a kill.
    Job(
        "capital_curve",
        "polymarketbot.strategy.reward.capital_curve",
        86400,
        280,
        ("--curve", "--reset"),
        failure_retry_s=300.0,
    ),
    Job("fill_intensity", "polymarketbot.tools.fit_intensity_model", 1800, 280),
    # incremental by default (watermarked partials); --force resets accumulation
    # and the artifact freezes at the first fit, so new tape never enters
    # the route counts.
    Job("deskew_pathways", "polymarketbot.tools.fit_deskew_pathways", 3600, 280,
        ()),  # incremental by default; --force would reset accumulation watermarks

    Job("fit_patience", "polymarketbot.tools.fit_patience", 3600, 280),
    # Measured 268 s on 2026-12-12 against the old 280 s cap, and the markout
    # variant timed out outright; both get the full bounded-subprocess budget.
    Job(
        "fill_table",
        "polymarketbot.tools.ctf_quote_fill_horizon",
        21600,
        590,
        ("--merge", "--horizons", "5", "10", "30", "60", "225",
         "600", "1200", "1800", "3600", "7200", "14400", "28800", "43200", "86400"),
        failure_retry_s=21600.0,
        validates_cells=True,
    ),
    Job(
        "maker_markout",
        "polymarketbot.tools.ctf_quote_fill_horizon",
        21600,
        590,
        ("--markout", "--merge", "--horizons", "5", "10", "30", "60", "225",
         "600", "1200", "1800", "3600", "7200", "14400", "28800", "43200", "86400"),
        failure_retry_s=21600.0,
        validates_cells=True,
    ),
    Job(
        "markout_prints",
        "polymarketbot.tools.markout_from_prints",
        21600,
        280,
        failure_retry_s=21600.0,
        validates_cells=True,
    ),
    Job("exit_calibration", "polymarketbot.tools.exit_calibration", 86400, 280, ("census", "--seconds", "240")),
    # Volatility-breaker hold fitted from measured post-jump recovery times
    # on tape (was a structural prior: base 120s x severity**1.25).
    Job(
        "volatility_cooldown",
        "polymarketbot.tools.fit_volatility_cooldown",
        21600,
        280,
        ("--seconds", "240"),
        failure_retry_s=21600.0,
    ),
    # Refit-block production (queue_fit / deskew_calibration /
    # reserve_calibration / risk partials -> combined live artifacts).
    # This ran inside the live supervisor until 2026-12-12; live/paper
    # never do the daemon's job. Same cadence/block size the supervisor
    # used (--refit-every 3600, 1 partition, 60s per fitter): partials are
    # per-partition complete files and combine publishes atomically only
    # when the summed sample meets each fitter's floor, so a killed block
    # leaves the previous complete artifacts live-readable.
    Job(
        "refit_blocks",
        "polymarketbot.tools.refit",
        3600,
        280,
        ("--max-partitions", "1", "--partition-timeout", "60.0"),
        failure_retry_s=300.0,
    ),
    # Venue-settled vs modelled epoch revenue (reward_payouts vs
    # reward_epochs in the live DB) -> pool calibration the allocator
    # scales rate_per_day by. Cheap sqlite reads only.
    Job(
        "reward_realized_calibration",
        "polymarketbot.tools.realized_calibration",
        3600,
        280,
        failure_retry_s=300.0,
    ),
    # Per-event neg-risk from Gamma (the CLOB rewards payload carries
    # no flag); incremental — only newly appearing events are fetched.
    Job(
        "event_neg_risk",
        "polymarketbot.tools.event_neg_risk",
        3600,
        280,
        failure_retry_s=3600.0,
    ),
)


def _load_state() -> dict[str, Any]:
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        state = {}
    state.setdefault("jobs", {})
    return state


def _save_state(state: dict[str, Any]) -> None:
    try:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_PATH.with_name(f".{STATE_PATH.name}.tmp")
        tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
        os.replace(tmp, STATE_PATH)
    except OSError as exc:
        log.warning(f"state write failed: {exc}")


OUTPUTS = {
    "reward_universe_census": ROOT / "data" / "derived" / "reward_universe_cache.json",
    "capital_curve_scan": ROOT / "data" / "derived" / "reward_market_measurements.json",
    "capital_curve": ROOT / "data" / "derived" / "kkt_capital_curve.json",
    "fill_intensity": ROOT / "data" / "derived" / "market_fill_intensity.json",
    "deskew_pathways": ROOT / "data" / "derived" / "deskew_pathways.json",
    "fit_patience": ROOT / "data" / "derived" / "patience_curve.json",
    "fill_table": ROOT / "data" / "derived" / "ctf_quote_fill_horizon.json",
    "maker_markout": ROOT / "data" / "derived" / "ctf_maker_markout.json",
    "markout_prints": ROOT / "data" / "derived" / "ctf_maker_markout.json",
    "exit_calibration": ROOT / "data" / "derived" / "exit_calibration.json",
    "volatility_cooldown": ROOT / "data" / "derived" / "volatility_cooldown.json",
    "reward_realized_calibration": ROOT / "data" / "derived" / "reward_realized_calibration.json",
    "event_neg_risk": ROOT / "data" / "derived" / "event_neg_risk.json",
}


def _restore_latest_backup(target: Path) -> Path | None:
    """Restore the newest backup that actually carries measured cells."""
    import json as _json

    files = sorted(
        BACKUP_DIR.glob(f"{target.stem}.*{target.suffix}"), reverse=True
    )
    for candidate in files:
        try:
            payload = _json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        cells = payload.get("cells") or []
        measured = any(
            c.get("p_fill_exact") is not None
            or c.get("p_fill") is not None
            or c.get("mean_markout_usd_per_share") is not None
            for c in cells
        )
        if not measured:
            continue
        try:
            target.write_bytes(candidate.read_bytes())
        except OSError as exc:
            log.warning(f"restore {target.name} failed: {exc}")
            return None
        return candidate
    return None


def _backup_artifacts() -> None:
    """Copy the artifacts a merge job rewrites, so a bad merge is recoverable."""
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    for name in ("ctf_maker_markout.json", "ctf_quote_fill_horizon.json"):
        src = ROOT / "data" / "derived" / name
        if src.exists():
            dst = BACKUP_DIR / f"{src.stem}.{stamp}{src.suffix}"
            try:
                dst.write_bytes(src.read_bytes())
            except OSError as exc:
                log.warning(f"backup {name} failed: {exc}")


def _run(job: Job) -> dict[str, Any]:
    if job.name in ("fill_table", "maker_markout"):
        _backup_artifacts()
    cmd = [sys.executable, "-m", job.module, *job.args]
    target = OUTPUTS.get(job.name)
    before = target.stat().st_mtime if target and target.exists() else None
    started = time.time()
    log.info(f"{job.name}: start ({' '.join(cmd[2:]) or 'default'})")
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=not job.inherit_output,
            text=True,
            timeout=job.timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "started": started, "duration_s": time.time() - started,
            "ok": False, "error": f"timeout after {job.timeout_s:.0f}s",
        }
    except OSError as exc:
        return {"started": started, "duration_s": time.time() - started,
                "ok": False, "error": str(exc)}
    tail = (proc.stdout or "").strip().splitlines()[-3:]
    if proc.returncode != 0:
        err = (proc.stderr or "").strip().splitlines()[-3:]
        if _STOP.is_set():
            # Ctrl-C reaches the whole console group: the subprocess dies
            # mid-read (rc 3221225786 = STATUS_CONTROL_C_EXIT on Windows).
            # That is the operator's shutdown, not a job failure.
            log.info(f"{job.name}: interrupted by shutdown rc={proc.returncode}")
        else:
            log.warning(f"{job.name}: failed rc={proc.returncode} {err}")
        return {
            "started": started, "duration_s": time.time() - started,
            "ok": False, "error": f"rc={proc.returncode}", "stderr": err,
        }
    if job.validates_cells and target is not None and target.exists():
        import json as _json

        try:
            cells = (_json.loads(target.read_text(encoding="utf-8")).get("cells") or [])
        except (OSError, ValueError):
            cells = []
        measured = sum(
            1 for c in cells if c.get("p_fill_exact") is not None
            or c.get("p_fill") is not None
            or c.get("mean_markout_usd_per_share") is not None
        )
        if measured == 0:
            restored = _restore_latest_backup(target)
            log.warning(
                f"{job.name}: wrote no measured cells; "
                f"{'restored ' + restored.name if restored else 'no backup to restore'}"
            )
            return {
                "started": started, "duration_s": time.time() - started,
                "ok": False,
                "error": "no measured cells (tape insufficient); previous artifact kept",
            }
    if target is not None:
        after = target.stat().st_mtime if target.exists() else None
        if after is None or after == before:
            log.warning(
                f"{job.name}: ok but {target.name} was not rewritten - "
                "the job does not refresh this artifact"
            )
    _tail_suffix = f" {tail}" if tail else ""
    log.info(f"{job.name}: ok in {time.time() - started:.1f}s{_tail_suffix}")
    return {
        "started": started, "duration_s": time.time() - started, "ok": True,
        "tail": tail,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Continuously refresh live measurement artifacts")
    ap.add_argument("--once", action="store_true", help="run every job once, then exit")
    ap.add_argument("--job", default=None, help="only this job (implies one run)")
    args = ap.parse_args(argv)
    for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, _on_stop)
            except (ValueError, OSError):
                pass

    jobs = [j for j in JOBS if args.job in (None, j.name)]
    if not jobs:
        ap.error(f"unknown job {args.job!r}; known: {[j.name for j in JOBS]}")
    state = _load_state()
    for job in jobs:
        state["jobs"].setdefault(job.name, {"next_due": 0.0})
        if args.once or args.job:
            state["jobs"][job.name]["next_due"] = 0.0

    while not _STOP.is_set():
        now = time.time()
        due = [
            j for j in jobs
            if float(state["jobs"][j.name].get("next_due") or 0.0) <= now
        ]
        if not due:
            if args.once or args.job:
                break
            _STOP.wait(10.0)
            continue
        job = due[0]
        result = _run(job)
        # A success must clear the previous failure's error fields, or the
        # state forever shows a stale error next to ok=True.
        for _stale in ("error", "stderr"):
            state["jobs"][job.name].pop(_stale, None)
        state["jobs"][job.name].update(result)
        state["jobs"][job.name]["next_due"] = time.time() + (
            job.interval_s if result["ok"] else job.failure_retry_s
        )
        state["heartbeat"] = time.time()
        _save_state(state)
        if args.once or args.job:
            jobs = [j for j in jobs if j.name != job.name]
            if not jobs:
                break
    log.info("measurement daemon stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
