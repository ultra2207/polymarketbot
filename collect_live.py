#!/usr/bin/env python3
"""Continuous live collector for the fill-rate, route-mix and per-route-loss models.

What this file is
-----------------
One process to leave running in the background. It:

1. keeps the existing tape collector alive (``polymarketbot.tools.reward_tape``),
   which records the two streams every fill model is measured from:
     * ``data/tape/clob_trades`` - every print: condition_id, recv_ts_ns, price,
       size, side, token_id (14-column schema, one part per minute)
     * ``data/tape/clob_events`` - L2 book events for both outcome tokens:
       price-level updates with sizes, so a fill at the touch, the completing
       print, the merge and the crossable book at the hold can all be seen
2. refreshes the measured artifacts on the refit cadence (the single
   gatherer: every artifact the trader reads is scheduled here) by running
   the fitters that consume that tape, in this order:
     * ``tape_to_backfill``        -> live tape prints as backfill parquet
       (runs first, so intensity/markout see live prints the same cycle)
     * ``fit_deskew_pathways``     -> per-market maker/merge/taker mix (posterior)
       (incremental recount; no ``--force``)
     * ``fit_patience``            -> patience/CDF cohort curves
     * ``fit_realized_costs``      -> realized deskew costs from our fill ledgers [per-job 1 h]
     * ``fit_intensity_model``     -> per-market fills/day posterior + 95% bound
     * ``markout_from_prints``     -> per-market fills/day and loss/fill at 1-24 h
     * ``ctf_quote_fill_horizon`` fill table + maker markout (``--merge``,
       the daemon horizons)                                  [per-job 6 h]
     * ``refresh_risk_calibration`` (``--budget-s 240``)     [per-job 6 h]
     * ``exit_calibration`` (``census --seconds 240``)       [per-job 24 h]
     * ``fit_queue_model`` (``--budget-seconds 240
       --kyle-budget-seconds 240``)                          [per-job 6 h]
   Per-job cadence: an optional 4th ``REFITS`` element is that job's
   interval in seconds; jobs without one use ``--refit-interval``. The
   due-check is an in-memory last-run table (``_LAST_REFIT_RUN``, mirrored
   into the heartbeat as ``refit_last_run_s``): a job runs when its interval
   has elapsed, and every job runs on the first cycle after (re)start, so
   heavy 6 h/24 h jobs refresh promptly after a restart instead of waiting
   a full interval. Retention defaults are unchanged (trades 60 d, book
   events 4 d); the fits are incremental, so the 4 d event window suffices.
3. writes one heartbeat JSON so a supervisor or a human can see it is alive, and
   prunes tape partitions older than the retention window so "forever" fits on
   the disk.

Why the data matters (the EV consumes exactly this)
---------------------------------------------------
* Fill rate: fills/day per market comes from the trade tape (prints) pooled into
  the intensity model, which needs covariates per market (print rate, mean print
  size, tick, days left, Bernoulli variance, category) and continuous history.
* Route split: a fill is a SELL print at or below the prevailing held-leg best
  bid. Its route is classified from the book events afterwards:
    - merge      - opposite-leg sells reach the held size within the holding
                   horizon (both legs equal -> complete set, merge)
    - maker_pair - partial opposite-leg completion, or a same-leg BUY print at
                   or above the resting ask within the horizon
    - taker_pair - no passive completion and a crossable book still exists
    - hold_to_resolution - no completion and resolution/no crossable book
  Merge is a maker-side completion (both legs acquired passively); the split is
  therefore maker = maker_pair + merge, taker = taker_pair.
* Losses per route: maker = measured drift + half-spread - maker rebate;
  taker = spread paid on both legs + taker fee; merge = measured gas / shares.
  The drift is the markout at the holding horizon, measured from the same book
  events; gas and POL/USD come from the on-chain measurement artifacts.

Usage
-----
    uv run collect_live.py                     # forever, full reward universe
    uv run collect_live.py --duration 60       # bounded smoke
    uv run collect_live.py --max-markets 200 --shards 2 --no-refit   # small test

Run exactly one instance. It takes a lock file and refuses a second copy; two
collectors appending to the same minute part corrupt the tape.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from polymarketbot.logs import get_logger

log = get_logger("collect_live")

ROOT = Path(__file__).resolve().parent
TAPE = ROOT / "data" / "tape"
HEARTBEAT = ROOT / "data" / "derived" / "live_collector_heartbeat.json"
LOCK = ROOT / "data" / "derived" / "live_collector.lock"
CHILD_LOG = ROOT / "data" / "logs" / "reward_tape_child.log"
CHILD_HEARTBEAT = ROOT / "data" / "derived" / "reward_tape_heartbeat.json"

_STOP = False

#: Every artifact refit, in run order. Each entry is
#: (module, extra args, timeout s[, interval s]). The optional 4th element
#: is the job's own cadence (daemon's 6 h / daily jobs keep theirs here);
#: without it the job runs on ``--refit-interval``. See ``_run_refits``.
#: Horizons/args for the daemon-only jobs copy measurement_daemon.py JOBS
#: verbatim; only the cadence plumbing differs (due-check, not a 2nd daemon).
REFITS = (
    ("polymarketbot.tools.tape_to_backfill", [], 300),
    ("polymarketbot.tools.fit_deskew_pathways", [], 300),
    ("polymarketbot.tools.fit_patience", [], 300),
    ("polymarketbot.tools.fit_route_proxy", [], 300, 21600),
    ("polymarketbot.tools.fit_market_depth", [], 300, 3600),
    ("polymarketbot.tools.fit_realized_costs", [], 300, 3600),
    ("polymarketbot.tools.fit_intensity_model", [], 900),
    ("polymarketbot.tools.markout_from_prints", [], 1800),
    (
        "polymarketbot.tools.ctf_quote_fill_horizon",
        ["--merge", "--horizons", "5", "10", "30", "60", "225",
         "600", "1200", "1800", "3600", "7200", "14400", "28800", "43200", "86400"],
        280,
        21600,
    ),
    (
        "polymarketbot.tools.ctf_quote_fill_horizon",
        ["--markout", "--merge", "--horizons", "5", "10", "30", "60", "225",
         "600", "1200", "1800", "3600", "7200", "14400", "28800", "43200", "86400"],
        280,
        21600,
    ),
    ("polymarketbot.tools.refresh_risk_calibration", ["--budget-s", "240"], 280, 21600),
    ("polymarketbot.tools.exit_calibration", ["census", "--seconds", "240"], 280, 86400),
    (
        "polymarketbot.tools.fit_queue_model",
        ["--budget-seconds", "240", "--kyle-budget-seconds", "240"],
        300,
        21600,
    ),
)

#: Last start time (epoch s, ``time.time()`` clock) per refit job key.
#: In-memory only by design: after a (re)start the table is empty, so every
#: job is due on the first cycle (see module docstring). Mirrored into the
#: heartbeat for observability; never read back.
_LAST_REFIT_RUN: dict[str, float] = {}


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _on_signal(signum: int, _frame: object) -> None:
    global _STOP
    if not _STOP:
        log.info(f"signal {signum}: stopping the collector")
    _STOP = True


def _write_heartbeat(payload: dict) -> None:
    HEARTBEAT.parent.mkdir(parents=True, exist_ok=True)
    tmp = HEARTBEAT.with_name("." + HEARTBEAT.name + ".tmp")
    payload["ts"] = time.time()
    payload["utc"] = _now()
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, HEARTBEAT)


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    except (AttributeError, ValueError):
        return False
    return True


def _acquire_lock() -> bool:
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing = json.loads(LOCK.read_text(encoding="utf-8"))
        pid = int(existing.get("pid") or 0)
    except (OSError, ValueError, TypeError):
        pid = 0
    if pid and _pid_alive(pid) and pid != os.getpid():
        log.error(f"collector already running as pid {pid}; refusing a second copy")
        return False
    LOCK.write_text(json.dumps({"pid": os.getpid(), "since": _now()}), encoding="utf-8")
    return True


def _release_lock() -> None:
    try:
        payload = json.loads(LOCK.read_text(encoding="utf-8"))
        if int(payload.get("pid") or 0) == os.getpid():
            LOCK.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError):
        pass


def _child_heartbeat_age() -> float | None:
    try:
        payload = json.loads(CHILD_HEARTBEAT.read_text(encoding="utf-8"))
        return max(0.0, time.time() - float(payload["ts"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _child_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        "-m",
        "polymarketbot.tools.reward_tape",
        "--duration", "0",
        "--flush", str(args.child_flush),
        "--rediscover", str(args.rediscover),
        "--min-rate", "0",
        "--max-markets", str(args.max_markets),
        "--max-pages", str(args.max_pages),
        "--max-shards", str(args.shards),
        "--tokens-per-shard", str(args.tokens_per_shard),
        "--shard-stagger", str(args.shard_stagger),
        "--poll-interval", "30.0",
        "--with-events",
    ]


def _start_child(args: argparse.Namespace) -> subprocess.Popen[bytes]:
    CHILD_LOG.parent.mkdir(parents=True, exist_ok=True)
    log.info("starting tape collector: " + " ".join(_child_command(args)))
    handle = open(CHILD_LOG, "ab")  # noqa: SIM115 - lives as long as the child process
    proc = subprocess.Popen(
        _child_command(args),
        cwd=str(ROOT),
        stdout=handle,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    proc._log_handle = handle  # type: ignore[attr-defined]  # keeps the fd open
    return proc


def _stop_child(child: subprocess.Popen[bytes], grace_s: float = 30.0) -> None:
    if child.poll() is not None:
        return
    log.info("stopping tape collector")
    child.terminate()
    try:
        child.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        log.warning(f"collector did not stop in {grace_s:.0f}s; killing")
        child.kill()
        child.wait(timeout=10.0)


def _job_key(module: str, extra: list[str]) -> str:
    """Result/due-table key for a refit job (old basenames kept stable)."""
    base = module.rsplit(".", 1)[-1]
    if base == "ctf_quote_fill_horizon":
        # Two jobs share this module; their daemon names differ.
        return (
            "ctf_quote_fill_horizon_markout"
            if "--markout" in extra
            else "ctf_quote_fill_horizon_fill_table"
        )
    return base


def _iter_refits(default_interval_s: float):
    """Yield (key, module, args, timeout_s, interval_s) for each REFITS entry."""
    for module, extra, timeout_s, *rest in REFITS:
        interval_s = float(rest[0]) if rest else float(default_interval_s)
        yield _job_key(module, list(extra)), module, list(extra), timeout_s, interval_s


def _resolved_schedule(
    default_interval_s: float = 3600.0, now: float | None = None
) -> list[dict]:
    """Resolved per-job schedule at ``now``; reads but never mutates state.

    A job with no recorded last run is due (first cycle after start).
    Otherwise it is due once ``now - last_run >= interval_s``.
    """
    tick = time.time() if now is None else now
    schedule: list[dict] = []
    for key, module, extra, timeout_s, interval_s in _iter_refits(default_interval_s):
        last = _LAST_REFIT_RUN.get(key)
        due = last is None or (tick - last) >= interval_s
        schedule.append(
            {
                "key": key,
                "module": module,
                "args": extra,
                "timeout_s": timeout_s,
                "interval_s": interval_s,
                "last_run_s": last,
                "due": due,
                "due_in_s": 0.0 if due else interval_s - (tick - last),
            }
        )
    return schedule


def _run_refits(
    default_interval_s: float = 3600.0, now: float | None = None
) -> dict:
    """Run due refits in REFITS order; a failure is recorded, never fatal.

    Jobs not due at ``now`` are skipped and omitted from the returned dict
    (the caller merges, so their last result stays in the heartbeat).
    The main loop only calls this every ``--refit-interval``, which is
    therefore also the floor cadence for shorter-interval jobs.
    """
    results: dict[str, dict] = {}
    for job in _resolved_schedule(default_interval_s, now):
        if _STOP or not job["due"]:
            continue
        module, extra, timeout_s, key = (
            job["module"], job["args"], job["timeout_s"], job["key"],
        )
        started = time.time()
        _LAST_REFIT_RUN[key] = started
        try:
            proc = subprocess.run(
                [sys.executable, "-m", module, *extra],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            ok = proc.returncode == 0
            tail = (proc.stdout or "").strip().splitlines()[-3:]
            results[key] = {
                "ok": ok,
                "duration_s": round(time.time() - started, 1),
                "tail": tail,
                "error": None if ok else (proc.stderr or "").strip()[-500:],
            }
            (log.info if ok else log.warning)(
                f"[REFIT] {module} {' '.join(extra)} {'ok' if ok else 'FAILED'} in "
                f"{time.time() - started:.1f}s".rstrip()
            )
        except subprocess.TimeoutExpired:
            results[key] = {
                "ok": False,
                "duration_s": round(time.time() - started, 1),
                "tail": [],
                "error": f"timeout after {timeout_s}s",
            }
            log.warning(f"[REFIT] {module} timed out after {timeout_s}s")
        except Exception as exc:  # noqa: BLE001 - a refit must not stop collection
            results[key] = {
                "ok": False,
                "duration_s": round(time.time() - started, 1),
                "tail": [],
                "error": str(exc)[:500],
            }
            log.warning(f"[REFIT] {module} failed: {exc}")
    return results


def _prune_tape(retain_days: int, event_days: int) -> list[str]:
    """Delete whole-day tape partitions older than the retention window.

    Trades are tiny and kept for the intensity model's history; book events
    are ~3 MB/min at 5,000 tokens and get a short rolling window, which is
    all the route refit consumes.
    """
    removed: list[str] = []
    if retain_days <= 0 and event_days <= 0:
        return removed
    today = datetime.now(UTC).date().toordinal()
    for stream, days in (("clob_trades", retain_days), ("clob_events", event_days)):
        if days <= 0:
            continue
        cutoff = today - days
        root = TAPE / stream
        if not root.is_dir():
            continue
        for part in root.iterdir():
            if not part.is_dir() or not part.name.startswith("date="):
                continue
            try:
                day = datetime.fromisoformat(part.name.split("=", 1)[1]).date()
            except ValueError:
                continue
            if day.toordinal() < cutoff:
                for f in part.rglob("*.parquet"):
                    f.unlink(missing_ok=True)
                try:
                    part.rmdir()
                except OSError:
                    pass
                removed.append(f"{stream}/{part.name}")
    if removed:
        log.info(f"[RETENTION] removed {len(removed)} partition(s): " + ", ".join(removed[:8]))
    return removed


def main() -> int:
    ap = argparse.ArgumentParser(description="Continuous live fill-data collector")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="seconds to run (0 = forever)")
    ap.add_argument("--max-markets", type=int, default=20000,
                    help="reward universe size to record (default: all discovered)")
    ap.add_argument("--shards", type=int, default=24,
                    help="book WebSocket shards (tokens_per_shard * shards must cover 2x markets)")
    ap.add_argument("--tokens-per-shard", type=int, default=1000,
                    help="book tokens per socket; 2 tokens per market, so "
                         "shards*tokens_per_shard must exceed 2*markets")
    ap.add_argument("--child-flush", type=float, default=60.0,
                    help="seconds between minute-part flushes")
    ap.add_argument("--rediscover", type=int, default=900,
                    help="seconds between discovery walks")
    ap.add_argument("--max-pages", type=int, default=200,
                    help="page cap for one walk; 200 covers the ~13k reward markets")
    ap.add_argument("--shard-stagger", type=float, default=1.0,
                    help="seconds between shard connections")
    ap.add_argument("--refit-interval", type=float, default=3600.0,
                    help="seconds between artifact refit cycles (default cadence; "
                         "per-job REFITS intervals of 6h/24h override it when longer)")
    ap.add_argument("--retain-event-days", type=int, default=4,
                    help="days of book-event tape to keep (0 disables)")
    ap.add_argument("--retain-days", type=int, default=60,
                    help="keep this many days of tape (0 disables pruning)")
    ap.add_argument("--no-refit", action="store_true")
    ap.add_argument("--no-retention", action="store_true")
    args = ap.parse_args()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    if not _acquire_lock():
        return 2
    TAPE.mkdir(parents=True, exist_ok=True)
    (ROOT / "data" / "logs").mkdir(parents=True, exist_ok=True)
    covered_tokens = int(args.shards) * int(args.tokens_per_shard)
    needed_tokens = 2 * int(args.max_markets)
    log.info(
        f"[COLLECT] start: up to {args.max_markets} markets, "
        f"{args.shards}x{args.tokens_per_shard}={covered_tokens} book tokens "
        f"(covers {covered_tokens // 2} markets; {needed_tokens // 2} at the cap), "
        f"refit every {args.refit_interval:.0f}s, retention {args.retain_days}d"
    )
    log.info(
        f"[COLLECT] refit schedule ({len(REFITS)} jobs): "
        + ", ".join(
            f"{j['key']} every {j['interval_s']:.0f}s (timeout {j['timeout_s']}s)"
            for j in _resolved_schedule(args.refit_interval)
        )
    )
    if covered_tokens < needed_tokens:
        log.warning(
            f"[COLLECT] book coverage {covered_tokens} tokens < {needed_tokens} "
            "needed for the market cap; markets beyond it will have trades but no "
            "book, so their route split cannot be classified"
        )

    started_at = time.time()
    child: subprocess.Popen[bytes] | None = None
    last_refit = 0.0
    refit_results: dict = {}
    restarts = 0
    child_started_at = 0.0
    last_payload: dict = {"state": "starting", "refits": {}}
    try:
        _write_heartbeat({"state": "starting", "refits": {}})
        while not _STOP:
            now = time.time()
            if args.duration > 0 and now - started_at >= args.duration:
                break

            age = _child_heartbeat_age()
            needs_start = child is None or child.poll() is not None
            # A freshly started child has not written its first heartbeat yet;
            # the file still carries the previous process's timestamp. Only call
            # it stale once this child has had its own grace window.
            child_age = now - child_started_at if child_started_at else 0.0
            stale = age is not None and age > 180.0 and child_age > 180.0
            if needs_start or stale:
                if child is not None:
                    reason = "exited" if child.poll() is not None else f"heartbeat {age:.0f}s stale"
                    log.warning(f"tape collector {reason}; restarting in 10s")
                    _stop_child(child)
                    restarts += 1
                    time.sleep(10.0)
                child = _start_child(args)
                child_started_at = time.time()

            if not args.no_refit and now - last_refit >= args.refit_interval:
                last_refit = now
                refit_results.update(
                    _run_refits(default_interval_s=args.refit_interval, now=now)
                )
                if not args.no_retention:
                    _prune_tape(args.retain_days, args.retain_event_days)

            last_payload = {
                "state": "recording",
                "child_pid": child.pid if child is not None else None,
                "child_heartbeat_age_s": _child_heartbeat_age(),
                "restarts": restarts,
                "refits": refit_results,
                "refit_last_run_s": dict(_LAST_REFIT_RUN),
                "tape_dirs": {
                    s: len(list((TAPE / s).glob("date=*"))) for s in ("clob_trades", "clob_events")
                },
            }
            _write_heartbeat(last_payload)
            time.sleep(15.0)
    finally:
        if child is not None:
            _stop_child(child)
        last_payload["state"] = "stopped"
        last_payload["refits"] = refit_results
        _write_heartbeat(last_payload)
        _release_lock()
        log.info("[COLLECT] stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
