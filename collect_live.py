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
2. refreshes the measured artifacts on an hourly cadence by running the fitters
   that consume that tape:
     * ``fit_deskew_pathways``     -> per-market maker/merge/taker mix (posterior)
     * ``fit_intensity_model``     -> per-market fills/day posterior + 95% bound
     * ``markout_from_prints``     -> per-market fills/day and loss/fill at 1-24 h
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

#: Fitters run hourly; each is (module, extra args, timeout s).
REFITS = (
    ("polymarketbot.tools.fit_deskew_pathways", ["--force"], 300),
    ("polymarketbot.tools.fit_patience", [], 300),
    ("polymarketbot.tools.fit_intensity_model", [], 900),
    ("polymarketbot.tools.markout_from_prints", [], 1800),
)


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


def _run_refits() -> dict:
    """Run the three fitters in order; a failure is recorded, never fatal."""
    results: dict[str, dict] = {}
    for module, extra, timeout_s in REFITS:
        if _STOP:
            break
        started = time.time()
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
            results[module.rsplit(".", 1)[-1]] = {
                "ok": ok,
                "duration_s": round(time.time() - started, 1),
                "tail": tail,
                "error": None if ok else (proc.stderr or "").strip()[-500:],
            }
            (log.info if ok else log.warning)(
                f"[REFIT] {module} {'ok' if ok else 'FAILED'} in "
                f"{time.time() - started:.1f}s"
            )
        except subprocess.TimeoutExpired:
            results[module.rsplit(".", 1)[-1]] = {
                "ok": False,
                "duration_s": round(time.time() - started, 1),
                "tail": [],
                "error": f"timeout after {timeout_s}s",
            }
            log.warning(f"[REFIT] {module} timed out after {timeout_s}s")
        except Exception as exc:  # noqa: BLE001 - a refit must not stop collection
            results[module.rsplit(".", 1)[-1]] = {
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
                    help="seconds between artifact refits")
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
                refit_results = _run_refits()
                if not args.no_retention:
                    _prune_tape(args.retain_days, args.retain_event_days)

            last_payload = {
                "state": "recording",
                "child_pid": child.pid if child is not None else None,
                "child_heartbeat_age_s": _child_heartbeat_age(),
                "restarts": restarts,
                "refits": refit_results,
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
