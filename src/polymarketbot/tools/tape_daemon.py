"""Supervisor for the continuous reward-universe tape recorder.

The fill table, the markout table and every "is this market worth quoting"
number are measured from ``data/tape/clob_events`` and ``data/tape/clob_trades``.
A tape that only exists for a few recorded hours is one regime sample, so the
recorder has to run continuously, survive a crash, and say whether it is
actually recording.

This process is the supervisor: it starts
``python -m polymarketbot.tools.reward_tape --duration 0`` as a child, restarts
it with backoff when it exits, and kills it when the child's heartbeat
(``data/derived/reward_tape_heartbeat.json``, written every minute by the
collector) goes stale -- a hung WebSocket loop otherwise looks alive forever.

Single instance. Run it under a service manager (``deploy/polymarket-tape.service``)
and never start a second copy: two collectors append to the same minute parts.
"""

from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from polymarketbot.logs import get_logger

log = get_logger("tools.tape_daemon")

ROOT = Path(__file__).resolve().parents[3]
HEARTBEAT_PATH = ROOT / "data" / "derived" / "reward_tape_heartbeat.json"

_STOP = threading.Event()


def _on_stop(signum: int, _frame: object) -> None:
    if not _STOP.is_set():
        log.info(f"signal {signum}: stopping the tape recorder")
    _STOP.set()


def _heartbeat_age() -> float | None:
    """Seconds since the collector last reported, or ``None`` when absent."""
    try:
        payload = json.loads(HEARTBEAT_PATH.read_text(encoding="utf-8"))
        return max(0.0, time.time() - float(payload["ts"]))
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _child_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable, "-m", "polymarketbot.tools.reward_tape",
        "--duration", "0",
        "--flush", str(args.flush),
        "--rediscover", str(args.rediscover),
        "--min-rate", str(args.min_rate),
        "--max-markets", str(args.max_markets),
        "--max-shards", str(args.max_shards),
        "--tokens-per-shard", str(args.tokens_per_shard),
        "--shard-stagger", str(args.shard_stagger),
        "--poll-interval", str(args.poll_interval),
    ]


def _terminate(child: subprocess.Popen[bytes], grace_s: float = 30.0) -> None:
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        log.warning(f"collector did not stop in {grace_s:.0f}s; killing")
        child.kill()
        child.wait(timeout=10.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the reward-universe tape recorder continuously")
    ap.add_argument("--flush", type=float, default=60.0,
                    help="seconds between parquet flushes (the collector's own cadence)")
    ap.add_argument("--rediscover", type=float, default=300.0,
                    help="seconds between reward-universe rediscovery cycles")
    ap.add_argument("--min-rate", type=float, default=0.0,
                    help="rewardsDailyRate floor; 0 records every paying market")
    ap.add_argument("--max-markets", type=int, default=250,
                    help="markets recorded per cycle (bounded by shard capacity; "
                         "raise --max-shards to raise this)")
    ap.add_argument("--max-shards", type=int, default=10)
    ap.add_argument("--tokens-per-shard", type=int, default=60)
    ap.add_argument("--shard-stagger", type=float, default=2.0)
    ap.add_argument("--poll-interval", type=float, default=2.0)
    ap.add_argument("--stale-after", type=float, default=900.0,
                    help="restart the collector when its heartbeat is older than this")
    args = ap.parse_args(argv)
    if args.max_shards < 1 or args.tokens_per_shard < 1:
        ap.error("--max-shards and --tokens-per-shard must be >= 1")

    for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, _on_stop)
            except (ValueError, OSError):
                pass

    cmd = _child_command(args)
    backoff_s = 5.0
    while not _STOP.is_set():
        started = time.time()
        log.info("starting collector: " + " ".join(cmd))
        try:
            child = subprocess.Popen(cmd, cwd=str(ROOT))
        except OSError as exc:
            log.error(f"collector failed to start: {exc}; retrying in {backoff_s:.0f}s")
            _STOP.wait(backoff_s)
            backoff_s = min(300.0, backoff_s * 2.0)
            continue

        while not _STOP.is_set() and child.poll() is None:
            age = _heartbeat_age()
            if age is not None and age > args.stale_after:
                log.warning(
                    f"collector heartbeat is {age:.0f}s old (> {args.stale_after:.0f}s); "
                    "restarting it"
                )
                _terminate(child)
                break
            time.sleep(5.0)

        if _STOP.is_set():
            _terminate(child)
            break

        code = child.poll()
        uptime = time.time() - started
        log.warning(f"collector exited (code={code}) after {uptime:.0f}s")
        if uptime >= 60.0:
            backoff_s = 5.0
        _STOP.wait(backoff_s)
        backoff_s = min(300.0, backoff_s * 2.0)

    log.info("tape supervisor stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
