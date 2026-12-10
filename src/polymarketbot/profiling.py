"""Opt-in whole-program profiling: phase wall-clock timers + an all-thread sampler.

Disabled by default. ``enable_profiling()`` (wired to ``--profile``) turns on:

* ``phase(name)`` context managers that log the wall-clock duration of each
  named startup/runtime phase (nested phases are reported with their parent
  path, e.g. ``startup/plan_portfolio/scan``) and aggregate count/total/max.
* ``SamplingProfiler``: a daemon thread that samples ``sys._current_frames()``
  for *every* thread at a fixed interval. cProfile cannot do this on Python
  3.12+ (it is built on ``sys.monitoring`` and only one profiler may be active
  per process), and most of this program's work runs in ``asyncio.to_thread``
  and ``ThreadPoolExecutor`` workers, which a main-thread profiler never sees.

Output is persisted incrementally (rewritten every ``flush_every_s``) so a run
killed at its timeout still leaves an inspectable profile:

* ``data/logs/profile/<run>/summary.json`` -- phases, per-thread sample counts,
  top functions by self and cumulative samples.
* ``data/logs/profile/<run>/collapsed.txt`` -- Brendan Gregg collapsed stacks
  (``thread;outer;...;inner count``), loadable by speedscope / flamegraph.pl.
"""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger

log = get_logger(__name__)

# The sampler's measured wall-time duty is kept under this share.  The audited
# 10 ms-interval runs measured 59.21 s / 791 s and 41.36 s / 846 s of sampler
# overhead (5-7 % of wall), which is a diagnostic cost, not a free timer; the
# budget is set to the noise level of the measurement itself (2 %), and the
# sampler halves its rate whenever it exceeds it.
MAX_SAMPLER_DUTY = 0.02

_ENABLED = False
_PHASE_LOCK = threading.Lock()
_PHASE_STATS: dict[str, dict[str, float]] = {}
_PHASE_STACK = threading.local()
_PROFILER: SamplingProfiler | None = None


def is_enabled() -> bool:
    return _ENABLED


@contextlib.contextmanager
def phase(name: str, *, log_each: bool = True) -> Iterator[None]:
    """Time a named phase when profiling is enabled; a no-op otherwise.

    ``log_each=False`` aggregates count/total/max silently (for per-tick phases
    that would otherwise flood the log); totals appear in ``summary.json``.
    """
    if not _ENABLED:
        yield
        return
    stack: list[str] = getattr(_PHASE_STACK, "stack", None) or []
    _PHASE_STACK.stack = stack
    stack.append(str(name))
    path = "/".join(stack)
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        stack.pop()
        with _PHASE_LOCK:
            st = _PHASE_STATS.setdefault(path, {"count": 0.0, "total_s": 0.0, "max_s": 0.0})
            st["count"] += 1.0
            st["total_s"] += elapsed
            st["max_s"] = max(st["max_s"], elapsed)
        if log_each:
            log.info(f"[PROFILE PHASE] {path}: {elapsed:.3f}s")


def timed(name: str, fn: Any) -> Any:
    """Call ``fn()`` inside ``phase(name)``; zero overhead beyond a flag check when off."""
    if not _ENABLED:
        return fn()
    with phase(name):
        return fn()


def phase_snapshot() -> dict[str, dict[str, float]]:
    with _PHASE_LOCK:
        return {k: dict(v) for k, v in _PHASE_STATS.items()}


def _frame_label(code: Any) -> str:
    filename = str(code.co_filename).replace("\\", "/")
    marker = "/polymarketbot/"
    idx = filename.rfind(marker)
    if idx >= 0:
        short = "polymarketbot/" + filename[idx + len(marker):]
    else:
        parts = filename.rsplit("/", 2)
        short = "/".join(parts[-2:]) if len(parts) >= 2 else filename
    return f"{short}:{code.co_name}:{code.co_firstlineno}"


@dataclass
class SamplingProfiler:
    """All-thread stack sampler with incremental on-disk persistence."""

    out_dir: Path
    interval_s: float
    flush_every_s: float
    max_depth: int = 128
    self_counts: Counter = field(default_factory=Counter)
    cum_counts: Counter = field(default_factory=Counter)
    collapsed: Counter = field(default_factory=Counter)
    thread_counts: Counter = field(default_factory=Counter)
    pkg_self_counts: Counter = field(default_factory=Counter)
    total_samples: int = 0
    started_ts: float = 0.0
    sampler_overhead_s: float = 0.0
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    _label_cache: dict[Any, str] = field(default_factory=dict)

    def start(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.started_ts = time.time()
        self._thread = threading.Thread(target=self._run, name="profiler-sampler", daemon=True)
        self._thread.start()
        log.info(
            f"[PROFILE] Sampling every thread at {self.interval_s * 1000:.1f}ms; "
            f"flushing to {self.out_dir} every {self.flush_every_s:.0f}s"
        )

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self.flush(final=True)

    def _label(self, code: Any) -> str:
        lbl = self._label_cache.get(code)
        if lbl is None:
            lbl = _frame_label(code)
            self._label_cache[code] = lbl
        return lbl

    def _sample_once(self) -> None:
        own_ident = threading.get_ident()
        names = {t.ident: t.name for t in threading.enumerate()}
        for ident, frame in sys._current_frames().items():
            if ident == own_ident:
                continue
            tname = names.get(ident, f"thread-{ident}")
            # Collapse pool worker indices so threads of one pool aggregate.
            tgroup = tname.rsplit("_", 1)[0] if "_" in tname else tname
            stack: list[str] = []
            f = frame
            depth = 0
            while f is not None and depth < self.max_depth:
                stack.append(self._label(f.f_code))
                f = f.f_back
                depth += 1
            if not stack:
                continue
            stack.reverse()
            self.thread_counts[tgroup] += 1
            self.self_counts[stack[-1]] += 1
            for lbl in set(stack):
                self.cum_counts[lbl] += 1
            pkg_leaf = next((s for s in reversed(stack) if s.startswith("polymarketbot/")), None)
            if pkg_leaf is not None:
                self.pkg_self_counts[pkg_leaf] += 1
            self.collapsed[tgroup + ";" + ";".join(stack)] += 1
        self.total_samples += 1

    def _run(self) -> None:
        next_flush = time.monotonic() + self.flush_every_s
        while not self._stop.wait(self.interval_s):
            t0 = time.perf_counter()
            try:
                self._sample_once()
            except Exception as exc:  # noqa: BLE001 - the profiler must never break the run
                log.debug(f"[PROFILE] sample failed: {exc}")
            self.sampler_overhead_s += time.perf_counter() - t0
            self._throttle_to_duty_budget()
            if time.monotonic() >= next_flush:
                next_flush = time.monotonic() + self.flush_every_s
                self.flush()

    def _throttle_to_duty_budget(self) -> None:
        """Halve the sample rate while the measured sampler duty exceeds budget.

        The two audited profile runs measured 59.21 s / 791 s and 41.36 s /
        846 s of sampler overhead, i.e. 5-7 % of wall time, at a 10 ms interval.
        Profiling is opt-in (``--profile``), but a diagnostic run must not be
        mistaken for a latency measurement, so the sampler keeps itself inside
        a measured duty budget instead of silently taxing the run.
        """
        elapsed = time.time() - self.started_ts
        # A duty measured over less than one flush interval is noise; the
        # profiler rewrites its own summary on that cadence anyway.
        if elapsed < self.flush_every_s:
            return
        duty = self.sampler_overhead_s / elapsed
        if duty <= MAX_SAMPLER_DUTY:
            return
        previous = self.interval_s
        self.interval_s = previous * 2.0
        log.info(
            f"[PROFILE] Sampler overhead {duty:.1%} of {elapsed:.0f}s wall exceeds the "
            f"{MAX_SAMPLER_DUTY:.0%} budget; sampling interval {previous * 1000:.1f}ms -> "
            f"{self.interval_s * 1000:.1f}ms."
        )

    def flush(self, *, final: bool = False, top_n: int = 40) -> None:
        try:
            elapsed = max(1e-9, time.time() - self.started_ts)
            per_s = self.total_samples / elapsed

            def _rows(counter: Counter) -> list[dict[str, Any]]:
                return [
                    {
                        "fn": k,
                        "samples": int(v),
                        "approx_s": round(v / per_s, 2) if per_s > 0 else None,
                    }
                    for k, v in counter.most_common(top_n)
                ]

            summary = {
                "final": final,
                "wall_elapsed_s": round(elapsed, 2),
                "sample_rounds": self.total_samples,
                "effective_rounds_per_s": round(per_s, 2),
                "sampler_overhead_s": round(self.sampler_overhead_s, 2),
                "sampler_overhead_pct_of_wall": round(
                    100.0 * self.sampler_overhead_s / elapsed, 2
                ),
                "sample_interval_ms": round(self.interval_s * 1000.0, 2),
                "phases": phase_snapshot(),
                "thread_samples": dict(self.thread_counts.most_common()),
                "top_self": _rows(self.self_counts),
                "top_cumulative": _rows(self.cum_counts),
                "top_polymarketbot_self": _rows(self.pkg_self_counts),
            }
            (self.out_dir / "summary.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8"
            )
            with (self.out_dir / "collapsed.txt").open("w", encoding="utf-8") as fh:
                for stack, count in self.collapsed.most_common():
                    fh.write(f"{stack} {count}\n")
            log.info(
                f"[PROFILE] {'final' if final else 'checkpoint'} flush: {self.total_samples} rounds "
                f"over {elapsed:.0f}s, overhead {self.sampler_overhead_s:.1f}s "
                f"({summary['sampler_overhead_pct_of_wall']:.1f}% of wall) -> {self.out_dir}"
            )
            if final:
                for row in summary["top_polymarketbot_self"][:15]:
                    log.info(
                        f"[PROFILE TOP] {row['samples']:>6} samples (~{row['approx_s']}s thread-time) "
                        f"{row['fn']}"
                    )
        except Exception as exc:  # noqa: BLE001 - the profiler must never break the run
            log.warning(f"[PROFILE] flush failed: {exc}")


def enable_profiling(
    *,
    out_root: str | Path = "data/logs/profile",
    interval_s: float = 0.01,
    flush_every_s: float = 60.0,
) -> SamplingProfiler:
    """Turn on phase timers and start the all-thread sampler (idempotent)."""
    global _ENABLED, _PROFILER
    if _PROFILER is not None:
        return _PROFILER
    _ENABLED = True
    run_dir = Path(out_root) / time.strftime("%Y%m%d_%H%M%S")
    _PROFILER = SamplingProfiler(
        out_dir=run_dir, interval_s=float(interval_s), flush_every_s=float(flush_every_s)
    )
    _PROFILER.start()
    return _PROFILER


def stop_profiling() -> None:
    global _PROFILER
    if _PROFILER is None:
        return
    prof = _PROFILER
    _PROFILER = None
    prof.stop()
