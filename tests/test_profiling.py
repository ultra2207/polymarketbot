"""Opt-in profiler: disabled by default, phases + all-thread sampler persist output."""

from __future__ import annotations

import json
import threading
import time

from polymarketbot import profiling


def test_profiling_disabled_by_default_is_noop() -> None:
    assert profiling.is_enabled() is False
    with profiling.phase("should_not_record"):
        pass
    assert profiling.timed("also_not", lambda: 7) == 7
    assert "should_not_record" not in profiling.phase_snapshot()


def test_profiling_samples_worker_threads_and_flushes(tmp_path) -> None:
    def _busy_worker_fn(stop: threading.Event) -> None:
        while not stop.is_set():
            sum(i * i for i in range(2000))

    prof = profiling.enable_profiling(out_root=tmp_path, interval_s=0.005, flush_every_s=3600.0)
    stop = threading.Event()
    worker = threading.Thread(target=_busy_worker_fn, args=(stop,), name="kkt-resolve_0")
    try:
        worker.start()
        with profiling.phase("startup"):
            with profiling.phase("plan_portfolio", log_each=False):
                time.sleep(0.3)
    finally:
        stop.set()
        worker.join()
        profiling.stop_profiling()
        profiling._ENABLED = False
        profiling._PHASE_STATS.clear()

    summary = json.loads((prof.out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["final"] is True
    assert "startup" in summary["phases"]
    assert "startup/plan_portfolio" in summary["phases"]
    assert summary["thread_samples"].get("kkt-resolve", 0) > 0
    assert any("_busy_worker_fn" in row["fn"] for row in summary["top_cumulative"])
    assert (prof.out_dir / "collapsed.txt").read_text(encoding="utf-8").strip()
