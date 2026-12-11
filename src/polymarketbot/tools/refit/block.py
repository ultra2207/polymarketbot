"""Block driver: pick pending partitions and run their fitters."""

from __future__ import annotations

import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from polymarketbot.tools.refit.combine import combine_artifact
from polymarketbot.tools.refit.config import (
    _QUEUE_FAMILY,
    _REPO_ROOT,
    ARTIFACTS,
    DEFAULT_FIRST_RUN_TIMEOUT_S,
    DEFAULT_INVOCATION_BUDGET_S,
    DEFAULT_MAX_PARTITIONS,
    DEFAULT_PARTITION_TIMEOUT_S,
    DERIVED_DIR,
    FIT_ORDER,
    PARTIALS_ROOT,
    STATE_PATH,
    TAPE_ROOT,
    log,
)
from polymarketbot.tools.refit.partitions import (
    Partition,
    complete_partitions,
    parse_partition,
)
from polymarketbot.tools.refit.runners import (
    _risk_streak_hours,
    _run_fit_for_artifact,
)
from polymarketbot.tools.refit.state import (
    _is_resumable_partial,
    _mark,
    _now_iso,
    _pending,
    atomic_write_json,
    load_state,
    partial_is_complete,
    partial_path,
)


def _select_artifacts(requested: Sequence[str] | None) -> list[str]:
    if not requested:
        return [name for name in FIT_ORDER if name in ARTIFACTS]
    selected: list[str] = []
    for name in requested:
        if name not in ARTIFACTS:
            raise ValueError(f"unknown artifact {name!r}; choose from {sorted(ARTIFACTS)}")
        if name not in selected:
            selected.append(name)
    return [name for name in FIT_ORDER if name in selected]


def _is_first_run(state: Mapping[str, Any]) -> bool:
    """A state with no partition entry has never run a fit.

    Only that first bounded run gets the 300 s cold-start ceiling; any later
    block (including one resuming a fitter-written partial) uses 60 s.
    """
    return not state.get("partitions")


def _pending_artifacts(
    state: Mapping[str, Any],
    partition: Partition,
    selected: Sequence[str],
    partials: Path,
    *,
    retry_failed: bool,
) -> list[str]:
    """The selected artifacts that still lack a usable partial."""
    return [
        artifact
        for artifact in selected
        if _pending(
            state,
            partition,
            artifact,
            partials,
            retry_failed=retry_failed,
        )
    ]


def run_block(
    *,
    max_partitions: int = DEFAULT_MAX_PARTITIONS,
    artifacts: Sequence[str] | None = None,
    partition_timeout_s: float = DEFAULT_PARTITION_TIMEOUT_S,
    first_run_timeout_s: float = DEFAULT_FIRST_RUN_TIMEOUT_S,
    invocation_budget_s: float = DEFAULT_INVOCATION_BUDGET_S,
    partition_filter: Iterable[str] | None = None,
    retry_failed: bool = False,
    risk_max_files: int | None = 1,
    python: str = sys.executable,
    tape_root: str | Path = TAPE_ROOT,
    derived_dir: str | Path = DERIVED_DIR,
    partials_root: str | Path = PARTIALS_ROOT,
    state_path: str | Path = STATE_PATH,
    cwd: str | Path = _REPO_ROOT,
) -> dict[str, Any]:
    """Process at most ``max_partitions`` pending partitions (0 = all).

    A partition gets ``first_run_timeout_s`` on the first invocation after a
    fresh state (cold caches) and ``partition_timeout_s`` afterwards.  No new
    fit starts once ``invocation_budget_s`` has elapsed; the cursor is saved so
    the next invocation resumes at the deferred partition.
    """
    selected = _select_artifacts(artifacts)
    derived = Path(derived_dir)
    partials = Path(partials_root)
    state_file = Path(state_path)
    workdir = Path(cwd)
    if partials_root == PARTIALS_ROOT and derived_dir != DERIVED_DIR:
        partials = derived / "fit_partials"
    if state_path == STATE_PATH and derived_dir != DERIVED_DIR:
        state_file = derived / "refit_state.json"

    all_partitions = complete_partitions(tape_root)
    partitions = all_partitions
    if partition_filter:
        wanted = {parse_partition(item) for item in partition_filter}
        partitions = [partition for partition in partitions if partition in wanted]
    if not partitions:
        log.warning("no complete partitions to refit")
        return {"processed": [], "failed": [], "partial": [], "skipped": True}

    streak_hours = (
        _risk_streak_hours(derived, all_partitions)
        if "risk_calibration" in selected
        else None
    )

    state = load_state(state_file)
    fit_timeout_s = (
        float(first_run_timeout_s)
        if _is_first_run(state)
        else float(partition_timeout_s)
    )
    invocation_started = time.monotonic()
    cursor = int(state.get("cursor") or 0) % len(partitions)
    candidates: list[tuple[int, Partition]] = []
    for offset in range(len(partitions)):
        index = (cursor + offset) % len(partitions)
        partition = partitions[index]
        pending = _pending_artifacts(
            state, partition, selected, partials, retry_failed=retry_failed
        )
        if pending:
            candidates.append((index, partition))
    if not candidates:
        log.info(
            f"refit: every selected artifact has a complete partial for "
            f"{len(partitions)} partition(s); nothing to do (cursor={cursor})"
        )
        return {"processed": [], "failed": [], "partial": [], "skipped": True}

    limit = len(candidates) if int(max_partitions) <= 0 else int(max_partitions)
    chosen = candidates[:limit]
    processed: list[str] = []
    failed: list[str] = []
    partial: list[str] = []
    last_index = cursor - 1
    budget_exhausted = False

    for index, partition in chosen:
        if budget_exhausted:
            break
        pending_all = _pending_artifacts(
            state, partition, selected, partials, retry_failed=retry_failed
        )
        # One queue command writes both queue artifacts; run it once.
        ran_queue = False
        for artifact in FIT_ORDER:
            if artifact not in selected:
                continue
            if artifact not in pending_all:
                continue
            if artifact in _QUEUE_FAMILY:
                if ran_queue:
                    continue
                ran_queue = True
                producer = "queue_fit"
            else:
                producer = artifact
            elapsed = time.monotonic() - invocation_started
            if elapsed >= float(invocation_budget_s):
                budget_exhausted = True
                log.info(
                    f"refit: invocation budget {float(invocation_budget_s):.0f}s "
                    f"reached before {partition.label}:{producer}; deferring it "
                    "to the next block"
                )
                break
            if producer == "reserve_calibration":
                # Reserve prices the de-skew horizon; consume the combined
                # artifact from the partials already on disk, not a stale one.
                combine_artifact(
                    "deskew_calibration",
                    partials_root=partials,
                    derived_dir=derived,
                )
            log.info(f"refit {partition.label}: {producer}")
            # A fit may use the remaining invocation budget but never more than
            # the partition's own ceiling.
            fit_budget = fit_timeout_s
            remaining = float(invocation_budget_s) - elapsed
            if remaining < fit_budget:
                fit_budget = max(10.0, remaining)
            ok, detail = _run_fit_for_artifact(
                producer,
                partition,
                python=python,
                partials_root=partials,
                derived_dir=derived,
                timeout_s=fit_budget,
                risk_max_files=risk_max_files,
                streak_hours=streak_hours,
                cwd=workdir,
            )
            produced = (
                _QUEUE_FAMILY
                if producer == "queue_fit"
                else (producer,)
            )
            for name in produced:
                path = partial_path(name, partition, partials)
                if ok and partial_is_complete(path):
                    _mark(state, partition, name, "ok", detail=detail, path=path)
                elif name == producer:
                    status = "partial" if _is_resumable_partial(path) else "failed"
                    _mark(state, partition, name, status, detail=detail, path=path)
                elif partial_is_complete(path):
                    # The dependent output from an earlier run is still a
                    # finished measurement of this partition; keep it.
                    _mark(
                        state,
                        partition,
                        name,
                        "ok",
                        detail=f"kept the previous partial after {producer}: {detail}",
                        path=path,
                    )
                else:
                    _mark(
                        state,
                        partition,
                        name,
                        "blocked",
                        detail=f"{name} is produced with {producer}; {detail}",
                        path=path,
                    )
            if not ok:
                if _is_resumable_partial(
                    partial_path(producer, partition, partials)
                ):
                    # The fitter stopped inside its budget and cached the
                    # finished stages: the next block resumes it.
                    partial.append(f"{partition.label}:{producer}")
                    log.info(
                        f"refit {partition.label}: {producer} paused on budget; "
                        "the next block resumes it"
                    )
                else:
                    failed.append(f"{partition.label}:{producer}")
                    log.warning(f"refit {partition.label}: {producer} failed: {detail}")
            # A reserve fit needs the de-skew artifact from the same partials.
            if producer == "deskew_calibration":
                combine_artifact(
                    "deskew_calibration",
                    partials_root=partials,
                    derived_dir=derived,
                )
        if budget_exhausted:
            # Do not advance the cursor past a partition that still has work.
            break
        last_index = index
        processed.append(partition.label)
        if int(max_partitions) > 0 and len(processed) >= int(max_partitions):
            break
        # Save after every partition so a kill resumes at the next one.
        state["cursor"] = (index + 1) % len(partitions)
        state["updated_at"] = _now_iso()
        atomic_write_json(state_file, state)

    # Combine every selected artifact from whatever finished partials exist.
    # ``queue_value`` is combined independently: a missing dependent never
    # blocks ``queue_fit``, and a rejected/thin partial never publishes.
    for artifact in selected:
        combined = combine_artifact(
            artifact,
            partials_root=partials,
            derived_dir=derived,
        )
        if combined is not None:
            state["artifacts"][artifact] = {
                "partitions": combined.get("partitions"),
                "window": combined.get("window"),
                "combined_at": combined.get("generated_at"),
                "sample": combined.get("combination", {}).get("sample"),
            }
    if last_index >= 0:
        state["cursor"] = (last_index + 1) % len(partitions)
    else:
        state["cursor"] = cursor
    state["updated_at"] = _now_iso()
    atomic_write_json(state_file, state)

    log.info(
        f"refit block: {len(processed)} partition(s) processed, "
        f"{len(failed)} failed, {len(partial)} resumable, cursor={state['cursor']}"
        + (", invocation budget exhausted" if budget_exhausted else "")
    )
    return {
        "processed": processed,
        "failed": failed,
        "partial": partial,
        "skipped": False,
        "cursor": state["cursor"],
        "artifacts": selected,
        "budget_exhausted": budget_exhausted,
    }
