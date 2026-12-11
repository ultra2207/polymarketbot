"""Bounded fitter subprocesses and the command lines that drive them."""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from polymarketbot.tools.refit.config import _QUEUE_FAMILY
from polymarketbot.tools.refit.partitions import Partition
from polymarketbot.tools.refit.state import (
    _read_partial,
    _write_failure_marker,
    partial_is_complete,
    partial_path,
)


@dataclass(frozen=True)
class FitOutput:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


def _terminate_tree(proc: subprocess.Popen[str]) -> None:
    """Kill a fitter and any worker processes it started.

    ``fit_queue_model`` uses a ``ProcessPoolExecutor``. Killing only the parent
    leaves those workers holding the output pipes, so a plain
    ``subprocess.run(timeout=...)`` can block long after the deadline.
    """
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            check=False,
        )
        return
    try:
        os.killpg(os.getpgid(proc.pid), 9)
    except (OSError, ProcessLookupError):
        with suppress(OSError):
            proc.kill()


def _run_command(
    command: Sequence[str],
    *,
    timeout_s: float,
    cwd: Path,
) -> FitOutput:
    env = os.environ.copy()
    source = str(cwd / "src")
    existing = env.get("PYTHONPATH")
    env["PYTHONPATH"] = source if not existing else source + os.pathsep + existing
    proc = subprocess.Popen(
        list(command),
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=os.name != "nt",
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        _terminate_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=10.0)
        except subprocess.TimeoutExpired:
            stdout, stderr = "", ""
        return FitOutput(-1, stdout or "", stderr or "", timed_out=True)
    return FitOutput(int(proc.returncode or 0), stdout or "", stderr or "")


def _budget(timeout_s: float) -> float:
    """Leave room for interpreter start-up inside the subprocess timeout."""
    return max(10.0, float(timeout_s) - 5.0)


def _queue_command(
    python: str,
    partition: Partition,
    out_fit: Path,
    out_value: Path,
    timeout_s: float,
) -> list[str]:
    return [
        python,
        "-m",
        "polymarketbot.tools.fit_queue_model",
        "--date",
        partition.date,
        "--hours",
        partition.hour,
        "--budget-seconds",
        f"{_budget(timeout_s):.1f}",
        "--kyle-dates",
        partition.date,
        "--kyle-hours",
        partition.label,
        "--kyle-workers",
        "1",
        "--kyle-budget-seconds",
        f"{_budget(timeout_s):.1f}",
        "--out",
        str(out_fit),
        "--value-out",
        str(out_value),
    ]


def _risk_command(
    python: str,
    partition: Partition,
    out: Path,
    panel: Path,
    timeout_s: float,
    max_files: int | None,
    streak_hours: Sequence[str] | None = None,
) -> list[str]:
    command = [
        python,
        "-m",
        "polymarketbot.tools.fit_risk_calibration",
        "--hours",
        partition.label,
        "--output",
        str(out),
        "--panel",
        str(panel),
        # Stop inside the budget and write the fitter's own resumable
        # ``partial: true`` (with the finished hours cached) instead of being
        # killed at the subprocess deadline.
        "--max-seconds",
        f"{_budget(timeout_s):.1f}",
    ]
    if streak_hours:
        # The streak threshold is pooled over the same hours as the live
        # artifact, not recomputed from this one partition.  A per-partition
        # streak is thin and would disagree with the pooled policy.
        command.extend(["--streak-hours", *[str(hour) for hour in streak_hours]])
    if max_files is not None:
        command.extend(["--max-files", str(int(max_files))])
    return command


def _deskew_command(
    python: str,
    partition: Partition,
    out: Path,
    absent_risk: Path,
    timeout_s: float,
) -> list[str]:
    return [
        python,
        "-m",
        "polymarketbot.tools.fit_deskew_calibration",
        "--dates",
        partition.date,
        "--hours",
        partition.hour,
        "--out",
        str(out),
        # Force the per-partition toxicity measurement: reusing a combined risk
        # artifact here would leak a value from another window into this one.
        "--risk-calibration",
        str(absent_risk),
        "--max-seconds",
        f"{_budget(timeout_s):.1f}",
    ]


def _reserve_command(
    python: str,
    partition: Partition,
    out: Path,
    deskew_artifact: Path,
    timeout_s: float,
) -> list[str]:
    return [
        python,
        "-m",
        "polymarketbot.tools.fit_reserve",
        "--dates",
        partition.date,
        "--hours",
        partition.hour,
        "--out",
        str(out),
        "--deskew-calibration",
        str(deskew_artifact),
        "--max-seconds",
        f"{_budget(timeout_s):.1f}",
    ]


def _output_tail(result: FitOutput) -> str:
    """Both streams: fitters log to stderr and print the refusal to stdout."""
    parts: list[str] = []
    stderr = (result.stderr or "").strip()
    stdout = (result.stdout or "").strip()
    if stderr:
        parts.append(stderr[-3000:])
    if stdout:
        parts.append("stdout:\n" + stdout[-1000:])
    return "\n".join(parts)[-4000:]


def _risk_streak_hours(
    derived_dir: str | Path,
    partitions: Sequence[Partition],
) -> list[str]:
    """The hours the live risk artifact pooled its streak over.

    The existing artifact records ``sample_size.streak_hours``; reusing that set
    makes a refit-driven partial reproduce the live ``consecutive_fills_threshold``
    instead of measuring a thin one-partition streak.  With no artifact yet,
    the first pass pools the full set of complete partitions.
    """
    artifact = _read_partial(Path(derived_dir) / "risk_calibration.json")
    if artifact is not None and artifact.get("partial") is not True:
        sample = artifact.get("sample_size")
        if isinstance(sample, Mapping):
            hours = sample.get("streak_hours")
            if isinstance(hours, list):
                cleaned = [
                    str(hour)
                    for hour in hours
                    if isinstance(hour, str) and "T" in hour
                ]
                if cleaned:
                    return cleaned
    return [partition.label for partition in partitions]


def _run_fit_for_artifact(
    artifact: str,
    partition: Partition,
    *,
    python: str,
    partials_root: Path,
    derived_dir: Path,
    timeout_s: float,
    risk_max_files: int | None,
    streak_hours: Sequence[str] | None = None,
    cwd: Path,
) -> tuple[bool, str]:
    """Run the producing fitter and report whether a complete partial exists."""
    out = partial_path(artifact, partition, partials_root)
    if artifact in _QUEUE_FAMILY:
        out_value = partial_path("queue_value", partition, partials_root)
        command = _queue_command(python, partition, out, out_value, timeout_s)
    elif artifact == "risk_calibration":
        command = _risk_command(
            python,
            partition,
            out,
            out.with_suffix(".panel.parquet"),
            timeout_s,
            risk_max_files,
            streak_hours=streak_hours,
        )
    elif artifact == "deskew_calibration":
        command = _deskew_command(
            python,
            partition,
            out,
            partials_root / "_none" / "risk_calibration.json",
            timeout_s,
        )
    elif artifact == "reserve_calibration":
        deskew = derived_dir / "deskew_calibration.json"
        if not deskew.exists():
            return False, (
                f"reserve fit needs a combined de-skew artifact at {deskew}; "
                "run --artifact deskew_calibration first"
            )
        command = _reserve_command(python, partition, out, deskew, timeout_s)
    else:  # pragma: no cover - ARTIFACTS is closed
        return False, f"unknown artifact {artifact}"

    started = time.time()
    result = _run_command(command, timeout_s=timeout_s, cwd=cwd)
    elapsed = time.time() - started
    produced_paths = (
        [partial_path(name, partition, partials_root) for name in _QUEUE_FAMILY]
        if artifact in _QUEUE_FAMILY
        else [out]
    )

    def _failed(detail: str, *, timed_out: bool = False) -> tuple[bool, str]:
        for name, path in zip(
            _QUEUE_FAMILY if artifact in _QUEUE_FAMILY else (artifact,),
            produced_paths,
        ):
            _write_failure_marker(
                path,
                name,
                partition,
                detail=detail,
                command=command,
                timed_out=timed_out,
            )
        return False, detail

    if result.timed_out:
        return _failed(f"timed out after {elapsed:.1f}s", timed_out=True)
    if result.returncode != 0:
        return _failed(f"exit {result.returncode}: {_output_tail(result)}")
    if not partial_is_complete(out):
        payload = _read_partial(out)
        if payload is not None and payload.get("partial") is True:
            return _failed("fitter reported partial=true (budget exhausted)")
        return _failed(f"fitter wrote no readable partial at {out}")
    return True, f"{elapsed:.1f}s"
