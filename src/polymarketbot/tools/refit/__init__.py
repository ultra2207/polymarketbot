"""Incremental, resumable refit of the tape-fitted live artifacts.

The block contract and its usage live in :mod:`polymarketbot.tools.refit.cli`;
this package re-exports the public entry points the rest of the repository uses.
"""

from __future__ import annotations

from polymarketbot.tools.refit.block import run_block
from polymarketbot.tools.refit.cli import main
from polymarketbot.tools.refit.combine import combine_artifact
from polymarketbot.tools.refit.config import (
    ARTIFACTS,
    DEFAULT_FIRST_RUN_TIMEOUT_S,
    DEFAULT_INVOCATION_BUDGET_S,
    DEFAULT_MAX_PARTITIONS,
    DEFAULT_PARTITION_TIMEOUT_S,
    DERIVED_DIR,
    FIT_ORDER,
    MIN_SAMPLES,
    PARTIALS_ROOT,
    POOLING_STATS_VERSION,
    STATE_PATH,
    TAPE_ROOT,
    log,
)
from polymarketbot.tools.refit.partitions import (
    Partition,
    complete_partitions,
    parse_partition,
)
from polymarketbot.tools.refit.runners import FitOutput
from polymarketbot.tools.refit.state import (
    atomic_write_json,
    load_state,
    partial_is_complete,
    partial_path,
    partial_problem,
)

__all__ = [
    "ARTIFACTS",
    "DEFAULT_FIRST_RUN_TIMEOUT_S",
    "DEFAULT_INVOCATION_BUDGET_S",
    "DEFAULT_MAX_PARTITIONS",
    "DEFAULT_PARTITION_TIMEOUT_S",
    "DERIVED_DIR",
    "FIT_ORDER",
    "MIN_SAMPLES",
    "PARTIALS_ROOT",
    "POOLING_STATS_VERSION",
    "STATE_PATH",
    "TAPE_ROOT",
    "FitOutput",
    "Partition",
    "atomic_write_json",
    "combine_artifact",
    "complete_partitions",
    "load_state",
    "log",
    "main",
    "parse_partition",
    "partial_is_complete",
    "partial_path",
    "partial_problem",
    "run_block",
]
