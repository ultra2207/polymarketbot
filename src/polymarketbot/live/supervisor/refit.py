"""Refit-block production lives in the measurement daemon, not live.

Historically the supervisor spawned bounded ``tools.refit`` blocks from
inside the trading process (one tape partition per block, hourly). That
made the live process a measurement producer — the same class of leak as
the startup census walk (measured 2026-12-12: paper startup blocked
>600s completing the daemon's census). Operator rule: live/paper consume
daemon artifacts read-only and never do the daemon's job; daemon writers
publish complete artifacts only, everything partial stays in sidecars.

Production now runs as daemon job ``refit_blocks``
(``polymarketbot.tools.refit --max-partitions 1 --partition-timeout 60``,
the same cadence/block size the supervisor used). This module keeps the
supervisor-facing API (``start``/``supervise``/``shutdown``) as no-ops so
startup/loop wiring is unchanged; the ``--refit-*`` CLI flags are accepted
for compatibility and ignored.
"""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any

from polymarketbot.logs import get_logger

log = get_logger("real_money_trader")

_LOGGED = False


def _log_once() -> None:
    global _LOGGED
    if not _LOGGED:
        _LOGGED = True
        log.info(
            "[REFIT] production moved to the measurement daemon "
            "(job refit_blocks); live does not spawn refit blocks"
        )


def start(ctx: Any) -> None:
    """No-op: the daemon owns refit production (see module docstring)."""
    _log_once()


async def supervise(ctx: Any, now: float) -> None:
    """No-op, kept for loop wiring. Reaps a legacy task defensively."""
    task = getattr(ctx, "refit_task", None)
    if task is not None and task.done():
        ctx.refit_task = None
        with suppress(BaseException):
            task.exception()


async def shutdown(ctx: Any) -> None:
    """Cancel a legacy in-flight block if one somehow exists."""
    task = getattr(ctx, "refit_task", None)
    ctx.refit_task = None
    if task is None or task.done():
        return
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
