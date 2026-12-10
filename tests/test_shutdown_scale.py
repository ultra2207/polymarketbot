"""Bounded, observable shutdown at scale (200 lightweight engines)."""

from __future__ import annotations

import asyncio
import re
import time
from types import SimpleNamespace

import pytest
from loguru import logger as _loguru

from polymarketbot.live.supervisor import loop


class _FakeFeed:
    def __init__(self) -> None:
        self.stopped = 0

    async def stop(self) -> None:
        self.stopped += 1


class _FakeClob:
    def __init__(self, *, timeout: float = 0.5) -> None:
        self.timeout = timeout
        self.open_order_calls = 0

    def get_open_orders(self, market=None):
        self.open_order_calls += 1
        return []


class _FakeEngine:
    """Lightweight stand-in exposing only the shutdown surface the supervisor uses."""

    def __init__(
        self,
        index: int,
        *,
        work_s: float = 0.01,
        cancel_result: bool = True,
        flatten_work_s: float | None = None,
    ) -> None:
        self.condition_id = f"0x{index:06x}"
        self.shares_yes = 1.0
        self.shares_no = 0.0
        self.work_s = float(work_s)
        self.flatten_work_s = float(work_s if flatten_work_s is None else flatten_work_s)
        self.cancel_result = cancel_result
        self.halted = 0
        self.cancelled = 0
        self.flattened = 0

    def _measured_clob_rtt_s(self) -> float:
        return 0.1

    def halt_trading(self, reason: str, cancel: bool = True) -> None:
        del reason, cancel
        self.halted += 1
        time.sleep(self.work_s)

    def cancel_all_quotes(self) -> bool:
        self.cancelled += 1
        time.sleep(self.work_s)
        return self.cancel_result

    def flatten_inventory(self, *, deadline_ts=None) -> dict:
        del deadline_ts
        self.flattened += 1
        time.sleep(self.flatten_work_s)
        return {
            "merged_sets": 0.0,
            "residual_yes": 0.0,
            "residual_no": 0.0,
            "realized_cost_usd": 0.0,
        }


def _context(engines: list[_FakeEngine], *, cancel_attempts: int = 1) -> SimpleNamespace:
    slots = [SimpleNamespace(engine=engine) for engine in engines]
    return SimpleNamespace(
        slots=slots,
        engine=None,
        feed=_FakeFeed(),
        clob_client=_FakeClob(),
        market={"condition_id": "0xshutdown_scale"},
        deps=SimpleNamespace(cancel_attempts=cancel_attempts, cancel_backoff=0.0),
        exit_code=0,
    )


def _capture(fn):
    messages: list[str] = []
    sink = _loguru.add(lambda message: messages.append(str(message)), level="INFO")
    try:
        result = fn()
    finally:
        _loguru.remove(sink)
    return result, messages


def _phase_elapsed(messages: list[str], phase: str) -> float:
    pattern = re.compile(rf"phase={phase} end elapsed_s=([0-9.]+)")
    for message in messages:
        match = pattern.search(message)
        if match:
            return float(match.group(1))
    raise AssertionError(f"phase={phase} end line missing")


def test_shutdown_200_engines_is_bounded_and_every_phase_is_logged() -> None:
    engines = [_FakeEngine(i, work_s=0.01) for i in range(200)]
    ctx = _context(engines)

    started = time.monotonic()
    _, messages = _capture(
        lambda: asyncio.run(
            loop.shutdown_trading_and_flatten(ctx, engines)
        )
    )
    wall_s = time.monotonic() - started

    for phase in ("halt", "feed_stop", "cancel", "flatten"):
        assert any(f"phase={phase} begin" in message for message in messages)
        _phase_elapsed(messages, phase)

    deadline_match = re.search(
        r"phase=flatten targets=200 displayed_exit_levels=(\d+) "
        r"per_engine_chain_s=([0-9.]+) phase_s=([0-9.]+)",
        "\n".join(messages),
    )
    assert deadline_match is not None
    chain_s = float(deadline_match.group(2))
    deadline_s = float(deadline_match.group(3))
    assert chain_s > 0.0

    assert all(engine.halted == 1 for engine in engines)
    assert all(engine.cancelled == 1 for engine in engines)
    assert all(engine.flattened == 1 for engine in engines)
    assert ctx.feed.stopped == 1
    # The flatten phase cannot outlive its own derived deadline.
    assert _phase_elapsed(messages, "flatten") <= deadline_s + 0.25
    # Bounded concurrency: 200 serial 10 ms calls per phase would be 2 s each.
    assert wall_s < deadline_s
    # No unconfirmed path when every engine proves its cancellation.
    assert ctx.exit_code == 0
    assert not any("QUOTE CANCELLATION UNCONFIRMED" in message for message in messages)


def test_shutdown_unconfirmed_cancel_still_exits_nonzero() -> None:
    engines = [
        _FakeEngine(0, work_s=0.001),
        _FakeEngine(1, work_s=0.001, cancel_result=False),
        _FakeEngine(2, work_s=0.001),
    ]
    ctx = _context(engines, cancel_attempts=1)

    _, messages = _capture(
        lambda: asyncio.run(
            loop.shutdown_trading_and_flatten(ctx, engines)
        )
    )

    assert ctx.exit_code == loop.EXIT_ORDERS_UNCONFIRMED
    assert any("QUOTE CANCELLATION UNCONFIRMED" in message for message in messages)
    # One read for the unconfirmed cancellation, one for the final verification.
    assert ctx.clob_client.open_order_calls == 2
    _phase_elapsed(messages, "cancel")


def test_flatten_started_engine_lands_after_the_deadline() -> None:
    """A task already inside its exit chain is never cancelled at the deadline."""
    # The simulated venue's chain is 17 measured flights for the four-level
    # fallback book: 0.34 s per engine, 0.42 s for the phase wait. 0.46 s of
    # work outlives the wait and still lands inside the 0.08 s grace.
    slow = _FakeEngine(0, work_s=0.001, flatten_work_s=0.46)
    slow._measured_clob_rtt_s = lambda: 0.02  # type: ignore[method-assign]
    ctx = _context([slow])
    ctx.clob_client.is_simulated = True

    started = time.monotonic()
    _, messages = _capture(
        lambda: asyncio.run(loop.shutdown_trading_and_flatten(ctx, [slow]))
    )
    elapsed = time.monotonic() - started

    deadline_line = next(
        i for i, message in enumerate(messages) if "allowed to land within" in message
    )
    report_line = next(
        i for i, message in enumerate(messages) if "Inventory flatten: merged" in message
    )
    assert report_line > deadline_line
    assert slow.flattened == 1
    assert not any("landing grace exhausted" in message for message in messages)
    _phase_elapsed(messages, "flatten")
    assert elapsed < 1.0


def test_flatten_refuses_when_measured_terms_are_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(
        "polymarketbot.live.engine.deskew.persisted_clob_rtt_s", lambda: None
    )
    engine = _FakeEngine(0, work_s=0.001)
    engine._measured_clob_rtt_s = lambda: None  # type: ignore[method-assign]
    ctx = _context([engine])

    _, messages = _capture(
        lambda: asyncio.run(loop.shutdown_trading_and_flatten(ctx, [engine]))
    )

    assert engine.flattened == 0
    assert any("phase=flatten refused" in message for message in messages)
    assert any("residual inventory:" in message for message in messages)
    _phase_elapsed(messages, "flatten")

def test_flatten_chain_bound_covers_every_venue_call_the_chain_makes() -> None:
    clob = _FakeClob(timeout=0.5)
    rtt = 0.198
    levels = 3
    chain, grace, phase = loop._shutdown_flatten_bounds(4, 8, rtt, clob, levels)

    # Per displayed exit level: the pre-flight that paces the read, the exit
    # flight, the place call and the reconcile -> 4 measured calls and 4 REST
    # reads. The complete-set merge adds one flight and the final open-order
    # verification adds one read.
    flights = 1 + 4 * levels
    reads = 4 * levels + 2
    assert chain == pytest.approx(flights * rtt + reads * 0.5)
    assert grace == pytest.approx(2 * rtt + 2 * 0.5 + 0.5)
    # One wave of 4 targets at concurrency 8.
    assert phase == pytest.approx(chain + grace)

    assert loop._shutdown_flatten_bounds(4, 8, None, clob, levels) is None
    assert loop._shutdown_flatten_bounds(4, 8, 0.198, _FakeClob(timeout=0.0), levels) is None


def test_flatten_chain_budget_is_measured_from_the_displayed_book() -> None:
    """The budget is the book the exit walks, not an assumed attempt count."""
    engine = _FakeEngine(0, work_s=0.001)
    engine.shares_yes = 215.19
    engine.shares_no = 0.0
    engine._book_depth = {  # type: ignore[attr-defined]
        "YES": ([(0.61, 180.0), (0.60, 35.19), (0.50, 900.0)], []),
        "NO": ([], []),
    }
    # The residual needs two displayed levels; the deeper 0.50 level is not
    # charged to the chain because the walk reaches zero first.
    assert loop._flatten_exit_levels(engine) == 2
    engine._book_depth["YES"] = ([(0.61, 180.0), (0.60, 20.0), (0.59, 15.19)], [])
    assert loop._flatten_exit_levels(engine) == 3
    # No readable snapshot is not evidence, so the caller budgets the
    # established measured chain instead of inventing a deeper book.
    del engine._book_depth
    assert loop._flatten_exit_levels(engine) == 0


def test_flatten_deadline_for_the_simulated_venue_has_no_network_timeout() -> None:
    clob = _FakeClob()
    clob.is_simulated = True
    levels = 3
    chain, grace, phase = loop._shutdown_flatten_bounds(2, 8, 0.1, clob, levels)
    assert chain == pytest.approx((1 + 4 * levels) * 0.1)
    assert grace == pytest.approx(2 * 0.1 + 2 * 0.1)
    assert phase == pytest.approx(chain + grace)


def test_every_engine_starts_its_flatten_with_a_full_measured_chain() -> None:
    """A later wave must not inherit a budget an earlier wave already spent.

    Run 2026-12-09 11:16:02: 9 engines shared one phase deadline, the partially
    filled 0x8488ccf9 exit ran out of it during read/plan, and 13.59 sellable
    YES were never submitted. Each engine now gets its own measured chain when
    it takes a slot.
    """
    budgets: list[float] = []

    class _Timed(_FakeEngine):
        def flatten_inventory(self, *, deadline_ts=None) -> dict:
            budgets.append(float(deadline_ts) - time.monotonic())
            return super().flatten_inventory(deadline_ts=deadline_ts)

    # rtt 0.01 -> one in-flight venue call, so the two engines run in two waves.
    engines = [_Timed(i, work_s=0.001, flatten_work_s=0.05) for i in range(2)]
    for engine in engines:
        engine._measured_clob_rtt_s = lambda: 0.01  # type: ignore[method-assign]
    ctx = _context(engines)
    ctx.clob_client.timeout = 0.02

    _, messages = _capture(
        lambda: asyncio.run(loop.shutdown_trading_and_flatten(ctx, engines))
    )

    chain_s, _grace, _phase = loop._shutdown_flatten_bounds(
        2, 1, 0.01, ctx.clob_client, loop._flatten_exit_levels(engines[0]) or 4
    )
    assert len(budgets) == 2
    for budget in budgets:
        assert budget >= chain_s - 0.05
    assert any("per_engine_chain_s=" in message for message in messages)
