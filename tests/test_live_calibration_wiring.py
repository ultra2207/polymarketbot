"""The live run collects its own calibration evidence and survives its absence.

No network: the feed, engines and monitor are local fakes. The rolling tape is
real, rooted under ``tmp_path``.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from polymarketbot.live import runner
from polymarketbot.live.supervisor.context import Deps, RunContext


class FakeFeed:
    def __init__(self) -> None:
        self.book_listeners: list = []
        self.trade_listeners: list = []

    def add_book_listener(self, listener) -> None:
        self.book_listeners.append(listener)

    def add_trade_listener(self, listener) -> None:
        self.trade_listeners.append(listener)

    def remove_book_listener(self, listener) -> None:
        self.book_listeners.remove(listener)

    def remove_trade_listener(self, listener) -> None:
        self.trade_listeners.remove(listener)


class FakeMonitor:
    instances: list[FakeMonitor] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.snapshot_calls = 0
        FakeMonitor.instances.append(self)

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def snapshot(self) -> SimpleNamespace:
        self.snapshot_calls += 1
        return SimpleNamespace(
            pull=False,
            validated=False,
            statistic=None,
            threshold=None,
            live_n=0,
            last_error=None,
            last_check_ts=None,
        )


class FailingStartMonitor(FakeMonitor):
    def start(self) -> None:
        raise RuntimeError("monitor cannot start")


def _context(*, engine=None, feed=None, slots=None, market=None) -> RunContext:
    return RunContext(
        args=SimpleNamespace(paper=True),
        deps=Deps(
            credentials_cls=None,
            clob_cls=None,
            ctf_cls=None,
            feed_cls=None,
            engine_cls=None,
            resolve_market_details=None,
            derive_quote_size=None,
            optimize_spread_offset=None,
            cancel_attempts=1,
            cancel_backoff=0.0,
        ),
        dry_run=False,
        engine=engine,
        feed=feed,
        slots=slots or [],
        market=market or {"condition_id": "condition-single"},
    )


class FakeEngine:
    def __init__(
        self,
        *,
        asset_id_yes: str = "token-yes",
        asset_id_no: str = "token-no",
        condition_id: str = "condition-single",
        micro_gate_active: bool = True,
        micro_gate_provisional: bool = False,
        ready_for_live: bool = True,
    ) -> None:
        self.asset_id_yes = asset_id_yes
        self.asset_id_no = asset_id_no
        self.condition_id = condition_id
        self.micro_gate_active = micro_gate_active
        self.micro_gate_provisional = micro_gate_provisional
        self.ready_for_live = ready_for_live
        self.closed = False
        self.cash = 100.0

    def close(self) -> None:
        self.closed = True

    def reconcile_startup(self) -> None:
        return None

    def preflight_check(self):
        return SimpleNamespace(
            order_version=2,
            ready_for_live=self.ready_for_live,
            summary=lambda: "preflight stub",
        )

    def settle_completed_reward_days(self) -> float:
        return 0.0


def _startup_ctx(*, engine: FakeEngine, paper: bool) -> RunContext:
    ctx = _context(engine=engine)
    ctx.args = SimpleNamespace(paper=paper)
    return ctx


# ---------------------------------------------------------------------------
# Rolling tape + monitor start
# ---------------------------------------------------------------------------
def test_start_attaches_tape_and_starts_monitor(tmp_path, monkeypatch):
    from polymarketbot.live.supervisor import startup

    FakeMonitor.instances.clear()
    monkeypatch.setattr(startup, "TAPE_ROOT", tmp_path / "tape_live")
    monkeypatch.setattr(startup, "_calibration_monitor_cls", lambda: FakeMonitor)
    feed = FakeFeed()
    engine = FakeEngine()
    ctx = _context(engine=engine, feed=feed)

    asyncio.run(startup.start_calibration_collection(ctx))

    writer = ctx.rolling_tape
    assert writer is not None
    assert writer.root == tmp_path / "tape_live"
    assert len(feed.book_listeners) == 1
    assert len(feed.trade_listeners) == 1

    monitor = ctx.calibration_monitor
    assert monitor is not None and monitor.started
    assert monitor.kwargs["tape_root"] == str(writer.root)
    assert "events_root" not in monitor.kwargs
    assert "trades_root" not in monitor.kwargs
    assert monitor.kwargs["artifact_path"].endswith("risk_calibration.json")
    assert monitor.kwargs["window_hours"] == 1.0
    assert monitor.kwargs["refit_hours"] == 12.0
    assert monitor.kwargs["poll_interval_s"] == 60.0
    assert monitor.snapshot_calls >= 1

    asyncio.run(startup.stop_calibration_collection(ctx))
    assert monitor.stopped is True
    assert ctx.rolling_tape is None
    assert ctx.calibration_monitor is None
    assert feed.book_listeners == []


def test_default_live_root_is_separate_from_the_historical_tape():
    from polymarketbot.live.rolling_tape import DEFAULT_ROOT
    from polymarketbot.live.supervisor import startup

    live_root = startup._tape_root()

    assert live_root == DEFAULT_ROOT.with_name("tape_live")
    assert live_root != DEFAULT_ROOT
    assert live_root.name == "tape_live"


def test_tape_attachment_carries_each_assets_condition_id(tmp_path, monkeypatch):
    from polymarketbot.live.supervisor import startup

    monkeypatch.setattr(startup, "TAPE_ROOT", tmp_path / "tape")
    monkeypatch.setattr(startup, "_calibration_monitor_cls", lambda: FakeMonitor)
    feed = FakeFeed()
    slot = SimpleNamespace(condition_id="condition-slot", engine=FakeEngine())
    ctx = _context(feed=feed, slots=[slot], market={})

    asyncio.run(startup.start_calibration_collection(ctx))
    try:
        mapping = startup._asset_condition_ids(ctx)
        assert mapping == {
            "token-yes": "condition-slot",
            "token-no": "condition-slot",
        }
    finally:
        asyncio.run(startup.stop_calibration_collection(ctx))


def test_monitor_start_failure_does_not_abort_the_run(tmp_path, monkeypatch):
    from polymarketbot.live.supervisor import startup

    monkeypatch.setattr(startup, "TAPE_ROOT", tmp_path / "tape")
    monkeypatch.setattr(startup, "_calibration_monitor_cls", lambda: FailingStartMonitor)
    feed = FakeFeed()
    ctx = _context(engine=FakeEngine(), feed=feed)

    asyncio.run(startup.start_calibration_collection(ctx))

    assert ctx.calibration_monitor is None
    assert ctx.rolling_tape is not None
    asyncio.run(startup.stop_calibration_collection(ctx))
    assert ctx.rolling_tape is None


def test_tape_failure_still_starts_the_monitor(tmp_path, monkeypatch):
    from polymarketbot.live.supervisor import startup

    FakeMonitor.instances.clear()

    class BrokenFeed(FakeFeed):
        def add_book_listener(self, listener) -> None:
            raise RuntimeError("feed cannot attach")

    class FakeWriter:
        def __init__(self, root) -> None:
            self.root = root
            self.stopped = False

        def start(self) -> None:
            return None

        def stop(self) -> None:
            self.stopped = True

    def failing_attach(feed, writer, *, condition_ids=None):
        raise RuntimeError("feed cannot attach")

    monkeypatch.setattr(startup, "TAPE_ROOT", tmp_path / "tape")
    monkeypatch.setattr(startup, "_calibration_monitor_cls", lambda: FakeMonitor)
    monkeypatch.setattr(
        startup, "_rolling_tape_classes", lambda: (FakeWriter, failing_attach)
    )
    ctx = _context(engine=FakeEngine(), feed=BrokenFeed())

    asyncio.run(startup.start_calibration_collection(ctx))

    assert ctx.rolling_tape is None
    monitor = ctx.calibration_monitor
    assert monitor is not None and monitor.started
    asyncio.run(startup.stop_calibration_collection(ctx))


# ---------------------------------------------------------------------------
# Startup check: an unproven-age fit refuses live; a missing one still refuses
# ---------------------------------------------------------------------------
def test_provisional_gate_refuses_live_startup():
    """An unproven-age calibration fails closed for real money."""
    from polymarketbot.live.supervisor.startup import run_startup_check

    engine = FakeEngine(micro_gate_active=True, micro_gate_provisional=True)
    ctx = _startup_ctx(engine=engine, paper=False)

    assert asyncio.run(run_startup_check(ctx)) == 1
    assert engine.closed is True


def test_provisional_gate_continues_in_paper():
    from polymarketbot.live.supervisor.startup import run_startup_check

    engine = FakeEngine(micro_gate_active=True, micro_gate_provisional=True)
    ctx = _startup_ctx(engine=engine, paper=True)

    assert asyncio.run(run_startup_check(ctx)) is None
    assert engine.closed is False


def test_a_gate_that_cannot_be_measured_refuses_startup(monkeypatch):
    """The engine measures the gate at construction and refuses to start without it."""
    from polymarketbot.fees import FeeSchedule
    from polymarketbot.live.base import RiskCalibrationUnavailable
    from polymarketbot.live.supervisor import startup

    class RefusingEngine:
        def __init__(self, **_kwargs) -> None:
            raise RiskCalibrationUnavailable("no event partitions in the trailing 24 h")

    monkeypatch.setattr(
        startup, "_market_fee_schedule", lambda _ctx: FeeSchedule.zero()
    )
    ctx = SimpleNamespace(
        deps=SimpleNamespace(engine_cls=RefusingEngine),
        clob_client=None,
        ctf_client=None,
        market={
            "condition_id": "condition-single",
            "token_yes": "token-yes",
            "token_no": "token-no",
            "tick_size": 0.01,
            "neg_risk": False,
            "fee_rate_bps": 0,
            "order_min_usd": 1.0,
            "days_to_resolution": 7.0,
        },
        args=SimpleNamespace(
            auto_merge_threshold=None,
            db_path=":memory:",
            ledger_path=None,
            legacy_mode=False,
            max_feed_staleness=5.0,
        ),
        trading_bankroll=100.0,
        total_wallet=100.0,
        budget_pct=1.0,
        max_budget=None,
        quote_sz=10.0,
        spread_off=1.0,
        daily_rew=0.0,
        max_spr=5.0,
        min_sz=10.0,
        comp_score=None,
        dry_run=False,
    )

    with pytest.raises(SystemExit):
        startup.build_engine(ctx)


# ---------------------------------------------------------------------------
# Runner wiring and shutdown
# ---------------------------------------------------------------------------
def _stub_supervision(monkeypatch, *, loop_raises: bool = False) -> list[str]:
    events: list[str] = []
    startup = runner._startup

    async def noop(*_args, **_kwargs):
        return None

    async def no_multi(*_args, **_kwargs):
        return False

    async def start_calibration(*_args, **_kwargs):
        events.append("start")

    async def start_recorder(*_args, **_kwargs):
        events.append("recorder")

    def wire_feed(*_args, **_kwargs):
        events.append("wire")

    async def stop_calibration(*_args, **_kwargs):
        events.append("stop")

    async def run_loop(*_args, **_kwargs):
        events.append("loop")
        if loop_raises:
            raise RuntimeError("loop exploded")
        return 7

    monkeypatch.setattr(startup, "prepare_venue", noop)
    monkeypatch.setattr(startup, "resolve_wallet", noop)
    monkeypatch.setattr(runner._sizing, "apply_sizing_cap", lambda _ctx: None)
    monkeypatch.setattr(runner._feed_phases, "create_feed", lambda _ctx: None)
    monkeypatch.setattr(startup, "resolve_and_build_portfolio", no_multi)
    monkeypatch.setattr(startup, "resolve_market", noop)
    monkeypatch.setattr(runner._sizing, "apply_quote_sizing", lambda _ctx: None)
    monkeypatch.setattr(startup, "build_engine", lambda _ctx: None)
    monkeypatch.setattr(startup, "run_startup_check", noop)
    monkeypatch.setattr(startup, "start_recorder", start_recorder)
    monkeypatch.setattr(startup, "start_calibration_collection", start_calibration)
    monkeypatch.setattr(startup, "resolve_order_version", noop)
    monkeypatch.setattr(startup, "write_run_banner", lambda _ctx: None)
    monkeypatch.setattr(startup, "stop_calibration_collection", stop_calibration)
    monkeypatch.setattr(runner._feed_phases, "wire_feed", wire_feed)
    monkeypatch.setattr(runner._feed_phases, "seed_books", noop)
    monkeypatch.setattr(runner._feed_phases, "finalize_equity_baseline", noop)
    monkeypatch.setattr(runner._loop, "init_state", lambda _ctx: None)
    monkeypatch.setattr(runner._switch, "init_switcher", lambda _ctx: None)
    monkeypatch.setattr(runner._feed_phases, "install_signal_handlers", lambda _ctx: None)
    monkeypatch.setattr(runner._loop, "run_loop", run_loop)
    return events


def test_runner_starts_collection_and_stops_it_after_the_loop(monkeypatch):
    events = _stub_supervision(monkeypatch)
    ctx = RunContext(args=SimpleNamespace(), deps=None, dry_run=False)

    assert asyncio.run(runner._run_phases(ctx)) == 7
    assert events == ["recorder", "start", "wire", "loop", "stop"]


def test_runner_stops_collection_even_when_the_loop_raises(monkeypatch):
    events = _stub_supervision(monkeypatch, loop_raises=True)
    ctx = RunContext(args=SimpleNamespace(), deps=None, dry_run=False)

    try:
        asyncio.run(runner._run_phases(ctx))
    except RuntimeError as exc:
        assert "loop exploded" in str(exc)
    else:  # pragma: no cover - the test asserts the exception reaches the caller
        raise AssertionError("the loop exception was swallowed")
    assert events == ["recorder", "start", "wire", "loop", "stop"]


def test_shutdown_tolerates_absent_collectors():
    from polymarketbot.live.supervisor.startup import stop_calibration_collection

    ctx = _context()
    assert asyncio.run(stop_calibration_collection(ctx)) is None
    assert ctx.rolling_tape is None
    assert ctx.calibration_monitor is None
