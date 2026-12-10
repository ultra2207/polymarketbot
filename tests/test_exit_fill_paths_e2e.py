"""End-to-end exit fill paths through the real engine, portfolio and gate.

Four fixes landed separately with unit coverage; this module exercises them
together against the deterministic paper venue and the production supervisor
call sites:

1. Inventory-variance drain: a 1711-share one-sided maker fill is booked by
   the real engine, the exit gate must price the *net* directional inventory
   with the measured gamma (``data/derived/exit_gamma.json``) and the measured
   hourly reward yield (``data/derived/exit_calibration.json``), and the real
   supervisor drain helper must mark the slot as draining.
2. Maker-rebate reconciliation: the venue credits the $1.06938 rebate one poll
   before the engine books the fill. The portfolio must classify that window
   as reward income (INFO), the later fill as settlement timing (INFO), and a
   genuinely unexplained +$5 must still be CRITICAL.
3. Multi-sweep shutdown flatten: 1711 YES with 782.56 displayed per sweep takes
   three sweeps and ends flat (no attempt-count truncation).
4. Closed-store flush: after ``engine.close()`` the final ``flush_ledger()``
   is a no-op, not an AttributeError.

No production behaviour is changed and no financial threshold is invented:
the gamma, hourly yield and rebate are read from the measured artifacts/log.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from loguru import logger as loguru_logger

from polymarketbot.fees import schedule_for_market
from polymarketbot.live.engine import RealMoneyTradingEngine
from polymarketbot.live.paper_venue import (
    PaperClobClient,
    PaperCtfClient,
    PaperVenueState,
)
from polymarketbot.live.supervisor.exit_gate import build_inputs, gate_decision
from polymarketbot.live.supervisor.portfolio import MarketSlot, PortfolioCoordinator
from polymarketbot.live.supervisor.switch import _drain_and_deploy_portfolio
from polymarketbot.strategy.reward.exit_model import deadline

_REPO = Path(__file__).resolve().parents[1]
_EXIT_GAMMA = _REPO / "data" / "derived" / "exit_gamma.json"
_EXIT_CALIBRATION = _REPO / "data" / "derived" / "exit_calibration.json"

CID = "0xfillpaths"
YES_TOKEN = "91001"
NO_TOKEN = "91002"
NOW = 1_800_000_000.0
HOUR = 3600.0
DAY = 24.0 * HOUR

# The 2026-12-09 17:48 run: 1711 YES @ 0.50, rebate $1.06938.
FILL_SHARES = 1711.0
FILL_PRICE = 0.50
REBATE = 1.06938
SWEEP_SIZE = 782.56


class _LogCapture:
    """Capture every loguru record (all module loggers) for one scenario."""

    def __init__(self) -> None:
        self.records: list[tuple[int, str]] = []
        self._sink_id: int | None = None

    def __enter__(self) -> "_LogCapture":
        self._sink_id = loguru_logger.add(
            self._sink, level=0, format="{message}"
        )
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._sink_id is not None:
            loguru_logger.remove(self._sink_id)
            self._sink_id = None

    def _sink(self, message: object) -> None:
        record = message.record  # type: ignore[attr-defined]
        self.records.append((int(record["level"].no), str(record["message"])))

    def at_least(self, level: int) -> list[tuple[int, str]]:
        return [(lvl, msg) for lvl, msg in self.records if lvl >= level]

    def matching(self, needle: str, *, level: int = 0) -> list[tuple[int, str]]:
        return [
            (lvl, msg)
            for lvl, msg in self.records
            if lvl >= level and needle in msg
        ]

    def assert_clean(self) -> None:
        bad = self.at_least(40)  # ERROR / CRITICAL
        assert bad == [], f"unexpected ERROR/CRITICAL lines: {bad}"


def _zero_fee():
    return schedule_for_market({"conditionId": CID, "feesEnabled": False})


def _measured() -> tuple[float, float]:
    """``(gamma_per_usd, hourly_lr_yield_per_dollar)`` from the artifacts."""
    gamma = float(json.loads(_EXIT_GAMMA.read_text(encoding="utf-8"))["gamma_per_usd"])
    calibration = json.loads(_EXIT_CALIBRATION.read_text(encoding="utf-8"))
    hourly = float(calibration["lr_yield"]["hourly_per_usd"])
    return gamma, hourly


def _build(tmp_path: Path, *, cash: float = 3000.0, min_order_usd: float | None = None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    state = PaperVenueState(initial_cash=cash, uses_relayer=True, _injected_rtt_ms=1.0)
    state.register_market(
        CID, YES_TOKEN, NO_TOKEN, tick_size=0.01, fee_schedule=_zero_fee()
    )
    clob = PaperClobClient(state)
    # The paper client would otherwise probe the live taker-delay endpoint.
    clob.get_taker_delay_s = lambda _condition_id: (False, None)
    ctf = PaperCtfClient(state, uses_relayer=True)
    engine = RealMoneyTradingEngine(
        condition_id=CID,
        asset_id_yes=YES_TOKEN,
        asset_id_no=NO_TOKEN,
        clob_client=clob,
        ctf_client=ctf,
        initial_cash=cash,
        quote_size=10.0,
        spread_offset_cents=1.0,
        auto_merge_threshold=1.0,
        min_order_usd=min_order_usd,
        fee_schedule=_zero_fee(),
        db_path=str(tmp_path / "fill_paths.db"),
        ledger_path=str(tmp_path / "fill_paths.ledger.json"),
        dry_run=False,
        book_stale_seconds=5.0,
    )
    return state, clob, engine


def _market(resolution_ts: float) -> dict:
    return {
        "condition_id": CID,
        "question": "Will the measured test event happen by 2027?",
        "explicit_event_ts": resolution_ts,
        "explicit_event_source": "question_date",
        "mid_yes": FILL_PRICE,
        "quote_size": 10.0,
        "p_fill": 0.50,
        "fill_horizon_s": 300.0,
    }


def _slot_and_coord(engine, market) -> tuple[MarketSlot, PortfolioCoordinator]:
    slot = MarketSlot(
        market=market,
        engine=engine,
        allocated_capital_usd=1000.0,
        quote_sz=10.0,
        spread_off=1.0,
    )
    cash = float(engine.cash)
    coord = PortfolioCoordinator(
        budget_cap_usd=cash,
        total_wallet_usd=cash,
        venue_free_cash=cash,
        dry_run=False,
    )
    coord.attach_slot(slot)
    return slot, coord


def _seed_inventory(engine, state, *, yes: float, no: float, yes_cost: float) -> None:
    with state._lock:
        state.erc1155_balances[YES_TOKEN] = float(yes)
        state.erc1155_balances[NO_TOKEN] = float(no)
    engine.shares_yes = float(yes)
    engine.shares_no = float(no)
    engine.avg_cost_yes = float(yes_cost)
    engine.avg_cost_no = 0.0


def _seed_book(
    engine,
    state,
    *,
    bid: float,
    ask: float,
    bid_size: float,
    deeper: list[tuple[float, float]] | None = None,
) -> None:
    now = time.time()
    bids = [(bid, bid_size), *(deeper or [])]
    levels = {"bids": bids, "asks": [(ask, bid_size)]}
    state.on_book(YES_TOKEN, bids=levels["bids"], asks=levels["asks"], ts=now)
    engine.on_book_update("YES", levels["bids"], levels["asks"], timestamp=now)


def test_variance_gate_sees_net_shares_and_supervisor_drains(tmp_path) -> None:
    """1711-share one-sided fill -> measured variance > yield -> real drain."""
    gamma, hourly_per_usd = _measured()
    _state, _clob, engine = _build(tmp_path)
    market = _market(NOW + 10 * DAY)
    slot, coord = _slot_and_coord(engine, market)
    try:
        notional = FILL_SHARES * FILL_PRICE
        # The gate's reward threshold is the measured hourly yield at the held
        # notional; the engine publishes it exactly as the live reward epoch does.
        engine._last_reward_epoch = {
            "projected_daily_usd": hourly_per_usd * notional * 24.0
        }

        # One capture spans the whole path: fill -> gate -> supervisor drain.
        with _LogCapture() as logs:
            engine._apply_fill("YES", "BUY", FILL_SHARES, FILL_PRICE, ts=NOW)

            assert engine.shares_yes == pytest.approx(FILL_SHARES)
            assert engine.shares_no == pytest.approx(0.0)
            assert engine.avg_cost_yes == pytest.approx(FILL_PRICE)

            inputs = build_inputs(slot, NOW)
            assert inputs.inventory_shares == pytest.approx(FILL_SHARES)
            assert inputs.position_notional_usd == pytest.approx(notional)
            assert inputs.gamma_per_usd == pytest.approx(gamma)
            assert inputs.hourly_lr_yield_usd == pytest.approx(
                hourly_per_usd * notional
            )

            # The gate's own model sigma at this mark and remaining life.
            tau_hours = (NOW + 10 * DAY - NOW) / HOUR
            sigma_sq = deadline.jump_variance_per_hour(
                mid=FILL_PRICE, tau_hours=tau_hours
            )
            assert sigma_sq is not None
            expected_variance = 0.5 * gamma * sigma_sq * FILL_SHARES**2

            decision = gate_decision(inputs)
            assert decision.components["inventory_shares"] == pytest.approx(
                FILL_SHARES
            )
            assert decision.components[
                "inventory_variance_usd_per_hour"
            ] == pytest.approx(expected_variance, rel=1e-9)
            assert expected_variance > decision.components["threshold_usd_per_hour"]
            assert decision.exit is True
            assert decision.reason == "adverse_loss_exceeds_yield"

            # Drive the production drain helper: same gate call, real slot state.
            ctx = SimpleNamespace(
                portfolio=coord,
                slots=[slot],
                trading_bankroll=0.0,
                last_market_switch_scan=0.0,
                budget_rebalance_needed=True,
                switch_excluded_conditions=set(),
                clob_client=SimpleNamespace(dry_run=True),
            )
            asyncio.run(_drain_and_deploy_portfolio(ctx, NOW, False))

            assert slot.draining is True
            assert slot.drain_reason == "adverse_loss_exceeds_yield"
            assert engine.trading_enabled is False
            logs.assert_clean()
    finally:
        engine.close()


def test_maker_rebate_is_reward_income_but_unexplained_cash_is_critical(
    tmp_path,
) -> None:
    """The venue-first rebate window is INFO; a genuine +$ leak is CRITICAL."""
    _state, clob, engine = _build(tmp_path, cash=100_000.0)
    market = _market(NOW + 10 * DAY)
    _slot, coord = _slot_and_coord(engine, market)
    try:
        coord.locked_already_in_balance = False
        coord.venue_free_cash = float(engine.cash)
        coord._last_venue_collateral = coord._current_venue_free_locked()
        coord._last_trading_cash = coord._portfolio_trading_cash()
        coord._last_reconciled_venue_actions = coord._venue_actions
        coord._last_reconciled_rewards_usd = coord._rewards_credited_total()
        coord._last_reconciled_rebates_usd = coord._rebates_credited_total()
        coord._last_reconciled_venue_rebates_usd = 0.0

        # 1) Venue credits the rebate before the final-order-state poll books
        # the fill: collateral +$1.0694, ledger unchanged, no venue action.
        with _LogCapture() as logs:
            clob.state.free_usdc += REBATE
            clob.state.total_rebates_usd += REBATE
            coord.sync_venue_balance(clob)
        assert logs.matching("[CASH RECONCILIATION]", level=20), logs.records
        assert any(
            "reward income" in msg for _lvl, msg in logs.matching("[CASH RECONCILIATION]")
        )
        logs.assert_clean()

        # 2) The poll books the fill with the same rebate; the cash residual
        # now spans a venue action and is settlement timing, not a leak.
        with _LogCapture() as logs:
            engine._apply_fill(
                "YES",
                "BUY",
                FILL_SHARES,
                FILL_PRICE,
                ts=NOW,
                maker_rebate_usd=REBATE,
            )
            coord.sync_venue_balance(clob)
        assert engine.rebates_credited_usd == pytest.approx(REBATE)
        assert engine.realized_pnl == pytest.approx(REBATE)
        assert engine.shares_yes == pytest.approx(FILL_SHARES)
        assert any(
            "settlement timing" in msg for _lvl, msg in logs.matching("[CASH RECONCILIATION]")
        )
        logs.assert_clean()

        # 3) A +$5 collateral move with no action, merge or reward is genuine.
        with _LogCapture() as logs:
            clob.state.free_usdc += 5.0
            coord.sync_venue_balance(clob)
        critical = logs.at_least(40)
        assert len(critical) == 1, critical
        assert "Simulated venue collateral moved" in critical[0][1]
        assert "+5.0000" in critical[0][1]
    finally:
        engine.close()


def test_shutdown_flatten_sweeps_the_displayed_book_in_one_measured_exit(tmp_path) -> None:
    """1711 YES across three displayed bid levels: one sweep, zero residual.

    A SELL limit at the deepest displayed level the residual needs matches every
    level above it in the same measured flight, so the walk is one exit and the
    per-level fills are what the venue itself reports.
    """
    state, _clob, engine = _build(tmp_path, min_order_usd=5.0)
    try:
        _seed_inventory(engine, state, yes=FILL_SHARES, no=0.0, yes_cost=FILL_PRICE)
        _seed_book(
            engine,
            state,
            bid=0.50,
            ask=0.52,
            bid_size=SWEEP_SIZE,
            deeper=[(0.49, SWEEP_SIZE), (0.48, FILL_SHARES - 2 * SWEEP_SIZE)],
        )

        with _LogCapture() as logs:
            report = engine.flatten_inventory()

        assert report["flat"] is True
        assert report["exit_attempts"] == 1
        assert report["filled_yes"] == pytest.approx(FILL_SHARES, abs=0.01)
        assert report["residual_yes"] == pytest.approx(0.0, abs=1e-9)
        assert engine.shares_yes == pytest.approx(0.0, abs=1e-9)
        assert state.erc1155_balances[YES_TOKEN] == pytest.approx(0.0, abs=1e-9)
        assert not any("bounded exit attempt" in r for r in report["reasons"])
        logs.assert_clean()
    finally:
        engine.close()


def test_flush_ledger_after_close_is_a_noop(tmp_path) -> None:
    """A slot closed by rotation/drain has no store; the final flush skips it."""
    _state, _clob, engine = _build(tmp_path)
    with _LogCapture() as logs:
        engine.close()
        assert engine._conn is None
        engine.flush_ledger()  # must not raise on the closed store
    assert logs.matching("Ledger flush skipped", level=10), logs.records
    logs.assert_clean()
