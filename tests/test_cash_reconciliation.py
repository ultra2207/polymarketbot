"""Venue cash reconciliation must classify a maker rebate as reward income.

Run 2026-12-09 17:48: the simulated exchange matched a resting maker BUY
(1711 YES @ 0.50) and credited its $1.06938 rebate to the venue's free cash;
the engine only booked the fill on the next final-order-state poll. The
balance read in between saw a +$1.0694 collateral move with no ledger fill yet
and logged CRITICAL, which the run audit treats as an undocumented refusal.
A rebate is venue-paid reward income, so the reconciliation must recognize it
even when the venue reports it first. A genuinely unexplained simulated cash
move must still be CRITICAL.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

import polymarketbot.live.supervisor.portfolio as portfolio_mod
from polymarketbot.live.supervisor.portfolio import MarketSlot, PortfolioCoordinator

REBATE = 1.06938


class _Recorder:
    """Captures the module logger (loguru writes through its own sinks)."""

    def __init__(self) -> None:
        self.records: list[tuple[int, str]] = []

    def _add(self, level: int, message: str) -> None:
        self.records.append((level, str(message)))

    def debug(self, message: str) -> None:
        self._add(logging.DEBUG, message)

    def info(self, message: str) -> None:
        self._add(logging.INFO, message)

    def warning(self, message: str) -> None:
        self._add(logging.WARNING, message)

    def critical(self, message: str) -> None:
        self._add(logging.CRITICAL, message)


class _FakeEngine:
    """The position-ledger fields the coordinator reads/writes."""

    def __init__(self) -> None:
        self.cash = 100000.0
        self.realized_pnl = 0.0
        self.shares_yes = 0.0
        self.shares_no = 0.0
        self.avg_cost_yes = 0.0
        self.avg_cost_no = 0.0
        self.total_rewards_credited = 0.0
        self.rebates_credited_usd = 0.0

    def _compute_locked_cash(self) -> float:
        return 0.0


class _FakeSimulatedVenue:
    """Paper venue: reports its free collateral and cumulative maker rebates."""

    is_simulated = True

    def __init__(self, available: float, rebates: float = 0.0) -> None:
        self.available = available
        self.state = SimpleNamespace(total_rebates_usd=rebates)

    def get_balance(self):
        return {"available": self.available, "locked": 0.0}


def _coordinator() -> tuple[PortfolioCoordinator, _FakeEngine]:
    engine = _FakeEngine()
    coord = PortfolioCoordinator(
        budget_cap_usd=100000.0,
        total_wallet_usd=100000.0,
        venue_free_cash=100000.0,
        dry_run=False,
    )
    coord.attach_slot(
        MarketSlot(
            market={"condition_id": "0xCOND", "question": "Reconciliation"},
            engine=engine,
            allocated_capital_usd=100000.0,
            quote_sz=10.0,
            spread_off=1.0,
        )
    )
    # The equity anchor normally primes these on the first telemetry read.
    coord._last_venue_collateral = coord.venue_free_cash
    coord._last_trading_cash = coord._portfolio_trading_cash()
    coord._last_reconciled_venue_actions = coord._venue_actions
    coord._last_reconciled_rewards_usd = coord._rewards_credited_total()
    coord._last_reconciled_rebates_usd = coord._rebates_credited_total()
    return coord, engine


def _reconciliation_records(recorder: _Recorder) -> list[tuple[int, str]]:
    return [
        (level, message)
        for level, message in recorder.records
        if "[CASH RECONCILIATION]" in message
    ]


def test_venue_first_maker_rebate_is_reward_income_not_critical(monkeypatch):
    """The venue credited the rebate; the ledger fill poll has not landed yet.

    This is the exact 2026-12-09 17:48 window: venue collateral +$1.0694,
    ledger trading cash unchanged, no coordinator venue action yet.
    """
    recorder = _Recorder()
    monkeypatch.setattr(portfolio_mod, "log", recorder)
    coord, _engine = _coordinator()

    coord.sync_venue_balance(_FakeSimulatedVenue(100000.0 + REBATE, REBATE))

    records = _reconciliation_records(recorder)
    assert not [level for level, _ in records if level >= logging.CRITICAL]
    assert any("reward income" in message for _, message in records)
    assert coord._last_reconciled_venue_rebates_usd == pytest.approx(REBATE)


def test_unexplained_simulated_venue_gain_still_critical(monkeypatch):
    recorder = _Recorder()
    monkeypatch.setattr(portfolio_mod, "log", recorder)
    coord, _engine = _coordinator()

    coord.sync_venue_balance(_FakeSimulatedVenue(100001.0, 0.0))

    criticals = [message for level, message in recorder.records if level >= logging.CRITICAL]
    assert len(criticals) == 1
    assert "no venue action, merge or reward" in criticals[0]


def test_ledger_booked_rebate_is_part_of_reward_income_total():
    """The ledger's rebate counter feeds the reconciliation, carried slot too."""
    coord, engine = _coordinator()
    engine.total_rewards_credited = 2.5
    engine.rebates_credited_usd = REBATE
    coord.carried_rebates_credited_usd = 0.25
    coord.carried_rewards_credited_usd = 0.5

    assert coord._rebates_credited_total() == pytest.approx(REBATE + 0.25)
    assert coord._rewards_credited_total() == pytest.approx(
        2.5 + REBATE + 0.5 + 0.25
    )


def test_taker_fee_moves_venue_and_ledger_together(monkeypatch):
    """A taker fee is unchanged: no reward classification, no CRITICAL."""
    recorder = _Recorder()
    monkeypatch.setattr(portfolio_mod, "log", recorder)
    coord, engine = _coordinator()
    fee = 0.37

    engine.realized_pnl -= fee
    coord.on_fill(engine, "BUY", 10.0, 0.5, fee, 0.0)
    coord.sync_venue_balance(_FakeSimulatedVenue(100000.0 - fee, 0.0))

    assert not _reconciliation_records(recorder)
    assert coord._rewards_credited_total() == pytest.approx(0.0)
