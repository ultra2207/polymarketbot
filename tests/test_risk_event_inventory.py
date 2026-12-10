"""Risk gate: wallet-level and correlated-event exposure across slots (P0).

Two engines in one event share one economic exposure. The event gate must read
the sum across slots, not each engine's own slice; otherwise N correlated
outcomes each spend the whole event cap.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from polymarketbot.live.engine.accounting import AccountingMixin
from polymarketbot.risk.manager import RiskConfig, RiskManager
from polymarketbot.risk.models import HedgeCalibration


class _Engine(AccountingMixin):
    """Minimal engine: only the accounting state the inventory hooks read."""

    def __init__(
        self,
        *,
        event_id: str | None,
        shares_yes: float = 0.0,
        avg_cost_yes: float = 0.5,
    ) -> None:
        self.event_id = event_id
        self.shares_yes = shares_yes
        self.shares_no = 0.0
        self.avg_cost_yes = avg_cost_yes
        self.avg_cost_no = 0.0
        self.cash = 1000.0
        self._book_ts: dict[str, float] = {}
        self._best_bids: dict[str, float] = {}
        self._best_asks: dict[str, float] = {}
        self._book_depth: dict[str, object] = {}
        self._portfolio_coordinator = None
        self.dry_run = True
        self.active_quotes: dict[str, dict[str, float]] = {}
        self.locked_cash = 0.0
        self.risk_manager: RiskManager | None = None


def _risk_manager(**overrides: float) -> RiskManager:
    config = RiskConfig(
        total_bankroll_usd=1000.0,
        max_position_cost_per_market=1000.0,
        max_position_shares_per_token=1000.0,
        max_quote_size_shares=1000.0,
        max_portfolio_inventory_usd=1000.0,
        # The event cap the correlated outcomes must share.
        max_event_inventory_usd=20.0,
        max_event_position_cost_usd=20.0,
        **overrides,
    )
    return RiskManager(config)


def _quote(
    rm: RiskManager,
    *,
    provider: object | None,
    event_inventory: float,
    event_cost: float,
) -> tuple[bool, str, float, float]:
    return rm.validate_quote(
        asset_id="tok_b",
        condition_id="cond_b",
        side="BUY",
        price=0.5,
        size=10.0,
        current_pos_shares=0.0,
        current_pos_cost=0.0,
        current_portfolio_inventory_usd=0.0,
        current_cash_usd=1000.0,
        mid_price=0.5,
        event_id="evt-1",
        current_event_inventory_usd=event_inventory,
        current_event_cost=event_cost,
        inventory_provider=provider,
    )


def _two_slot_event() -> tuple[_Engine, _Engine, RiskManager]:
    slot_a = _Engine(event_id="evt-1", shares_yes=40.0)  # $20 at a 0.50 mark
    slot_b = _Engine(event_id="evt-1")
    coordinator = SimpleNamespace(
        slots=[
            SimpleNamespace(engine=slot_a),
            SimpleNamespace(engine=slot_b),
        ]
    )
    slot_a._portfolio_coordinator = coordinator
    slot_b._portfolio_coordinator = coordinator
    rm_a = _risk_manager()
    rm_b = _risk_manager()
    slot_a.risk_manager = rm_a
    slot_b.risk_manager = rm_b
    return slot_a, slot_b, rm_b


def test_event_inventory_sums_every_slot_in_the_event():
    slot_a, slot_b, _ = _two_slot_event()
    assert slot_b._inventory_value() == pytest.approx(0.0)
    assert slot_a._inventory_value() == pytest.approx(20.0)
    assert slot_b.event_inventory_value("evt-1") == pytest.approx(20.0)
    assert slot_b.event_position_cost("evt-1") == pytest.approx(20.0)
    # A different event is a different exposure.
    assert slot_b.event_inventory_value("evt-2") == pytest.approx(0.0)


def test_portfolio_inventory_sums_every_slot_on_the_wallet():
    slot_a, slot_b, _ = _two_slot_event()
    assert slot_b.portfolio_inventory_value() == pytest.approx(20.0)
    # Caps are ceilings from the same account policy, never additive.
    assert slot_b.portfolio_inventory_cap_usd() == pytest.approx(1000.0)
    slot_a.risk_manager.config.max_portfolio_inventory_usd = 2500.0
    assert slot_b.portfolio_inventory_cap_usd() == pytest.approx(2500.0)


def test_second_slot_quote_sees_first_slot_inventory_and_is_rejected_at_event_cap():
    slot_a, slot_b, rm_b = _two_slot_event()

    # Without the provider the gate only sees slot B's empty slice and allows
    # the quote. With it, slot A's $20 already consumes the $20 event cap.
    allowed_alone, _, size_alone, _ = _quote(
        rm_b, provider=None, event_inventory=0.0, event_cost=0.0
    )
    assert allowed_alone and size_alone > 0.0

    allowed_aggregated, reason, size_aggregated, _ = _quote(
        rm_b, provider=slot_b, event_inventory=0.0, event_cost=0.0
    )
    assert not allowed_aggregated
    assert size_aggregated == 0.0
    assert "reduced to 0" in reason


def test_provider_that_cannot_aggregate_refuses_instead_of_using_the_slice():
    _, _, rm_b = _two_slot_event()
    allowed, reason, size, _ = _quote(
        rm_b, provider=object(), event_inventory=0.0, event_cost=0.0
    )
    assert not allowed
    assert size == 0.0
    assert "cannot aggregate" in reason


def test_fitted_hedge_thresholds_replace_pinned_constants():
    config = RiskConfig(total_bankroll_usd=1000.0, max_quote_size_shares=1000.0)
    assert config.q_urgency_threshold_shares is None
    assert config.max_synthetic_cross_spread_cents is None
    assert config.toxic_markout_threshold_cents is None

    calibration = HedgeCalibration(
        drift_toxicity_cents=1.175,
        median_spread_cents=0.78,
        q_soft_bankroll_fraction=0.0088,
        q_hard_risk_fraction=0.0101,
    )
    rm = RiskManager(config)
    rm.set_hedge_calibration(calibration)

    # q_hard = 0.0101 * $1000 / 0.50 = 20.2 shares; 25 shares is urgent.
    allowed, reason, size = rm.evaluate_synthetic_hedge(25.0, 0.5, 0.49)
    assert allowed and size == pytest.approx(25.0)
    assert "urgent_hedge" in reason

    # 10 shares with a 0.5c markout is neither urgent nor toxic.
    assert rm.evaluate_synthetic_hedge(10.0, 0.5, 0.49, 0.5)[0] is False

    # The fitted 1.175c drift toxicity triggers the cross on its own.
    assert rm.evaluate_synthetic_hedge(1.0, 0.5, 0.49, 1.18)[0] is True


def test_hedge_refuses_when_no_fit_was_ever_produced():
    rm = RiskManager(RiskConfig(total_bankroll_usd=1000.0))
    rm.set_hedge_calibration(None)
    assert rm.evaluate_synthetic_hedge(1000.0, 0.5, 0.49) == (
        False,
        "hedge_calibration_unmeasured",
        0.0,
    )
