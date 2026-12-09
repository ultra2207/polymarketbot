"""Integer, per-leg-aware venue minimums: the floor, not a floor artefact.

The G10k run showed three ways a size can land under the venue's real minimum:
a fractional affordable size floored to 19, a $7 KKT slice reaching a market
whose minimum pair is $18.80, and a $0.001 leg whose $5 per-leg exchange
minimum needs 5,000 shares. Every layer now uses the same integer floor::

    n = max(ceil(rewards_min_size), max_legs ceil(min_order_usd / leg_price))
"""

from __future__ import annotations

import math

from polymarketbot.fees import schedule_for_market
from polymarketbot.live.base import BaseMarketMakingEngine, PositionView
from polymarketbot.strategy.reward.allocator import LiquidityRewardsAllocator
from polymarketbot.strategy.sizing import minimum_pair_shares


def _fee_schedule():
    return schedule_for_market({"conditionId": "0xFLOOR", "feesEnabled": False})


# ---------------------------------------------------------------------------
# The floor formula
# ---------------------------------------------------------------------------


def test_floor_is_the_rewards_minimum_without_an_exchange_minimum() -> None:
    assert minimum_pair_shares(rewards_min_size=20.0) == 20
    assert minimum_pair_shares(rewards_min_size=20.4) == 21  # whole shares


def test_floor_clears_the_exchange_minimum_on_every_leg() -> None:
    # $5 per leg at $0.47 needs 11 shares, so the 20-share rewards minimum wins.
    assert minimum_pair_shares(rewards_min_size=20.0, min_order_usd=5.0, leg_prices=[0.47, 0.47]) == 20
    # Asymmetric pair: the cheap leg sets the exchange term.
    assert minimum_pair_shares(rewards_min_size=20.0, min_order_usd=5.0, leg_prices=[0.10, 0.90]) == 50


def test_tiny_leg_price_computes_its_true_thousand_share_floor() -> None:
    # The G10k $59.64 slice: a 0.001 leg needs 5,000 shares for $5.
    assert minimum_pair_shares(rewards_min_size=200.0, min_order_usd=5.0, leg_prices=[0.001, 0.999]) == 5000


def test_unusable_leg_price_refuses_to_invent_a_floor() -> None:
    assert minimum_pair_shares(rewards_min_size=20.0, min_order_usd=5.0, leg_prices=[0.0]) == 0
    assert minimum_pair_shares(rewards_min_size=20.0, min_order_usd=5.0, leg_prices=[]) == 0


# ---------------------------------------------------------------------------
# Allocator hard constraint
# ---------------------------------------------------------------------------


def _candidate(
    *,
    leg_yes: float,
    leg_no: float,
    min_size: float,
    order_min_usd: float = 5.0,
    capital_per_share: float | None = None,
) -> dict:
    pair_cost = leg_yes + leg_no
    return {
        "condition_id": "0xfloor",
        "question": "floor market",
        "daily_pool": 500.0,
        "competing_score": 100.0,
        "max_spread": 4.0,
        "min_size": min_size,
        "real_mid": leg_yes,
        "spread_offset_cents": 1.0,
        "lot_price": min(leg_yes, leg_no),
        "capital_per_share": pair_cost if capital_per_share is None else capital_per_share,
        "order_min_usd": order_min_usd,
        "legs": [
            {"outcome": "YES", "price": leg_yes},
            {"outcome": "NO", "price": leg_no},
        ],
    }


def _solve(candidates: list[dict], bankroll: float):
    return LiquidityRewardsAllocator(reserve_pct=0.0).optimize_allocation_milp(
        candidates,
        bankroll_usd=bankroll,
        use_endogenous_reserve=False,
        floor_target=0.0,
        enforce_aggregate_floor=False,
    )


def test_a_seven_dollar_slice_is_never_allocated() -> None:
    # Pair 0.94, 20 shares, $5/leg: the concrete lot is $18.80.
    result = _solve([_candidate(leg_yes=0.47, leg_no=0.47, min_size=20.0)], bankroll=7.0)
    assert result.allocations == []


def test_a_tiny_leg_market_is_dropped_by_the_allocator() -> None:
    # 5,000 shares at a $0.001/$0.999 pair is a $5,000 lot: not fundable here.
    cand = _candidate(leg_yes=0.001, leg_no=0.999, min_size=200.0, capital_per_share=1.0)
    result = _solve([cand], bankroll=59.64)
    assert result.allocations == []


def test_a_fundable_lot_is_not_truncated_by_the_allocator() -> None:
    # $19.80 funds 21 whole shares at 0.94; the allocator emits the slice and
    # the quoter clamps it to the configured 20 (never below the 20-share floor).
    result = _solve([_candidate(leg_yes=0.47, leg_no=0.47, min_size=20.0)], bankroll=19.80)
    assert len(result.allocations) == 1
    assert result.allocations[0].quote_size == math.floor(19.80 / 0.94 + 1e-9)


# ---------------------------------------------------------------------------
# Quoting layer: never floor below the integer minimum
# ---------------------------------------------------------------------------


class _HarnessEngine(BaseMarketMakingEngine):
    """Minimal engine: real neutral-quoting path, in-memory execution hooks."""

    def __init__(
        self,
        tmp_path,
        *,
        cash: float,
        quote_size: float = 20.0,
        rewards_min_size: float = 20.0,
        min_order_usd: float = 5.0,
        spread_offset_cents: float = 3.0,
    ) -> None:
        self.cash = float(cash)
        self.position = PositionView(condition_id="0xFLOOR")
        self.placed: list[tuple[str, float, float, float]] = []
        self.canceled: list[str] = []
        super().__init__(
            condition_id="0xFLOOR",
            asset_id_yes="YES_TOKEN",
            asset_id_no="NO_TOKEN",
            quote_size=quote_size,
            spread_offset_cents=spread_offset_cents,
            daily_reward_rate=28.80,
            rewards_max_spread_cents=4.0,
            rewards_min_size=rewards_min_size,
            institutional_mode=True,
            db_path=tmp_path / "floor.db",
            ledger_path=tmp_path / "floor_ledger.json",
            fee_schedule=_fee_schedule(),
            bankroll_usd=self.cash,
            cash_reserve_usd=0.0,
        )
        self.quote_tick_size = 0.01
        # The venue's per-order USDC notional is wired after construction, as
        # the live market-configuration step does.
        self.min_order_usd = float(min_order_usd)

    def _set_quote(self, token_side, quote_side, price, size, ts) -> None:
        qid = f"{quote_side}_{token_side}".upper()
        self.placed.append((qid, price, size, ts))
        self.active_quotes[qid] = {
            "quote_id": qid,
            "token_side": token_side.upper(),
            "side": quote_side.upper(),
            "price": price,
            "size": size,
            "timestamp": ts,
            "status": "ACTIVE",
        }

    def _cancel_quote(self, qid: str) -> None:
        if qid in self.active_quotes:
            self.active_quotes.pop(qid)
            self.canceled.append(qid)

    def cancel_all_quotes(self) -> None:
        self.canceled.extend(self.active_quotes.keys())
        self.active_quotes.clear()

    def _execute_tier2_taker_deskew(self, decision, ts) -> None:
        return None

    def trigger_ctf_merge(self, amount_sets=None):
        return None

    def trigger_ctf_split(self, amount_usdc):
        return None

    def get_cash(self) -> float:
        return self.cash

    def get_position(self, condition_id=None) -> PositionView:
        return self.position

    def get_equity(self, prices=None) -> float:
        return self.cash

    def _unrealized_pnl(self) -> float:
        return 0.0


def _book(engine: _HarnessEngine) -> None:
    # 0.49/0.51 touch on both legs; a 3c distance puts both bids at 0.47, so the
    # matched pair costs 0.94 per share and $19.80 funds 21.06 shares.
    for side in ("YES", "NO"):
        engine._best_bids[side] = 0.49
        engine._best_asks[side] = 0.51


def _engine(tmp_path, *, cash: float, **kwargs) -> _HarnessEngine:
    eng = _HarnessEngine(tmp_path, cash=cash, **kwargs)
    _book(eng)
    return eng


def test_affordable_fraction_quotes_the_floor_twenty_not_nineteen(monkeypatch, tmp_path) -> None:
    engine = _engine(tmp_path, cash=19.80)
    monkeypatch.setattr(engine, "_micro_leg_decision", lambda *a, **k: (False, 0.0, 1.0))
    try:
        engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1000.0)
        sizes = {qid: size for qid, _price, size, _ts in engine.placed}
        assert sizes["BUY_YES"] == 20.0
        assert sizes["BUY_NO"] == 20.0
        assert min(sizes.values()) >= 20.0
    finally:
        engine.close()


def test_seven_dollar_slot_is_unfunded_and_never_retried(monkeypatch, tmp_path) -> None:
    engine = _engine(tmp_path, cash=7.0)
    monkeypatch.setattr(engine, "_micro_leg_decision", lambda *a, **k: (False, 0.0, 1.0))
    try:
        engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1000.0)
        assert engine.placed == []
        assert engine.active_quotes == {}
        assert engine._min_size_suppressed is True
        assert engine._quote_floor_unfunded is True
        # A second tick with the same cash attempts no order again (no churn).
        engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1001.0)
        assert engine.placed == []
    finally:
        engine.close()


def test_streak_reduction_below_the_floor_suppresses_the_leg(monkeypatch, tmp_path) -> None:
    engine = _engine(tmp_path, cash=100.0)
    # YES leg's micro-risk streak asks for a 0.95x size: floor(20 * 0.95) = 19,
    # below the 20-share integer floor, so the leg is suppressed rather than
    # placed at 19. NO keeps the full size.
    def _decision(asset_id, side, price, mid, ts, label):
        return (False, 0.0, 0.95 if "YES" in str(label) else 1.0)

    monkeypatch.setattr(engine, "_micro_leg_decision", _decision)
    try:
        engine._execute_neutral_maker_quoting(0.50, 0.49, 0.51, 1000.0)
        placed = {qid: size for qid, _price, size, _ts in engine.placed}
        assert "BUY_YES" not in placed
        assert placed["BUY_NO"] == 20.0
    finally:
        engine.close()
