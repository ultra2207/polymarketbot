"""Economic-property tests for FIFO queue priority, CTF gas and switching frictions.

The queue model has no default parameters, so every test supplies the fitted
inputs explicitly. Assertions are economic properties (monotonicity, refusal),
not a re-derivation of the model's formula.
"""

from __future__ import annotations

import pytest

from polymarketbot.strategy.reward.queue import (
    CapitalMigrationEngine,
    CTFGasProfile,
    LiquidationRoute,
    PolygonPoSEnvironment,
    QueuePriorityValuationModel,
    solve_inventory_liquidation_friction,
)


def _fitted_model() -> QueuePriorityValuationModel:
    """A model built from an explicit fit (no constructor defaults exist)."""
    return QueuePriorityValuationModel(
        trade_arrival_rate_shares_sec=25.0,
        cancellation_rate_intensity=0.05,
        kyle_lambda=0.00015,
        volatility_annualized=0.45,
        annual_capital_hurdle_rate=0.12,
    )


def _measured_gas_env() -> PolygonPoSEnvironment:
    """A priced environment supplied by the test instead of a network read."""
    return PolygonPoSEnvironment(
        base_fee_gwei=100.0,
        priority_fee_gwei=0.0,
        pol_usd_rate=0.09,
    )


def _engine() -> CapitalMigrationEngine:
    return CapitalMigrationEngine(
        gas_env=_measured_gas_env(),
        queue_model=_fitted_model(),
    )


def test_polygon_gas_calculations() -> None:
    env = PolygonPoSEnvironment(base_fee_gwei=35.0, priority_fee_gwei=45.0, pol_usd_rate=0.35)
    assert env.total_gas_price_gwei == 80.0

    profile = CTFGasProfile()
    cost_usd = env.gas_units_to_usd(profile.gas_merge_direct_typical)
    # 78,000 * 80e-9 * 0.35 = 0.002184 USD
    assert 0.0020 <= cost_usd <= 0.0025


def test_queue_model_refuses_unmeasured_parameters() -> None:
    with pytest.raises(TypeError):
        QueuePriorityValuationModel()  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        QueuePriorityValuationModel(
            trade_arrival_rate_shares_sec=0.0,
            cancellation_rate_intensity=0.05,
            kyle_lambda=0.00015,
            volatility_annualized=0.45,
            annual_capital_hurdle_rate=0.12,
        )
    with pytest.raises(ValueError):
        QueuePriorityValuationModel(
            trade_arrival_rate_shares_sec=25.0,
            cancellation_rate_intensity=-1.0,
            kyle_lambda=0.00015,
            volatility_annualized=0.45,
            annual_capital_hurdle_rate=0.12,
        )


def test_deeper_queue_strictly_lowers_projection() -> None:
    model = _fitted_model()
    level_size = 10_000.0
    ahead = (0.0, 1_000.0, 5_000.0)

    valuations = [
        model.evaluate_queue_value(
            quote_size=100.0,
            queue_ahead=queue_ahead,
            half_spread_cents=1.5,
            token_mid_price=0.50,
            level_size_shares=level_size,
        )
        for queue_ahead in ahead
    ]

    # FIFO depth strictly lowers fill probability and the projected net value,
    # and strictly lengthens the wait for the shares ahead to clear.
    probabilities = [v.fill_probability for v in valuations]
    values = [v.net_queue_value_usd for v in valuations]
    waits = [v.expected_wait_time_seconds for v in valuations]
    assert probabilities[0] > probabilities[1] > probabilities[2]
    assert values[0] > values[1] > values[2]
    assert waits[0] < waits[1] < waits[2]


def test_synthetic_liquidation_dominance() -> None:
    # Scenario 1: Direct bid is depressed (0.45) but opposite ask is tight (0.51)
    # Sum: 0.45 + 0.51 + Gas/q < 1.00 -> Synthetic completion should dominate!
    res_synth = solve_inventory_liquidation_friction(
        q=150.0,
        p_mid=0.50,
        p_bid=0.45,
        p_ask_opp=0.51,
        gas_merge_usd=0.015,
        taker_fee_rate=0.0,
    )
    assert res_synth.route == LiquidationRoute.SYNTHETIC_MERGE
    assert res_synth.synthetic_savings_usd > 0.0
    assert res_synth.effective_exit_price > 0.45  # Better exit than direct bid

    # Scenario 2: Direct bid is tight (0.495) and opposite ask is wide (0.53)
    # Direct crossing should dominate!
    res_direct = solve_inventory_liquidation_friction(
        q=150.0,
        p_mid=0.50,
        p_bid=0.495,
        p_ask_opp=0.53,
        gas_merge_usd=0.015,
        taker_fee_rate=0.0,
    )
    assert res_direct.route == LiquidationRoute.DIRECT_CROSS
    assert res_direct.optimal_friction_usd == pytest.approx(150.0 * (0.50 - 0.495))


def test_missing_taker_fee_is_refused() -> None:
    with pytest.raises(TypeError):
        solve_inventory_liquidation_friction(  # type: ignore[call-arg]
            q=150.0,
            p_mid=0.50,
            p_bid=0.45,
            p_ask_opp=0.51,
            gas_merge_usd=0.015,
        )
    with pytest.raises(ValueError):
        solve_inventory_liquidation_friction(
            q=150.0,
            p_mid=0.50,
            p_bid=0.45,
            p_ask_opp=0.51,
            gas_merge_usd=0.015,
            taker_fee_rate=None,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        solve_inventory_liquidation_friction(
            q=150.0,
            p_mid=0.50,
            p_bid=0.45,
            p_ask_opp=0.51,
            gas_merge_usd=0.015,
            taker_fee_rate=-0.01,
        )


def test_higher_taker_fee_strictly_raises_switching_cost() -> None:
    engine = _engine()
    kwargs = {
        "q_a": 100.0,
        "p_mid_a": 0.50,
        "p_bid_a": 0.48,
        "p_ask_opp_a": 0.51,
        "resting_bid_size": 100.0,
        "resting_ask_size": 100.0,
        "queue_ahead_bid": 50.0,
        "queue_ahead_ask": 50.0,
        "half_spread_cents_a": 1.5,
        "daily_yield_a": 15.0,
        # One measured CLOB round trip; the former 4.5 s placeholder is gone.
        "transit_latency_seconds": 0.57,
    }
    free = engine.compute_switching_cost(taker_fee_rate=0.0, **kwargs)
    charged = engine.compute_switching_cost(taker_fee_rate=0.05, **kwargs)

    # A measured taker fee can only add friction: it is never free.
    assert charged.liquidation_friction_usd > free.liquidation_friction_usd
    assert charged.total_switching_cost_usd > free.total_switching_cost_usd


def test_switching_cost_refuses_a_missing_fee() -> None:
    engine = _engine()
    with pytest.raises(TypeError):
        engine.compute_switching_cost(  # type: ignore[call-arg]
            q_a=100.0,
            p_mid_a=0.50,
            p_bid_a=0.48,
            p_ask_opp_a=0.51,
            resting_bid_size=100.0,
            resting_ask_size=100.0,
            queue_ahead_bid=50.0,
            queue_ahead_ask=50.0,
            half_spread_cents_a=1.5,
            daily_yield_a=15.0,
            transit_latency_seconds=0.57,
        )
    with pytest.raises(ValueError):
        engine.compute_switching_cost(
            q_a=100.0,
            p_mid_a=0.50,
            p_bid_a=0.48,
            p_ask_opp_a=0.51,
            resting_bid_size=100.0,
            resting_ask_size=100.0,
            queue_ahead_bid=50.0,
            queue_ahead_ask=50.0,
            half_spread_cents_a=1.5,
            daily_yield_a=15.0,
            transit_latency_seconds=0.57,
            taker_fee_rate=None,  # type: ignore[arg-type]
        )


def test_capital_migration_engine_requires_a_fitted_queue_model() -> None:
    with pytest.raises(TypeError):
        CapitalMigrationEngine()  # type: ignore[call-arg]


def test_capital_migration_hurdle_evaluation() -> None:
    engine = _engine()

    cost = engine.compute_switching_cost(
        q_a=100.0,
        p_mid_a=0.50,
        p_bid_a=0.48,
        p_ask_opp_a=0.51,
        resting_bid_size=100.0,
        resting_ask_size=100.0,
        queue_ahead_bid=50.0,
        queue_ahead_ask=50.0,
        half_spread_cents_a=1.5,
        daily_yield_a=15.0,
        transit_latency_seconds=0.57,
        taker_fee_rate=0.0,
    )

    assert cost.total_switching_cost_usd > 0.0
    assert cost.liquidation_friction_usd > 0.0

    # Short holding horizon (0.5h): should reject modest yield delta
    dec_short = engine.evaluate_switching_hurdle(
        y_net_a_daily=15.0,
        y_net_b_daily=20.0,
        switching_cost_usd=cost.total_switching_cost_usd,
        holding_horizon_hours=0.5,
    )
    assert not dec_short.should_switch

    # Long holding horizon (24h) with substantial yield delta ($35 vs $15): should accept
    dec_long = engine.evaluate_switching_hurdle(
        y_net_a_daily=15.0,
        y_net_b_daily=35.0,
        switching_cost_usd=cost.total_switching_cost_usd,
        holding_horizon_hours=24.0,
    )
    assert dec_long.should_switch
    assert dec_long.net_alpha_holding_usd > 0.0


def test_pricing_expected_losses_adapts_to_queue_ratio_and_level_size() -> None:
    from polymarketbot.strategy.reward.regime import MarketRegime
    from polymarketbot.strategy.reward.scanner.pricing import calculate_expected_yield

    regime = MarketRegime(
        condition_id="0xqueue_pricing",
        window_start_ns=0,
        window_end_ns=24 * 3_600_000_000_000,
        trades=100,
        trades_per_min=1.0,
        mean_trade_size_shares=80.0,
        size_cv=0.5,
        realised_vol_bps_per_min=1.0,
        jump_freq=0.0,
        span_minutes=1440.0,
        required_sample=4,
        jump_band_cents=4.0,
    )
    common = dict(
        daily_rate=40.0,
        max_spread_cents=4.0,
        min_size=20.0,
        allocated_capital_usd=100.0,
        tick_size=0.001,
        quote_horizon_s=60.0,
        spread_cents=0.1,
        mid_price=0.50,
        competing_score=500.0,
        regime=regime,
        gas_fee_per_merge=0.01,
    )
    exposed = calculate_expected_yield(**common, queue_ratio=0.02, level_size_shares=100.0)
    shielded = calculate_expected_yield(**common, queue_ratio=0.95, level_size_shares=1000.0)
    assert exposed["daily_reward_payout"] is not None
    assert exposed["expected_fills_per_day"] > shielded["expected_fills_per_day"]
    assert exposed["expected_adverse_selection"] > shielded["expected_adverse_selection"] > 0.0
    assert shielded["net_expected_yield"] > exposed["net_expected_yield"]


def test_back_requeue_ev_gate_and_anti_leapfrog_safeguards() -> None:
    from polymarketbot.fill_model import FillModel

    fm = FillModel(
        intercept=1.95,
        queue_ratio_coef=-3.30,
        log_size_coef=-0.27,
        observations=543,
        fills=86,
        base_rate=0.16,
        p_floor=0.03,
        p_ceiling=0.70,
        by_size=((5000.0, 0.16),),
        by_ratio=((0.0, 0.5, 0.45), (0.5, 1.0, 0.08)),
    )
    model = QueuePriorityValuationModel(
        trade_arrival_rate_shares_sec=25.0,
        cancellation_rate_intensity=0.05,
        kyle_lambda=0.00015,
        volatility_annualized=0.45,
        annual_capital_hurdle_rate=0.12,
        fill_model=fm,
    )
    base = dict(
        quote_size=50.0,
        ahead_now=10.0,
        initial_ahead=500.0,
        level_size=600.0,
        half_spread_cents=0.5,
        daily_reward_rate_usd=5.0,
        rtt_seconds=0.05,
        order_age_seconds=30.0,
        time_since_last_requeue_seconds=30.0,
        behind_persistence_seconds=5.0,
        adverse_loss_per_share_usd=0.02,
    )
    ok = model.evaluate_back_requeue(**base)
    assert ok.should_requeue is True
    assert ok.expected_saved_loss_usd > ok.reset_cost_usd

    # Safeguard 1: Anti-leapfrog — if front cushion never shrank since entry, do NOT reset.
    intact = model.evaluate_back_requeue(**{**base, "ahead_now": 500.0, "level_size": 800.0})
    assert intact.should_requeue is False
    assert intact.reason == "front_cushion_intact"

    # Safeguard 2: Refuse if RTT is unmeasured.
    assert model.evaluate_back_requeue(**{**base, "rtt_seconds": None}).reason == "unmeasured_rtt"

    # Safeguard 3: Refuse transient single-tick depth behind (< 3.5s).
    assert (
        model.evaluate_back_requeue(**{**base, "behind_persistence_seconds": 1.0}).reason
        == "behind_depth_transient"
    )

    # Safeguard 4: Refuse before cooldown + anti-sync jitter clears.
    assert (
        model.evaluate_back_requeue(**{**base, "time_since_last_requeue_seconds": 4.0}).reason
        == "requeue_cooldown_active"
    )


def test_quote_mixin_requeues_behind_on_persistent_front_erosion() -> None:
    from types import SimpleNamespace

    from polymarketbot.fill_model import FillModel
    from polymarketbot.live.engine.quotes import QuoteMixin
    from polymarketbot.risk.queue_position import QueuePositionTracker
    from polymarketbot.strategy.reward.queue import CapitalMigrationEngine

    fm = FillModel(
        intercept=1.95,
        queue_ratio_coef=-3.30,
        log_size_coef=-0.27,
        observations=543,
        fills=86,
        base_rate=0.16,
        p_floor=0.03,
        p_ceiling=0.70,
        by_size=((5000.0, 0.16),),
        by_ratio=((0.0, 0.5, 0.45), (0.5, 1.0, 0.08)),
    )
    q_model = QueuePriorityValuationModel(
        trade_arrival_rate_shares_sec=25.0,
        cancellation_rate_intensity=0.05,
        kyle_lambda=0.0025,
        volatility_annualized=0.45,
        annual_capital_hurdle_rate=0.12,
        fill_model=fm,
    )
    tracker = QueuePositionTracker()
    tracker.on_entry("oid_1", "tok_yes", "BUY", 0.50, 50.0, 100.0, bids=[(0.50, 500.0)], asks=[(0.52, 500.0)])
    # Front cushion erodes from 500 -> 20 while 600 shares rest behind us (level = 670 = 20 + 50 + 600).
    tracker.on_book("tok_yes", bids=[(0.50, 70.0)], asks=[(0.52, 500.0)], ts=115.0)
    tracker.on_book("tok_yes", bids=[(0.50, 670.0)], asks=[(0.52, 500.0)], ts=120.0)

    class _DummyMarkout:
        @staticmethod
        def supported_horizons(_tick: float) -> tuple[float, ...]:
            return (60.0,)

        @staticmethod
        def markout(_h: float, _tick: float) -> float:
            # MakerMarkout convention: positive value = adverse drift loss per share after fill
            return 0.02

    class _DummyQuoteEngine(QuoteMixin):
        condition_id = "0xmkt_requeue"
        tick_size = 0.01
        daily_reward_rate = 10.0
        clob_client = SimpleNamespace(last_clob_rtt_ms=50.0)
        migration_engine = CapitalMigrationEngine(gas_env=_measured_gas_env(), queue_model=q_model)
        micro_risk = SimpleNamespace(queue_progress=tracker.progress, _markout=_DummyMarkout())

        @staticmethod
        def get_current_daily_yield() -> float:
            return 10.0

    eng = _DummyQuoteEngine()
    existing = {"order_id": "oid_1", "timestamp": 100.0}
    # First observation records behind persistence timestamp -> holds without cancel
    assert (
        eng._should_requeue_to_back(
            qid="BUY_YES",
            existing=existing,
            tok="YES",
            side="BUY",
            price=0.50,
            requested_size=50.0,
            token_mid=0.505,
            ts=120.0,
        )
        is False
    )
    # After behind size persists >= 3.5s and cooldown + jitter cleared, EV check triggers reset
    assert (
        eng._should_requeue_to_back(
            qid="BUY_YES",
            existing=existing,
            tok="YES",
            side="BUY",
            price=0.50,
            requested_size=50.0,
            token_mid=0.505,
            ts=132.0,
        )
        is True
    )
    # Immediate follow-up tick within cooldown is blocked
    assert (
        eng._should_requeue_to_back(
            qid="BUY_YES",
            existing=existing,
            tok="YES",
            side="BUY",
            price=0.50,
            requested_size=50.0,
            token_mid=0.505,
            ts=133.0,
        )
        is False
    )


def test_scanner_passes_live_book_queue_exposure_to_pricing() -> None:
    from polymarketbot.strategy.reward.scanner import state as scanner_state
    from polymarketbot.strategy.reward.scanner.venue import estimate_pair_bid_queue_exposure

    yes_tok = "0xyes_exposure_test"
    no_tok = "0xno_exposure_test"
    try:
        # Thin book: no size ahead at 0.49 on YES or NO -> low queue_ratio (~0.0)
        scanner_state._cache_put(
            scanner_state._BOOK_LEVELS_CACHE,
            yes_tok,
            ([(0.49, 0.0)], [(0.51, 50.0)]),
            scanner_state._BOOK_CACHE_MAX_ENTRIES,
        )
        scanner_state._cache_put(
            scanner_state._BOOK_LEVELS_CACHE,
            no_tok,
            ([(0.49, 0.0)], [(0.51, 50.0)]),
            scanner_state._BOOK_CACHE_MAX_ENTRIES,
        )
        q_thin, lvl_thin = estimate_pair_bid_queue_exposure(
            yes_token=yes_tok,
            no_token=no_tok,
            mid_yes=0.50,
            spread_cents=1.0,
            quote_size=50.0,
            tick_size=0.01,
        )
        # Deep book: 800 shares resting ahead at 0.49 -> high queue_ratio (>0.9)
        scanner_state._cache_put(
            scanner_state._BOOK_LEVELS_CACHE,
            yes_tok,
            ([(0.49, 800.0)], [(0.51, 50.0)]),
            scanner_state._BOOK_CACHE_MAX_ENTRIES,
        )
        scanner_state._cache_put(
            scanner_state._BOOK_LEVELS_CACHE,
            no_tok,
            ([(0.49, 800.0)], [(0.51, 50.0)]),
            scanner_state._BOOK_CACHE_MAX_ENTRIES,
        )
        q_deep, lvl_deep = estimate_pair_bid_queue_exposure(
            yes_token=yes_tok,
            no_token=no_tok,
            mid_yes=0.50,
            spread_cents=1.0,
            quote_size=50.0,
            tick_size=0.01,
        )
        assert q_thin is not None and q_deep is not None
        assert lvl_thin is not None and lvl_deep is not None
        assert q_thin < q_deep
        assert lvl_deep > lvl_thin
    finally:
        scanner_state._BOOK_LEVELS_CACHE.pop(yes_tok, None)
        scanner_state._BOOK_LEVELS_CACHE.pop(no_tok, None)


def test_paper_reward_runner_requeues_behind_on_front_erosion() -> None:
    from types import SimpleNamespace

    from polymarketbot.fill_model import FillModel
    from polymarketbot.paper.actions import Resting
    from polymarketbot.paper.pillars.reward_runner import _should_requeue_to_back_paper
    from polymarketbot.risk.queue_position import QueuePositionTracker

    fm = FillModel(
        intercept=1.95,
        queue_ratio_coef=-3.30,
        log_size_coef=-0.27,
        observations=543,
        fills=86,
        base_rate=0.16,
        p_floor=0.03,
        p_ceiling=0.70,
        by_size=((5000.0, 0.16),),
        by_ratio=((0.0, 0.5, 0.45), (0.5, 1.0, 0.08)),
    )
    q_model = QueuePriorityValuationModel(
        trade_arrival_rate_shares_sec=25.0,
        cancellation_rate_intensity=0.05,
        kyle_lambda=0.0025,
        volatility_annualized=0.45,
        annual_capital_hurdle_rate=0.12,
        fill_model=fm,
    )
    tracker = QueuePositionTracker()
    tracker.on_entry("paper_oid_1", "tok_yes", "BUY", 0.50, 50.0, 100.0, bids=[(0.50, 500.0)], asks=[(0.52, 500.0)])
    # Front cushion erodes from 500 -> 20, then 600 shares rest behind us (670 = 20 + 50 + 600)
    tracker.on_book("tok_yes", bids=[(0.50, 70.0)], asks=[(0.52, 500.0)], ts=115.0)
    tracker.on_book("tok_yes", bids=[(0.50, 670.0)], asks=[(0.52, 500.0)], ts=120.0)

    class _DummyMarkout:
        @staticmethod
        def supported_horizons(_tick: float) -> tuple[float, ...]:
            return (10.0,)

        @staticmethod
        def markout(_h: float, _tick: float) -> float:
            return 0.02

    eng = SimpleNamespace(
        queues=tracker,
        _queue_model=q_model,
        _queue_model_loaded=True,
        _rtt=lambda: 0.05,
        interval=10.0,
        paper_micro=SimpleNamespace(markout=_DummyMarkout()),
    )
    current = Resting(
        strategy="RewardHarvester",
        condition_id="0xmkt_paper",
        token_id="tok_yes",
        price=0.50,
        shares=50.0,
        min_order=20.0,
        placed=100.0,
        tick=0.01,
        order_id="paper_oid_1",
    )
    book = {"bids": [{"price": "0.50", "size": "670"}], "asks": [{"price": "0.51", "size": "500"}]}

    # First observation records persistence timestamp without cancelling
    assert (
        _should_requeue_to_back_paper(
            eng,
            current=current,
            price=0.50,
            shares=50.0,
            book=book,
            tick=0.01,
            daily_rate=10.0,
            now=120.0,
        )
        is False
    )
    # After behind depth persists >= 3.5s and cooldown + jitter clear, EV gate triggers requeue
    assert (
        _should_requeue_to_back_paper(
            eng,
            current=current,
            price=0.50,
            shares=50.0,
            book=book,
            tick=0.01,
            daily_rate=10.0,
            now=132.0,
        )
        is True
    )
    # Immediate tick inside cooldown is blocked
    assert (
        _should_requeue_to_back_paper(
            eng,
            current=current,
            price=0.50,
            shares=50.0,
            book=book,
            tick=0.01,
            daily_rate=10.0,
            now=133.0,
        )
        is False
    )
