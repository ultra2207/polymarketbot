"""Kernel tests: classification, breakeven crossing, leads and overrides."""

from __future__ import annotations

import math

import pytest

from polymarketbot.strategy.reward.exit_model import (
    MarketExitInputs,
    classify_payoff,
    decide,
)
from polymarketbot.strategy.reward.exit_model.deadline import (
    expected_hourly_adverse_usd as deadline_loss,
)

DAY_S = 24 * 3600.0


def _inputs(**overrides) -> MarketExitInputs:
    base = dict(
        condition_id="cond-1",
        question="Will BTC be above $100000 on 2027-01-01?",
        resolution_ts=1_800_000_000.0,
        now_ts=1_800_000_000.0 - DAY_S,
        mid=0.5,
        hourly_lr_yield_usd=10.0,
        position_notional_usd=1_000.0,
        time_to_flatten_s=60.0,
    )
    base.update(overrides)
    return MarketExitInputs(**base)


def _loss(value: float | None, name: str = "component"):
    def component(_inputs: MarketExitInputs) -> float | None:
        return value

    component.__name__ = name
    return component


def _no_override(_inputs: MarketExitInputs) -> str | None:
    return None


def test_loss_above_yield_exits_and_equality_does_not():
    exit_decision = decide(
        _inputs(), components=(_loss(10.0001),), overrides=()
    )
    assert exit_decision.exit is True
    assert exit_decision.reason == "adverse_loss_exceeds_yield"
    assert exit_decision.components["loss_usd_per_hour"] == pytest.approx(10.0001)

    keep_decision = decide(_inputs(), components=(_loss(10.0),), overrides=())
    assert keep_decision.exit is False
    assert keep_decision.reason == "below_breakeven"


def test_measured_yield_above_loss_keeps_position():
    decision = decide(
        _inputs(hourly_lr_yield_usd=50.0),
        components=(_loss(10.0),),
        overrides=(),
    )
    assert decision.exit is False
    assert decision.reason == "below_breakeven"
    assert decision.components["hourly_lr_yield_usd"] == 50.0


def test_safety_margin_scales_the_breakeven():
    inputs = _inputs(hourly_lr_yield_usd=10.0)
    assert decide(inputs, components=(_loss(15.0),), overrides=(), safety_margin=1.0).exit is True
    assert decide(inputs, components=(_loss(15.0),), overrides=(), safety_margin=2.0).exit is False
    # ``safety_margin or 1.0`` semantics: zero falls back to the raw breakeven.
    assert decide(inputs, components=(_loss(15.0),), overrides=(), safety_margin=0.0).exit is True


def test_max_of_component_losses_drives_the_verdict():
    decision = decide(
        _inputs(hourly_lr_yield_usd=10.0),
        components=(_loss(5.0, "binary"), _loss(50.0, "schedule")),
        overrides=(),
    )
    assert decision.exit is True
    assert decision.components["binary"] == 5.0
    assert decision.components["schedule"] == 50.0
    assert decision.components["loss_usd_per_hour"] == 50.0


def test_nan_component_is_treated_as_missing():
    decision = decide(
        _inputs(hourly_lr_yield_usd=10.0),
        components=(_loss(math.nan, "binary"), _loss(5.0, "deadline")),
        overrides=(),
    )
    assert decision.exit is False
    assert decision.components["loss_usd_per_hour"] == 5.0
    assert "binary" not in decision.components


def test_override_forces_exit_even_without_a_flatten_time():
    def kyle_override(_inputs: MarketExitInputs) -> str | None:
        return "kyle_lambda_spike"

    decision = decide(
        _inputs(time_to_flatten_s=None),
        components=(_loss(0.0),),
        overrides=(kyle_override,),
    )
    assert decision.exit is True
    assert decision.reason == "override:kyle_lambda_spike"


def test_no_override_and_missing_flatten_time_is_conservative_exit():
    decision = decide(
        _inputs(time_to_flatten_s=None),
        components=(_loss(0.0),),
        overrides=(_no_override,),
    )
    assert decision.exit is True
    assert decision.reason == "missing_time_to_flatten"


def test_resolution_behind_now_is_past_resolution():
    decision = decide(
        _inputs(resolution_ts=1_800_000_000.0 - 60.0, now_ts=1_800_000_000.0),
        components=(_loss(0.0),),
        overrides=(),
    )
    assert decision.exit is True
    assert decision.reason == "past_resolution"


def test_lead_time_gate_uses_flatten_time_and_measured_buffer():
    inputs = _inputs(
        resolution_ts=1_800_000_000.0,
        now_ts=1_800_000_000.0 - 100.0,
        time_to_flatten_s=90.0,
    )
    assert decide(inputs, components=(_loss(0.0),), overrides=()).exit is False
    buffered = decide(
        inputs,
        components=(_loss(0.0),),
        overrides=(),
        flatten_buffer_s=20.0,
    )
    assert buffered.exit is True
    assert buffered.reason == "time_to_flatten_exceeds_resolution"
    assert buffered.lead_seconds == 110.0


def test_negative_flatten_time_is_missing_not_fast():
    decision = decide(
        _inputs(time_to_flatten_s=-1.0),
        components=(_loss(0.0),),
        overrides=(),
    )
    assert decision.exit is True
    assert decision.reason == "missing_time_to_flatten"


def test_non_finite_resolution_time_is_conservative_exit():
    decision = decide(
        _inputs(resolution_ts=math.nan),
        components=(_loss(0.0),),
        overrides=(),
    )
    assert decision.exit is True
    assert decision.reason == "missing_resolution_time"


def test_no_components_is_conservative_exit():
    decision = decide(_inputs(), components=(), overrides=())
    assert decision.exit is True
    assert decision.reason == "no_components"


def test_component_without_a_value_is_conservative_exit():
    decision = decide(_inputs(), components=(_loss(None),), overrides=())
    assert decision.exit is True
    assert decision.reason == "missing_component_inputs"


def test_decide_is_deterministic():
    inputs = _inputs(hourly_lr_yield_usd=10.0)
    first = decide(inputs, components=(_loss(25.0),), overrides=(_no_override,))
    second = decide(inputs, components=(_loss(25.0),), overrides=(_no_override,))
    assert first == second
    assert first.components == second.components


def test_no_clock_reads_change_verdict_for_frozen_inputs():
    inputs = _inputs()
    decision = decide(inputs, components=(_loss(0.0),), overrides=())
    assert decision.components["tau_hours"] == pytest.approx(24.0)
    assert decision.lead_seconds == 60.0


@pytest.mark.parametrize(
    ("question", "tags", "expected"),
    [
        # Bucket A: underlying price strike.
        ("Will Bitcoin be above $100,000 on December 31?", (), "diffusive"),
        ("Will ETH close above $4,000 by Friday?", (), "diffusive"),
        ("Will gold be over $3,000 at year end?", (), "diffusive"),
        ("Will SPY finish above 600?", (), "diffusive"),
        ("Will the price of Solana be at least $250?", (), "diffusive"),
        ("Will NVDA hit $200?", (), "diffusive"),
        # Diffusive precedence over deadline wording: the strike decides.
        ("Will BTC reach $100k by Friday?", (), "diffusive"),
        # Bucket C: first-passage deadlines.
        ("Will OpenAI release GPT-6 by March 2027?", (), "deadline"),
        ("Will the shutdown end before Jan 15?", (), "deadline"),
        ("Will the merger close prior to Q2 2027?", (), "deadline"),
        ("Will the bill pass no later than 2027?", (), "deadline"),
        ("Will the deal close by the end of the month?", (), "deadline"),
        ("Will the merger complete by the 31st of December?", (), "deadline"),
        # "by <amount>" is not a deadline: the Fed catalyst is scheduled.
        ("Will the Fed cut rates by 50bps in March?", (), "scheduled"),
        # Bucket B: scheduled catalysts by wording.
        ("Will Apple report earnings next week?", (), "scheduled"),
        ("Fed rate decision in December?", (), "scheduled"),
        ("Will CPI come in below 3%?", (), "scheduled"),
        ("Will the Lakers win the 2026 championship?", (), "scheduled"),
        ("Will the movie top the box office this weekend?", (), "scheduled"),
        # Bucket B: scheduled catalysts by tag.
        ("Will there be an announcement?", ("earnings",), "scheduled"),
        ("Will the market react?", ("macro",), "scheduled"),
        ("Will the home team cover the spread?", ("sports",), "scheduled"),
        ("Will the film gross more?", ("box-office",), "scheduled"),
        # Bucket D: no strike, no date, no catalyst.
        ("Will aliens land on Earth?", (), "open_ended"),
        ("Will a new country join the union?", (), "open_ended"),
        ("Will the winner be decided by the delegates?", (), "open_ended"),
    ],
)
def test_classify_payoff_rules(question, tags, expected):
    assert classify_payoff(question=question, tags=tags) == expected


def test_underlying_measured_precedence():
    no_ticker = "Will the announcement happen by 2027?"
    ticker = "Will BTC be above $100000?"
    # A fully enriched market is diffusive even when wording lacks a ticker.
    assert classify_payoff(question=no_ticker, underlying_measured=True) == "diffusive"
    # A partial feed can never claim diffusive from wording alone.
    assert classify_payoff(question=ticker, underlying_measured=False) != "diffusive"
    # No enrichment keeps the legacy wording-only rule.
    assert classify_payoff(question=ticker, underlying_measured=None) == "diffusive"


def test_equal_tau_high_probability_market_is_farmed_longer():
    """P=0.5 must exit while P=0.9 at the same tau and yield stays put."""

    def component(inputs: MarketExitInputs) -> float | None:
        return deadline_loss(
            mid=inputs.mid,
            tau_hours=inputs.tau_hours,
            position_notional_usd=inputs.position_notional_usd,
        )

    at_fifty = decide(
        _inputs(mid=0.5, hourly_lr_yield_usd=12.0),
        components=(component,),
        overrides=(),
    )
    at_ninety = decide(
        _inputs(mid=0.9, hourly_lr_yield_usd=12.0),
        components=(component,),
        overrides=(),
    )
    assert at_fifty.components["loss_usd_per_hour"] == pytest.approx(
        1_000.0 * (-math.log(0.5) / 24.0) * 0.5
    )
    assert at_ninety.components["loss_usd_per_hour"] == pytest.approx(
        1_000.0 * (-math.log(0.1) / 24.0) * 0.1
    )
    assert at_fifty.exit is True
    assert at_ninety.exit is False
