"""Deadline-bucket tests: first-passage hazard and its edge cases."""

from __future__ import annotations

import math

import pytest

from polymarketbot.strategy.reward.exit_model import MarketExitInputs, decide
from polymarketbot.strategy.reward.exit_model.deadline import (
    expected_hourly_adverse_usd,
)


def _loss(p: float, tau_hours: float = 10.0, notional: float = 1_000.0):
    return expected_hourly_adverse_usd(
        mid=p,
        tau_hours=tau_hours,
        position_notional_usd=notional,
    )


def test_hazard_matches_first_passage_algebra():
    """P=1-e^{-lambda*tau} => loss = N * (-ln(1-P)/tau) * (1-P)."""
    p = 0.8
    tau = 10.0
    notional = 1_000.0
    hazard = -math.log(1.0 - p) / tau
    expected = notional * hazard * (1.0 - p)
    assert _loss(p, tau, notional) == pytest.approx(expected, rel=1e-12)


def test_equal_tau_0_5_has_more_hourly_jump_risk_than_0_9():
    at_fifty = _loss(0.5)
    at_ninety = _loss(0.9)
    assert at_fifty > 0.0
    assert at_ninety > 0.0
    assert at_fifty > at_ninety
    assert at_fifty / at_ninety == pytest.approx(
        (math.log(0.5) * 0.5) / (math.log(0.1) * 0.1)
    )


def test_risk_peaks_at_one_minus_inverse_e():
    peak = 1.0 - 1.0 / math.e
    peak_loss = _loss(peak)
    for p in (0.1, 0.3, 0.5, 0.9, 0.99):
        assert peak_loss > _loss(p)


def test_both_tails_reduce_the_risk():
    assert _loss(0.01) < _loss(0.5)
    assert _loss(0.99) < _loss(1.0 - 1.0 / math.e)


def test_loss_grows_as_the_deadline_approaches():
    assert _loss(0.7, tau_hours=1.0) > _loss(0.7, tau_hours=10.0) > _loss(0.7, tau_hours=100.0)
    near_zero = _loss(0.5, tau_hours=1e-6)
    assert near_zero is not None
    assert near_zero > _loss(0.5, tau_hours=1e-3)


def test_tau_at_or_past_resolution_is_undefined_not_fabricated():
    assert _loss(0.5, tau_hours=0.0) is None
    assert _loss(0.5, tau_hours=-2.0) is None


@pytest.mark.parametrize("p", [0.0, 1.0, -0.25, 1.25])
def test_probability_outside_open_interval_is_undefined(p):
    assert _loss(p) is None


def test_zero_position_has_zero_jump_loss_and_negative_is_invalid():
    assert _loss(0.5, notional=0.0) == 0.0
    assert _loss(0.5, notional=-100.0) is None


def test_loss_scales_linearly_with_notional():
    one = _loss(0.6, notional=100.0)
    two = _loss(0.6, notional=400.0)
    assert one is not None and two is not None
    assert two == pytest.approx(4.0 * one)


def test_non_finite_inputs_return_none():
    assert _loss(math.nan) is None
    assert _loss(math.inf) is None
    assert _loss(0.5, tau_hours=math.nan) is None
    assert _loss(0.5, tau_hours=math.inf) is None
    assert _loss(0.5, notional=math.nan) is None
    assert _loss(0.5, notional=math.inf) is None


def test_kernel_treats_undefined_deadline_as_conservative_exit():
    """A certain outcome leaves the hazard undefined; the kernel must exit."""

    inputs = MarketExitInputs(
        condition_id="c",
        question="Will X happen by 2027?",
        resolution_ts=1_800_000_000.0,
        now_ts=1_800_000_000.0 - 24 * 3600.0,
        mid=1.0,
        hourly_lr_yield_usd=100.0,
        position_notional_usd=1_000.0,
        time_to_flatten_s=0.0,
    )

    def component(state: MarketExitInputs) -> float | None:
        return expected_hourly_adverse_usd(
            mid=state.mid,
            tau_hours=state.tau_hours,
            position_notional_usd=state.position_notional_usd,
        )

    decision = decide(inputs, components=(component,), overrides=())
    assert decision.exit is True
    assert decision.reason == "missing_component_inputs"
