"""Tests for the live microstructure circuit breakers of the exit model."""

import pytest

from polymarketbot.strategy.reward.exit_model.microstructure import (
    KYLE_LAMBDA_SPIKE,
    POOL_SHARE_SPIKE,
    SPREAD_EXPANSION,
    MicrostructureThresholds,
    override_reason,
)

THRESHOLDS = MicrostructureThresholds(
    kyle_lambda_ratio=2.5,
    spread_expansion_ratio=1.5,
    pool_share_ratio=1.4,
)


def _call(**overrides):
    kwargs = dict(
        kyle_lambda=None,
        kyle_baseline=None,
        spread_cents=None,
        spread_baseline_cents=None,
        pool_share=None,
        pool_share_baseline=None,
        thresholds=THRESHOLDS,
    )
    kwargs.update(overrides)
    return override_reason(**kwargs)


@pytest.mark.parametrize(
    ("live", "expected"),
    [(2.50 * 1.01, KYLE_LAMBDA_SPIKE), (2.50, None), (2.50 * 0.99, None), (0.0, None)],
)
def test_kyle_lambda_breaker_fires_only_above_measured_threshold(live, expected):
    assert (
        _call(kyle_lambda=live, kyle_baseline=1.0)
        == expected
    )


@pytest.mark.parametrize(
    ("live", "expected"),
    [(1.50 * 1.01, SPREAD_EXPANSION), (1.50, None), (1.50 * 0.99, None), (0.0, None)],
)
def test_spread_breaker_fires_only_above_measured_threshold(live, expected):
    assert (
        _call(spread_cents=live, spread_baseline_cents=1.0)
        == expected
    )


@pytest.mark.parametrize(
    ("live", "expected"),
    [(1.40 * 1.01, POOL_SHARE_SPIKE), (1.40, None), (1.40 * 0.99, None), (0.0, None)],
)
def test_pool_share_breaker_fires_only_above_measured_threshold(live, expected):
    assert (
        _call(pool_share=live, pool_share_baseline=1.0)
        == expected
    )


def test_threshold_is_scale_free_ratio():
    # The same ratio triggers with different absolute baselines.
    assert _call(kyle_lambda=2.6, kyle_baseline=1.0) == KYLE_LAMBDA_SPIKE
    assert _call(kyle_lambda=0.26, kyle_baseline=0.1) == KYLE_LAMBDA_SPIKE


def test_all_inputs_missing_returns_none():
    assert _call() is None


def test_thresholds_missing_returns_none():
    assert (
        override_reason(
            kyle_lambda=10.0,
            kyle_baseline=1.0,
            spread_cents=None,
            spread_baseline_cents=None,
            pool_share=None,
            pool_share_baseline=None,
        )
        is None
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kyle_baseline": 1.0},  # live missing
        {"kyle_lambda": 10.0},  # baseline missing
        {"kyle_lambda": 10.0, "kyle_baseline": 0.0},  # no scale
        {"kyle_lambda": 10.0, "kyle_baseline": -1.0},
        {"spread_baseline_cents": 2.0},
        {"spread_cents": 10.0},
        {"spread_cents": 10.0, "spread_baseline_cents": 0.0},
        {"pool_share_baseline": 0.2},
        {"pool_share": 0.9},
        {"pool_share": 0.9, "pool_share_baseline": 0.0},
    ],
)
def test_missing_or_unusable_inputs_are_silent(kwargs):
    assert _call(**kwargs) is None


def test_missing_threshold_field_is_silent():
    thresholds = MicrostructureThresholds(kyle_lambda_ratio=2.5)
    assert _call(
        kyle_lambda=100.0,
        kyle_baseline=1.0,
        spread_cents=100.0,
        spread_baseline_cents=1.0,
        thresholds=thresholds,
    ) == KYLE_LAMBDA_SPIKE
    assert (
        _call(
            spread_cents=100.0,
            spread_baseline_cents=1.0,
            thresholds=thresholds,
        )
        is None
    )


def test_non_positive_threshold_is_unavailable_not_always_on():
    thresholds = MicrostructureThresholds(
        kyle_lambda_ratio=0.0,
        spread_expansion_ratio=-1.0,
        pool_share_ratio=None,
    )
    assert (
        _call(
            kyle_lambda=0.0,
            kyle_baseline=1.0,
            spread_cents=0.0,
            spread_baseline_cents=1.0,
            thresholds=thresholds,
        )
        is None
    )


def test_mapping_thresholds_supported():
    thresholds = {
        "kyle_lambda_ratio": 2.5,
        "spread_expansion_ratio": 1.5,
        "pool_share_ratio": 1.4,
    }
    assert (
        _call(kyle_lambda=3.0, kyle_baseline=1.0, thresholds=thresholds)
        == KYLE_LAMBDA_SPIKE
    )


def test_dual_signal_returns_kyle_first():
    reason = _call(
        kyle_lambda=3.0,
        kyle_baseline=1.0,
        spread_cents=3.0,
        spread_baseline_cents=1.0,
        pool_share=3.0,
        pool_share_baseline=1.0,
    )
    assert reason == KYLE_LAMBDA_SPIKE


def test_spread_wins_when_kyle_quiet():
    reason = _call(
        kyle_lambda=1.0,
        kyle_baseline=1.0,
        spread_cents=3.0,
        spread_baseline_cents=1.0,
        pool_share=3.0,
        pool_share_baseline=1.0,
    )
    assert reason == SPREAD_EXPANSION


def test_pool_share_wins_when_others_quiet():
    reason = _call(
        kyle_lambda=1.0,
        kyle_baseline=1.0,
        spread_cents=1.0,
        spread_baseline_cents=1.0,
        pool_share=3.0,
        pool_share_baseline=1.0,
    )
    assert reason == POOL_SHARE_SPIKE


def test_repeated_calls_are_deterministic():
    kwargs = dict(
        kyle_lambda=3.0,
        kyle_baseline=1.0,
        spread_cents=3.0,
        spread_baseline_cents=1.0,
        pool_share=3.0,
        pool_share_baseline=1.0,
    )
    assert {_call(**kwargs) for _ in range(20)} == {KYLE_LAMBDA_SPIKE}
