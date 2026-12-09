"""Tests for the live Kyle lambda and its wiring into the exit gate.

The estimator is the fitter's through-origin slope
``sum(flow * dmid) / sum(flow * flow)`` per 5-minute market window, measured
from the engine's own book and trade stream.  These tests drive the real
tracker, the engine's reading accessor, and the real gate wiring; nothing
reimplements the regression.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from polymarketbot.live import kyle
from polymarketbot.live.base import BaseMarketMakingEngine
from polymarketbot.live.kyle import KyleLambdaTracker
from polymarketbot.live.supervisor import exit_gate
from polymarketbot.live.supervisor.exit_gate import build_inputs, gate_decision
from polymarketbot.strategy.reward.exit_model.microstructure import (
    KYLE_LAMBDA_SPIKE,
    MicrostructureThresholds,
)
from polymarketbot.tools import fit_exit_microstructure as fitter

#: The measured p95 ratio in ``data/derived/exit_microstructure.json``
#: (5-minute windows, 486 ratios over 76 markets).
KYLE_THRESHOLD = 4.8405829276507895
NOW = 1_800_000_000.0
HOUR = 3600.0
WINDOW = 300.0
WINDOW_MINUTES = 5
TOKEN = "0xtoken"


def _feed_window(
    tracker: KyleLambdaTracker,
    window_index: int,
    *,
    dmid: float,
    notional_per_bucket: float = 20.0,
    token: str = TOKEN,
) -> None:
    """Feed one closed window of synthetic tape with a constant (flow, dmid).

    Each 60 s bucket publishes its first mid at +1 s, one aggressor BUY print
    whose notional is ``notional_per_bucket`` at +10 s, and its last mid at
    +50 s.  All buckets repeat the same pair, so the window's through-origin
    slope is exactly ``dmid / notional_per_bucket``.
    """
    start_mid = 0.50 - dmid / 2.0
    end_mid = 0.50 + dmid / 2.0
    for minute in range(WINDOW_MINUTES):
        base = window_index * WINDOW + minute * 60.0
        tracker.on_book(token, start_mid - 0.005, start_mid + 0.005, base + 1.0)
        size = notional_per_bucket / 0.5
        tracker.on_trade(token, 0.5, size, "BUY", base + 10.0)
        tracker.on_book(token, end_mid - 0.005, end_mid + 0.005, base + 50.0)


# --------------------------------------------------------------------------- estimator
def test_window_lambda_matches_through_origin_ols() -> None:
    tracker = KyleLambdaTracker()
    _feed_window(tracker, 1, dmid=0.002)

    reading = tracker.reading(TOKEN, now=2 * WINDOW)

    assert reading is not None
    assert reading.windows == 1
    assert reading.value == pytest.approx(0.002 / 20.0, rel=0, abs=1e-15)
    # The fitter's baseline needs two windows; one is not a baseline.
    assert reading.baseline is None


def test_signed_flow_uses_aggressor_side() -> None:
    """A SELL print against a falling mid is positive lambda, not negative."""
    tracker = KyleLambdaTracker()
    window = 1
    for minute in range(WINDOW_MINUTES):
        base = window * WINDOW + minute * 60.0
        side = "BUY" if minute % 2 == 0 else "SELL"
        dmid = 0.002 if side == "BUY" else -0.002
        tracker.on_book(TOKEN, 0.5 - 0.005, 0.5 + 0.005, base + 1.0)
        tracker.on_trade(TOKEN, 0.5, 40.0, side, base + 10.0)
        tracker.on_book(
            TOKEN,
            0.5 + dmid - 0.005,
            0.5 + dmid + 0.005,
            base + 50.0,
        )

    reading = tracker.reading(TOKEN, now=2 * WINDOW)

    assert reading is not None and reading.value is not None
    # Every bucket contributes +0.04 to xy and 400 to xx, whichever side it is.
    assert reading.value == pytest.approx(0.04 / 400.0, rel=0, abs=1e-15)


def test_window_rollover_and_baseline_mean() -> None:
    tracker = KyleLambdaTracker()
    _feed_window(tracker, 1, dmid=0.002)  # lambda 1e-4
    _feed_window(tracker, 2, dmid=0.004)  # lambda 2e-4

    reading = tracker.reading(TOKEN, now=3 * WINDOW)

    assert reading is not None
    assert reading.windows == 2
    assert reading.value == pytest.approx(2e-4, rel=0, abs=1e-15)
    assert reading.baseline == pytest.approx(1.5e-4, rel=0, abs=1e-15)


def test_incomplete_window_is_not_a_reading() -> None:
    tracker = KyleLambdaTracker()
    # One bucket inside the first window: no window has closed yet.
    base = WINDOW
    tracker.on_book(TOKEN, 0.495, 0.505, base + 1.0)
    tracker.on_trade(TOKEN, 0.5, 40.0, "BUY", base + 10.0)
    tracker.on_book(TOKEN, 0.497, 0.507, base + 50.0)

    reading = tracker.reading(TOKEN, now=base + 50.0)

    assert reading is not None
    assert reading.windows == 0
    assert reading.value is None
    assert reading.baseline is None
    assert tracker.reading("never-seen", now=WINDOW) is None


def test_book_without_prints_adds_no_flow() -> None:
    """A minute with no print must not contribute a fabricated flow pair."""
    tracker = KyleLambdaTracker()
    for minute in range(WINDOW_MINUTES):
        base = WINDOW + minute * 60.0
        tracker.on_book(TOKEN, 0.495, 0.505, base + 1.0)
        tracker.on_book(TOKEN, 0.497, 0.507, base + 50.0)

    reading = tracker.reading(TOKEN, now=2 * WINDOW)

    assert reading is not None
    assert reading.windows == 0
    assert reading.value is None


def test_breaker_activates_after_two_windows_at_the_chosen_horizon() -> None:
    """A 10-minute run (two 5-minute windows) completes the baseline."""
    assert kyle.REGRESSION_SECONDS == fitter.KYLE_WINDOW_SECONDS == 300.0
    engine = object.__new__(BaseMarketMakingEngine)
    engine.asset_id_yes = "yes-token"
    engine.asset_id_no = "no-token"
    engine.condition_id = "0xmarket"
    engine.kyle_tape = KyleLambdaTracker()
    # Window 1 spans 300-600 s, window 2 spans 600-900 s: ten minutes of tape.
    _feed_window(engine.kyle_tape, 1, dmid=0.002, token="yes-token")
    _feed_window(engine.kyle_tape, 2, dmid=0.004, token="yes-token")

    reading = engine.kyle_lambda_reading("YES", now=3 * WINDOW)

    assert reading is not None
    assert reading["kyle_windows"] == 2
    assert reading["kyle_lambda"] == pytest.approx(2e-4, rel=0, abs=1e-15)
    assert reading["kyle_lambda_baseline"] == pytest.approx(1.5e-4, rel=0, abs=1e-15)


def test_fitter_window_sample_matches_the_tracker() -> None:
    """The fitter groups the same 60 s buckets into the same 5-minute windows."""
    tracker = KyleLambdaTracker()
    _feed_window(tracker, 1, dmid=0.002)
    _feed_window(tracker, 2, dmid=0.004)
    reading = tracker.reading(TOKEN, now=3 * WINDOW)
    assert reading is not None

    buckets = pd.DataFrame(
        {
            "token": [TOKEN] * 10,
            "bucket": list(range(5, 15)),
            "flow": [20.0] * 10,
            "dmid": [0.002] * 5 + [0.004] * 5,
        }
    )
    windows, usable, ratios = fitter._kyle_window_sample(buckets, 300)

    assert len(windows) == 2
    assert list(usable["lambda"]) == pytest.approx([1e-4, 2e-4], rel=0, abs=1e-15)
    assert reading.value == pytest.approx(usable["lambda"].iloc[-1], rel=0, abs=1e-15)
    assert reading.baseline == pytest.approx(
        usable["lambda"].mean(), rel=0, abs=1e-15
    )
    assert list(ratios) == pytest.approx(
        [1e-4 / 1.5e-4, 2e-4 / 1.5e-4], rel=0, abs=1e-15
    )


# --------------------------------------------------------------------------- engine
def test_engine_publishes_yes_token_reading() -> None:
    engine = object.__new__(BaseMarketMakingEngine)
    engine.asset_id_yes = "yes-token"
    engine.asset_id_no = "no-token"
    engine.condition_id = "0xmarket"
    engine.kyle_tape = KyleLambdaTracker()
    _feed_window(engine.kyle_tape, 1, dmid=0.002, token="yes-token")

    reading = engine.kyle_lambda_reading("YES", now=2 * WINDOW)

    assert reading is not None
    assert reading["kyle_lambda"] == pytest.approx(1e-4, rel=0, abs=1e-15)
    assert reading["kyle_lambda_baseline"] is None
    assert reading["kyle_windows"] == 1
    # The NO token never printed: its reading is missing, not zero.
    assert engine.kyle_lambda_reading("NO", now=2 * WINDOW) is None


# --------------------------------------------------------------------------- gate
def _candidate(**overrides):
    base = {
        "condition_id": "0xmarket",
        "question": "Will the test event happen by 2027?",
        "explicit_event_ts": NOW + 20 * 24 * HOUR,
        "explicit_event_source": "question_date",
        "mid_yes": 0.90,
        "quote_size": 100.0,
        "p_fill": 0.50,
        "fill_horizon_s": 60.0,
        "net_yield_per_dollar": 0.04,
        "allocated_capital_usd": 100.0,
    }
    base.update(overrides)
    return base


class _StubEngine:
    condition_id = "0xmarket"

    def __init__(self, kyle_lambda: float | None, baseline: float | None) -> None:
        self._reading = {
            "kyle_lambda": kyle_lambda,
            "kyle_lambda_baseline": baseline,
            "kyle_windows": 3,
        }

    def kyle_lambda_reading(self, token_side: str = "YES", now: float | None = None):
        return self._reading


@pytest.fixture
def kyle_threshold(monkeypatch):
    thresholds = MicrostructureThresholds(kyle_lambda_ratio=KYLE_THRESHOLD)
    monkeypatch.setattr(exit_gate, "_micro_thresholds", lambda: thresholds)
    return thresholds


def test_gate_fires_above_measured_threshold_only(kyle_threshold) -> None:
    above = build_inputs(
        _candidate(), NOW, engine=_StubEngine(KYLE_THRESHOLD * 1.05, 1.0)
    )
    assert above.kyle_lambda is not None
    assert above.kyle_lambda_baseline == pytest.approx(1.0)
    decision = gate_decision(above)
    assert decision.exit
    assert decision.reason == f"override:{KYLE_LAMBDA_SPIKE}"

    at_threshold = build_inputs(
        _candidate(), NOW, engine=_StubEngine(KYLE_THRESHOLD, 1.0)
    )
    assert gate_decision(at_threshold).reason != f"override:{KYLE_LAMBDA_SPIKE}"


def test_missing_engine_reading_disables_breaker(kyle_threshold) -> None:
    inputs = build_inputs(_candidate(), NOW, engine=_StubEngine(None, None))
    assert inputs.kyle_lambda is None
    assert inputs.kyle_lambda_baseline is None
    assert gate_decision(inputs).reason != f"override:{KYLE_LAMBDA_SPIKE}"


def test_single_window_baseline_is_not_frozen_to_the_reading(kyle_threshold) -> None:
    """One completed window has no measured baseline; the gate must not invent it."""
    inputs = build_inputs(_candidate(), NOW, engine=_StubEngine(1e-4, None))
    assert inputs.kyle_lambda == pytest.approx(1e-4)
    assert inputs.kyle_lambda_baseline is None
    assert gate_decision(inputs).reason != f"override:{KYLE_LAMBDA_SPIKE}"


def test_scanner_supplied_kyle_field_is_not_a_live_producer(kyle_threshold) -> None:
    candidate = _candidate(kyle_lambda=1_000.0, kyle_lambda_baseline=1.0)
    inputs = build_inputs(candidate, NOW, engine=None)
    assert inputs.kyle_lambda is None
    assert inputs.kyle_lambda_baseline is None
    assert gate_decision(inputs).reason != f"override:{KYLE_LAMBDA_SPIKE}"


def test_gate_uses_the_engines_measured_baseline() -> None:
    """The engine's rolling mean, not the first reading, is the baseline."""
    candidate = _candidate()
    first = build_inputs(candidate, NOW, engine=_StubEngine(2e-4, 1.5e-4))
    second = build_inputs(candidate, NOW + 1.0, engine=_StubEngine(3e-4, 1.8e-4))

    assert first.kyle_lambda_baseline == pytest.approx(1.5e-4)
    assert second.kyle_lambda == pytest.approx(3e-4)
    assert second.kyle_lambda_baseline == pytest.approx(1.8e-4)
    # The gate must not have frozen the first reading into a stored baseline.
    assert not math.isclose(second.kyle_lambda_baseline, second.kyle_lambda)
