"""End-to-end tests for the deterministic reward exit gate wiring.

The gate replaces the model-driven catalyst exit.  These tests drive the same
call sites the live loop uses: candidate screening (``switch``), the active-slot
drain decision (``switch._active_catalyst_exit_reason``), and the kernel itself
with live microstructure overrides.  Every input is a measured/telemetry value;
a missing measurement must fail safe rather than keep quoting.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from polymarketbot.live.supervisor import exit_gate
from polymarketbot.live.supervisor.exit_gate import build_inputs, gate_decision
from polymarketbot.strategy.reward.exit_model import schedule
from polymarketbot.strategy.reward.exit_model.microstructure import (
    KYLE_LAMBDA_SPIKE,
    MicrostructureThresholds,
)

NOW = 1_800_000_000.0
HOUR = 3600.0


def _candidate(**overrides):
    """A measured candidate: yield, fill telemetry and a deterministic date."""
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


def test_far_safe_market_is_kept() -> None:
    inputs = build_inputs(_candidate(), NOW)
    assert math.isfinite(inputs.tau_hours) and inputs.tau_hours == pytest.approx(480.0)
    assert inputs.hourly_lr_yield_usd == pytest.approx(0.15)
    assert inputs.time_to_flatten_s is not None
    decision = gate_decision(inputs)
    assert not decision.exit
    assert decision.reason == "below_breakeven"
    assert decision.components["loss_usd_per_hour"] < decision.components["threshold_usd_per_hour"]


def test_near_resolution_market_is_excluded() -> None:
    inputs = build_inputs(
        _candidate(explicit_event_ts=NOW + 6 * 60.0),  # six minutes left
        NOW,
    )
    decision = gate_decision(inputs)
    assert decision.exit
    assert decision.reason == "adverse_loss_exceeds_yield"


def test_missing_fill_telemetry_is_excluded_not_guessed() -> None:
    candidate = _candidate()
    candidate.pop("p_fill")
    decision = gate_decision(build_inputs(candidate, NOW))
    assert decision.exit
    assert decision.reason == "missing_time_to_flatten"


def test_missing_yield_is_excluded() -> None:
    candidate = _candidate()
    candidate.pop("net_yield_per_dollar")
    decision = gate_decision(build_inputs(candidate, NOW))
    assert decision.exit
    assert decision.reason == "missing_hourly_lr_yield"


def test_marginal_yield_is_not_used_as_a_yield_fallback() -> None:
    candidate = _candidate()
    candidate.pop("net_yield_per_dollar")
    candidate["marginal_yield_per_dollar_day"] = 50.0
    inputs = build_inputs(candidate, NOW)
    assert math.isnan(inputs.hourly_lr_yield_usd)
    decision = gate_decision(inputs)
    assert decision.exit
    assert decision.reason == "missing_hourly_lr_yield"


def test_schedule_p95_prices_the_single_fill_tail(tmp_path, monkeypatch) -> None:
    payload = {
        "measured_ts": "2026-12-09T00:00:00+00:00",
        "n_markets": 10,
        "months_covered": ["2026-12"],
        "toxicity_curve": [
            {
                "tau_high_hours": 4.0,
                "loss_rate_per_usd_hour": 0.04,
                "loss_rate_p95_per_usd_hour": 0.10,
            },
            {
                "tau_high_hours": 1.0,
                "loss_rate_per_usd_hour": 0.16,
                "loss_rate_p95_per_usd_hour": 0.40,
            },
        ],
    }
    path = tmp_path / "exit_calibration.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    calibration = schedule.load_exit_calibration(path)
    assert calibration is not None
    monkeypatch.setattr(
        exit_gate.schedule, "load_exit_calibration", lambda path=None: calibration
    )
    monkeypatch.setattr(exit_gate, "_class_cutoffs", lambda: {"sports": 4.0})
    candidate = _candidate(
        condition_id="0xtail",
        question="Will the NBA game 7 match end today?",
        explicit_event_ts=NOW + 2 * HOUR,
        mid_yes=0.50,
    )
    inputs = replace(
        build_inputs(candidate, NOW),
        position_notional_usd=1_000.0,
        hourly_lr_yield_usd=150.0,
    )
    assert inputs.tau_hours == pytest.approx(2.0)
    # tau=2h interpolates the fixture: median 0.10 (100 USD/h, kept at the
    # 150 USD/h yield) and p95 0.25 (250 USD/h, exits).  The old median-only
    # gate did not exit; the p95 rate does.
    median_loss = schedule.expected_hourly_adverse_usd(
        mid=0.5,
        tau_hours=2.0,
        class_cutoff_hours=4.0,
        position_notional_usd=1_000.0,
        quantile="median",
    )
    assert median_loss == pytest.approx(100.0)
    decision = gate_decision(inputs)
    assert decision.exit
    assert decision.reason == "adverse_loss_exceeds_yield"
    assert decision.components["_schedule_component"] == pytest.approx(250.0)


def test_underlying_measured_flows_to_the_classifier(monkeypatch) -> None:
    seen: list[bool | None] = []
    real = exit_gate.classify_payoff

    def capture(**kwargs):
        seen.append(kwargs.get("underlying_measured"))
        return real(**kwargs)

    monkeypatch.setattr(exit_gate, "classify_payoff", capture)
    question = "Will the announcement happen by 2027?"
    enriched = _candidate(
        question=question,
        underlying_spot=100.0,
        underlying_strike=90.0,
        underlying_iv=0.5,
    )
    inputs = build_inputs(enriched, NOW)
    assert inputs.underlying_measured is True
    gate_decision(inputs)
    assert seen[:2] == [True, True]

    partial = build_inputs(_candidate(question=question, underlying_spot=100.0), NOW)
    assert partial.underlying_measured is False
    assert seen[-1] is False

    bare = build_inputs(_candidate(question=question), NOW)
    assert bare.underlying_measured is None
    assert seen[-1] is None


def test_missing_resolution_timestamp_is_excluded() -> None:
    candidate = _candidate(question="Will the test event happen?")
    candidate.pop("explicit_event_ts")
    candidate.pop("explicit_event_source")
    inputs = build_inputs(candidate, NOW)
    assert math.isnan(inputs.resolution_ts)
    decision = gate_decision(inputs)
    assert decision.exit
    assert decision.reason == "missing_resolution_time"


def test_live_microstructure_override_excludes(monkeypatch) -> None:
    thresholds = MicrostructureThresholds(
        kyle_lambda_ratio=2.5,
        spread_expansion_ratio=1.5,
        pool_share_ratio=1.4,
    )
    monkeypatch.setattr(exit_gate, "_micro_thresholds", lambda: thresholds)
    inputs = replace(
        build_inputs(_candidate(), NOW),
        kyle_lambda=3.0,
        kyle_lambda_baseline=1.0,
    )
    decision = gate_decision(inputs)
    assert decision.exit
    assert decision.reason == f"override:{KYLE_LAMBDA_SPIKE}"


def test_candidate_filter_excludes_near_and_unmeasured_and_keeps_far_safe() -> None:
    from polymarketbot.live.supervisor.switch import filter_candidates_optimistic_catalyst

    near = _candidate(
        condition_id="0xnear",
        explicit_event_ts=NOW + 6 * 60.0,
    )
    far = _candidate(condition_id="0xfar")
    unmeasured = _candidate(
        condition_id="0xunmeasured",
        explicit_event_ts=NOW + 20 * 24 * HOUR,
    )
    unmeasured.pop("p_fill")

    ctx = SimpleNamespace(
        catalyst_db_path=None,
        catalyst_coordinator=None,
        slots=[],
        switcher=None,
        switch_excluded_conditions=set(),
        condition_cooldowns={},
        marginal_opportunities=[],
        last_marginal_list_ts=0.0,
        _pending_catalyst_targets=[],
    )
    kept, missing = filter_candidates_optimistic_catalyst(
        ctx, [near, far, unmeasured], now=NOW
    )
    assert [c["condition_id"] for c in kept] == ["0xfar"]
    assert missing == []


def test_held_slot_near_cutoff_gets_drain_reason() -> None:
    from polymarketbot.live.supervisor.switch import _active_catalyst_exit_reason

    market = {
        "condition_id": "0xheld",
        "question": "Will the test event happen by 2027?",
        "explicit_event_ts": NOW + 6 * 60.0,
        "mid_yes": 0.90,
        "quote_size": 50.0,
        "p_fill": 0.50,
        "fill_horizon_s": 60.0,
        "net_yield_per_dollar": 0.04,
    }
    engine = SimpleNamespace(
        shares_yes=10.0,
        shares_no=0.0,
        get_current_daily_yield=lambda: 1.0,
    )
    slot = SimpleNamespace(
        market=market,
        engine=engine,
        allocated_capital_usd=100.0,
        quote_sz=50.0,
        draining=False,
        market_halt_done=False,
        condition_id="0xheld",
    )
    ctx = SimpleNamespace(slots=[slot], market=market, engine=engine)
    reason = _active_catalyst_exit_reason(ctx, "0xheld", NOW)
    assert reason == "adverse_loss_exceeds_yield"


def test_scheduled_bucket_uses_measured_category_cutoff(monkeypatch) -> None:
    monkeypatch.setattr(exit_gate, "_class_cutoffs", lambda: {"sports": 4.0})
    candidate = _candidate(
        condition_id="0xsports",
        question="Will the NBA game 7 match end today?",
        explicit_event_ts=NOW + 2 * HOUR,
        mid_yes=0.50,
        net_yield_per_dollar=0.01,
    )
    inputs = build_inputs(candidate, NOW)
    assert inputs.class_cutoff_hours == pytest.approx(4.0)
    decision = gate_decision(inputs)
    assert decision.exit
    assert decision.reason == "adverse_loss_exceeds_yield"
    assert decision.components["_schedule_component"] > decision.components["threshold_usd_per_hour"]


def test_schedule_component_passes_the_resolved_schedule_category(monkeypatch) -> None:
    captured: dict = {}

    def fake(**kwargs):
        captured.update(kwargs)
        return None

    monkeypatch.setattr(exit_gate, "_class_cutoffs", lambda: {"sports": 4.0})
    monkeypatch.setattr(exit_gate.schedule, "expected_hourly_adverse_usd", fake)
    candidate = _candidate(
        condition_id="0xsports",
        question="Will the NBA game 7 match end today?",
        explicit_event_ts=NOW + 2 * HOUR,
        mid_yes=0.50,
    )
    inputs = build_inputs(candidate, NOW)
    assert inputs.class_cutoff_hours == pytest.approx(4.0)
    assert exit_gate._schedule_component(inputs) is None
    # The gate must price the market's own measured category curve, not the
    # pooled curve the loader used before per-category curves existed.
    assert captured["category"] == "sports"
    assert captured["class_cutoff_hours"] == pytest.approx(4.0)


def test_scheduled_without_measured_cutoff_is_excluded(monkeypatch) -> None:
    monkeypatch.setattr(exit_gate, "_class_cutoffs", lambda: {})
    candidate = _candidate(
        condition_id="0xsports",
        question="Will the NBA game 7 match end today?",
        explicit_event_ts=NOW + 2 * HOUR,
        mid_yes=0.50,
    )
    decision = gate_decision(build_inputs(candidate, NOW))
    assert decision.exit
    assert decision.reason == "missing_component_inputs"


def test_llm_coordinator_defaults_off() -> None:
    from polymarketbot.live.runner_cli import parse_args
    from polymarketbot.paper.main import build_parser

    assert parse_args([]).llm_catalyst is False
    assert build_parser().parse_args([]).llm_catalyst is False
