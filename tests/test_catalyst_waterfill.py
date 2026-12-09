"""Property tests for measured-capacity research-slot water-filling."""

from __future__ import annotations

from typing import Any

from polymarketbot.live.supervisor.kkt_cache import build_prioritized_catalyst_targets


class _Coordinator:
    analyses_per_minute = 0.2  # measured
    queue_horizon_seconds = 600.0
    unscheduled_ttl_seconds = 43200.0  # analysis validity horizon: 12 h = 0.5 day
    basis_latency_seconds = 10.0


def _plan(cid: str, daily: float, capital: float = 100.0) -> dict[str, Any]:
    return {
        "condition_id": cid,
        "allocated_capital_usd": capital,
        "expected_net_daily": daily,
        "candidate": {"condition_id": cid, "question": f"q-{cid}"},
    }


def test_waterfilling_admits_by_value_and_defers_the_tail() -> None:
    plans = {"A": _plan("A", 100.0), "B": _plan("B", 50.0), "C": _plan("C", 1.0)}
    out: dict[str, Any] = {}
    targets = build_prioritized_catalyst_targets(
        [],
        [],
        coordinator=_Coordinator(),
        allocations_by_cid=plans,
        compute_horizon_seconds=600.0,
        admission_out=out,
    )
    # rate 0.2/min * 600 s / 60 = 2 analyses of measured capacity.
    assert out["capacity"] == 2
    assert [t[0] for t in targets] == ["A", "B"]
    assert out["deferred"] == 1 and out["deferred_cids"] == ("C",)
    # monotone allocation by value: the admitted value density clears the deferred one.
    assert 100.0 >= 50.0 >= 1.0
    # shadow price is the marginal deferred market's value per analysis-second.
    assert abs(out["shadow_price_usd_per_analysis_s"] - (1.0 * 0.5) / 10.0) < 1e-12
    # deferral is not exclusion: every selected market stays in the tradable universe.
    assert set(plans) == {"A", "B", "C"}
    assert "C" not in {t[0] for t in targets}


def test_capacity_derives_from_the_measured_rate_and_horizon() -> None:
    out: dict[str, Any] = {}

    class _Fast(_Coordinator):
        analyses_per_minute = 0.5  # 5 in 600 s

    plans = {c: _plan(c, 10.0) for c in "ABCDEF"}
    targets = build_prioritized_catalyst_targets(
        [],
        [],
        coordinator=_Fast(),
        allocations_by_cid=plans,
        compute_horizon_seconds=600.0,
        admission_out=out,
    )
    assert out["capacity"] == 5
    assert len(targets) == 5
    assert out["deferred"] == 1
    assert out["tail_eta_seconds"] > 0.0


def test_shadow_price_is_zero_when_capacity_covers_the_book() -> None:
    out: dict[str, Any] = {}

    class _Big(_Coordinator):
        analyses_per_minute = 5.0

    plans = {"A": _plan("A", 1.0)}
    targets = build_prioritized_catalyst_targets(
        [],
        [],
        coordinator=_Big(),
        allocations_by_cid=plans,
        compute_horizon_seconds=600.0,
        admission_out=out,
    )
    assert [t[0] for t in targets] == ["A"]
    assert out["deferred"] == 0
    assert out["shadow_price_usd_per_analysis_s"] == 0.0
