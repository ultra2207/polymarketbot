"""Property tests for measured switching-cost hysteresis in the KKT handoff."""

from __future__ import annotations

from typing import Any

from polymarketbot.live.supervisor.kkt_cache import (
    ContinuousKktCache,
    build_prioritized_catalyst_targets,
)


def _plan(cid: str, capital: float, daily_yield: float) -> dict[str, Any]:
    return {
        "condition_id": cid,
        "allocated_capital_usd": capital,
        "expected_net_daily": daily_yield,
        "candidate": {"condition_id": cid, "question": f"q-{cid}"},
        "allocation": None,
    }


def _solve(
    cache: ContinuousKktCache,
    plans: list[dict[str, Any]],
    *,
    costs=None,
    now=0.0,
    budget: float | None = None,
    viable: list[str] | None = None,
):
    return cache.update_from_solve(
        budget_usd=budget if budget is not None else sum(float(p["allocated_capital_usd"]) for p in plans),
        plans=plans,
        enriched_candidates=[{"condition_id": cid, "question": f"q-{cid}"} for cid in (viable or [])],
        switch_cost_usd_by_cid=costs,
        now=now,
    )


def test_unchanged_book_and_capital_keeps_the_selected_set_identical() -> None:
    cache = ContinuousKktCache()
    plans = [_plan("A", 500.0, 5.0), _plan("B", 500.0, 4.0)]
    first = _solve(cache, plans, costs={"A": 10.0, "B": 10.0})
    second = _solve(cache, plans, costs={"A": 10.0, "B": 10.0}, now=60.0)
    assert set(first.allocations_by_cid) == set(second.allocations_by_cid) == {"A", "B"}
    assert second.retained_conditions == ()

    targets = build_prioritized_catalyst_targets(
        [], [], waitlist_limit=0, allocations_by_cid=second.allocations_by_cid
    )
    assert {cid for cid, *_ in targets} == {"A", "B"}


def test_gain_below_measured_cost_keeps_the_incumbent() -> None:
    cache = ContinuousKktCache()
    _solve(cache, [_plan("A", 500.0, 5.0)], costs={}, now=0.0, viable=["B"])
    book = _solve(
        cache,
        [_plan("B", 500.0, 5.05)],
        costs={"A": 10.0},
        now=60.0,
        budget=500.0,
        viable=["A"],
    )
    # (5.05 - 5.00)/500 * 500 * (3600/86400) = $0.0002 << $10 measured cost.
    assert set(book.allocations_by_cid) == {"A"}
    assert book.retained_conditions == ("A",)


def test_gain_above_measured_cost_switches() -> None:
    cache = ContinuousKktCache()
    _solve(cache, [_plan("A", 500.0, 5.0)], costs={}, now=0.0, viable=["B"])
    book = _solve(
        cache,
        [_plan("B", 500.0, 1000.0)],
        costs={"A": 10.0},
        now=60.0,
        budget=500.0,
        viable=["A"],
    )
    # (1000 - 5)/500 * 500 * (3600/86400) = $41.46 > $10 measured cost.
    assert set(book.allocations_by_cid) == {"B"}
    assert book.retained_conditions == ()


def test_unmeasured_incumbent_uses_the_run_average_measured_cost() -> None:
    cache = ContinuousKktCache()
    _solve(cache, [_plan("A", 500.0, 5.0), _plan("C", 500.0, 3.0)], costs={}, now=0.0, viable=["B"])
    # A has no own history; the priced peers average $10, which still exceeds the gain.
    book = _solve(
        cache,
        [_plan("B", 500.0, 5.05)],
        costs={"C": 10.0},
        now=60.0,
        budget=1000.0,
        viable=["A", "C"],
    )
    assert set(book.allocations_by_cid) == {"A", "C"}
    assert set(book.retained_conditions) == {"A", "C"}


def test_measured_switch_costs_sums_fees_slippage_and_deskew(tmp_path) -> None:
    import sqlite3

    from polymarketbot.live.store import measured_switch_costs

    db = tmp_path / "costs.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE fills (timestamp REAL, condition_id TEXT, fee_usd REAL, "
        "slippage_cents REAL, size REAL)"
    )
    conn.execute(
        "CREATE TABLE rebalances (ts REAL, condition_id TEXT, crossed_cents REAL, "
        "taker_fee_usd REAL, inventory_before REAL, inventory_after REAL)"
    )
    conn.execute(
        "CREATE TABLE deskew_events (timestamp REAL, condition_id TEXT, size REAL, savings_cents REAL)"
    )
    conn.execute("INSERT INTO fills VALUES (100.0, 'A', 0.50, 2.0, 100.0)")  # 0.50 + 2.00
    conn.execute("INSERT INTO fills VALUES (100.0, 'B', 0.10, 0.0, 10.0)")  # 0.10
    conn.execute("INSERT INTO rebalances VALUES (100.0, 'A', 1.0, 0.25, 0.0, 50.0)")  # 0.50 + 0.25
    conn.execute("INSERT INTO deskew_events VALUES (100.0, 'A', 200.0, 0.5)")  # 1.00
    conn.commit()
    conn.close()
    costs = measured_switch_costs(db, window_s=10.0, now=105.0)
    assert costs == {"A": 4.25, "B": 0.1}


def _book_candidate(cid: str) -> dict[str, Any]:
    return {
        "condition_id": cid,
        "question": f"q-{cid}",
        "touch_spread_cents": 2.0,
        "capital_per_share": 1.0,
        "real_mid": 0.5,
        "fee_rate_bps": 100,  # 1% -> 0.25 USDC taker fee on 100 shares at 0.5
    }


def test_book_fallback_value_equals_spread_plus_fee() -> None:
    from polymarketbot.live.supervisor.kkt_cache import _book_switch_cost_usd

    cost, source = _book_switch_cost_usd(100.0, _book_candidate("A"), 3600.0 / 86400.0, 0.0)
    assert source == "book"
    assert cost == 2.25  # 2.00 spread + 0.25 taker fee, no recorded noise


def test_zero_journal_book_cost_retains_and_genuine_gain_switches() -> None:
    cache = ContinuousKktCache()
    inc = _plan("A", 100.0, 1.0)
    inc["candidate"] = _book_candidate("A")
    _solve(cache, [inc], costs={}, now=0.0, viable=["A"])

    # A 2% daily improvement over the horizon cannot cover a $2.25 measured book cost.
    below = _plan("B", 100.0, 1.02)
    book = _solve(cache, [below], costs={}, now=60.0, budget=100.0, viable=["A"])
    assert set(book.allocations_by_cid) == {"A"}
    assert book.retention_sources == {"A": "book"}

    # A 100x daily-yield gain over the horizon covers the $2.25 measured book cost.
    above = _plan("B", 100.0, 100.0)
    book = _solve(cache, [above], costs={}, now=120.0, budget=100.0, viable=["A"])
    assert set(book.allocations_by_cid) == {"B"}
    assert book.retained_conditions == ()


def test_zero_fill_journal_and_unchanged_book_keep_the_selected_set() -> None:
    cache = ContinuousKktCache()
    plans = [_plan("A", 100.0, 1.0), _plan("B", 100.0, 1.0)]
    first = _solve(cache, plans, costs={}, now=0.0, budget=200.0, viable=["A", "B"])
    second = _solve(cache, plans, costs={}, now=60.0, budget=200.0, viable=["A", "B"])
    assert set(first.allocations_by_cid) == set(second.allocations_by_cid) == {"A", "B"}
    assert second.retained_conditions == ()


def test_yield_noise_is_measured_from_recorded_solves() -> None:
    from polymarketbot.live.supervisor.kkt_cache import _book_switch_cost_usd

    cache = ContinuousKktCache()
    inc = _plan("A", 100.0, 10.0)
    inc["candidate"] = _book_candidate("A")
    _solve(cache, [inc], costs={}, now=0.0, viable=["A"])
    inc2 = _plan("A", 100.0, 20.0)
    inc2["candidate"] = _book_candidate("A")
    _solve(cache, [inc2], costs={}, now=30.0, viable=["A"])
    inc3 = _plan("A", 100.0, 15.0)
    inc3["candidate"] = _book_candidate("A")
    _solve(cache, [inc3], costs={}, now=60.0, viable=["A"])
    # rates: 0.10, 0.20, 0.15 -> mean(|0.10|, |0.05|) = 0.075 USD/USD/day
    assert abs(cache._rate_noise("A") - 0.075) < 1e-12
    cost, _ = _book_switch_cost_usd(100.0, _book_candidate("A"), 3600.0 / 86400.0, cache._rate_noise("A"))
    assert abs(cost - (2.25 + 0.075 * 100.0 * 3600.0 / 86400.0)) < 1e-9


def _screen_cand(cid: str, *, touch: float = 2.0, depth: float = 1000.0, payout: float = 10.0) -> dict[str, Any]:
    return {
        "condition_id": cid,
        "question": f"q-{cid}",
        "touch_spread_cents": touch,
        "qualifying_shares": depth,
        "real_daily_payout": payout,
        "max_spread": 5.0,
        "clears_floor": True,
    }


def test_screen_hysteresis_keeps_an_unchanged_candidate_set() -> None:
    cache = ContinuousKktCache()
    suite = [_screen_cand("A"), _screen_cand("B")]
    first, _ = cache.stabilize_candidates(suite, now=0.0)
    second, stats = cache.stabilize_candidates(suite, now=60.0)
    assert {c["condition_id"] for c in first} == {c["condition_id"] for c in second} == {"A", "B"}
    assert stats["retained"] == 0 and stats["degraded"] == 0


def test_screen_hysteresis_retains_through_universe_churn_within_noise() -> None:
    cache = ContinuousKktCache()
    cache.stabilize_candidates([_screen_cand("A", touch=2.0)], now=0.0)
    cache.stabilize_candidates([_screen_cand("A", touch=2.1)], now=60.0)
    # A is missing from the scanner universe at t=120, but its last snapshot passes and its
    # 0.1c move is inside the measured solve-to-solve touch noise -> retained.
    kept, stats = cache.stabilize_candidates([], now=120.0)
    assert stats["retained"] == 1
    assert [c["condition_id"] for c in kept] == ["A"]
    assert kept[0]["_retained_by_screen"] is True


def test_screen_hysteresis_drops_a_metric_degradation_beyond_noise() -> None:
    cache = ContinuousKktCache()
    cache.stabilize_candidates([_screen_cand("A", touch=2.0)], now=0.0)
    cache.stabilize_candidates([_screen_cand("A", touch=2.0)], now=30.0)
    cache.stabilize_candidates([_screen_cand("A", touch=5.0)], now=60.0)  # noise 1.5, delta +3
    kept, stats = cache.stabilize_candidates([], now=90.0)
    assert stats["degraded"] == 1
    assert kept == []


def test_screen_metric_noise_is_computed_from_recorded_solves() -> None:
    cache = ContinuousKktCache()
    cache.stabilize_candidates([_screen_cand("A", touch=2.0)], now=0.0)
    cache.stabilize_candidates([_screen_cand("A", touch=3.0)], now=30.0)
    cache.stabilize_candidates([_screen_cand("A", touch=4.0)], now=60.0)
    assert cache._metric_noise("A", "touch_spread_cents") == 1.0
    assert cache._measured_cadence() == 30.0
