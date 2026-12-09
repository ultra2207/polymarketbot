"""The catalyst queue is sized to the work its slots can clear, not to a fixed 60.

``limit = slots x round(horizon / measured_mean_seconds_per_market)``: the
measured basis is the 2026-12-09 run's ~60 s per Bonsai market, the slot count
and horizon come from the coordinator (or its same env/GPU resolution), and an
operator can pin the product via ``POLYMARKET_CATALYST_WAITLIST_LIMIT``.
"""

from __future__ import annotations

from types import SimpleNamespace

from polymarketbot.live.supervisor import kkt_cache
from polymarketbot.live.supervisor.kkt_cache import (
    DEFAULT_WAITLIST_CATALYST_LIMIT,
    build_prioritized_catalyst_targets,
    resolve_waitlist_catalyst_limit,
)


def _waitlist(n: int) -> list[dict]:
    return [
        {"condition_id": f"0xwl_{i}", "question": f"Waitlist {i}?", "_cached_marginal_yield": 0.01}
        for i in range(n)
    ]


def _slot(cid: str = "0xactive") -> SimpleNamespace:
    return SimpleNamespace(
        condition_id=cid,
        market={"condition_id": cid, "question": f"{cid}?", "expected_payout_usd": 1.0},
    )


def test_sentinel_is_derive_not_a_fixed_sixty() -> None:
    # The call sites pass this module attribute; ``None`` means "derive".
    assert DEFAULT_WAITLIST_CATALYST_LIMIT is None


def test_derived_from_coordinator_slots_horizon_and_basis(monkeypatch) -> None:
    monkeypatch.delenv("POLYMARKET_CATALYST_WAITLIST_LIMIT", raising=False)
    coord = SimpleNamespace(
        max_slots=8,
        queue_horizon_seconds=3600.0,
        mean_latency_seconds=None,  # no sample yet: measured 60 s/market basis
    )
    assert resolve_waitlist_catalyst_limit(coord) == 8 * round(3600.0 / 60.0)  # 480


def test_measured_latency_replaces_the_basis(monkeypatch) -> None:
    monkeypatch.delenv("POLYMARKET_CATALYST_WAITLIST_LIMIT", raising=False)
    coord = SimpleNamespace(
        max_slots=8,
        queue_horizon_seconds=3600.0,
        mean_latency_seconds=120.0,
    )
    assert resolve_waitlist_catalyst_limit(coord) == 8 * 30  # 240


def test_env_override_wins_over_the_derivation(monkeypatch) -> None:
    monkeypatch.setenv("POLYMARKET_CATALYST_WAITLIST_LIMIT", "37")
    assert resolve_waitlist_catalyst_limit() == 37


def test_resolves_from_the_process_slot_budget_without_the_instance(monkeypatch) -> None:
    monkeypatch.delenv("POLYMARKET_CATALYST_WAITLIST_LIMIT", raising=False)
    monkeypatch.delenv("POLYMARKET_CATALYST_SLOTS", raising=False)
    monkeypatch.setenv("POLYMARKET_CATALYST_QUEUE_HORIZON_S", "600")
    monkeypatch.setattr(kkt_cache, "_SLOT_BUDGET_CACHE", (3, "test-budget"))
    assert resolve_waitlist_catalyst_limit() == 3 * round(600.0 / 60.0)  # 30


def test_build_uses_the_derived_budget_and_logs_its_inputs(monkeypatch) -> None:
    from loguru import logger

    monkeypatch.delenv("POLYMARKET_CATALYST_WAITLIST_LIMIT", raising=False)
    coord = SimpleNamespace(max_slots=8, queue_horizon_seconds=3600.0, mean_latency_seconds=None)
    messages: list[str] = []
    sink = logger.add(lambda m: messages.append(str(m)), level="INFO")
    try:
        targets = build_prioritized_catalyst_targets(
            [_slot()], _waitlist(600), coordinator=coord
        )
    finally:
        logger.remove(sink)
    # One active slot first, then the derived 480-market waitlist budget: the
    # universe is not pre-filtered, only the queue depth is capacity-sized.
    assert len(targets) == 1 + 480
    assert targets[0][0] == "0xactive"
    assert any("waitlist limit 480" in m and "8 slot(s)" in m and "3600s horizon" in m for m in messages)


def test_explicit_limit_still_wins() -> None:
    targets = build_prioritized_catalyst_targets([_slot()], _waitlist(50), waitlist_limit=5)
    assert len(targets) == 6
