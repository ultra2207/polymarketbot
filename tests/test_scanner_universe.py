"""The scanner must hand the solver the whole reward universe, not a prefix.

Two invariants are pinned here:

* the fetch paginates to cursor exhaustion, so a universe larger than one page
  (or larger than the old 3000-pool convenience cap) reaches the screen whole,
  and telemetry states the size that reached the solver;
* a candidate whose measured net is negative at the bankroll quote is still
  published to the allocator, which prices it at its own marginal size instead
  of the scan erasing it.
"""

from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from polymarketbot.strategy.reward.scanner import (
    find_optimal_lp_markets,
    reset_scanner_telemetry,
)
from polymarketbot.strategy.reward.scanner import state as scanner_state


@pytest.fixture(autouse=True)
def _isolated_scanner_caches():
    reset_scanner_telemetry()
    with scanner_state._CACHE_LOCK:
        scanner_state._SPREAD_CACHE.clear()
        scanner_state._BOOK_LEVELS_CACHE.clear()
    yield
    reset_scanner_telemetry()
    with scanner_state._CACHE_LOCK:
        scanner_state._SPREAD_CACHE.clear()
        scanner_state._BOOK_LEVELS_CACHE.clear()


def _token(seed: int, outcome: str) -> str:
    return f"{seed}{'1' if outcome == 'YES' else '2'}".ljust(60, "0")


def _expired_market(idx: int) -> dict:
    """A pool that the screen refuses on expiry, so no L2 audit is triggered."""
    return {
        "condition_id": f"0xpool{idx}",
        "question": f"Expired pool {idx}",
        "rewards_config": [{"rate_per_day": 10.0}],
        "rewards_max_spread": 4.5,
        "rewards_min_size": 20.0,
        "end_date_iso": "2020-01-01T00:00:00Z",
        "tokens": [
            {"token_id": _token(idx, "YES"), "outcome": "YES", "price": 0.50},
            {"token_id": _token(idx, "NO"), "outcome": "NO", "price": 0.50},
        ],
    }


def test_paginates_past_the_old_3000_cap_and_fetches_all_4000_pools() -> None:
    """4000 pools, 500 per page: eight pages, every pool fetched."""
    pools = [_expired_market(i) for i in range(4000)]
    pages = [pools[i : i + 500] for i in range(0, len(pools), 500)]
    requested_cursors: list[str | None] = []

    def fake_get(url, params=None, timeout=10):
        params = params or {}
        if "rewards/markets/current" in str(url):
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"data": [], "next_cursor": "LTE="}
            return resp
        cursor = params.get("next_cursor")
        requested_cursors.append(cursor)
        index = 0 if cursor is None else int(cursor)
        resp = MagicMock()
        resp.status_code = 200
        nxt = str(index + 1) if index + 1 < len(pages) else "LTE="
        resp.json.return_value = {"data": pages[index], "next_cursor": nxt}
        return resp

    with patch("requests.Session.get", side_effect=fake_get):
        ranked = find_optimal_lp_markets(
            bankroll_usd=44.71,
            max_candidates=3000,
            limit_output=None,
        )

    assert ranked == []
    # Every page was requested: nothing was cut at the deprecated 3000 cap.
    assert len(requested_cursors) == 8
    assert requested_cursors == [None, "1", "2", "3", "4", "5", "6", "7"]
    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    assert telemetry.reward_pools_fetched == 4000
    assert telemetry.universe_truncated is False


def test_universe_incomplete_is_published_when_the_fetch_budget_expires() -> None:
    """A caller-chosen time budget may stop early, but never silently."""
    pools = [_expired_market(i) for i in range(1500)]
    pages = [pools[i : i + 500] for i in range(0, len(pools), 500)]

    def fake_get(url, params=None, timeout=10):
        params = params or {}
        if "rewards/markets/current" in str(url):
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"data": [], "next_cursor": "LTE="}
            return resp
        cursor = params.get("next_cursor")
        index = 0 if cursor is None else int(cursor)
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"data": pages[index], "next_cursor": str(index + 1)}
        return resp

    with patch("requests.Session.get", side_effect=fake_get):
        find_optimal_lp_markets(bankroll_usd=44.71, limit_output=None, fetch_budget_s=0.0)

    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    assert telemetry.reward_pools_fetched == 500
    assert telemetry.universe_truncated is True


def test_negative_net_candidate_reaches_the_allocator() -> None:
    """A measured negative net is published, not used to erase the market."""
    yes_token = _token(7, "YES")
    no_token = _token(7, "NO")
    market = {
        "condition_id": "0xnegative",
        "question": "Negative net pool",
        "rewards_config": [{"rate_per_day": 100.0}],
        "rewards_max_spread": 4.5,
        "rewards_min_size": 20.0,
        "end_date_iso": "2027-06-01T00:00:00Z",
        "tokens": [
            {"token_id": yes_token, "outcome": "YES", "price": 0.50},
            {"token_id": no_token, "outcome": "NO", "price": 0.50},
        ],
    }
    with scanner_state._CACHE_LOCK:
        now = time.time()
        scanner_state._BOOK_LEVELS_CACHE[yes_token] = (
            now,
            ([(0.49, 500.0), (0.48, 500.0)], [(0.51, 500.0), (0.52, 500.0)]),
        )
        scanner_state._BOOK_LEVELS_CACHE[no_token] = (
            now,
            ([(0.49, 500.0), (0.48, 500.0)], [(0.51, 500.0), (0.52, 500.0)]),
        )

    class _StubDataAPI:
        def __init__(self, **_kwargs):
            self.session = MagicMock()

        def trades(self, **_kwargs):
            return []

    negative_summary = {
        "conservative_net_daily": -12.5,
        "fill_risk_daily": 14.0,
        "fees_daily": 0.0,
        "reward_daily": 1.5,
        "k_ticks": 1,
        "fills_per_day": 3.0,
    }

    with (
        patch("requests.Session.get", side_effect=lambda url, params=None, timeout=10: _resp(url, market)),
        patch("polymarketbot.strategy.reward.scanner.lp_screen.get_real_l2_score") as mock_l2,
        patch("polymarketbot.strategy.reward.scanner.lp_screen._maker_fee_usd", return_value=0.0),
        patch(
            "polymarketbot.live.store.query_sponsorship_cohort_markouts",
            return_value={},
        ),
        patch("polymarketbot.dataapi.DataAPIClient", _StubDataAPI),
        patch(
            "polymarketbot.strategy.sizing.live_microstructure_summary",
            return_value=negative_summary,
        ),
    ):
        mock_l2.return_value = (500.0, 1000.0, 0.50)
        ranked = find_optimal_lp_markets(
            bankroll_usd=100_000.0,
            limit_output=None,
            require_positive_net=True,
            use_live_microstructure=True,
        )

    assert len(ranked) == 1
    cand = ranked[0]
    assert cand["condition_id"] == "0xnegative"
    assert cand["conservative_net_daily"] < 0.0
    assert "risk_adjusted_score" in cand


def _resp(url, market: dict) -> MagicMock:
    resp = MagicMock()
    resp.status_code = 200
    if "tick-size" in str(url):
        resp.json.return_value = {"minimum_tick_size": "0.01"}
    else:
        resp.json.return_value = {"data": [market], "next_cursor": "LTE="}
    return resp
