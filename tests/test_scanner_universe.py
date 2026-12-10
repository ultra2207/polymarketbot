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


def _paying_market(idx: int) -> dict:
    """A pool that survives the screen, so the whole scan pipeline runs."""
    market = _expired_market(idx)
    market["question"] = f"Paying pool {idx}"
    market["end_date_iso"] = "2027-06-01T00:00:00Z"
    return market


def _zero_rate_market(idx: int) -> dict:
    """A pool whose page publishes no positive reward rate (field absent too)."""
    return {
        "condition_id": f"0xdead{idx}",
        "question": f"Unpaid pool {idx}",
        "rewards_max_spread": 4.5,
        "rewards_min_size": 20.0,
        "end_date_iso": "2027-06-01T00:00:00Z",
        "tokens": [
            {"token_id": _token(idx, "YES"), "outcome": "YES", "price": 0.50},
            {"token_id": _token(idx, "NO"), "outcome": "NO", "price": 0.50},
        ],
    }


def _paged_get(pages: list[list[dict]]):
    """A ``Session.get`` fake serving ``pages`` by cursor index."""
    requested_cursors: list[str | None] = []

    def fake_get(url, params=None, timeout=10):
        params = params or {}
        resp = MagicMock()
        resp.status_code = 200
        if "rewards/markets/current" in str(url):
            resp.json.return_value = {"data": [], "next_cursor": "LTE="}
            return resp
        if "tick-size" in str(url):
            resp.json.return_value = {"minimum_tick_size": "0.01"}
            return resp
        cursor = params.get("next_cursor")
        requested_cursors.append(cursor)
        index = 0 if cursor is None else int(cursor)
        nxt = "LTE=" if index + 1 >= len(pages) else str(index + 1)
        resp.json.return_value = {"data": pages[index], "next_cursor": nxt}
        return resp

    return fake_get, requested_cursors


def test_safety_bound_hands_every_paying_pool_within_it_to_the_solver() -> None:
    """4000 paying pools, 500 per page: eight pages, every pool fetched."""
    pools = [_expired_market(i) for i in range(4000)]
    pages = [pools[i : i + 500] for i in range(0, len(pools), 500)]
    fake_get, requested_cursors = _paged_get(pages)

    with patch("requests.Session.get", side_effect=fake_get):
        ranked = find_optimal_lp_markets(
            bankroll_usd=44.71,
            max_candidates=3000,
            limit_output=None,
        )

    assert ranked == []
    # Every page inside the safety bound was requested: nothing was cut at the
    # deprecated 3000 cap and the feed ended by exhaustion, not by the bound.
    assert requested_cursors == [None, "1", "2", "3", "4", "5", "6", "7"]
    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    assert telemetry.reward_pools_fetched == 4000
    assert telemetry.universe_truncated is False


def test_stops_at_the_first_page_that_pays_nothing_in_a_9500_pool_feed() -> None:
    """9500 published pools, but the tail pays nothing: the scan stops there."""
    paying = [_expired_market(i) for i in range(3500)]
    unpaid = [_zero_rate_market(i) for i in range(3500, 9500)]
    pools = paying + unpaid
    pages = [pools[i : i + 500] for i in range(0, len(pools), 500)]
    fake_get, requested_cursors = _paged_get(pages)

    with patch("requests.Session.get", side_effect=fake_get):
        find_optimal_lp_markets(bankroll_usd=44.71, limit_output=None)

    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    # Seven paying pages were fetched; page eight (cursor "7") is the stop and
    # its rows were not appended.
    assert requested_cursors == [None, "1", "2", "3", "4", "5", "6", "7"]
    assert telemetry.reward_pools_fetched == 3500
    assert telemetry.universe_truncated is False


def test_safety_bound_bounds_a_9500_pool_feed_that_all_claims_to_pay() -> None:
    """A feed claiming a positive rate on every row stops at the 4000-pool wall."""
    pools = [_expired_market(i) for i in range(9500)]
    pages = [pools[i : i + 500] for i in range(0, len(pools), 500)]
    fake_get, requested_cursors = _paged_get(pages)

    with patch("requests.Session.get", side_effect=fake_get):
        find_optimal_lp_markets(bankroll_usd=44.71, limit_output=None)

    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    # Eight pages = 4000 pools, including the pool at rank 3500; the tail still
    # claims a rate, so the scan publishes itself as a truncated prefix.
    assert requested_cursors == [None, "1", "2", "3", "4", "5", "6", "7"]
    assert telemetry.reward_pools_fetched == 4000
    assert telemetry.universe_truncated is True


def test_large_universe_stage_budget_keeps_every_pool_and_logs_stages() -> None:
    """600 paying pools: the trade window is budgeted, no candidate is dropped."""
    pools = [_paying_market(i) for i in range(600)]
    pages = [pools]
    fake_get, _cursors = _paged_get(pages)

    with scanner_state._CACHE_LOCK:
        now = time.time()
        for market in pools:
            for token in market["tokens"]:
                scanner_state._BOOK_LEVELS_CACHE[token["token_id"]] = (
                    now,
                    ([(0.49, 500.0), (0.48, 500.0)], [(0.51, 500.0), (0.52, 500.0)]),
                )

    trade_calls: list[str] = []

    class _SlowDataAPI:
        def __init__(self, **_kwargs):
            self.session = MagicMock()

        def trades(self, **kwargs):
            trade_calls.append(str(kwargs.get("condition")))
            time.sleep(0.02)
            return []

    summary = {
        "conservative_net_daily": 1.25,
        "fill_risk_daily": 0.5,
        "fees_daily": 0.0,
        "reward_daily": 1.75,
        "k_ticks": 1,
        "fills_per_day": 3.0,
    }

    with (
        patch("requests.Session.get", side_effect=fake_get),
        patch("polymarketbot.strategy.reward.scanner.lp_screen.get_real_l2_score") as mock_l2,
        patch("polymarketbot.strategy.reward.scanner.lp_screen._maker_fee_usd", return_value=0.0),
        patch(
            "polymarketbot.live.store.query_sponsorship_cohort_markouts",
            return_value={},
        ),
        patch("polymarketbot.dataapi.DataAPIClient", _SlowDataAPI),
        patch(
            "polymarketbot.strategy.sizing.live_microstructure_summary",
            return_value=summary,
        ),
    ):
        mock_l2.return_value = (500.0, 1000.0, 0.50)
        ranked = find_optimal_lp_markets(
            bankroll_usd=100_000.0,
            limit_output=None,
            use_live_microstructure=True,
            trades_budget_s=0.2,
        )

    # The bound is on the trade window, not on the universe: all 600 pools that
    # survived the screen reach the solver, and the ones the budget did not
    # reach are published as unmeasured instead of being dropped.
    assert len(ranked) == 600
    unmeasured = sum(1 for cand in ranked if cand.get("trades_unmeasured"))
    assert unmeasured > 0
    assert len(trade_calls) < len(ranked)

    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    stages = telemetry.last_stage_durations_s
    for stage in ("fetch", "sponsor", "screen", "books", "ticks", "audit", "trades", "rank"):
        assert stage in stages, stage
    assert stages["trades"] < 5.0  # bounded by trades_budget_s, not by 600 requests
    assert telemetry.last_scan_duration_s > 0.0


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
