"""The scanner must hand the solver the whole reward universe, not a prefix.

Invariants pinned here:

* the fetch paginates to cursor exhaustion (no rate-based stop, no pool cap), so
  a universe larger than one page - or larger than the old 3000-pool convenience
  cap - reaches the screen whole, and only the measured fetch-time budget may
  end it early, logging the cursor and the error bound;
* the raw pool list is cached for a measured TTL: scans inside it issue no
  reward-universe request, an expired TTL refreshes inline, and the cached list
  drives the same candidates;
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
    """A pool that survives the screen, so the whole scan pipeline runs.

    Each pool publishes a distinct rate so the ranking is deterministic: equal
    scores would leave the tie order to the audit's completion order.
    """
    market = _expired_market(idx)
    market["question"] = f"Paying pool {idx}"
    market["end_date_iso"] = "2027-06-01T00:00:00Z"
    market["rewards_config"] = [{"rate_per_day": 10.0 + idx}]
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


def test_fetches_to_exhaustion_regardless_of_the_deprecated_cap() -> None:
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
    # Every page was requested: nothing was cut at the deprecated 3000 cap and
    # the feed ended by exhaustion, not by the safety wall.
    assert requested_cursors == [None, "1", "2", "3", "4", "5", "6", "7"]
    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    assert telemetry.reward_pools_fetched == 4000
    assert telemetry.universe_truncated is False


def test_fetches_past_a_zero_rate_page_to_the_positives_after_it() -> None:
    """A mid-universe zero page is not a tail: the paying pools after it count."""
    pools = [
        _expired_market(0),
        _zero_rate_market(1),
        _zero_rate_market(2),
        _expired_market(3),  # pays, and sits *after* the zero page
        _expired_market(4),
    ]
    pages = [[pools[0], pools[1]], [pools[2]], [pools[3], pools[4]]]
    fake_get, requested_cursors = _paged_get(pages)

    with patch("requests.Session.get", side_effect=fake_get):
        find_optimal_lp_markets(bankroll_usd=44.71, limit_output=None)

    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    assert requested_cursors == [None, "1", "2"]
    assert telemetry.reward_pools_fetched == 5
    assert telemetry.universe_truncated is False


def test_fetches_all_pages_of_a_9500_pool_feed_that_ends_at_lte() -> None:
    """The whole 9500-pool fixture is fetched; the feed ends by exhaustion."""
    pools = [_expired_market(i) for i in range(9500)]
    pages = [pools[i : i + 500] for i in range(0, len(pools), 500)]
    fake_get, requested_cursors = _paged_get(pages)

    with patch("requests.Session.get", side_effect=fake_get):
        find_optimal_lp_markets(bankroll_usd=44.71, limit_output=None)

    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    # 19 pages, no truncation: the feed ended by exhaustion, not a time budget.
    assert requested_cursors == [None] + [str(i) for i in range(1, 19)]
    assert telemetry.reward_pools_fetched == 9500
    assert telemetry.universe_truncated is False


def test_fetches_a_20000_pool_feed_to_exhaustion() -> None:
    """A 20000-pool feed is fetched whole: no pool cap, no rate-based stop."""
    pools = [_expired_market(i) for i in range(20_000)]
    pages = [pools[i : i + 500] for i in range(0, len(pools), 500)]
    fake_get, requested_cursors = _paged_get(pages)

    with patch("requests.Session.get", side_effect=fake_get):
        find_optimal_lp_markets(bankroll_usd=44.71, limit_output=None)

    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    # 40 pages, every cursor walked, exhausted at LTE=.
    assert requested_cursors == [None] + [str(i) for i in range(1, 40)]
    assert telemetry.reward_pools_fetched == 20_000
    assert telemetry.universe_truncated is False


def _seed_book_levels(pools: list[dict]) -> None:
    """Warm the book-level cache so the flow pass can price every candidate."""
    with scanner_state._CACHE_LOCK:
        now = time.time()
        for market in pools:
            for token in market["tokens"]:
                scanner_state._BOOK_LEVELS_CACHE[token["token_id"]] = (
                    now,
                    ([(0.49, 500.0), (0.48, 500.0)], [(0.51, 500.0), (0.52, 500.0)]),
                )


def _run_paying_scans(
    pools: list[dict],
    *,
    scans: int = 1,
    between=None,
    dataapi_cls=None,
    **scan_kwargs,
) -> tuple[list[list[dict]], list[str | None], list[str]]:
    """Run ``scans`` full scans over ``pools`` with the venue and DataAPI stubbed.

    The candidate-level 5 s cache is cleared between scans so each one really
    re-audits its books/trades; only the universe cache is left in place.
    ``between`` runs after each scan but the last (used to age the TTL).
    """
    fake_get, requested_cursors = _paged_get([pools])
    _seed_book_levels(pools)
    trade_calls: list[str] = []

    class _RecordingDataAPI:
        def __init__(self, **_kwargs):
            self.session = MagicMock()

        def trades(self, **kwargs):
            trade_calls.append(str(kwargs.get("condition")))
            return []

    summary = {
        "conservative_net_daily": 1.25,
        "fill_risk_daily": 0.5,
        "fees_daily": 0.0,
        "reward_daily": 1.75,
        "k_ticks": 1,
        "fills_per_day": 3.0,
    }
    results: list[list[dict]] = []
    with (
        patch("requests.Session.get", side_effect=fake_get),
        patch("polymarketbot.strategy.reward.scanner.lp_screen.get_real_l2_score") as mock_l2,
        patch("polymarketbot.strategy.reward.scanner.lp_screen._maker_fee_usd", return_value=0.0),
        patch(
            "polymarketbot.live.store.query_sponsorship_cohort_markouts",
            return_value={},
        ),
        patch("polymarketbot.dataapi.DataAPIClient", dataapi_cls or _RecordingDataAPI),
        patch(
            "polymarketbot.strategy.sizing.live_microstructure_summary",
            return_value=summary,
        ),
    ):
        mock_l2.return_value = (500.0, 1000.0, 0.50)
        for scan_index in range(scans):
            if scan_index:
                with scanner_state._CACHE_LOCK:
                    scanner_state._SCANNER_CACHE.clear()
                if between is not None:
                    between()
            scan_kwargs.setdefault("trades_budget_s", None)
            results.append(
                find_optimal_lp_markets(
                    bankroll_usd=100_000.0,
                    limit_output=None,
                    use_live_microstructure=True,
                    **scan_kwargs,
                )
            )
    return results, requested_cursors, trade_calls


def test_second_scan_within_the_ttl_does_not_refetch_and_keeps_candidates() -> None:
    """The cached pool list drives the same candidates without a new fetch."""
    pools = [_paying_market(i) for i in range(5)]
    results, requested_cursors, _trade_calls = _run_paying_scans(pools, scans=2)

    first, second = results
    assert [c["condition_id"] for c in first] == [c["condition_id"] for c in second]
    assert len(first) == len(pools)
    # One page fetched once; the second scan reused the cached universe.
    assert requested_cursors == [None]
    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    assert telemetry.last_stage_durations_s["fetch"] < 0.05


def test_ttl_expiry_refreshes_the_universe_inline() -> None:
    """Past the universe TTL the scan re-fetches the pool list inline."""

    def _expire() -> None:
        with scanner_state._CACHE_LOCK:
            key = next(iter(scanner_state._UNIVERSE_CACHE))
            _timestamp, payload = scanner_state._UNIVERSE_CACHE[key]
            scanner_state._UNIVERSE_CACHE[key] = (
                time.time() - (scanner_state.UNIVERSE_CACHE_TTL_SECONDS + 1.0),
                payload,
            )

    pools = [_paying_market(i) for i in range(5)]
    results, requested_cursors, _trade_calls = _run_paying_scans(
        pools, scans=2, between=_expire
    )

    assert requested_cursors == [None, None]
    assert [c["condition_id"] for c in results[0]] == [
        c["condition_id"] for c in results[1]
    ]


def test_large_universe_stage_budget_keeps_every_pool_and_logs_stages() -> None:
    """600 paying pools: the trade window is budgeted, no candidate is dropped."""
    pools = [_paying_market(i) for i in range(600)]
    trade_calls: list[str] = []

    class _SlowDataAPI:
        def __init__(self, **_kwargs):
            self.session = MagicMock()

        def trades(self, **kwargs):
            trade_calls.append(str(kwargs.get("condition")))
            time.sleep(0.02)
            return []

    results, _cursors, _calls = _run_paying_scans(
        pools, dataapi_cls=_SlowDataAPI, trades_budget_s=0.2
    )
    ranked = results[0]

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
        resp.json.return_value = {"data": pages[index], "next_cursor": str(index + 1)}
        return resp

    with patch("requests.Session.get", side_effect=fake_get):
        find_optimal_lp_markets(bankroll_usd=44.71, limit_output=None, fetch_budget_s=0.0)
        first_requests = list(requested_cursors)
        # The measured prefix is cached: the next scan inside the TTL does not
        # pay for another partial fetch, it reuses and re-states it.
        with scanner_state._CACHE_LOCK:
            scanner_state._SCANNER_CACHE.clear()
        find_optimal_lp_markets(bankroll_usd=44.71, limit_output=None, fetch_budget_s=0.0)

    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    assert first_requests == [None]
    assert requested_cursors == first_requests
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
