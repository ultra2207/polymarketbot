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

import inspect
import json
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests

from polymarketbot.strategy.reward.scanner import (
    find_optimal_lp_markets,
    reset_scanner_telemetry,
)
from polymarketbot.strategy.reward.scanner import lp_screen as lp_screen_module
from polymarketbot.strategy.reward.scanner import state as scanner_state


@pytest.fixture(autouse=True)
def _isolated_scanner_caches(tmp_path, monkeypatch):
    # Never touch the repo's real census file from a test.
    monkeypatch.setattr(
        scanner_state, "UNIVERSE_CACHE_PATH", tmp_path / "reward_universe_cache.json"
    )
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


def _response(payload: dict) -> requests.Response:
    """A real ``requests.Response`` so the scan treats it as a venue measurement.

    The universe is only persisted when the session returned real HTTP objects,
    so a fake that returns a ``MagicMock`` would exercise the offline path
    instead of the one a live scan takes.
    """
    resp = requests.Response()
    resp.status_code = 200
    resp._content = json.dumps(payload).encode()
    return resp


def _paged_get(pages: list[list[dict]]):
    """A ``Session.get`` fake serving ``pages`` by cursor index."""
    requested_cursors: list[str | None] = []

    def fake_get(url, params=None, timeout=10):
        params = params or {}
        if "rewards/markets/current" in str(url):
            return _response({"data": [], "next_cursor": "LTE="})
        if "tick-size" in str(url):
            return _response({"minimum_tick_size": "0.01"})
        cursor = params.get("next_cursor")
        requested_cursors.append(cursor)
        index = 0 if cursor is None else int(cursor)
        nxt = "LTE=" if index + 1 >= len(pages) else str(index + 1)
        return _response({"data": pages[index], "next_cursor": nxt})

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


def _write_disk_universe(
    pools: list[dict], *, fetched_at: float | None = None
) -> bool:
    return lp_screen_module._write_universe_disk(
        fetched_at=time.time() if fetched_at is None else fetched_at,
        pages=1,
        fetch_s=0.42,
        truncation=None,
        markets=pools,
    )


class _RecordingLogger:
    """A stand-in for the module logger that records severity and message."""

    def __init__(self) -> None:
        self.lines: list[tuple[str, str]] = []

    def _record(self, level: str, message, *args, **kwargs) -> None:
        self.lines.append((level, str(message)))

    def info(self, message, *args, **kwargs) -> None:
        self._record("info", message)

    def warning(self, message, *args, **kwargs) -> None:
        self._record("warning", message)

    def error(self, message, *args, **kwargs) -> None:
        self._record("error", message)

    def debug(self, message, *args, **kwargs) -> None:
        self._record("debug", message)


def test_failed_census_write_logs_the_path_and_keeps_the_old_census(monkeypatch) -> None:
    """A failing replace is an ERROR and leaves the previous census intact."""
    old = [_paying_market(0)]
    assert _write_disk_universe(old, fetched_at=1_000.0)
    path = scanner_state.UNIVERSE_CACHE_PATH
    before = path.read_bytes()

    original_replace = Path.replace

    def _boom(self, target):
        if str(self).endswith(".tmp"):
            raise OSError("no space left on device")
        return original_replace(self, target)

    recorder = _RecordingLogger()
    monkeypatch.setattr(lp_screen_module, "logger", recorder)
    monkeypatch.setattr(Path, "replace", _boom)

    persisted = _write_disk_universe([_paying_market(1)], fetched_at=2_000.0)

    assert persisted is False
    assert path.read_bytes() == before
    assert not path.with_suffix(path.suffix + ".tmp").exists()
    errors = [msg for level, msg in recorder.lines if level == "error"]
    assert len(errors) == 1
    assert "[SCANNER UNIVERSE NOT PERSISTED]" in errors[0]
    assert "no space left on device" in errors[0]
    assert str(path.resolve()) in errors[0]
    assert "bytes=" in errors[0]
    assert not any("[SCANNER UNIVERSE PERSISTED]" in msg for _lvl, msg in recorder.lines)


def test_census_write_reads_back_the_same_fetched_at_and_pools() -> None:
    """A successful write is verified by reading its own header back."""
    pools = [_paying_market(i) for i in range(4)]
    assert _write_disk_universe(pools, fetched_at=1_234_567.5)

    payload = json.loads(
        scanner_state.UNIVERSE_CACHE_PATH.read_text(encoding="utf-8")
    )
    assert payload["fetched_at"] == 1_234_567.5
    assert payload["pools"] == len(pools)
    assert len(payload["rows"]) == len(pools)


def test_census_read_back_mismatch_is_reported(monkeypatch) -> None:
    """A file whose header does not match what was written is refused loudly."""
    original_write_text = Path.write_text

    def _tampered(self, data, encoding=None, errors=None):
        payload = json.loads(data)
        payload["pools"] = int(payload["pools"]) + 1
        return original_write_text(self, json.dumps(payload), encoding=encoding)

    recorder = _RecordingLogger()
    monkeypatch.setattr(lp_screen_module, "logger", recorder)
    monkeypatch.setattr(Path, "write_text", _tampered)

    persisted = _write_disk_universe([_paying_market(0)], fetched_at=5.0)

    assert persisted is False
    errors = [msg for level, msg in recorder.lines if level == "error"]
    assert len(errors) == 1
    assert "read-back" in errors[0]
    assert "[SCANNER UNIVERSE NOT PERSISTED]" in errors[0]


def _expire_universe_caches() -> None:
    """Age both the in-process and the disk census past their TTLs."""
    with scanner_state._CACHE_LOCK:
        for key in list(scanner_state._UNIVERSE_CACHE):
            _timestamp, payload = scanner_state._UNIVERSE_CACHE[key]
            scanner_state._UNIVERSE_CACHE[key] = (
                time.time() - (scanner_state.UNIVERSE_CACHE_TTL_SECONDS + 1.0),
                payload,
            )
    path = scanner_state.UNIVERSE_CACHE_PATH
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["fetched_at"] = time.time() - (scanner_state.UNIVERSE_DISK_TTL_SECONDS + 1.0)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_universe_disk_round_trip() -> None:
    """The persisted rows carry the fetch bookkeeping and the screen's fields."""
    market = _paying_market(0)
    market["event_id"] = "0xevent"
    market["rewards_config"] = [{"rate_per_day": 12.5}, {"rate_per_day": 2.5}]
    _write_disk_universe([market])

    raw = json.loads(scanner_state.UNIVERSE_CACHE_PATH.read_text(encoding="utf-8"))
    assert raw["pools"] == 1
    assert raw["cursor"] is None
    assert raw["truncation"] is None
    row = raw["rows"][0]
    assert row["condition_id"] == "0xpool0"
    assert row["rate_per_day"] == 15.0
    assert row["min_size"] == 20.0
    assert row["max_spread"] == 4.5
    assert row["event_id"] == "0xevent"

    loaded = lp_screen_module._read_universe_disk()
    assert loaded is not None
    assert loaded["pages"] == 1
    assert loaded["fetch_s"] == 0.42
    assert loaded["truncation"] is None
    rebuilt = loaded["markets"][0]
    assert rebuilt["condition_id"] == "0xpool0"
    assert rebuilt["rewards_config"] == [{"rate_per_day": 15.0}]
    assert rebuilt["rewards_min_size"] == 20.0
    assert rebuilt["rewards_max_spread"] == 4.5
    assert rebuilt["event_id"] == "0xevent"
    assert [t["token_id"] for t in rebuilt["tokens"]] == [
        t["token_id"] for t in market["tokens"]
    ]


def test_fresh_disk_cache_avoids_the_universe_fetch() -> None:
    """A census written within the disk TTL serves the scan with no fetch."""
    pools = [_paying_market(i) for i in range(5)]
    _write_disk_universe(pools)

    results, requested_cursors, _trade_calls = _run_paying_scans(pools, scans=1)

    assert len(results[0]) == len(pools)
    assert requested_cursors == []


def test_stale_disk_cache_fetches_and_rewrites() -> None:
    """A census older than the disk TTL is refreshed and persisted again."""
    pools = [_paying_market(i) for i in range(5)]
    _write_disk_universe(
        pools, fetched_at=time.time() - (scanner_state.UNIVERSE_DISK_TTL_SECONDS + 1.0)
    )

    results, requested_cursors, _trade_calls = _run_paying_scans(pools, scans=1)

    assert len(results[0]) == len(pools)
    assert requested_cursors == [None]
    raw = json.loads(scanner_state.UNIVERSE_CACHE_PATH.read_text(encoding="utf-8"))
    assert raw["pools"] == len(pools)
    assert time.time() - float(raw["fetched_at"]) < 60.0


def test_scan_serves_the_disk_census_when_the_in_process_copy_expires() -> None:
    """In-process expiry falls through to the fresh disk census, not a fetch."""
    pools = [_paying_market(i) for i in range(5)]

    def _expire_in_process() -> None:
        with scanner_state._CACHE_LOCK:
            scanner_state._UNIVERSE_CACHE.clear()

    results, requested_cursors, _trade_calls = _run_paying_scans(
        pools, scans=2, between=_expire_in_process
    )

    assert requested_cursors == [None]
    assert [c["condition_id"] for c in results[0]] == [
        c["condition_id"] for c in results[1]
    ]


def test_ttl_expiry_of_both_caches_refreshes_inline() -> None:
    """When both the in-process and disk censuses expire the scan re-fetches."""
    pools = [_paying_market(i) for i in range(5)]
    results, requested_cursors, _trade_calls = _run_paying_scans(
        pools, scans=2, between=_expire_universe_caches
    )

    assert requested_cursors == [None, None]
    assert [c["condition_id"] for c in results[0]] == [
        c["condition_id"] for c in results[1]
    ]


def test_deep_fetch_budget_is_six_hundred_seconds_by_default() -> None:
    """The exhaustion run is budgeted at a measured 600 s, not opt-in."""
    default = inspect.signature(find_optimal_lp_markets).parameters[
        "fetch_budget_s"
    ].default
    assert default == 600.0
    assert lp_screen_module._FETCH_TIME_BUDGET_S == 600.0


def test_fetches_a_62500_pool_feed_and_persists_the_census() -> None:
    """A 62,500-pool feed is fetched whole and written to the disk census."""
    page_size = 500
    total_pages = 125
    requested_cursors: list[str | None] = []

    def fake_get(url, params=None, timeout=10):
        params = params or {}
        if "rewards/markets/current" in str(url):
            return _response({"data": [], "next_cursor": "LTE="})
        cursor = params.get("next_cursor")
        requested_cursors.append(cursor)
        index = 0 if cursor is None else int(cursor)
        first = index * page_size
        page = [_expired_market(first + i) for i in range(page_size)]
        nxt = "LTE=" if index + 1 >= total_pages else str(index + 1)
        return _response({"data": page, "next_cursor": nxt})

    written: list[dict] = []

    def _capture(**kwargs):
        written.append(kwargs)

    with (
        patch("requests.Session.get", side_effect=fake_get),
        patch.object(lp_screen_module, "_write_universe_disk", side_effect=_capture),
    ):
        find_optimal_lp_markets(bankroll_usd=44.71, limit_output=None)

    telemetry = scanner_state.GLOBAL_SCANNER_TELEMETRY
    assert requested_cursors == [None] + [str(i) for i in range(1, total_pages)]
    assert telemetry.reward_pools_fetched == 62_500
    assert telemetry.universe_truncated is False
    assert len(written) == 1
    assert len(written[0]["markets"]) == 62_500
    assert written[0]["truncation"] is None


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
            return _response({"data": [], "next_cursor": "LTE="})
        cursor = params.get("next_cursor")
        requested_cursors.append(cursor)
        index = 0 if cursor is None else int(cursor)
        return _response({"data": pages[index], "next_cursor": str(index + 1)})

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

    # The persisted census states what stopped it and where: the error bound is
    # carried with the prefix instead of being lost with the process.
    raw = json.loads(scanner_state.UNIVERSE_CACHE_PATH.read_text(encoding="utf-8"))
    assert raw["pools"] == 500
    assert raw["truncation"][0] == "fetch_budget"
    assert raw["cursor"] == raw["truncation"][1]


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
