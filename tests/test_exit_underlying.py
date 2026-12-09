"""Tests for the bucket-A underlying parser, vol estimator and enrichment."""

from __future__ import annotations

import math

import pytest

from polymarketbot.strategy.reward.exit_model.kernel import classify_payoff
from polymarketbot.strategy.reward.exit_model.underlying import (
    HOURS_PER_YEAR,
    annualized_volatility,
    hourly_log_returns,
    parse_underlying_target,
    realized_hourly_variance,
    snapshot_from_klines,
    snapshot_from_yahoo_chart,
    yahoo_chart_series,
)

BASE_MS = 1_700_000_000_000
HOUR_MS = 3_600_000


def _klines(closes: list[float], *, start_ms: int = BASE_MS) -> list[list]:
    """Binance-shaped 1h candles whose closes follow ``closes``."""
    candles: list[list] = []
    for index, close in enumerate(closes):
        open_ms = start_ms + index * HOUR_MS
        close_ms = open_ms + HOUR_MS - 1
        candles.append(
            [open_ms, close, close, close, close, 1.0, close_ms, 0, 0, 0, 0, 0]
        )
    return candles


def _alternating_closes(count: int, step: float = 0.01, start: float = 100.0) -> list[float]:
    closes = [start]
    for index in range(count):
        direction = 1.0 if index % 2 == 0 else -1.0
        closes.append(closes[-1] * math.exp(direction * step))
    return closes


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("question", "tags", "symbol", "strike", "direction"),
    [
        ("Will Bitcoin be above $100,000 on December 31, 2027?", (), "BTC", 100_000.0, "above"),
        ("Will BTC be above $100k on 2027-01-01?", (), "BTC", 100_000.0, "above"),
        ("Will ETH close above $4,000 by Friday?", (), "ETH", 4_000.0, "above"),
        ("Will the price of Solana be at least $250?", (), "SOL", 250.0, "above"),
        ("Will DOGE dip below $0.25?", (), "DOGE", 0.25, "below"),
        ("Will XRP be at most 2.50?", (), "XRP", 2.5, "below"),
        ("Will BTC be $100k or higher?", (), "BTC", 100_000.0, "above"),
        ("Will it close above $4,000?", ("crypto", "bitcoin"), "BTC", 4_000.0, "above"),
    ],
)
def test_parse_single_strike_digital(question, tags, symbol, strike, direction):
    target = parse_underlying_target(question=question, tags=tags)
    assert target is not None
    assert target.symbol == symbol
    assert target.binance_symbol == f"{symbol}USDT"
    assert target.direction == direction
    assert target.strike == pytest.approx(strike)
    assert target.single_strike is True


def test_parse_between_range_keeps_bounds_and_no_single_strike():
    target = parse_underlying_target(
        question="Will BTC be between $3k and $3.5k on Friday?"
    )
    assert target is not None
    assert target.direction == "between"
    assert target.strike is None
    assert target.single_strike is False
    assert target.strike_low == pytest.approx(3_000.0)
    assert target.strike_high == pytest.approx(3_500.0)


def test_parse_between_range_without_dollar_prefix():
    target = parse_underlying_target(
        question="Will BTC be between 3k and 3.5k on Friday?"
    )
    assert target is not None
    assert (target.strike_low, target.strike_high) == (3_000.0, 3_500.0)
    assert target.single_strike is False


def test_parse_metadata_symbol_and_strike():
    target = parse_underlying_target(
        question="Will it close above 4,000?",
        metadata={"underlying": "ETH", "strike": 4_000},
    )
    assert target is not None
    assert (target.symbol, target.strike, target.direction) == ("ETH", 4_000.0, "above")
    pair = parse_underlying_target(
        question="Will it close above 4,000?",
        metadata={"underlying": "ETHUSDT"},
    )
    assert pair is not None and pair.symbol == "ETH"


@pytest.mark.parametrize(
    (
        "question",
        "symbol",
        "feed_symbol",
        "provider",
        "asset_class",
        "strike",
        "direction",
    ),
    [
        ("Will the S&P 500 close above 6,000?", "SPX", "^GSPC", "yahoo", "index", 6_000.0, "above"),
        ("Will Nasdaq 100 hit 20,000?", "NDX", "^NDX", "yahoo", "index", 20_000.0, "above"),
        ("Will the Dow be above 45,000?", "DJI", "^DJI", "yahoo", "index", 45_000.0, "above"),
        ("Will Russell 2000 finish above 2,500?", "RUT", "^RUT", "yahoo", "index", 2_500.0, "above"),
        ("Will SPY close below 550?", "SPY", "SPY", "yahoo", "index", 550.0, "below"),
        ("Will NVDA hit $200?", "NVDA", "NVDA", "yahoo", "stock", 200.0, "above"),
        ("Will Apple close above $250?", "AAPL", "AAPL", "yahoo", "stock", 250.0, "above"),
        ("Will EUR/USD be above 1.10?", "EURUSD", "EURUSD=X", "yahoo", "fx", 1.1, "above"),
        ("Will USD/JPY dip below 150?", "USDJPY", "JPY=X", "yahoo", "fx", 150.0, "below"),
        ("Will gold be over $3,000 at year end?", "XAU", "GC=F", "yahoo", "commodity", 3_000.0, "above"),
        ("Will WTI crude settle above $80?", "WTI", "CL=F", "yahoo", "commodity", 80.0, "above"),
        ("Will copper be below $4.50?", "COPPER", "HG=F", "yahoo", "commodity", 4.5, "below"),
        ("Will natural gas trade above $3?", "NG", "NG=F", "yahoo", "commodity", 3.0, "above"),
        ("Will Bitcoin be above $100,000?", "BTC", "BTCUSDT", "binance", "crypto", 100_000.0, "above"),
    ],
)
def test_parse_price_targets_across_asset_classes(
    question, symbol, feed_symbol, provider, asset_class, strike, direction
):
    target = parse_underlying_target(question=question)
    assert target is not None
    assert target.symbol == symbol
    assert target.feed_symbol == feed_symbol
    assert target.provider == provider
    assert target.asset_class == asset_class
    assert target.direction == direction
    assert target.strike == pytest.approx(strike)
    assert target.single_strike is True


@pytest.mark.parametrize(
    ("metadata", "symbol", "feed_symbol"),
    [
        ({"underlying": "^GSPC"}, "SPX", "^GSPC"),
        ({"symbol": "GC=F"}, "XAU", "GC=F"),
        ({"ticker": "EURUSD=X"}, "EURUSD", "EURUSD=X"),
        ({"asset": "SPY"}, "SPY", "SPY"),
        ({"underlying_symbol": "BTC-USD"}, "BTC", "BTCUSDT"),
    ],
)
def test_metadata_symbol_mapping(metadata, symbol, feed_symbol):
    target = parse_underlying_target(
        question="Will it close above 100?",
        metadata=metadata,
    )
    assert target is not None
    assert (target.symbol, target.feed_symbol) == (symbol, feed_symbol)


@pytest.mark.parametrize(
    "question",
    [
        "Will CPI be above 3.2%?",
        "Will GDP growth come in above 2%?",
        "Will nonfarm payrolls come in above 200k?",
        "Will XYZ be above $10?",  # unknown ticker: no registered feed
        "Will BTC be above $100k or below $90k?",  # two directions
        "Will BTC hit $100k before $120k?",  # two strikes
        "Will Bitcoin Up or Down - December 8, 4:15PM-4:30PM ET",  # no strike
        "Will ETH trade above an unknown level?",
        "Will BTC reach a new all-time high?",
        "",
    ],
)
def test_parse_malformed_or_non_tradable_returns_none(question):
    assert parse_underlying_target(question=question) is None


def test_parse_rejects_conflicting_metadata_and_question_underlyings():
    assert (
        parse_underlying_target(
            question="Will BTC close above $4,000?",
            metadata={"underlying": "ETH"},
        )
        is None
    )


# ---------------------------------------------------------------------------
# volatility measurement
# ---------------------------------------------------------------------------
def test_hourly_returns_and_zero_mean_variance():
    closes = _alternating_closes(24, step=0.01)
    returns = hourly_log_returns(closes)
    assert len(returns) == 24
    assert realized_hourly_variance(returns) == pytest.approx(0.01**2)
    assert annualized_volatility(returns) == pytest.approx(
        0.01 * math.sqrt(HOURS_PER_YEAR)
    )


def test_annualization_scales_hourly_variance_by_hours_per_year():
    # sigma_annual^2 = 8760 * mean(r^2), the same factor binary.py divides by.
    returns = [0.02, -0.02, 0.02, -0.02]
    variance = realized_hourly_variance(returns)
    assert annualized_volatility(returns) == pytest.approx(
        math.sqrt(variance * 8760.0)
    )


def test_snapshot_from_klines_measures_spot_and_vol():
    closes = _alternating_closes(24, step=0.01)
    candles = _klines(closes)
    now_ts = (candles[-1][6] + 1) / 1000.0
    snapshot = snapshot_from_klines("BTCUSDT", candles, now_ts=now_ts)
    assert snapshot is not None
    assert snapshot.spot == pytest.approx(closes[-1])
    assert snapshot.annualized_volatility == pytest.approx(
        0.01 * math.sqrt(HOURS_PER_YEAR)
    )
    assert snapshot.samples == 24
    assert snapshot.window_hours == pytest.approx(24.0)
    assert snapshot.as_of_ts == pytest.approx(candles[-1][0] / 1000.0)
    assert snapshot.source == "binance_1h_klines_realized"


def test_snapshot_refuses_insufficient_or_degenerate_klines():
    two_closes = _klines(_alternating_closes(2))
    now_ts = (two_closes[-1][6] + 1) / 1000.0
    assert snapshot_from_klines("BTCUSDT", two_closes, now_ts=now_ts) is None
    flat = _klines([100.0] * 25)
    flat_now = (flat[-1][6] + 1) / 1000.0
    assert snapshot_from_klines("BTCUSDT", flat, now_ts=flat_now) is None
    assert hourly_log_returns([100.0, 0.0, 101.0]) == []


def test_snapshot_uses_only_candles_known_at_now():
    closes = _alternating_closes(30)
    candles = _klines(closes)
    # Cut the clock after 25 closed candles: the last 5 must be ignored.
    now_ts = candles[24][6] / 1000.0
    snapshot = snapshot_from_klines("BTCUSDT", candles, now_ts=now_ts)
    assert snapshot is not None
    assert snapshot.spot == pytest.approx(closes[24])
    assert snapshot.samples == 24


BASE_S = BASE_MS // 1000


def _yahoo_payload(closes: list[float | None], *, start_s: int = BASE_S) -> dict:
    """Yahoo-shaped v8 chart payload with 1h bar start timestamps."""
    return {
        "chart": {
            "result": [
                {
                    "meta": {"regularMarketPrice": closes[-1]},
                    "timestamp": [start_s + index * 3600 for index in range(len(closes))],
                    "indicators": {"quote": [{"close": list(closes)}]},
                }
            ],
            "error": None,
        }
    }


def test_snapshot_from_yahoo_chart_measures_spot_and_realized_vol():
    closes = _alternating_closes(24, step=0.01)
    payload = _yahoo_payload(closes)
    now_ts = BASE_S + (len(closes) - 1) * 3600 + 3600
    snapshot = snapshot_from_yahoo_chart("^GSPC", payload, now_ts=now_ts)
    assert snapshot is not None
    assert snapshot.feed_symbol == "^GSPC"
    assert snapshot.spot == pytest.approx(closes[-1])
    assert snapshot.annualized_volatility == pytest.approx(
        0.01 * math.sqrt(HOURS_PER_YEAR)
    )
    assert snapshot.samples == 24
    assert snapshot.as_of_ts == pytest.approx(BASE_S + 24 * 3600)
    assert snapshot.source == "yahoo_v8_chart_1h_realized"


def test_yahoo_series_drops_nulls_and_refuses_thin_or_error_payloads():
    series = yahoo_chart_series(_yahoo_payload([100.0, None, 101.0, 102.0]))
    assert [close for _ts, close in series] == [100.0, 101.0, 102.0]

    thin = _yahoo_payload(_alternating_closes(2))
    now_ts = BASE_S + 10 * 3600
    assert snapshot_from_yahoo_chart("SPY", thin, now_ts=now_ts) is None

    error_payload = {
        "chart": {"result": None, "error": {"code": "Not Found", "description": "x"}}
    }
    assert yahoo_chart_series(error_payload) == []
    assert snapshot_from_yahoo_chart("^BAD", error_payload, now_ts=now_ts) is None
    assert snapshot_from_yahoo_chart("^BAD", {}, now_ts=now_ts) is None


# ---------------------------------------------------------------------------
# cache + enrichment wiring
# ---------------------------------------------------------------------------
def _make_feed(monkeypatch, *, ttl_s: float = 60.0):
    from polymarketbot.strategy.reward.scanner import candidates

    closes = _alternating_closes(24)
    candles = _klines(closes)
    calls: list[tuple] = []

    def fake_fetch(symbol, interval, start_ms, end_ms):
        calls.append((symbol, interval, start_ms, end_ms))
        return candles

    feed = candidates.UnderlyingFeed(fake_fetch, cache_ttl_s=ttl_s)
    now_ts = (candles[-1][6] + 1) / 1000.0
    return feed, calls, now_ts, closes[-1]


def test_feed_reuses_one_fetch_per_ticker_per_ttl(monkeypatch):
    feed, calls, now_ts, spot = _make_feed(monkeypatch, ttl_s=60.0)
    first = feed.snapshot("BTCUSDT", now_ts)
    second = feed.snapshot("BTCUSDT", now_ts + 1.0)
    assert first is not None and second is first
    assert len(calls) == 1
    third = feed.snapshot("BTCUSDT", now_ts + 61.0)
    assert third is not None
    assert len(calls) == 2
    assert spot == pytest.approx(first.spot)


def test_feed_caches_failure_for_the_ttl(monkeypatch):
    from polymarketbot.strategy.reward.scanner import candidates

    calls: list[str] = []

    def failing_fetch(symbol, interval, start_ms, end_ms):
        calls.append(symbol)
        raise OSError("feed down")

    feed = candidates.UnderlyingFeed(failing_fetch, cache_ttl_s=60.0)
    assert feed.snapshot("BTCUSDT", 1_000.0) is None
    assert feed.snapshot("BTCUSDT", 1_030.0) is None
    assert len(calls) == 1
    assert feed.snapshot("BTCUSDT", 1_061.0) is None
    assert len(calls) == 2


def _make_yahoo_feed(*, ttl_s: float = 60.0):
    from polymarketbot.strategy.reward.scanner import candidates

    closes = _alternating_closes(24)
    payload = _yahoo_payload(closes)
    calls: list[tuple[str, str, str]] = []

    def fake_yahoo(symbol, interval, range_):
        calls.append((symbol, interval, range_))
        return payload

    feed = candidates.UnderlyingFeed(
        lambda *_: [], yahoo_fetch=fake_yahoo, cache_ttl_s=ttl_s
    )
    now_ts = BASE_S + (len(closes) - 1) * 3600 + 3600
    return feed, calls, now_ts, closes[-1]


def test_feed_dispatches_yahoo_provider_and_caches_per_provider():
    feed, calls, now_ts, spot = _make_yahoo_feed()
    first = feed.snapshot("^GSPC", now_ts, provider="yahoo")
    second = feed.snapshot("^GSPC", now_ts + 1.0, provider="yahoo")
    assert first is not None and second is first
    assert spot == pytest.approx(first.spot)
    assert calls == [("^GSPC", "1h", "7d")]
    # A different provider for the same string is a distinct cache key/fetch.
    feed.snapshot("^GSPC", now_ts, provider="binance")
    assert len(calls) == 1


def test_feed_yahoo_failure_is_cached_for_the_ttl():
    from polymarketbot.strategy.reward.scanner import candidates

    calls: list[str] = []

    def failing_yahoo(symbol, interval, range_):
        calls.append(symbol)
        raise OSError("yahoo down")

    feed = candidates.UnderlyingFeed(yahoo_fetch=failing_yahoo, cache_ttl_s=60.0)
    assert feed.snapshot("GC=F", 1_000.0, provider="yahoo") is None
    assert feed.snapshot("GC=F", 1_030.0, provider="yahoo") is None
    assert len(calls) == 1
    assert feed.snapshot("GC=F", 1_061.0, provider="yahoo") is None
    assert len(calls) == 2


def test_enrich_underlying_market_adds_inputs_from_measured_feed(monkeypatch):
    from polymarketbot.strategy.reward.scanner.candidates import (
        enrich_underlying_market,
    )

    feed, calls, now_ts, spot = _make_feed(monkeypatch)
    market = {
        "condition_id": "0xbtc",
        "question": "Will BTC be above $100k on 2027-01-01?",
    }
    enriched = enrich_underlying_market(market, now_ts, feed=feed)
    assert enriched is market
    assert market["underlying_symbol"] == "BTC"
    assert market["underlying_spot"] == pytest.approx(spot)
    assert market["underlying_strike"] == pytest.approx(100_000.0)
    assert market["underlying_iv"] == pytest.approx(
        0.01 * math.sqrt(HOURS_PER_YEAR)
    )
    assert market["underlying_direction"] == "above"
    assert market["underlying_vol_source"] == "binance_1h_klines_realized"
    assert market["underlying_as_of"] == pytest.approx(
        (BASE_MS + 24 * HOUR_MS) / 1000.0
    )
    assert len(calls) == 1


@pytest.mark.parametrize(
    "question",
    [
        "Will CPI be above 3.2%?",  # economic datum: no spot, never guessed
        "Will GDP growth come in above 2%?",
        "Will nonfarm payrolls come in above 200k?",
        "Will BTC be between $3k and $3.5k on Friday?",
        "Will BTC be above $100k or below $90k?",
    ],
)
def test_enrich_leaves_unsupported_markets_untouched(monkeypatch, question):
    from polymarketbot.strategy.reward.scanner.candidates import (
        enrich_underlying_market,
    )

    def unexpected_fetch(*_args):
        raise AssertionError("no fetch for a market with no clean price target")

    def unexpected_yahoo(*_args):
        raise AssertionError("no yahoo fetch for a market with no clean price target")

    from polymarketbot.strategy.reward.scanner import candidates

    feed = candidates.UnderlyingFeed(unexpected_fetch, yahoo_fetch=unexpected_yahoo)
    market = {"condition_id": "0xnone", "question": question}
    before = dict(market)
    enrich_underlying_market(market, 1_000.0, feed=feed)
    assert market == before


def test_enrich_index_market_uses_yahoo_snapshot():
    from polymarketbot.strategy.reward.scanner.candidates import (
        enrich_underlying_market,
    )

    feed, calls, now_ts, spot = _make_yahoo_feed()
    market = {
        "condition_id": "0xspx",
        "question": "Will the S&P 500 close above 6,000 on December 31, 2027?",
    }
    enrich_underlying_market(market, now_ts, feed=feed)
    assert market["underlying_symbol"] == "SPX"
    assert market["underlying_feed_symbol"] == "^GSPC"
    assert market["underlying_provider"] == "yahoo"
    assert market["underlying_asset_class"] == "index"
    assert market["underlying_spot"] == pytest.approx(spot)
    assert market["underlying_strike"] == pytest.approx(6_000.0)
    assert market["underlying_iv"] == pytest.approx(
        0.01 * math.sqrt(HOURS_PER_YEAR)
    )
    assert market["underlying_vol_source"] == "yahoo_v8_chart_1h_realized"
    assert calls == [("^GSPC", "1h", "7d")]


@pytest.mark.parametrize(
    "question",
    [
        "Will the S&P 500 close above 6,000?",
        "Will NVDA hit $200?",
        "Will EUR/USD be above 1.10?",
        "Will gold be over $3,000?",
    ],
)
def test_enrich_does_not_fabricate_when_yahoo_feed_fails(question):
    from polymarketbot.strategy.reward.scanner import candidates
    from polymarketbot.strategy.reward.scanner.candidates import (
        enrich_underlying_market,
    )

    def failing_yahoo(*_args):
        raise OSError("yahoo down")

    feed = candidates.UnderlyingFeed(lambda *_: [], yahoo_fetch=failing_yahoo)
    market = {"condition_id": "0xnone", "question": question}
    before = dict(market)
    enrich_underlying_market(market, 1_000.0, feed=feed)
    assert market == before
    assert "underlying_spot" not in market
    assert "underlying_iv" not in market


def test_missing_feed_stays_conservative_at_the_gate():
    """An unenriched price digital reaches the gate with no sigma -> exit."""
    from polymarketbot.live.supervisor.exit_gate import build_inputs

    candidate = {
        "condition_id": "0xspxnofeed",
        "question": "Will the S&P 500 close above 6,000 on 2027-01-01?",
        "mid_price": 0.50,
        "end_date_iso": "2027-01-01T00:00:00Z",
    }
    inputs = build_inputs(candidate, BASE_S)
    assert inputs.underlying_spot is None
    assert inputs.underlying_strike is None
    assert inputs.underlying_iv is None
    # No measured spot/vol means the binary component returns None, and the
    # kernel must exit conservatively rather than price a guess.
    assert inputs.sigma_p_hour is None


def test_enrich_does_not_fabricate_when_feed_has_no_data():
    from polymarketbot.strategy.reward.scanner import candidates
    from polymarketbot.strategy.reward.scanner.candidates import (
        enrich_underlying_market,
    )

    feed = candidates.UnderlyingFeed(lambda *_: [])
    market = {
        "condition_id": "0xbtc",
        "question": "Will BTC be above $100k on 2027-01-01?",
    }
    enrich_underlying_market(market, 1_000.0, feed=feed)
    assert "underlying_spot" not in market
    assert "underlying_strike" not in market
    assert "underlying_iv" not in market


def test_screened_candidate_reaches_gate_with_underlying_inputs(monkeypatch):
    """End-to-end wiring: screener dict -> gate inputs -> binary component."""
    from datetime import UTC, datetime

    from polymarketbot.live.supervisor.exit_gate import build_inputs
    from polymarketbot.strategy.reward.scanner import candidates
    from polymarketbot.strategy.reward.scanner.candidates import _screen_lp_candidate

    feed, _calls, now_ts, spot = _make_feed(monkeypatch)
    monkeypatch.setattr(candidates, "_UNDERLYING_FEED", feed)

    raw_market = {
        "condition_id": "0xbtcstrike",
        "question": "Will BTC be above $100k on 2027-01-01?",
        "tokens": [
            {"outcome": "YES", "token_id": "7001", "price": 0.50},
            {"outcome": "NO", "token_id": "7002", "price": 0.50},
        ],
        "rewards_min_size": 10.0,
        "rewards_max_spread": 4.0,
        "rewards_daily_rate": 40.0,
        "end_date_iso": "2027-01-01T00:00:00Z",
        "accepting_orders": True,
        "closed": False,
        "archived": False,
        "tick_size": 0.01,
    }
    candidate, reason = _screen_lp_candidate(
        raw_market,
        now_utc=datetime.fromtimestamp(now_ts, UTC),
        min_days_to_expiry=0.0,
        min_mid_price=0.12,
        max_mid_price=0.88,
        bankroll_usd=300.0,
    )
    assert reason == "" and candidate is not None
    assert candidate["underlying_spot"] == pytest.approx(spot)

    inputs = build_inputs(candidate, now_ts)
    assert inputs.underlying_spot == pytest.approx(spot)
    assert inputs.underlying_strike == pytest.approx(100_000.0)
    assert inputs.underlying_iv == pytest.approx(0.01 * math.sqrt(HOURS_PER_YEAR))


def test_screened_index_candidate_reaches_binary_with_yahoo_inputs(monkeypatch):
    """Index digital: screener -> Yahoo enrichment -> gate -> binary sigma."""
    from datetime import UTC, datetime

    from polymarketbot.live.supervisor.exit_gate import build_inputs
    from polymarketbot.strategy.reward.scanner import candidates
    from polymarketbot.strategy.reward.scanner.candidates import _screen_lp_candidate

    feed, _calls, now_ts, spot = _make_yahoo_feed()
    monkeypatch.setattr(candidates, "_UNDERLYING_FEED", feed)

    raw_market = {
        "condition_id": "0xspxstrike",
        "question": "Will the S&P 500 close above 6,000 on 2027-01-01?",
        "tokens": [
            {"outcome": "YES", "token_id": "7101", "price": 0.50},
            {"outcome": "NO", "token_id": "7102", "price": 0.50},
        ],
        "rewards_min_size": 10.0,
        "rewards_max_spread": 4.0,
        "rewards_daily_rate": 40.0,
        "end_date_iso": "2027-01-01T00:00:00Z",
        "accepting_orders": True,
        "closed": False,
        "archived": False,
        "tick_size": 0.01,
    }
    candidate, reason = _screen_lp_candidate(
        raw_market,
        now_utc=datetime.fromtimestamp(now_ts, UTC),
        min_days_to_expiry=0.0,
        min_mid_price=0.12,
        max_mid_price=0.88,
        bankroll_usd=300.0,
    )
    assert reason == "" and candidate is not None
    assert candidate["underlying_symbol"] == "SPX"
    assert candidate["underlying_provider"] == "yahoo"
    assert candidate["underlying_spot"] == pytest.approx(spot)

    inputs = build_inputs(candidate, now_ts)
    assert inputs.underlying_spot == pytest.approx(spot)
    assert inputs.underlying_strike == pytest.approx(6_000.0)
    assert inputs.underlying_iv == pytest.approx(0.01 * math.sqrt(HOURS_PER_YEAR))
    # The real binary component ran on measured inputs, not a fabricated spot.
    assert inputs.sigma_p_hour is not None


# ---------------------------------------------------------------------------
# classifier precedence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Will CPI come in above 3.2%?", "scheduled"),
        ("Will GDP growth be above 2%?", "scheduled"),
        ("Will nonfarm payrolls come in above 200k?", "scheduled"),
        ("Will unemployment be below 4%?", "scheduled"),
        ("Will CPI be above 3% by Friday?", "deadline"),
        ("Will the S&P 500 be above 6,000?", "diffusive"),
        ("Will gold be over $3,000?", "diffusive"),
        ("Will gold be above $3,000 on inflation fears?", "diffusive"),
        ("Will CPI be above 3.2%?", "scheduled"),
    ],
)
def test_classifier_precedence_keeps_economic_data_off_the_diffusive_path(
    question, expected
):
    assert classify_payoff(question=question) == expected
    # The strict path can never call an economic datum diffusive either.
    assert classify_payoff(question=question, underlying_measured=False) != "diffusive"


def test_classifier_strict_flag_requires_a_measured_feed():
    question = "Will SPY finish above 600?"
    assert classify_payoff(question=question) == "diffusive"  # legacy wording
    assert classify_payoff(question=question, underlying_measured=True) == "diffusive"
    assert (
        classify_payoff(question=question, underlying_measured=False) == "open_ended"
    )
    # An economic datum is never diffusive even if a price ticker appears.
    mixed = "Will CPI be above 3.2% and gold above $3,000?"
    assert classify_payoff(question=mixed) != "diffusive"
