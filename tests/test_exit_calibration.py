"""Tests for the catalyst classifier used by exit-calibration discovery."""

from __future__ import annotations

from polymarketbot.tools.exit_calibration import (
    BUCKETS,
    MIN_RATES_PER_BUCKET,
    _aggregate,
    classify_category,
    measure_market,
)


def test_eps_substring_is_not_earnings() -> None:
    # "DeepSeek" contains "eps"; a substring match filed AI-release markets
    # under earnings and left the earnings cohort with no real catalyst.
    assert classify_category("Next DeepSeek Pro released by November 30, 2026?") == "other"


def test_earnings_catalyst_keywords() -> None:
    assert classify_category("Will Apple (AAPL) beat quarterly earnings?") == "earnings"
    assert classify_category("Will NVIDIA pull guidance by November 17?") == "earnings"
    assert classify_category("Will NVIDIA (NVDA) Q3 revenue be above $115B?") == "earnings"
    assert classify_category("Will Microsoft say \"Azure\" during earnings call?") == "earnings"


def test_crypto_requires_a_price_level() -> None:
    assert classify_category("Will the price of Solana be above $90 on December 31?") == "crypto"
    assert classify_category("Will Solana Sierra win the match?") == "sports"


def _market(**rates) -> dict:
    buckets = {}
    for label, _high, _low in BUCKETS:
        if label not in rates:
            continue
        rate = rates[label]
        buckets[label] = {
            "n_trades": 1,
            "active_hours": 1.0,
            "loss_rate_per_usd_hour": rate,
            "mean_price": 0.5 if rate is not None else None,
            "realized_var_per_hour": 0.01 if rate is not None else None,
        }
    return {"buckets": buckets}


def test_thin_marker_tracks_the_measured_cohort() -> None:
    measured = [_market(**{"7d": 0.01}) for _ in range(MIN_RATES_PER_BUCKET)]
    measured.append(_market(**{"7d": 0.02, "1h": 0.5}))
    buckets = _aggregate(measured)
    assert buckets["7d"]["n_rates"] == MIN_RATES_PER_BUCKET + 1
    assert buckets["7d"]["thin"] is False
    # One market's print is kept in the term structure (marked), not dropped.
    assert buckets["1h"]["n_rates"] == 1
    assert buckets["1h"]["thin"] is True
    assert buckets["1h"]["loss_rate_per_usd_hour"] == 0.5
    # A bucket with no measured rate at all is also marked thin.
    assert buckets["4h"]["thin"] is True
    assert buckets["4h"]["loss_rate_per_usd_hour"] is None


def test_measure_market_winsorizes_at_the_economic_bound() -> None:
    raw = {
        "condition_id": "0xprobe",
        "resolution_ts": 10_000.0,
        "token_id": "yes-token",
        "prices": [
            {"timestamp": 9_000, "price": 0.5},
            {"timestamp": 9_300, "price": 0.05},
        ],
        "final_prices": [],
        # A taker SELL at 0.5 followed by a collapse to 0.05 is adverse to the
        # maker who bought; the 5-minute markout is 0.45/share.
        "trades": [
            {"timestamp": 9_000, "token_id": "yes-token", "side": "SELL",
             "price": 0.5, "size": 10.0},
        ],
    }
    bucket = measure_market(raw)["buckets"]["1h"]
    # 0.45 adverse / 0.275 mean price at 12 prints/hour is 19.6/hour, far above
    # the bound a binary position can lose (1 / tau_high for the 1h bucket).
    assert bucket["winsorized"] is True
    assert bucket["loss_rate_cap_per_usd_hour"] == 1.0
    assert bucket["loss_rate_per_usd_hour"] == 1.0
