"""Tests for the catalyst classifier used by exit-calibration discovery."""

from __future__ import annotations

import pytest

from polymarketbot.tools.exit_calibration import (
    BUCKETS,
    MIN_RATES_PER_BUCKET,
    _aggregate,
    _cutoff,
    _nearest_rank,
    build,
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
    # The single-fill tail is the same measured print and is clipped the same.
    assert bucket["p95_adverse_usd_per_share"] == 0.45
    assert bucket["p95_winsorized"] is True
    assert bucket["loss_rate_p95_markout_per_usd_hour"] == 1.0


def test_measure_market_prices_the_single_fill_tail() -> None:
    # Four SELL prints at 0.5; each 5-minute forward price makes the markout
    # 0, 0.02, 0.06 and 0.08 per share.  Nearest-rank p95 over four prints is
    # the max, 0.08, and the rate uses the same print rate as the median.
    prices = [
        (6_600, 0.50),
        (6_900, 0.50),
        (7_200, 0.50),
        (7_500, 0.48),
        (7_800, 0.50),
        (8_100, 0.44),
        (8_400, 0.50),
        (8_700, 0.42),
        (9_000, 0.40),
        (9_300, 0.40),
        (9_600, 0.40),
    ]
    raw = {
        "condition_id": "0xfilltail",
        "resolution_ts": 10_000.0,
        "token_id": "yes-token",
        "prices": [{"timestamp": ts, "price": px} for ts, px in prices],
        "final_prices": [],
        "trades": [
            {"timestamp": ts, "token_id": "yes-token", "side": "SELL",
             "price": 0.5, "size": 10.0}
            for ts in (6_600, 7_200, 7_800, 8_400)
        ],
    }
    bucket = measure_market(raw)["buckets"]["1h"]
    assert bucket["p95_adverse_usd_per_share"] == pytest.approx(0.08)
    # active_hours = 3000 s, prints_per_hour = 4.8, mean_price = 5.04 / 11.
    expected = 4.8 * 0.08 / (5.04 / 11.0)
    assert bucket["loss_rate_p95_markout_per_usd_hour"] == pytest.approx(expected)
    assert bucket["loss_rate_per_usd_hour"] == pytest.approx(4.8 * 0.04 / (5.04 / 11.0))
    assert bucket["loss_rate_p95_markout_per_usd_hour"] > bucket["loss_rate_per_usd_hour"]


def test_nearest_rank_p95_is_the_ceil_order_statistic() -> None:
    assert _nearest_rank([float(value) for value in range(1, 21)], 0.95) == 19.0
    assert _nearest_rank([3.0, 1.0, 2.0], 0.95) == 3.0
    # A single observation is returned unchanged, not snapped to a tail.
    assert _nearest_rank([0.5], 0.95) == 0.5
    assert _nearest_rank([], 0.95) is None


def _p95_market(label: str, median: float, p95_markout: float) -> dict:
    return {
        "buckets": {
            label: {
                "n_trades": 1,
                "active_hours": 1.0,
                "loss_rate_per_usd_hour": median,
                "loss_rate_p95_markout_per_usd_hour": p95_markout,
                "mean_price": 0.5,
                "realized_var_per_hour": 0.01,
            }
        }
    }


def test_aggregate_takes_the_worse_of_both_p95_cohort_rates() -> None:
    # p95 across 20 markets of the per-market p95-markout rate: nearest-rank
    # ceil(19)-th ascending observation is 0.19.  The median rates all sit at
    # 0.01, so the conservative rate must come from the single-fill tail.
    measured = [
        _p95_market("4h", median=0.01, p95_markout=0.01 * (index + 1))
        for index in range(20)
    ]
    bucket = _aggregate(measured)["4h"]
    assert bucket["loss_rate_p95_markout_per_usd_hour"] == pytest.approx(0.19)
    assert bucket["loss_rate_p95_market_per_usd_hour"] == pytest.approx(0.01)
    assert bucket["loss_rate_p95_per_usd_hour"] == pytest.approx(0.19)
    assert bucket["loss_rate_per_usd_hour"] == pytest.approx(0.01)
    assert bucket["thin"] is False


def test_aggregate_p95_falls_back_to_the_single_market() -> None:
    bucket = _aggregate([_p95_market("4h", median=0.02, p95_markout=0.03)])["4h"]
    assert bucket["n_rates"] == 1
    assert bucket["thin"] is True
    assert bucket["loss_rate_p95_markout_per_usd_hour"] == pytest.approx(0.03)
    assert bucket["loss_rate_p95_market_per_usd_hour"] == pytest.approx(0.02)
    assert bucket["loss_rate_p95_per_usd_hour"] == pytest.approx(0.03)


def test_cutoff_prices_the_p95_rate_not_the_median() -> None:
    buckets = [
        {
            "tau_high_hours": 168.0,
            "n_rates": 5,
            "loss_rate_per_usd_hour": 0.0005,
            "loss_rate_p95_per_usd_hour": 0.002,
        },
        {
            "tau_high_hours": 4.0,
            "n_rates": 5,
            "loss_rate_per_usd_hour": 0.001,
            "loss_rate_p95_per_usd_hour": 0.001,
        },
    ]
    # Only the farthest bucket's p95 exceeds the 0.0015 yield; its median does
    # not, so a median gate would have missed the crossing entirely.
    cutoff, basis = _cutoff(buckets, 0.0015)
    assert cutoff == 168.0
    assert basis == "measured crossing"


def test_cutoff_falls_back_to_the_median_and_respects_thin() -> None:
    buckets = [
        {
            "tau_high_hours": 24.0,
            "n_rates": 4,
            "loss_rate_per_usd_hour": 0.002,
        },
        {
            "tau_high_hours": 12.0,
            "n_rates": 2,  # thin: cannot set a cutoff even though p95 crosses
            "loss_rate_per_usd_hour": 0.004,
            "loss_rate_p95_per_usd_hour": 0.004,
        },
    ]
    cutoff, _ = _cutoff(buckets, 0.0015)
    assert cutoff == 24.0


def test_build_records_the_conservative_cutoff_and_fields(
    tmp_path, monkeypatch
) -> None:
    from polymarketbot.tools import exit_calibration as module

    monkeypatch.setattr(module, "ARTIFACT", tmp_path / "exit_calibration.json")
    monkeypatch.setattr(
        module,
        "_hourly_yield",
        lambda: {"hourly_per_usd": 0.001, "source": "test"},
    )
    partial = {
        "n_markets": 1,
        "months_covered": ["2026-01"],
        "n_raw": 1,
        "measured_condition_ids": ["0x1"],
        "buckets": [
            {
                "label": "24h",
                "tau_high_hours": 24.0,
                "tau_low_hours": 12.0,
                "n_markets": 5,
                "n_rates": 5,
                "thin": False,
                "n_trades": 10,
                "n_winsorized": 0,
                "n_p95_winsorized": 1,
                "loss_rate_per_usd_hour": 0.0005,
                "loss_rate_p95_per_usd_hour": 0.002,
            }
        ],
        "market_rates": {"24h": [0.0005] * 5},
        "market_rates_p95_markout": {"24h": [0.002] * 5},
    }
    artifact = build({"earnings": partial})
    category = artifact["categories"]["earnings"]
    assert category["cutoff_hours"] == 24.0
    assert category["cutoff_quantile"] == 0.95
    assert artifact["definition"]["category_cutoff_quantile"] == 0.95
    assert "loss_rate_p95_per_usd_hour" in artifact["definition"]
    pooled = next(
        row for row in artifact["toxicity_curve"] if row["label"] == "24h"
    )
    assert pooled["loss_rate_p95_per_usd_hour"] == pytest.approx(0.002)
    assert pooled["loss_rate_p95_markout_per_usd_hour"] == pytest.approx(0.002)
    assert pooled["loss_rate_p95_market_per_usd_hour"] == pytest.approx(0.0005)
    assert pooled["n_p95_winsorized"] == 1
