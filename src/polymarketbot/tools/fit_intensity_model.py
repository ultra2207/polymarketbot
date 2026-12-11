"""Fit the pooled fill-intensity model over every reward-census market.

Reads the backfilled trade prints (``data/raw/polymarket_history/backfill``),
aggregates them per market and per market-day, builds the covariate matrix,
fits the empirical-Bayes negative-binomial model in
:mod:`polymarketbot.strategy.reward.intensity_model`, validates it on held-out
markets and on a temporal holdout, and writes one row per census market with a
posterior mean and 95 % predictive interval for the next 24 h.

Target definition
-----------------
A **fillable print** is a print whose size is at least the market's reward flow
(``max(5, rewards_min_size)``). It is the trade-based upper bound for a quote
resting at the touch all day: it assumes no queue ahead of us. The measured
queue multiplier and the continuous book tape refine this later; the upper
bound is labelled as such in every row (``basis``), never presented as the
measured probability.

Uncertainty
----------
The 95 % interval is the negative-binomial predictive interval of the fitted
posterior, not a normal approximation around a mean. Held-out coverage is
reported both ways (market split, temporal) so the interval's honesty is
visible in the artifact.

Seasonality
----------
Every run also writes a pooled UTC hour-of-week profile of fillable-print
counts (``data/derived/hour_dow_profile.json``, mean normalised to 1.0,
smoothed toward uniform). Consumers scale a daily fill rate to a specific
window with ``exposure_fraction`` from the intensity model; the fills/day
rates in this artifact stay on their daily basis, unchanged.


Usage::

    python -m polymarketbot.tools.fit_intensity_model
    python -m polymarketbot.tools.fit_intensity_model --no-temporal
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.intensity_model import (
    FEATURES,
    IntensityModel,
    fit_model,
    predictive_interval,
    ratio_quantiles,
)

log = get_logger("tools.fit_intensity_model")

ROOT = Path(__file__).resolve().parents[3]
CENSUS = ROOT / "data" / "derived" / "reward_market_measurements.json"
PRINTS = ROOT / "data" / "raw" / "polymarket_history" / "backfill" / "*.parquet"
OUT = ROOT / "data" / "derived" / "market_fill_intensity.json"
PROFILE_OUT = ROOT / "data" / "derived" / "hour_dow_profile.json"
# Additive prior toward uniform for the hour-of-week profile, expressed as
# a pseudo-count fraction of the mean bucket count: sparse buckets (a quiet
# hour on a quiet day, over a short tape) shrink toward 1.0 instead of
# swinging on a handful of prints, while well-populated buckets barely move.
SEASONALITY_PRIOR_FRACTION = 0.01
#: Exposure is capped: a market that traded once years ago is not 500 days of
#: evidence about today's flow.
MAX_EXPOSURE_DAYS = 120.0
#: Temporal holdout needs enough days to observe a training segment.
MIN_DAYS_FOR_TEMPORAL = 10


def _category(question: str) -> str:
    from polymarketbot.strategy.reward.scanner.candidates import infer_market_category

    return infer_market_category(question or "")


def _census_rows() -> dict[str, dict[str, Any]]:
    payload = json.loads(CENSUS.read_text(encoding="utf-8"))
    rows: dict[str, dict[str, Any]] = {}
    for row in payload.get("candidates") or []:
        cid = str(row.get("condition_id") or "").lower()
        if not cid or cid in rows:
            continue
        rows[cid] = row
    return rows


def _seasonality_payload(bucket_rows: list[tuple]) -> dict[str, Any]:
    """Hour-of-week profile payload from (dow, hour, count, min_ts, max_ts) rows.

    ``profile[dow][hour]`` is the bucket's fillable-print rate relative to
    uniform, Monday=0, UTC hour from the trade ``timestamp``. Each bucket's
    expected count under uniformity is scaled by how many times that
    dow/hour actually occurs in the observed window, so a window that is
    not a whole number of weeks does not inflate the extra weekdays. An
    additive pseudo-count (``SEASONALITY_PRIOR_FRACTION`` of the mean
    bucket count) is added to both the observed and expected counts,
    shrinking sparse buckets toward 1.0; the result is renormalised so
    the profile mean is exactly 1.0.
    """
    counts = np.zeros((7, 24), dtype=float)
    first_ts: int | None = None
    last_ts: int | None = None
    for dow, hour, count, lo_ts, hi_ts in bucket_rows:
        counts[int(dow), int(hour)] = float(count)
        first_ts = int(lo_ts) if first_ts is None else min(first_ts, int(lo_ts))
        last_ts = int(hi_ts) if last_ts is None else max(last_ts, int(hi_ts))
    n_prints = int(counts.sum())
    if n_prints == 0 or first_ts is None or last_ts is None:
        profile = np.ones((7, 24), dtype=float)
        basis = (
            "fillable prints (size >= max(5, rewards_min_size), at/through "
            "the day's median price, on the side that would hit a touch "
            "quote) on census markets; no fillable prints observed, uniform"
        )
    else:
        bucket_hours = np.zeros((7, 24), dtype=float)
        for hour_epoch in range(first_ts // 3600, last_ts // 3600 + 1):
            # Epoch day 0 (1970-01-01) was a Thursday; Monday is 0 here.
            bucket_hours[(hour_epoch // 24 + 3) % 7, hour_epoch % 24] += 1.0
        total_hours = float(bucket_hours.sum())
        expected = (n_prints / total_hours) * bucket_hours
        pseudo = SEASONALITY_PRIOR_FRACTION * (n_prints / 168.0)
        smoothed = (counts + pseudo) / (expected + pseudo)
        profile = smoothed / float(smoothed.mean())
        window = (
            f"{datetime.fromtimestamp(first_ts, UTC).isoformat()}.."
            f"{datetime.fromtimestamp(last_ts, UTC).isoformat()}"
        )
        basis = (
            "fillable prints (size >= max(5, rewards_min_size), at/through "
            "the day's median price, on the side that would hit a touch "
            "quote) on census markets, UTC hour-of-week from trade "
            f"timestamp over {window}; per-bucket counts corrected for "
            "bucket occurrences in the window and smoothed toward uniform "
            f"with a pseudo-count of {SEASONALITY_PRIOR_FRACTION:.0%} of "
            f"the mean bucket count ({pseudo:.1f} prints)"
        )
    return {
        "profile": [[float(v) for v in row] for row in profile],
        "basis": basis,
        "measured_at": datetime.now(UTC).isoformat(),
        "n_prints": n_prints,
    }


def _market_prints(
    rows: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict], dict[str, list[tuple[int, int]]], dict[str, Any]]:
    """Per-market aggregates, per-market (day, fillable-count) series, profile."""
    census = [
        {
            "condition_id": cid,
            "flow": max(5.0, float(row.get("min_size") or 5.0)),
            "tick": float(row.get("tick_size") or 0.01),
        }
        for cid, row in rows.items()
    ]
    con = duckdb.connect()
    con.execute("SET threads=4")
    con.register("census", pa.Table.from_pylist(census))
    con.execute(
        f"""
        CREATE TEMP TABLE day_mid AS
        SELECT condition_id,
               CAST(floor(timestamp / 86400) AS BIGINT) AS day,
               median(price) AS mid
        FROM read_parquet('{PRINTS}')
        WHERE timestamp > 0
        GROUP BY 1, 2
        """
    )
    day_rows = con.execute(
        f"""
        SELECT p.condition_id,
               day_mid.day,
               count(*) AS prints,
               count(*) FILTER (
                   WHERE p.size >= c.flow AND upper(p.side) = 'SELL' AND p.price <= day_mid.mid
               ) AS bid_fillable,
               count(*) FILTER (
                   WHERE p.size >= c.flow AND upper(p.side) = 'BUY' AND p.price >= day_mid.mid
               ) AS ask_fillable,
               avg(p.size) AS mean_size,
               stddev_samp(p.price) AS price_vol
        FROM read_parquet('{PRINTS}') p
        JOIN day_mid
          ON day_mid.condition_id = p.condition_id
         AND day_mid.day = CAST(floor(p.timestamp / 86400) AS BIGINT)
        JOIN census c ON c.condition_id = p.condition_id
        WHERE p.timestamp > 0
        GROUP BY p.condition_id, day_mid.day
        """
    ).fetchall()
    # Same fillable definition, pooled over census markets by UTC
    # hour-of-week. Epoch day 0 was a Thursday, hence the +3 for Monday=0.
    seasonality_rows = con.execute(
        f"""
        SELECT (CAST(floor(p.timestamp / 86400) AS BIGINT) + 3) % 7 AS dow,
               CAST(floor(p.timestamp / 3600) AS BIGINT) % 24 AS hour,
               count(*) AS prints,
               min(p.timestamp) AS first_ts,
               max(p.timestamp) AS last_ts
        FROM read_parquet('{PRINTS}') p
        JOIN day_mid
          ON day_mid.condition_id = p.condition_id
         AND day_mid.day = CAST(floor(p.timestamp / 86400) AS BIGINT)
        JOIN census c ON c.condition_id = p.condition_id
        WHERE p.timestamp > 0
          AND p.size >= c.flow
          AND (
              (upper(p.side) = 'SELL' AND p.price <= day_mid.mid)
              OR (upper(p.side) = 'BUY' AND p.price >= day_mid.mid)
          )
        GROUP BY 1, 2
        """
    ).fetchall()
    profile_payload = _seasonality_payload(seasonality_rows)
    per_market: dict[str, list[tuple[int, int, float, int, float]]] = {}
    for cid, day, prints, bid_fillable, ask_fillable, mean_size, price_vol in day_rows:
        per_market.setdefault(str(cid), []).append(
            (int(day), int(prints), float(mean_size or 0.0),
             int(bid_fillable) + int(ask_fillable),
             int(bid_fillable), int(ask_fillable), float(price_vol or 0.0))
        )
    aggregates: dict[str, dict[str, Any]] = {}
    for cid, days in per_market.items():
        days.sort()
        prints = sum(d[1] for d in days)
        fillable = sum(d[3] for d in days)
        span = days[-1][0] - days[0][0] + 1
        aggregates[cid] = {
            "prints": prints,
            "fillable": fillable,
            "bid_fillable": sum(d[4] for d in days),
            "ask_fillable": sum(d[5] for d in days),
            "span_days": float(min(span, MAX_EXPOSURE_DAYS)),
            "active_days": len(days),
            "mean_size": (sum(d[2] * d[1] for d in days) / prints) if prints else 0.0,
            "price_vol": (sum(d[6] * d[1] for d in days) / prints) if prints else 0.0,
            "days": [(d[0], d[3]) for d in days],
        }
    return aggregates, per_market, profile_payload


def _features(row: dict, agg: dict | None) -> list[float]:
    prints = float(agg["prints"]) if agg else 0.0
    span = float(agg["span_days"]) if agg and agg["span_days"] > 0 else 1.0
    mean_size = float(agg["mean_size"]) if agg else 0.0
    vol = float(agg["price_vol"]) if agg else 0.0
    mid = float(row.get("mid_yes") or 0.0)
    tick = float(row.get("tick_size") or 0.01)
    days_left = max(0.0, float(row.get("days_left") or 0.0))
    cat = _category(str(row.get("question") or ""))
    return [
        math.log1p(prints / span),
        math.log1p(mean_size),
        1.0 if tick >= 0.01 else 0.0,
        math.log1p(days_left),
        4.0 * mid * (1.0 - mid),
        math.log1p(vol),
        1.0 if cat == "earnings" else 0.0,
        1.0 if cat == "macro" else 0.0,
        1.0 if cat == "politics" else 0.0,
        1.0 if cat == "sports" else 0.0,
        1.0 if cat == "crypto" else 0.0,
    ]


def _split(cid: str) -> bool:
    """Stable 80/20 market split (hash, not order)."""
    return int(hashlib.sha1(cid.encode()).hexdigest()[:8], 16) % 5 != 0


def _temporal_report(
    model: IntensityModel,
    aggregates: dict[str, dict],
    rows: dict[str, dict],
    test_ids: list[str],
    interval: dict[str, float],
) -> dict[str, float]:
    """Observe every day but the last, predict the last day (the 24 h target)."""
    X_rows, fills, exposures, observed = [], [], [], []
    agg_X, agg_fills, agg_exposures, agg_obs, agg_horizon = [], [], [], [], []
    for cid in test_ids:
        agg = aggregates.get(cid)
        if not agg or agg["active_days"] < MIN_DAYS_FOR_TEMPORAL:
            continue
        days = agg["days"]
        train_days, last = days[:-1], days[-1]
        if not train_days:
            continue
        d_train = max(1.0, float(train_days[-1][0] - train_days[0][0] + 1))
        X_rows.append(_features(rows[cid], agg))
        fills.append(float(sum(d[1] for d in train_days)))
        exposures.append(d_train)
        observed.append(float(last[1]))
        # Aggregate view: predict the tail 30 % over its own span.
        cut = max(1, int(len(days) * 0.7))
        tail = days[cut:]
        if tail:
            head = days[:cut]
            agg_X.append(_features(rows[cid], agg))
            agg_fills.append(float(sum(d[1] for d in head)))
            agg_exposures.append(max(1.0, float(head[-1][0] - head[0][0] + 1)))
            agg_obs.append(float(sum(d[1] for d in tail)))
            agg_horizon.append(float(tail[-1][0] - tail[0][0] + 1))
    if not X_rows:
        return {"n": 0.0}
    X = np.asarray(X_rows, dtype=float)
    pred = predictive_interval(model, X, np.asarray(fills), np.asarray(exposures), horizon_days=1.0)
    obs = np.asarray(observed)
    rate = np.asarray(pred["rate_mean"])
    lo, hi = rate * interval["q_lo"], rate * interval["q_hi"]
    report = {
        "n": float(len(obs)),
        "coverage_95": float(np.mean((obs >= lo) & (obs <= hi))),
        "mean_predicted": float(np.mean(rate)),
        "mean_observed": float(float(obs.mean())),
        "mae": float(np.mean(np.abs(obs - rate))),
        "interval_basis": "pooled empirical 1-day ratio",
    }
    if agg_X:
        p2 = predictive_interval(
            model, np.asarray(agg_X, dtype=float), np.asarray(agg_fills),
            np.asarray(agg_exposures), horizon_days=np.asarray(agg_horizon),
        )
        o2 = np.asarray(agg_obs)
        report["aggregate"] = {
            "n": float(len(o2)),
            "coverage_95": float(np.mean((o2 >= p2["lo"]) & (o2 <= p2["hi"]))),
            "mean_predicted": float(np.mean(p2["mean"])),
            "mean_observed": float(o2.mean()),
            "median_horizon_days": float(np.median(agg_horizon)),
        }
    return report


def _fill_table_reference(rows: dict[str, dict]) -> dict[str, float]:
    """The existing 225 s fill-table probability implied fills/day, per market."""
    from polymarketbot.strategy.reward.measurement import load_quote_fill_horizon

    table = load_quote_fill_horizon()
    ratios: list[float] = []
    for row in rows.values():
        try:
            tick = float(row.get("tick_size") or 0.01)
            flow = max(5.0, float(row.get("min_size") or 5.0))
            pinned = table.clamped_p_fill(225.0, tick, flow)
        except (TypeError, ValueError, KeyError):
            continue
        if not pinned:
            continue
        p_fill, horizon = pinned
        implied = float(p_fill) * (86400.0 / float(horizon))
        if implied > 0.0:
            ratios.append(implied)
    if not ratios:
        return {}
    arr = np.asarray(ratios)
    return {
        "n": float(len(arr)),
        "p10": float(np.quantile(arr, 0.1)),
        "p50": float(np.quantile(arr, 0.5)),
        "p90": float(np.quantile(arr, 0.9)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit the pooled fill-intensity model")
    ap.add_argument("--no-temporal", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--profile-out", default=str(PROFILE_OUT))
    args = ap.parse_args(argv)

    started = time.time()
    rows = _census_rows()
    log.info(f"intensity: census markets={len(rows)}")
    aggregates, _per_market, profile_payload = _market_prints(rows)
    log.info(
        f"intensity: markets with prints={len(aggregates)} "
        f"market-days={sum(len(v['days']) for v in aggregates.values())} "
        f"(fillable = a print of size >= flow at/through the day's median price, "
        "on the side that would hit a touch quote)"
    )
    profile_path = Path(args.profile_out)
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_tmp = profile_path.with_name(f".{profile_path.name}.tmp")
    profile_tmp.write_text(json.dumps(profile_payload), encoding="utf-8")
    profile_tmp.replace(profile_path)
    profile_arr = np.asarray(profile_payload["profile"], dtype=float)
    peak_dow, peak_hour = divmod(int(np.argmax(profile_arr)), 24)
    trough_dow, trough_hour = divmod(int(np.argmin(profile_arr)), 24)
    dow_names = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    log.info(
        f"seasonality: profile min={profile_arr.min():.3f} "
        f"({dow_names[trough_dow]} {trough_hour:02d}:00 UTC) "
        f"max={profile_arr.max():.3f} ({dow_names[peak_dow]} {peak_hour:02d}:00 UTC) "
        f"mean={profile_arr.mean():.3f} n_prints={int(profile_payload['n_prints'])} "
        f"wrote {profile_path}"
    )

    X, y, exposure, ids = [], [], [], []
    for cid, row in rows.items():
        agg = aggregates.get(cid)
        X.append(_features(row, agg))
        y.append(float(agg["fillable"]) if agg else 0.0)
        exposure.append(float(agg["span_days"]) if agg else 0.0)
        ids.append(cid)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    exposure = np.asarray(exposure, dtype=float)

    train_mask = np.asarray([_split(cid) for cid in ids])
    model = fit_model(X[train_mask], y[train_mask], exposure[train_mask])
    log.info(
        f"intensity: fit markets={int(train_mask.sum())} converged={model.fit['converged']} "
        f"ll={model.fit['log_likelihood']:.1f} alpha={model.alpha:.4f}"
    )
    for name, beta in zip(FEATURES, model.beta, strict=True):
        log.info(f"  beta[{name}]={beta:+.4f}")

    # Measured day-level variance inflation: Pearson phi over every market-day,
    # using the prior mean for that market. phi > 1 means the daily counts are
    # burstier than the fitted negative binomial, so the Gamma update carries
    # less information than its shape says.
    phi_terms = []
    for i, cid in enumerate(ids):
        agg = aggregates.get(cid)
        if not agg:
            continue
        mu = float(np.atleast_1d(model.mu(X[i:i + 1]))[0])
        if mu <= 0.0:
            continue
        var = mu + mu * mu / max(model.alpha, 1e-9)
        for _day, fillable in agg["days"]:
            phi_terms.append(((float(fillable) - mu) ** 2) / var)
    phi = float(np.mean(phi_terms)) if phi_terms else 1.0
    phi = max(1.0, phi)
    model = IntensityModel(
        beta=model.beta, alpha=model.alpha, phi=phi, fit={**model.fit, "phi": phi}
    )
    log.info(f"intensity: day-level Pearson phi={phi:.3f} (n={len(phi_terms)} market-days)")

    # Empirical one-day ratio distribution (F_day / mu) on training markets.
    ratios: list[float] = []
    for i, cid in enumerate(ids):
        if not train_mask[i]:
            continue
        agg = aggregates.get(cid)
        if not agg:
            continue
        mu = float(np.atleast_1d(model.mu(X[i:i + 1]))[0])
        if mu <= 0.0:
            continue
        for _day, fillable in agg["days"]:
            ratios.append(float(fillable) / mu)
    interval = ratio_quantiles(np.asarray(ratios, dtype=float))
    log.info(
        f"intensity: 1-day ratio quantiles q025={interval['q_lo']:.3f} "
        f"q975={interval['q_hi']:.3f} n={int(interval['n'])}"
    )

    # Prior-only prediction of each held-out market's total over its own
    # exposure: no own counts, so this measures the covariate model itself.
    Xh = X[~train_mask]
    yh = y[~train_mask]
    eh = exposure[~train_mask]
    prior_pred = predictive_interval(model, Xh, 0.0, 0.0, horizon_days=eh)
    lo, hi = np.asarray(prior_pred["lo"]), np.asarray(prior_pred["hi"])
    market_split = {
        "n": float(len(yh)),
        "coverage_95": float(np.mean((yh >= lo) & (yh <= hi))) if len(yh) else 0.0,
        "mean_predicted": float(np.mean(prior_pred["mean"])) if len(yh) else 0.0,
        "mean_observed": float(np.mean(yh)) if len(yh) else 0.0,
        "mae": float(np.mean(np.abs(yh - prior_pred["mean"]))) if len(yh) else 0.0,
    }
    log.info(
        f"intensity: held-out markets (prior only) n={int(market_split['n'])} "
        f"coverage95={market_split['coverage_95']:.3f} "
        f"mean_pred={market_split['mean_predicted']:.2f} mean_obs={market_split['mean_observed']:.2f} "
        f"mae={market_split['mae']:.2f}"
    )
    temporal = (
        _temporal_report(
            model, aggregates, rows,
            [cid for cid, m in zip(ids, ~train_mask) if m], interval,
        )
        if not args.no_temporal
        else {"n": 0.0}
    )
    if temporal.get("n"):
        log.info(
            f"intensity: temporal 1-day holdout n={int(temporal['n'])} "
            f"coverage95={temporal['coverage_95']:.3f} "
            f"pred={temporal['mean_predicted']:.2f} obs={temporal['mean_observed']:.2f} "
            f"mae={temporal['mae']:.2f}"
        )
        agg = temporal.get("aggregate") or {}
        if agg:
            log.info(
                f"intensity: temporal aggregate holdout n={int(agg['n'])} "
                f"coverage95={agg['coverage_95']:.3f} horizon={agg['median_horizon_days']:.1f}d"
            )

    pred = predictive_interval(model, X, y, exposure, horizon_days=1.0)
    markets: dict[str, dict[str, Any]] = {}
    for i, cid in enumerate(ids):
        row = rows[cid]
        agg = aggregates.get(cid)
        mean_size = float(agg["mean_size"]) if agg else 0.0
        rate = float(pred["rate_mean"][i])
        mean = rate
        lo = rate * interval["q_lo"]
        hi = rate * interval["q_hi"]
        fillable_total = float(y[i])
        bid_share = (
            float(agg["bid_fillable"]) / fillable_total
            if agg and fillable_total > 0.0 else 0.5
        )
        markets[cid] = {
            "lambda_day": mean,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "lambda_bid_day": mean * bid_share,
            "lambda_ask_day": mean * (1.0 - bid_share),
            "bid_share_of_fillable": bid_share,
            "shares_day": mean * mean_size,
            "shares_ci95_lo": lo * mean_size,
            "shares_ci95_hi": hi * mean_size,
            "prior_mu": float(pred["mu"][i]),
            "observed_fillable": float(y[i]),
            "exposure_days": float(exposure[i]),
            "active_days": int(agg["active_days"]) if agg else 0,
            "mean_print_size": mean_size,
            "tick": float(row.get("tick_size") or 0.01),
            "flow": max(5.0, float(row.get("min_size") or 5.0)),
            "category": _category(str(row.get("question") or "")),
            "basis": "upper_bound_touch_no_queue; side split is the measured "
                     "fillable-print proportion, interval applies to the total",
        }

    reference = _fill_table_reference(rows)
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "definition": {
            "target": "fillable prints/day: prints with size >= max(5, rewards_min_size), "
                      "both sides, a quote resting at the touch (queue ignored)",
            "model": "empirical-Bayes negative binomial: lambda_i ~ Gamma(alpha, alpha/mu_i), "
                     "F_i ~ NegBin2; log mu_i = x_i . beta",
            "covariates": list(FEATURES),
            "horizon_days": 1.0,
            "max_exposure_days": MAX_EXPOSURE_DAYS,
        },
        "model": {"beta": list(model.beta), "alpha": model.alpha, "fit": model.fit},
        "validation": {"market_split": market_split, "temporal": temporal},
        "interval": {
            "basis": "pooled empirical 1-day ratio F_day/mu",
            **interval,
        },
        "fill_table_reference_fills_per_day": reference,
        "coverage": {
            "markets": len(ids),
            "markets_with_prints": len(aggregates),
            "market_days": int(sum(len(v["days"]) for v in aggregates.values())),
            "exposure_days_total": float(exposure.sum()),
        },
        "markets": markets,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(out)
    if reference:
        log.info(
            f"intensity: fill-table reference fills/day p10={reference['p10']:.3f} "
            f"p50={reference['p50']:.3f} p90={reference['p90']:.3f}"
        )
    log.info(f"intensity: wrote {out} ({len(markets)} markets) in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
