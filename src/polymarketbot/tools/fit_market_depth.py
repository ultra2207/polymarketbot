"""Fit per-market fillable print-size depth over every census market.

Reads the same backfill prints as ``fit_intensity_model`` (30 d historical
plus live-adapted parts merged by ``tape_to_backfill`` under
``data/raw/polymarket_history/backfill/*.parquet``) in two DuckDB passes
(day-median prices, then one per-market aggregation) and writes
``data/derived/market_depth.json``: for every reward-census market, the
distribution of its *fillable* print sizes.

Definitions
-----------
A **fillable print** is exactly the intensity fitter's: size at least the
market's reward flow ``max(5, rewards_min_size)``, at/through the day's
median price, on the side that would hit a touch quote (SELL at/below the
median fills a bid, BUY at/above fills an ask). It is a trade-based upper
bound (no queue), labelled as such in every row's ``basis``.

Buckets are the fill-horizon cells' venue minimum flows,
``DEFAULT_MIN_FLOWS`` from ``tools.ctf_quote_fill_horizon`` (currently
5/20/50/200 shares): disjoint ``[5,20)``, ``[20,50)``, ``[50,200)``,
``[200,inf)`` of fillable print sizes, plus the cumulative
``size >= edge`` counts derived from them. Per market we also store raw
p50/p90/p99 of fillable sizes, total prints/fillable counts, active days
and exposure days (observed span, capped at 120 d like the intensity
fitter).

Shrinkage (partial pooling)
---------------------------
Within-cohort variance is huge - two markets with the same pool size can
differ wildly in popularity and in the sizes that hit them - so a pure
per-market distribution is noise for sparse markets and a pure cohort
distribution erases the signal the artifact exists to capture. Bucket
shares are therefore shrunk with a Dirichlet prior::

    share_b = (count_b + ALPHA0 * prior_b) / (n_fillable + ALPHA0)

``prior_b`` is the leave-one-out share of the market's cohort (category
inferred from its census question; the pooled universe when no category
is present or the cohort has too little data), renormalised over the
buckets attainable at the market's own flow: a market whose flow is
200 never produces a fillable print in ``[5,20)``, so that bucket gets
prior (and shrunk) share exactly 0 rather than borrowed mass. Bucket
means shrink the same way toward the leave-one-out cohort bucket mean.

``ALPHA0 = 20`` pseudo-counts, justified from the cell counts this fit
measures: over the current census the median market has 24 fillable
prints (p90: 171), so a median market's own counts carry
24/(24+20) = 55% weight; a market with a single fillable print keeps
95% cohort prior (its one bucket is evidence, not a distribution) and a
p90 market is 90% its own. Prior totals below ``MIN_PRIOR_N`` fall back
to the pooled universe, marked in ``cohort_basis``.

Markets with zero prints appear with ``n_fillable = 0``, null quantiles
and pure-prior shrunk shares, ``basis`` naming them insufficient data:
the depth consumer refuses them (see
``strategy.reward.depth_economics``) because genuine zero volume vs
short observation is the intensity artifact's classification to make.

Usage::

    python -m polymarketbot.tools.fit_market_depth
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa

from polymarketbot.logs import get_logger
from polymarketbot.tools.ctf_quote_fill_horizon import DEFAULT_MIN_FLOWS

log = get_logger("tools.fit_market_depth")

ROOT = Path(__file__).resolve().parents[3]
CENSUS = ROOT / "data" / "derived" / "reward_market_measurements.json"
PRINTS = ROOT / "data" / "raw" / "polymarket_history" / "backfill" / "*.parquet"
OUT = ROOT / "data" / "derived" / "market_depth.json"

#: Dirichlet prior total pseudo-count for bucket shares (and bucket
#: means). See module docstring for the cell-count justification.
ALPHA0 = 20.0
#: Minimum leave-one-out fillable prints for a category cohort prior;
#: below this the pooled universe prior is used instead.
MIN_PRIOR_N = 100
#: Exposure cap, shared with the intensity fitter.
MAX_EXPOSURE_DAYS = 120.0

EDGES: tuple[float, ...] = tuple(sorted(float(e) for e in DEFAULT_MIN_FLOWS))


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


def _fillable_sql() -> str:
    return (
        "p.size >= c.flow AND ("
        "(upper(p.side) = 'SELL' AND p.price <= day_mid.mid) OR "
        "(upper(p.side) = 'BUY' AND p.price >= day_mid.mid))"
    )


def _bucket_condition(i: int) -> str:
    lo = EDGES[i]
    if i + 1 < len(EDGES):
        return f"p.size >= {lo:g} AND p.size < {EDGES[i + 1]:g}"
    return f"p.size >= {lo:g}"


def _market_aggregates(
    rows: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """One DuckDB aggregation pass over fillable prints, per census market."""
    census = [
        {
            "condition_id": cid,
            "flow": max(5.0, float(row.get("min_size") or 5.0)),
        }
        for cid, row in rows.items()
    ]
    fillable = _fillable_sql()
    bucket_counts = ", ".join(
        f"count(*) FILTER (WHERE {fillable} AND {_bucket_condition(i)}) AS b{i}_n"
        for i in range(len(EDGES))
    )
    bucket_sums = ", ".join(
        f"coalesce(sum(p.size) FILTER (WHERE {fillable} AND {_bucket_condition(i)}), 0.0) AS b{i}_sum"
        for i in range(len(EDGES))
    )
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
    query = f"""
        SELECT p.condition_id,
               count(*) AS n_prints,
               count(DISTINCT day_mid.day) AS active_days,
               min(day_mid.day) AS first_day,
               max(day_mid.day) AS last_day,
               count(*) FILTER (WHERE {fillable}) AS n_fillable,
               count(*) FILTER (WHERE {fillable} AND upper(p.side) = 'SELL') AS n_bid,
               count(*) FILTER (WHERE {fillable} AND upper(p.side) = 'BUY') AS n_ask,
               avg(p.size) FILTER (WHERE {fillable}) AS mean_fillable_size,
               quantile_cont(p.size, 0.5) FILTER (WHERE {fillable}) AS q50,
               quantile_cont(p.size, 0.9) FILTER (WHERE {fillable}) AS q90,
               quantile_cont(p.size, 0.99) FILTER (WHERE {fillable}) AS q99,
               {bucket_counts},
               {bucket_sums}
        FROM read_parquet('{PRINTS}') p
        JOIN day_mid
          ON day_mid.condition_id = p.condition_id
         AND day_mid.day = CAST(floor(p.timestamp / 86400) AS BIGINT)
        JOIN census c ON c.condition_id = p.condition_id
        WHERE p.timestamp > 0
        GROUP BY p.condition_id
        """
    out: dict[str, dict[str, Any]] = {}
    for row in con.execute(query).fetchall():
        agg: dict[str, Any] = {
            "n_prints": int(row[1]),
            "active_days": int(row[2]),
            "first_day": int(row[3]) if row[3] is not None else None,
            "last_day": int(row[4]) if row[4] is not None else None,
            "n_fillable": int(row[5]),
            "n_bid": int(row[6]),
            "n_ask": int(row[7]),
            "mean_fillable_size": float(row[8]) if row[8] is not None else None,
            "q50": float(row[9]) if row[9] is not None else None,
            "q90": float(row[10]) if row[10] is not None else None,
            "q99": float(row[11]) if row[11] is not None else None,
            "bucket_counts": [int(v) for v in row[12 : 12 + len(EDGES)]],
            "bucket_sums": [float(v or 0.0) for v in row[12 + len(EDGES) :]],
        }
        out[str(row[0]).lower()] = agg
    return out


def _attainable(i: int, flow: float) -> bool:
    hi = EDGES[i + 1] if i + 1 < len(EDGES) else math.inf
    return hi > flow


def _prior_shares_and_means(
    own_counts: list[int],
    own_sums: list[float],
    flow: float,
    cohort_counts: list[int],
    cohort_sums: list[int] | list[float],
    pooled_counts: list[int],
    pooled_sums: list[int] | list[float],
) -> tuple[list[float], list[float], str]:
    """Leave-one-out prior bucket shares/means for one market, flow-aware."""
    nb = len(EDGES)
    cohort_loo = [max(0, cohort_counts[i] - own_counts[i]) for i in range(nb)]
    if sum(cohort_loo) >= MIN_PRIOR_N:
        loo_counts, loo_sums = cohort_loo, [
            max(0.0, float(cohort_sums[i]) - own_sums[i]) for i in range(nb)
        ]
        basis = "category"
    else:
        loo_counts = [max(0, pooled_counts[i] - own_counts[i]) for i in range(nb)]
        loo_sums = [max(0.0, float(pooled_sums[i]) - own_sums[i]) for i in range(nb)]
        basis = "pooled"
    shares = [0.0] * nb
    attainable_total = sum(loo_counts[i] for i in range(nb) if _attainable(i, flow))
    if attainable_total > 0:
        for i in range(nb):
            if _attainable(i, flow):
                shares[i] = loo_counts[i] / attainable_total
    else:
        live = [i for i in range(nb) if _attainable(i, flow)]
        for i in live:
            shares[i] = 1.0 / len(live) if live else 0.0
    means: list[float] = []
    for i in range(nb):
        if loo_counts[i] > 0:
            means.append(loo_sums[i] / loo_counts[i])
        elif sum(loo_sums) > 0 and sum(c for c in loo_counts) > 0:
            means.append(sum(loo_sums) / sum(loo_counts))
        else:
            means.append(float(EDGES[i]))
    return shares, means, basis


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fit per-market fillable print-size depth")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--alpha0", type=float, default=ALPHA0)
    args = ap.parse_args(argv)
    alpha0 = float(args.alpha0)
    if not (alpha0 > 0.0):
        raise SystemExit("--alpha0 must be positive")

    started = time.time()
    rows = _census_rows()
    log.info(f"depth: census markets={len(rows)} edges={list(EDGES)} alpha0={alpha0:g}")
    aggregates = _market_aggregates(rows)
    log.info(
        f"depth: markets with prints={len(aggregates)} "
        f"with fillable={sum(1 for a in aggregates.values() if a['n_fillable'] > 0)}"
    )

    # Cohort / pooled bucket totals over fillable prints.
    cohorts: dict[str, dict[str, Any]] = {}
    pooled_counts = [0] * len(EDGES)
    pooled_sums = [0.0] * len(EDGES)
    cats: dict[str, str] = {}
    for cid, row in rows.items():
        cat = _category(str(row.get("question") or ""))
        cats[cid] = cat
        agg = aggregates.get(cid)
        if not agg:
            cohorts.setdefault(cat, {"n": 0, "counts": [0] * len(EDGES), "sums": [0.0] * len(EDGES), "markets": 0})
            cohorts[cat]["markets"] += 1
            continue
        entry = cohorts.setdefault(
            cat, {"n": 0, "counts": [0] * len(EDGES), "sums": [0.0] * len(EDGES), "markets": 0}
        )
        entry["markets"] += 1
        entry["n"] += agg["n_fillable"]
        for i in range(len(EDGES)):
            entry["counts"][i] += agg["bucket_counts"][i]
            entry["sums"][i] += agg["bucket_sums"][i]
            pooled_counts[i] += agg["bucket_counts"][i]
            pooled_sums[i] += agg["bucket_sums"][i]

    markets: dict[str, dict[str, Any]] = {}
    fillable_ns: list[int] = []
    for cid, row in rows.items():
        cat = cats[cid]
        flow = max(5.0, float(row.get("min_size") or 5.0))
        agg = aggregates.get(cid)
        counts = list(agg["bucket_counts"]) if agg else [0] * len(EDGES)
        sums = list(agg["bucket_sums"]) if agg else [0.0] * len(EDGES)
        n = int(agg["n_fillable"]) if agg else 0
        fillable_ns.append(n)
        cohort = cohorts.get(cat) or {"n": 0, "counts": [0] * len(EDGES), "sums": [0.0] * len(EDGES)}
        prior_shares, prior_means, prior_basis = _prior_shares_and_means(
            counts, sums, flow, cohort["counts"], cohort["sums"], pooled_counts, pooled_sums
        )
        denom = n + alpha0
        shrunk = [(counts[i] + alpha0 * prior_shares[i]) / denom if denom > 0 else 0.0 for i in range(len(EDGES))]
        total_shrunk = sum(shrunk)
        if total_shrunk > 0:
            shrunk = [s / total_shrunk for s in shrunk]
        shrunk_means = [
            (sums[i] + alpha0 * prior_means[i]) / (counts[i] + alpha0) for i in range(len(EDGES))
        ]
        raw_shares = [(counts[i] / n if n > 0 else 0.0) for i in range(len(EDGES))]
        cum_ge_counts = {
            f"ge_{EDGES[i]:g}": int(sum(counts[i:])) for i in range(len(EDGES))
        }
        cum_ge_shrunk = {
            f"ge_{EDGES[i]:g}": float(sum(shrunk[i:])) for i in range(len(EDGES))
        }
        span = (
            float(agg["last_day"] - agg["first_day"] + 1)
            if agg and agg["first_day"] is not None and agg["last_day"] is not None
            else 0.0
        )
        exposure = min(span, MAX_EXPOSURE_DAYS) if span > 0 else 0.0
        own_weight = n / denom if denom > 0 else 0.0
        if n <= 0:
            basis = (
                "insufficient_data: zero fillable prints (size >= flow, at/through "
                "day median, touch side); shrunk shares are the pure "
                f"{prior_basis} prior (alpha0={alpha0:g}) and the depth "
                "consumer refuses this market - zero-volume classification "
                "applies upstream"
            )
        else:
            basis = (
                "upper_bound_touch_no_queue; fillable prints size >= "
                f"flow={flow:g} shrunk toward {prior_basis} prior "
                f"(cohort={cat}, leave-one-out, alpha0={alpha0:g}, "
                f"own_weight={own_weight:.2f})"
            )
        markets[cid] = {
            "category": cat,
            "cohort": cat if prior_basis == "category" else "pooled",
            "cohort_basis": prior_basis,
            "flow": flow,
            "n_prints": int(agg["n_prints"]) if agg else 0,
            "n_fillable": n,
            "n_bid_fillable": int(agg["n_bid"]) if agg else 0,
            "n_ask_fillable": int(agg["n_ask"]) if agg else 0,
            "active_days": int(agg["active_days"]) if agg else 0,
            "exposure_days": float(exposure),
            "span_days": float(span),
            "first_day_epoch": agg["first_day"] if agg else None,
            "last_day_epoch": agg["last_day"] if agg else None,
            "bucket_counts": counts,
            "bucket_size_sums": sums,
            "bucket_shares": raw_shares,
            "bucket_shares_prior": prior_shares,
            "bucket_shares_shrunk": shrunk,
            "bucket_mean_size": [
                (sums[i] / counts[i] if counts[i] > 0 else None) for i in range(len(EDGES))
            ],
            "bucket_mean_size_shrunk": shrunk_means,
            "cum_ge_counts": cum_ge_counts,
            "cum_ge_shares_shrunk": cum_ge_shrunk,
            "mean_fillable_size": agg["mean_fillable_size"] if agg else None,
            "size_quantiles": {
                "p50": agg["q50"] if agg else None,
                "p90": agg["q90"] if agg else None,
                "p99": agg["q99"] if agg else None,
            },
            "own_weight": float(own_weight),
            "basis": basis,
        }

    positive = sorted(v for v in fillable_ns if v > 0)
    coverage = {
        "markets": len(markets),
        "markets_with_prints": len(aggregates),
        "markets_with_fillable": len(positive),
        "markets_zero_prints": sum(1 for c in markets if markets[c]["n_prints"] == 0),
        "markets_zero_fillable": sum(1 for v in fillable_ns if v == 0),
        "total_prints": int(sum(m["n_prints"] for m in markets.values())),
        "total_fillable": int(sum(fillable_ns)),
        "n_fillable_median": float(statistics.median(fillable_ns)) if fillable_ns else 0.0,
        "n_fillable_p90": float(positive[int(0.9 * (len(positive) - 1))]) if positive else 0.0,
        "n_fillable_max": float(max(fillable_ns)) if fillable_ns else 0.0,
        "cohorts": {
            name: {
                "markets": int(entry["markets"]),
                "n_fillable": int(entry["n"]),
                "bucket_counts": [int(v) for v in entry["counts"]],
            }
            for name, entry in sorted(cohorts.items())
        },
    }
    bucket_labels = [
        f"[{EDGES[i]:g},{EDGES[i + 1]:g})" if i + 1 < len(EDGES) else f"[{EDGES[i]:g},inf)"
        for i in range(len(EDGES))
    ]
    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "definition": {
            "fillable": (
                "size >= max(5, rewards_min_size), at/through the day's median "
                "price, on the side that would hit a touch quote (SELL <= median "
                "fills bid, BUY >= median fills ask); queue ignored"
            ),
            "bucket_edges": list(EDGES),
            "bucket_labels": bucket_labels,
            "source_min_flows": "tools.ctf_quote_fill_horizon.DEFAULT_MIN_FLOWS",
            "alpha0": alpha0,
            "shrinkage": (
                "share_b = (count_b + alpha0 * prior_b) / (n_fillable + alpha0); "
                "prior_b is the leave-one-out cohort (category from census "
                "question, else pooled) bucket share renormalised over "
                "buckets attainable at the market's flow; bucket means shrink "
                "identically toward the leave-one-out cohort bucket mean"
            ),
            "min_prior_n": MIN_PRIOR_N,
            "max_exposure_days": MAX_EXPOSURE_DAYS,
            "quantiles": "raw (unshrunk) p50/p90/p99 of fillable print sizes; null when n_fillable=0",
        },
        "coverage": coverage,
        "markets": markets,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    tmp.replace(out)
    log.info(
        f"depth: wrote {out} markets={len(markets)} "
        f"with_fillable={coverage['markets_with_fillable']} "
        f"total_fillable={coverage['total_fillable']} "
        f"median_n={coverage['n_fillable_median']:.0f} "
        f"p90_n={coverage['n_fillable_p90']:.0f} in {time.time() - started:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
