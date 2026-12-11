"""Fit a prints-only route-fraction proxy from the historical backfill.

Bridge artifact, not a measurement: while live-classified pathway fractions
(``deskew_pathways.json``, fit from the recorded book tape) accumulate, this
tool replays the same fractional classifier over backfill prints alone, using
a pseudo-book reconstructed from prints, and writes a separate artifact
``data/derived/route_proxy.json``. It never writes the measured artifact.

Pseudo-book per token:

* pseudo-mid(t) is the price of the last print of that token strictly before
  ``t``; a print older than :data:`LOOKBACK_S` (1 h) before ``t`` leaves no
  pseudo-mid at ``t`` (no stale fills are fabricated);
* pseudo-spread is measured from the live tape: the median quoted spread
  (``best_ask - best_bid`` over book/price_change rows) of the market's own
  tokens, falling back to the median of per-market medians in the market's
  census cohort, then to the pooled median. The basis is recorded per market
  (``spread_basis``);
* pseudo-bid = pseudo-mid - spread/2, pseudo-ask = pseudo-mid + spread/2.

Eligible fills mirror the measured classifier (``fit_deskew_pathways``): a
SELL print at or below the held leg's pseudo-bid. Subsequent prints are walked
in time order within the same measured holding horizon the pathways fit uses
(read from the deskew calibration diagnostics the same way): opposite-leg
SELLs at/below the resting pseudo-bid complete against it, same-leg BUYs
at/above the resting pseudo-ask complete against that ask. Attribution is
identical to the measured classifier: opposite total >= held size -> whole
fill ``merge``; else passive completions -> ``maker_pair`` and the remainder
is ``taker_pair`` when a crossable pseudo-book exists at the deadline
(held and opposite pseudo-mids both within the lookback at the deadline and
the opposite pseudo-ask < 1), else ``hold_to_resolution``; a resolution
inside the horizon sends the remainder to ``hold_to_resolution``. Fractions
sum to 1 per fill.

Backfill prints that duplicate live-tape prints are excluded before replay.
The tape's ``transaction_hash`` column is null on the retained parts
(measured at fit time and reported in the artifact header), so the exact
dedupe key is the transaction hash where present, else the full print tuple
``(condition_id, token_id, recv_ts_ns, price, size, side)`` -- live parts are
verbatim copies of tape rows, so the tuple matches exactly. The overlap count
is reported; nothing is excluded on a time cutoff guess.

Per market the artifact carries raw proxy ``weights`` and ``sample`` (no
shrinkage; blending happens at the consumer), expected-fraction-completed
checkpoints ``F`` at 376 s / 30 m / 1 h / 7 h from the same replay (passive
completion fraction accumulated by each checkpoint, averaged over fills),
``spread_basis`` and the print ``window``.

Validation runs in the same fit: on markets whose measured (pathways-artifact)
sample is >= 3 and that also have proxy fills, proxy weights are compared to
the measured posterior weights and to the cohort prior. The header records
per-route MAE and bias for both, the market count, and the derived discount
``clamp(1 - MAE_total, 0.05, 1.0)`` where ``MAE_total`` is the mean over
markets of the L1 distance between proxy and measured weights (summed over
the four routes). Effective proxy sample at the consumer is
``discount * min(sample, cap)``. Fewer than 10 overlap markets -> discount
0.25 (conservative, noted).

Usage
-----
    uv run python -m polymarketbot.tools.fit_route_proxy
"""

from __future__ import annotations

import argparse
import json
import math
from bisect import bisect_left
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.deskew_cost import (
    DESKEW_CALIBRATION_ARTIFACT,
    PATHWAYS,
    PATHWAYS_ARTIFACT,
    load_deskew_diagnostics,
)
from polymarketbot.strategy.reward.scanner.candidates import infer_market_category

log = get_logger("fit_route_proxy")

CENSUS_ARTIFACT = Path("data/derived/reward_market_measurements.json")
BACKFILL_GLOB = "data/raw/polymarket_history/backfill/*.parquet"
TAPE_TRADES_GLOB = "data/tape/clob_trades/date=*/hour=*/*.parquet"
TAPE_EVENTS_GLOB = "data/tape/clob_events/date=*/hour=*/*.parquet"
PROXY_ARTIFACT = Path("data/derived/route_proxy.json")

#: Pseudo-mid staleness bound: a token with no print in the last hour has no
#: pseudo-book. Documented here and in the artifact header.
LOOKBACK_S = 3600.0

#: Expected-fraction-completed checkpoints (the first is the measured horizon
#: rounded to seconds at fit time only if it differs; see ``_checkpoints_ns``).
CHECKPOINT_LABELS = ("376s", "30m", "1h", "7h")

#: Cap on effective proxy pseudo-counts at the consumer (artifact header).
EFFECTIVE_SAMPLE_CAP = 20

#: Minimum measured sample for a market to enter overlap validation.
VALIDATION_MIN_MEASURED_SAMPLE = 3

#: Minimum overlap markets before the MAE-derived discount is trusted.
VALIDATION_MIN_MARKETS = 10

_TOL = 1e-9
_NS_PER_S = 1_000_000_000


def _load_census(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise SystemExit(f"{path} carries no candidates")
    markets: dict[str, dict[str, Any]] = {}
    for row in candidates:
        cid = str(row.get("condition_id") or "")
        if cid:
            markets[cid] = row
    if not markets:
        raise SystemExit(f"{path} carries no condition_id")
    log.info(f"census: {len(markets)} markets")
    return markets


def _print_key(cid: str, token: str, ts: int, price: float, size: float, side: str) -> tuple[Any, ...]:
    return (cid, token, int(ts), round(float(price), 10), round(float(size), 6), str(side).upper())


def _load_tape_keys(con: duckdb.DuckDBPyConnection) -> tuple[set[str], set[tuple[Any, ...]], int, int]:
    """Tape dedupe keys: non-null transaction hashes and exact print tuples."""
    rows = con.execute(
        f"""
        select condition_id, asset_id, recv_ts_ns, price, size, side, transaction_hash
        from read_parquet('{TAPE_TRADES_GLOB}', union_by_name=true)
        where price > 0 and size > 0
        """
    ).fetchall()
    hashes: set[str] = set()
    keys: set[tuple[Any, ...]] = set()
    min_ts = 0
    for cid, asset_id, ts, price, size, side, tx_hash in rows:
        if tx_hash:
            hashes.add(str(tx_hash))
        keys.add(_print_key(str(cid), str(asset_id), int(ts), float(price), float(size), str(side)))
        ts_int = int(ts)
        min_ts = ts_int if min_ts == 0 else min(min_ts, ts_int)
    log.info(
        f"tape prints: {len(rows)} rows, {len(hashes)} non-null transaction hashes, "
        f"{len(keys)} exact print keys"
    )
    return hashes, keys, len(rows), min_ts


def _load_market_spreads(
    con: duckdb.DuckDBPyConnection, markets: dict[str, dict[str, Any]]
) -> dict[str, float]:
    """Per-market median quoted spread from live tape book events, per token.

    Median spread per token over all retained book rows, then the median of
    the market's token medians. Tokens absent from the tape contribute none.
    """
    rows = con.execute(
        f"""
        select asset_id, median(best_ask - best_bid) as spread
        from read_parquet('{TAPE_EVENTS_GLOB}', union_by_name=true)
        where best_bid is not null and best_ask is not null
          and best_bid > 0 and best_ask > 0 and best_bid < best_ask
        group by asset_id
        """
    ).fetchall()
    token_spread = {str(asset): float(spread) for asset, spread in rows if spread is not None}
    log.info(f"tape spreads: median quoted spread for {len(token_spread)} tokens")
    spreads: dict[str, float] = {}
    for cid, row in markets.items():
        vals = [
            token_spread[token]
            for token in (str(row.get("yes_token") or ""), str(row.get("no_token") or ""))
            if token in token_spread
        ]
        if vals:
            spreads[cid] = float(np.median(vals))
    return spreads


def _load_backfill(
    con: duckdb.DuckDBPyConnection, condition_ids: list[str]
) -> dict[str, list[tuple[int, str, float, float, str, int]]]:
    """Backfill prints for census markets, sorted per market by event time.

    Event time is the venue ``timestamp`` (epoch seconds): the historical
    parts' ``recv_ts_ns`` is ingestion-sequential, not event time (measured:
    consecutive rows microseconds apart in recv time span hours-to-days in
    venue time), so replaying on recv time would fabricate completions
    inside the horizon. ``recv_ts_ns`` is carried only for the exact
    tape-overlap dedupe key, where live parts hold verbatim tape rows.
    """
    rows = con.execute(
        """
        select condition_id, token_id, recv_ts_ns, timestamp, price, size, side
        from read_parquet(?)
        where condition_id in (select unnest(?)) and price > 0 and size > 0
          and timestamp is not null and timestamp > 0
        order by condition_id, timestamp, recv_ts_ns
        """,
        [BACKFILL_GLOB, condition_ids],
    ).fetchall()
    grouped: dict[str, list[tuple[int, str, float, float, str, int]]] = defaultdict(list)
    for cid, token, recv_ts, venue_ts, price, size, side in rows:
        grouped[str(cid)].append(
            (
                int(venue_ts) * _NS_PER_S,
                str(token),
                float(price),
                float(size),
                str(side).upper(),
                int(recv_ts),
            )
        )
    log.info(f"backfill: {len(rows)} prints over {len(grouped)} census markets")
    return grouped


class _PseudoBook:
    """Last-print pseudo-mids per token (strictly-before, 1 h lookback)."""

    def __init__(self, trades: list[tuple[int, str, float, float, str, int]], lookback_ns: int) -> None:
        self._lookback_ns = lookback_ns
        per_token: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for ts, token, price, _size, _side, _recv in trades:
            per_token[token].append((ts, price))
        self._series: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for token, items in per_token.items():
            ts_arr = np.fromiter((i[0] for i in items), dtype=np.int64, count=len(items))
            price_arr = np.fromiter((i[1] for i in items), dtype=float, count=len(items))
            self._series[token] = (ts_arr, price_arr)

    def mid_at(self, token: str, ts_ns: int) -> float | None:
        series = self._series.get(token)
        if series is None:
            return None
        ts_arr, price_arr = series
        index = int(np.searchsorted(ts_arr, ts_ns, side="left")) - 1
        if index < 0 or ts_ns - int(ts_arr[index]) > self._lookback_ns:
            return None
        return float(price_arr[index])


def _classify_market(
    row: dict[str, Any],
    trades: list[tuple[int, str, float, float, str, int]],
    spread: float,
    horizon_ns: int,
    checkpoints_ns: list[int],
    lookback_ns: int,
) -> tuple[dict[str, float], int, dict[str, float]]:
    """Replay eligible pseudo-fills; return fraction sums, n fills, F sums."""
    counts: dict[str, float] = {p: 0.0 for p in PATHWAYS}
    f_sums: dict[str, float] = {label: 0.0 for label in CHECKPOINT_LABELS}
    yes = str(row.get("yes_token") or "")
    no = str(row.get("no_token") or "")
    if not yes or not no or not trades:
        return counts, 0, f_sums
    try:
        end_ts = float(row.get("explicit_event_ts"))
        end_ns = int(end_ts * _NS_PER_S) if math.isfinite(end_ts) and end_ts > 0 else None
    except (TypeError, ValueError):
        end_ns = None
    try:
        quote_size = float(row.get("quote_size") or row.get("min_size") or 0.0)
    except (TypeError, ValueError):
        quote_size = 0.0
    half = spread / 2.0
    book = _PseudoBook(trades, lookback_ns)
    max_walk_ns = max(checkpoints_ns)
    ts_list = [t[0] for t in trades]
    classified = 0
    for index, (ts, asset_id, price, size, side, _recv) in enumerate(trades):
        if side != "SELL" or (asset_id != yes and asset_id != no):
            continue
        opposite = no if asset_id == yes else yes
        mid_held = book.mid_at(asset_id, ts)
        mid_opp = book.mid_at(opposite, ts)
        if mid_held is None or mid_opp is None or not (0.0 < mid_held < 1.0 and 0.0 < mid_opp < 1.0):
            continue
        bid_held = mid_held - half
        ask_held = mid_held + half
        bid_opp = mid_opp - half
        if price > bid_held + _TOL:
            continue
        held_size = min(float(size), quote_size) if quote_size > 0.0 else float(size)
        if held_size <= 0.0:
            continue
        deadline = ts + horizon_ns
        walk_end_idx = bisect_left(ts_list, ts + max_walk_ns, lo=index + 1)
        remaining = held_size
        opp_filled_h = 0.0
        held_filled_h = 0.0
        filled_total = 0.0
        cp_index = 0
        cp_filled: dict[str, float] = {}
        for ts2, asset2, price2, size2, side2, _recv2 in trades[index + 1 : walk_end_idx]:
            while cp_index < len(checkpoints_ns) and ts2 > ts + checkpoints_ns[cp_index]:
                cp_filled[CHECKPOINT_LABELS[cp_index]] = min(filled_total / held_size, 1.0)
                cp_index += 1
            if remaining <= _TOL:
                break
            filled = 0.0
            is_opp = asset2 == opposite and side2 == "SELL" and price2 <= bid_opp + _TOL
            is_held = asset2 == asset_id and side2 == "BUY" and price2 >= ask_held - _TOL
            if is_opp or is_held:
                filled = min(float(size2), remaining)
                remaining -= filled
                filled_total += filled
                if ts2 <= deadline:
                    if is_opp:
                        opp_filled_h += filled
                    else:
                        held_filled_h += filled
        while cp_index < len(checkpoints_ns):
            cp_filled[CHECKPOINT_LABELS[cp_index]] = min(filled_total / held_size, 1.0)
            cp_index += 1
        for label in CHECKPOINT_LABELS:
            f_sums[label] += cp_filled[label]
        fractions: dict[str, float] = {p: 0.0 for p in PATHWAYS}
        # Attribution is the horizon snapshot only; the walk above continues
        # to 7h solely for the F checkpoints.
        remaining_h = held_size - opp_filled_h - held_filled_h
        if opp_filled_h + _TOL >= held_size:
            fractions["merge"] = 1.0
        else:
            fractions["maker_pair"] = (opp_filled_h + held_filled_h) / held_size
            if remaining_h > _TOL:
                if end_ns is not None and end_ns - ts <= horizon_ns:
                    remainder_pathway = "hold_to_resolution"
                else:
                    mid_held_end = book.mid_at(asset_id, deadline)
                    mid_opp_end = book.mid_at(opposite, deadline)
                    crossable = (
                        mid_held_end is not None
                        and mid_opp_end is not None
                        and mid_held_end - half > 0.0
                        and mid_opp_end + half < 1.0
                    )
                    remainder_pathway = (
                        "taker_pair" if crossable else "hold_to_resolution"
                    )
                fractions[remainder_pathway] += remaining_h / held_size
        total_fraction = sum(fractions.values())
        assert abs(total_fraction - 1.0) <= 1e-9, (ts, fractions)
        for pathway in PATHWAYS:
            counts[pathway] += fractions[pathway]
        classified += 1
    return counts, classified, f_sums


def _fractions(counts: dict[str, float]) -> dict[str, float]:
    total = sum(float(counts.get(p, 0.0)) for p in PATHWAYS)
    if total <= 0.0:
        return {p: 0.0 for p in PATHWAYS}
    return {p: float(counts.get(p, 0.0)) / total for p in PATHWAYS}


def _validation(
    proxy_markets: dict[str, dict[str, Any]],
    pathways_payload: dict[str, Any],
    cohort_of: dict[str, str],
) -> dict[str, Any]:
    """Overlap comparison vs measured posterior weights and the cohort prior."""
    measured = pathways_payload.get("markets") or {}
    cohorts = pathways_payload.get("cohorts") or {}
    mae_proxy: dict[str, list[float]] = {p: [] for p in PATHWAYS}
    mae_cohort: dict[str, list[float]] = {p: [] for p in PATHWAYS}
    bias_proxy: dict[str, list[float]] = {p: [] for p in PATHWAYS}
    l1_proxy: list[float] = []
    l1_cohort: list[float] = []
    n = 0
    for cid, proxy_row in proxy_markets.items():
        measured_row = measured.get(cid)
        if not isinstance(measured_row, dict):
            continue
        if int(measured_row.get("sample") or 0) < VALIDATION_MIN_MEASURED_SAMPLE:
            continue
        measured_w = measured_row.get("weights") or {}
        proxy_w = proxy_row["weights"]
        cohort_w = cohorts.get(cohort_of.get(cid, "")) or {}
        dist_proxy = 0.0
        dist_cohort = 0.0
        for pathway in PATHWAYS:
            target = float(measured_w.get(pathway, 0.0))
            diff_proxy = float(proxy_w.get(pathway, 0.0)) - target
            mae_proxy[pathway].append(abs(diff_proxy))
            bias_proxy[pathway].append(diff_proxy)
            dist_proxy += abs(diff_proxy)
            if cohort_w:
                diff_cohort = float(cohort_w.get(pathway, 0.0)) - target
                mae_cohort[pathway].append(abs(diff_cohort))
                dist_cohort += abs(diff_cohort)
        l1_proxy.append(dist_proxy)
        if cohort_w:
            l1_cohort.append(dist_cohort)
        n += 1

    def _mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    mae_total = _mean(l1_proxy)
    mae_cohort_total = _mean(l1_cohort)
    if n < VALIDATION_MIN_MARKETS:
        discount = 0.25
        discount_basis = (
            f"conservative 0.25: only {n} overlap markets "
            f"(< {VALIDATION_MIN_MARKETS} required for the MAE-derived discount)"
        )
    else:
        discount = max(0.05, min(1.0, 1.0 - mae_total))
        discount_basis = (
            "clamp(1 - MAE_total, 0.05, 1.0) where MAE_total is the mean L1 "
            "distance (summed over routes) between proxy and measured weights "
            f"over {n} overlap markets: 1 - {mae_total:.6f} = {1.0 - mae_total:.6f}"
        )
    return {
        "n_markets": n,
        "min_measured_sample": VALIDATION_MIN_MEASURED_SAMPLE,
        "mae_per_route": {p: round(_mean(v), 12) for p, v in mae_proxy.items()},
        "bias_per_route": {p: round(_mean(v), 12) for p, v in bias_proxy.items()},
        "mae_total_l1_mean": round(mae_total, 12),
        "cohort_mae_per_route": {p: round(_mean(v), 12) for p, v in mae_cohort.items()},
        "cohort_mae_total_l1_mean": round(mae_cohort_total, 12),
        "proxy_worse_than_cohort": bool(l1_cohort) and mae_total > mae_cohort_total,
        "discount": round(float(discount), 12),
        "discount_formula": "clamp(1 - MAE_total, 0.05, 1.0); 0.25 conservative if overlap markets < 10",
        "discount_basis": discount_basis,
        "effective_sample": "discount * min(proxy_sample, effective_sample_cap)",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--census", type=Path, default=CENSUS_ARTIFACT)
    parser.add_argument("--pathways", type=Path, default=PATHWAYS_ARTIFACT)
    parser.add_argument("--out", type=Path, default=PROXY_ARTIFACT)
    args = parser.parse_args(argv)

    started = datetime.now(UTC)
    markets = _load_census(args.census)
    diagnostics = load_deskew_diagnostics(DESKEW_CALIBRATION_ARTIFACT)
    if diagnostics is None:
        raise SystemExit(
            "deskew calibration diagnostics absent: the measured holding "
            "horizon is required to classify a fill's pathway"
        )
    horizon_ns = round(diagnostics.holding_horizon_s * _NS_PER_S)
    # Fixed F checkpoints (376s is the pathways-fit horizon vintage; the
    # classification horizon above is read live from diagnostics).
    checkpoints_ns = [
        376 * _NS_PER_S,
        30 * 60 * _NS_PER_S,
        60 * 60 * _NS_PER_S,
        7 * 60 * 60 * _NS_PER_S,
    ]
    log.info(
        f"measured holding horizon {diagnostics.holding_horizon_s:.3f}s ({horizon_ns} ns)"
    )

    con = duckdb.connect()
    con.execute("SET threads = 4")
    tape_hashes, tape_keys, tape_prints, tape_min_ns = _load_tape_keys(con)
    market_spreads = _load_market_spreads(con, markets)
    backfill = _load_backfill(con, sorted(markets))
    con.close()

    cohort_of = {
        cid: infer_market_category(str(row.get("question") or ""))
        for cid, row in markets.items()
    }
    spreads_by_cohort: dict[str, list[float]] = defaultdict(list)
    for cid, spread in market_spreads.items():
        spreads_by_cohort[cohort_of[cid]].append(spread)
    cohort_spread = {
        name: float(np.median(vals)) for name, vals in spreads_by_cohort.items() if vals
    }
    pooled_spread = (
        float(np.median(list(market_spreads.values()))) if market_spreads else None
    )
    if pooled_spread is None:
        raise SystemExit("no measured quoted spread in the live tape to build a pseudo-book")

    lookback_ns = round(LOOKBACK_S * _NS_PER_S)
    out_markets: dict[str, dict[str, Any]] = {}
    total_fills = 0
    overlap_excluded = 0
    window_min_ns: int | None = None
    window_max_ns: int | None = None
    for cid in sorted(backfill):
        raw_trades = backfill[cid]
        trades: list[tuple[int, str, float, float, str, int]] = []
        for event_ts, token, price, size, side, recv_ts in raw_trades:
            key = _print_key(cid, token, recv_ts, price, size, side)
            # Live-adapted rows carry no transaction hash (measured above);
            # the exact print tuple on recv time is the dedupe key then
            # (live parts are verbatim tape copies).
            if key in tape_keys:
                overlap_excluded += 1
                continue
            trades.append((event_ts, token, price, size, side, recv_ts))
        if not trades:
            continue
        window_min_ns = trades[0][0] if window_min_ns is None else min(window_min_ns, trades[0][0])
        window_max_ns = trades[-1][0] if window_max_ns is None else max(window_max_ns, trades[-1][0])
        if cid in market_spreads:
            spread, spread_basis = market_spreads[cid], "market"
        elif cohort_of[cid] in cohort_spread:
            spread, spread_basis = cohort_spread[cohort_of[cid]], f"cohort:{cohort_of[cid]}"
        else:
            spread, spread_basis = pooled_spread, "pooled"
        counts, classified, f_sums = _classify_market(
            markets[cid], trades, spread, horizon_ns, checkpoints_ns, lookback_ns
        )
        if classified <= 0:
            continue
        total_fills += classified
        out_markets[cid] = {
            "weights": {p: round(v, 12) for p, v in _fractions(counts).items()},
            "sample": classified,
            "F": {
                label: round(f_sums[label] / classified, 12)
                for label in CHECKPOINT_LABELS
            },
            "spread_basis": spread_basis,
            "spread": round(float(spread), 12),
            "window": [
                datetime.fromtimestamp(trades[0][0] / _NS_PER_S, UTC).isoformat(),
                datetime.fromtimestamp(trades[-1][0] / _NS_PER_S, UTC).isoformat(),
            ],
        }

    pathways_payload = json.loads(args.pathways.read_text(encoding="utf-8"))
    validation = _validation(out_markets, pathways_payload, cohort_of)

    def _fmt(ns: int | None) -> str | None:
        return datetime.fromtimestamp(ns / _NS_PER_S, UTC).isoformat() if ns else None

    artifact = {
        "schema_version": 1,
        "measured_at": datetime.now(UTC).isoformat(),
        "definition": {
            "proxy": "prints-only pseudo-book replay of the measured pathway classifier over backfill prints excluding live-tape overlap; raw fractions, no shrinkage (blending at the consumer)",
            "pseudo_mid": "last print price of the token strictly before t, within 1h lookback, else none",
            "pseudo_spread": "median quoted spread from live tape book events per market token median; cohort median of per-market medians, then pooled median (basis per market)",
            "fill": "SELL print at/below pseudo-bid (pseudo-mid - half spread)",
            "merge": "opposite-leg pseudo-fills totalling >= held size within horizon (whole fill)",
            "maker_pair": "passive completions short of a complete set (opposite pseudo-bid fills + held pseudo-ask fills)",
            "taker_pair": "remainder with a crossable pseudo-book at the deadline (both pseudo-mids within lookback, opposite pseudo-ask < 1)",
            "hold_to_resolution": "remainder with resolution inside the horizon or no crossable pseudo-book at the deadline",
            "F": "mean passive-completed fraction of a fill by each checkpoint, from the same replay walked to 7h",
            "horizon": "measured median round-trip holding time from deskew calibration diagnostics (same source as fit_deskew_pathways)",
        },
        "source": {
            "backfill_glob": BACKFILL_GLOB,
            "tape_trades_glob": TAPE_TRADES_GLOB,
            "tape_events_glob": TAPE_EVENTS_GLOB,
            "census": str(args.census),
            "pathways_artifact": str(args.pathways),
            "holding_horizon_s": diagnostics.holding_horizon_s,
            "checkpoints_s": [c / _NS_PER_S for c in checkpoints_ns],
            "lookback_s": LOOKBACK_S,
            "tape_prints": tape_prints,
            "tape_transaction_hashes_present": len(tape_hashes),
            "tape_min_recv_ts_ns": tape_min_ns,
            "overlap_prints_excluded": overlap_excluded,
            "dedupe": "exact print tuple (condition_id, token_id, recv_ts_ns, price, size, side); tape transaction_hash column is null on retained parts so hash dedupe covers 0 rows (reported, not assumed)",
            "event_time": "venue timestamp (epoch s) x 1e9; backfill recv_ts_ns is ingestion-sequential for historical parts (not event time) and is used only in the dedupe tuple, where live parts hold verbatim tape rows",
            "markets_with_spread": len(market_spreads),
            "pooled_spread": round(pooled_spread, 12),
        },
        "window": [_fmt(window_min_ns), _fmt(window_max_ns)],
        "effective_sample_cap": EFFECTIVE_SAMPLE_CAP,
        "validation": validation,
        "markets": out_markets,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(artifact, sort_keys=True), encoding="utf-8")
    temp.replace(args.out)
    elapsed = (datetime.now(UTC) - started).total_seconds()
    log.info(
        f"wrote {args.out}: {len(out_markets)} markets, {total_fills} pseudo-fills, "
        f"{overlap_excluded} overlap prints excluded, "
        f"validation n={validation['n_markets']} MAE_total={validation['mae_total_l1_mean']} "
        f"cohort_MAE_total={validation['cohort_mae_total_l1_mean']} "
        f"discount={validation['discount']}, {elapsed:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
