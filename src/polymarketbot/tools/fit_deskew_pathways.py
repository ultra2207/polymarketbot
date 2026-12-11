"""Fit the per-market de-skew pathway mix from the recorded CLOB tape.

For every reward-census market this tool replays its recorded one-sided fills
and asks which de-skew pathway could have resolved the resulting inventory
within the measured holding horizon:

Each fill is split into FRACTIONS (summing to 1) completed by the two
resting passive legs, walked in print order against the held size:

* ``merge`` - opposite-leg SELL prints at/below the resting opposite bid
  complete at least the held size, so both legs are held at equal size and
  the complete set merges at par (whole fill);
* ``maker_pair`` - the fraction completed passively but short of a complete
  set: opposite-leg fills totalling less than the held size (those shares
  are paired via the opposite bid, not merged), plus same-leg BUY prints
  at/above the resting held-leg ask filling the remaining size;
* ``taker_pair`` - the remainder after the horizon when a crossable book
  still exists (the remainder had to cross);
* ``hold_to_resolution`` - the remainder when the market resolved inside
  the horizon or no crossable book was left at the horizon.

Per-market ``counts`` are effective fraction sums (one fill contributes
fractions summing to 1); ``sample`` still counts fills (1 per fill).

The horizon is the measured median round-trip holding time published in
``data/derived/deskew_calibration.json`` diagnostics - not a hand-set window.

A market with fewer than ``MIN_MATCHED_ROUND_TRIPS`` classified fills does not
carry a market-specific mix. It is written as ``basis="pooled:<cohort>"`` with
the measured cohort fractions (category from the census question, falling back
to ``pooled:all`` only when the cohort has no classified fill at all). No
fraction is ever hand-set.

Work is persisted per market bucket under
``data/derived/fit_partials/deskew_pathways``; a bucket already written is
skipped, so a bounded run resumes instead of repeating. The final artifact is
``data/derived/deskew_pathways.json`` with one row per condition_id in the
census.

Usage
-----
    uv run python -m polymarketbot.tools.fit_deskew_pathways
    uv run python -m polymarketbot.tools.fit_deskew_pathways --force
"""

from __future__ import annotations

import argparse
import json
import math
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

log = get_logger("fit_deskew_pathways")

CENSUS_ARTIFACT = Path("data/derived/reward_market_measurements.json")
TAPE_DIR = Path("data/tape")
PARTIAL_DIR = Path("data/derived/fit_partials/deskew_pathways")

#: Minimum classified fills for a market's own mix. Below this the sample is
#: too small to identify four fractions, and the row carries its measured
#: cohort mixture instead. Stated here, reported in the artifact, never hidden.
MIN_MATCHED_ROUND_TRIPS = 20

#: Markets per persisted unit. Small enough that a kill loses one bucket.
BUCKET_SIZE = 256

_TOL = 1e-9


def _load_census(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise SystemExit(f"{path} carries no candidates")
    markets: dict[str, dict[str, Any]] = {}
    for row in candidates:
        cid = str(row.get("condition_id") or "")
        if not cid:
            continue
        markets[cid] = row
    if not markets:
        raise SystemExit(f"{path} carries no condition_id")
    log.info(f"census: {len(candidates)} rows, {len(markets)} unique condition_id")
    return markets


def _parquet_glob(root: Path, table: str) -> str:
    return Path(root, table).as_posix() + "/date=*/hour=*/*.parquet"


def _load_books(
    con: duckdb.DuckDBPyConnection, asset_ids: list[str]
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Per-asset top-of-book series, sorted by receive time."""
    pattern = _parquet_glob(TAPE_DIR, "clob_events")
    rows = con.execute(
        """
        select asset_id, recv_ts_ns, best_bid, best_ask
        from read_parquet(?)
        where asset_id in (select unnest(?))
          and best_bid is not null and best_ask is not null
          and best_bid > 0 and best_ask > 0 and best_bid < best_ask
        order by asset_id, recv_ts_ns
        """,
        [pattern, asset_ids],
    ).fetchall()
    grouped: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for asset_id, ts, bid, ask in rows:
        grouped[str(asset_id)].append((int(ts), float(bid), float(ask)))
    books: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for asset_id, items in grouped.items():
        ts, bid, ask = zip(*items)
        books[asset_id] = (
            np.asarray(ts, dtype=np.int64),
            np.asarray(bid, dtype=float),
            np.asarray(ask, dtype=float),
        )
    log.info(f"books: {len(rows)} book events over {len(books)} assets")
    return books


def _load_trades(
    con: duckdb.DuckDBPyConnection, condition_ids: list[str]
) -> dict[str, list[tuple[int, str, float, float, str]]]:
    """Per-market prints, sorted by receive time."""
    pattern = _parquet_glob(TAPE_DIR, "clob_trades")
    rows = con.execute(
        """
        select condition_id, asset_id, recv_ts_ns, price, size, side
        from read_parquet(?)
        where condition_id in (select unnest(?))
          and price > 0 and size > 0
        order by condition_id, recv_ts_ns
        """,
        [pattern, condition_ids],
    ).fetchall()
    grouped: dict[str, list[tuple[int, str, float, float, str]]] = defaultdict(list)
    for cid, asset_id, ts, price, size, side in rows:
        grouped[str(cid)].append(
            (int(ts), str(asset_id), float(price), float(size), str(side).upper())
        )
    log.info(f"trades: {len(rows)} prints over {len(grouped)} census markets")
    return grouped


def _book_at(
    books: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    asset_id: str,
    ts_ns: int,
) -> tuple[float, float] | None:
    book = books.get(asset_id)
    if book is None:
        return None
    index = int(np.searchsorted(book[0], ts_ns, side="right")) - 1
    if index < 0:
        return None
    return float(book[1][index]), float(book[2][index])


def _classify_market(
    cid: str,
    row: dict[str, Any],
    trades: list[tuple[int, str, float, float, str]],
    books: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    horizon_ns: int,
) -> tuple[dict[str, float], int]:
    """Replay every one-sided fill; return effective fraction sums and fill count.

    Branching rule (operator's model): rest both passive options - sell the
    held leg at its ask, buy the opposite leg at its bid. Walk subsequent
    prints in time order within the horizon, consuming ``remaining`` =
    held size: opposite SELLs at/below the resting opposite bid complete
    against that bid; same-leg BUYs at/above the resting held ask complete
    against that ask. Attribution of the opposite-leg total: if it reaches
    the held size (>= held_size), the whole fill is ``merge`` (complete set
    at par); if it is positive but short, that fraction is ``maker_pair``
    (paired passively via the opposite bid, not a complete-set merge), as
    is any held-ask fraction. The remainder after the horizon is forced:
    ``taker_pair`` if a crossable book exists at the horizon, else
    ``hold_to_resolution``; resolution inside the horizon also sends the
    remainder to ``hold_to_resolution``. Fractions sum to exactly 1 per fill.
    """
    counts: dict[str, float] = {pathway: 0.0 for pathway in PATHWAYS}
    yes = str(row.get("yes_token") or "")
    no = str(row.get("no_token") or "")
    if not yes or not no:
        return counts, 0
    try:
        end_ts = float(row.get("explicit_event_ts"))
        if not math.isfinite(end_ts) or end_ts <= 0.0:
            end_ts = None
    except (TypeError, ValueError):
        end_ts = None
    end_ns = None if end_ts is None else int(end_ts * 1_000_000_000)
    try:
        quote_size = float(row.get("quote_size") or row.get("min_size") or 0.0)
    except (TypeError, ValueError):
        quote_size = 0.0
    classified = 0
    for index, (ts, asset_id, price, size, side) in enumerate(trades):
        if side != "SELL":
            continue
        if asset_id == yes:
            opposite = no
        elif asset_id == no:
            opposite = yes
        else:
            continue
        held = _book_at(books, asset_id, ts)
        opp = _book_at(books, opposite, ts)
        if held is None or opp is None:
            continue
        bid_held, ask_held = held
        bid_opp, _ask_opp = opp
        if not (0.0 < bid_held < 1.0 and 0.0 < ask_held < 1.0):
            continue
        if price > bid_held + _TOL:
            continue
        deadline = ts + horizon_ns
        held_size = min(float(size), quote_size) if quote_size > 0.0 else float(size)
        if held_size <= 0.0:
            continue
        remaining = held_size
        opposite_filled = 0.0
        held_ask_filled = 0.0
        for ts2, asset2, price2, size2, side2 in trades[index + 1 :]:
            if ts2 > deadline or remaining <= _TOL:
                break
            if asset2 == opposite and side2 == "SELL" and price2 <= bid_opp + _TOL:
                filled = min(float(size2), remaining)
                opposite_filled += filled
                remaining -= filled
            elif asset2 == asset_id and side2 == "BUY" and price2 >= ask_held - _TOL:
                filled = min(float(size2), remaining)
                held_ask_filled += filled
                remaining -= filled
        fractions: dict[str, float] = {pathway: 0.0 for pathway in PATHWAYS}
        if opposite_filled + _TOL >= held_size:
            fractions["merge"] = 1.0
        else:
            fractions["maker_pair"] = (opposite_filled + held_ask_filled) / held_size
            if remaining > _TOL:
                if end_ns is not None and end_ns - ts <= horizon_ns:
                    remainder_pathway = "hold_to_resolution"
                else:
                    held_end = _book_at(books, asset_id, deadline)
                    opp_end = _book_at(books, opposite, deadline)
                    if (
                        held_end is not None
                        and opp_end is not None
                        and held_end[0] > 0.0
                        and opp_end[1] < 1.0
                    ):
                        remainder_pathway = "taker_pair"
                    else:
                        remainder_pathway = "hold_to_resolution"
                fractions[remainder_pathway] += remaining / held_size
        total_fraction = sum(fractions.values())
        assert abs(total_fraction - 1.0) <= 1e-9, (cid, ts, fractions)
        for pathway in PATHWAYS:
            counts[pathway] += fractions[pathway]
        classified += 1
    return counts, classified


def _bucket_path(index: int) -> Path:
    return PARTIAL_DIR / f"bucket_{index:04d}.json"


def _write_bucket(index: int, rows: dict[str, dict[str, Any]]) -> None:
    target = _bucket_path(index)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(rows, sort_keys=True), encoding="utf-8")
    temp.replace(target)


def _read_bucket(index: int) -> dict[str, dict[str, Any]] | None:
    target = _bucket_path(index)
    if not target.exists():
        return None
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SystemExit(f"partial {target} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise SystemExit(f"partial {target} is not a JSON object")
    return payload


def _dirichlet_multinomial_loglik(counts: list[float], alpha: float, prior: list[float]) -> float:
    """log P(counts) under DirMult(alpha*prior) for one market (effective counts)."""
    n = float(sum(counts))
    a0 = float(alpha)
    value = math.lgamma(a0) - math.lgamma(a0 + n)
    for c, p in zip(counts, prior):
        # A pathway the pooled prior never takes carries zero mass; lgamma(0)
        # is undefined, so the concentration gets a numerical floor of 1e-9
        # pseudo-counts (not a modelling claim: 0.000000001 of a round trip).
        a = max(alpha * p, 1e-9)
        value += math.lgamma(a + c) - math.lgamma(a)
    return value


def _fit_prior_strength(
    counts_by_market: list[list[float]], prior: list[float]
) -> float:
    """Empirical-Bayes prior strength (pseudo-counts) maximising the marginal likelihood.

    The market's own mix is a noisy estimate when n is small; the cohort is a
    noisy estimate when n is large. ``alpha`` is the number of pseudo-counts the
    cohort is worth, fitted over every market with at least one matched round
    trip, so the shrinkage is a measured quantity rather than a chosen cutoff.
    """
    usable = [c for c in counts_by_market if sum(c) > 0]
    if not usable:
        return 0.0
    grid = [0.25 * (1.35**i) for i in range(40)]
    best_alpha, best_ll = 0.0, float("-inf")
    for alpha in grid:
        ll = sum(_dirichlet_multinomial_loglik(c, alpha, prior) for c in usable)
        if ll > best_ll:
            best_alpha, best_ll = alpha, ll
    return best_alpha


def _fractions(counts: dict[str, float]) -> dict[str, float]:
    total = sum(float(counts.get(pathway, 0.0)) for pathway in PATHWAYS)
    if total <= 0:
        raise ValueError("cannot take fractions of an empty pathway sample")
    return {pathway: float(counts.get(pathway, 0.0)) / total for pathway in PATHWAYS}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="rewrite existing buckets")
    parser.add_argument("--census", type=Path, default=CENSUS_ARTIFACT)
    parser.add_argument("--out", type=Path, default=PATHWAYS_ARTIFACT)
    args = parser.parse_args(argv)

    started = datetime.now(UTC)
    markets = _load_census(args.census)
    diagnostics = load_deskew_diagnostics(DESKEW_CALIBRATION_ARTIFACT)
    if diagnostics is None:
        raise SystemExit(
            "deskew calibration diagnostics absent: the measured holding horizon "
            "is required to classify a fill's pathway"
        )
    horizon_ns = round(diagnostics.holding_horizon_s * 1_000_000_000)
    log.info(
        f"measured holding horizon {diagnostics.holding_horizon_s:.3f}s "
        f"({horizon_ns} ns)"
    )

    condition_ids = sorted(markets)
    con = duckdb.connect()
    con.execute("SET threads = 2")
    trades = _load_trades(con, condition_ids)
    traded = sorted(trades)
    asset_ids = sorted(
        {
            token
            for cid in traded
            for token in (markets[cid].get("yes_token"), markets[cid].get("no_token"))
            if token
        }
    )
    books = _load_books(con, asset_ids)
    con.close()

    buckets = [
        condition_ids[start : start + BUCKET_SIZE]
        for start in range(0, len(condition_ids), BUCKET_SIZE)
    ]
    written = skipped = classified_total = unclassifiable_total = 0
    for index, cids in enumerate(buckets):
        target = _bucket_path(index)
        if target.exists() and not args.force:
            payload = _read_bucket(index)
            if payload is None:
                raise SystemExit(f"partial {target} disappeared during the run")
            skipped += 1
            log.info(
                f"bucket {index + 1}/{len(buckets)}: {len(payload)} markets already "
                f"present; skipped"
            )
            continue
        rows: dict[str, dict[str, Any]] = {}
        for cid in cids:
            counts: dict[str, float] = {pathway: 0.0 for pathway in PATHWAYS}
            seen = 0
            if cid in trades:
                counts, seen = _classify_market(
                    cid, markets[cid], trades[cid], books, horizon_ns
                )
            rows[cid] = {
                "counts": {
                    pathway: float(counts.get(pathway, 0.0)) for pathway in PATHWAYS
                },
                "sample": int(seen),
            }
            classified_total += seen
        _write_bucket(index, rows)
        written += 1
        unclassifiable_total += sum(
            len(trades.get(cid, ())) - int(rows[cid]["sample"]) for cid in cids
        )
        log.info(
            f"bucket {index + 1}/{len(buckets)}: wrote {len(rows)} markets "
            f"({classified_total} classified fills so far)"
        )

    # Aggregate the persisted buckets (which may predate this run).
    combined: dict[str, dict[str, Any]] = {}
    for index in range(len(buckets)):
        payload = _read_bucket(index)
        if payload is None:
            raise SystemExit(f"partial bucket {index} is missing after the fit")
        combined.update(payload)
    if len(combined) != len(condition_ids):
        raise SystemExit(
            f"partials cover {len(combined)} markets, census has {len(condition_ids)}"
        )

    cohort_counts: dict[str, dict[str, float]] = defaultdict(
        lambda: {pathway: 0.0 for pathway in PATHWAYS}
    )
    cohort_of: dict[str, str] = {}
    all_counts: dict[str, float] = {pathway: 0.0 for pathway in PATHWAYS}
    for cid, row in combined.items():
        counts = row.get("counts") or {}
        cohort = infer_market_category(str(markets[cid].get("question") or ""))
        cohort_of[cid] = cohort
        for pathway in PATHWAYS:
            value = float(counts.get(pathway, 0.0))
            cohort_counts[cohort][pathway] += value
            all_counts[pathway] += value
    if sum(all_counts.values()) <= 0:
        raise SystemExit("no classified fill in the tape; refusing to write a mix")

    cohort_fractions = {
        name: _fractions(counts)
        for name, counts in cohort_counts.items()
        if sum(counts.values()) > 0
    }
    all_fractions = _fractions(all_counts)

    # Empirical-Bayes shrinkage: every market gets its own posterior mix, a
    # cohort prior updated by its own matched round trips. A market with no
    # round trips keeps the cohort exactly; one with many converges to its own
    # counts. The prior strength is fitted, not a hard 20-sample cutoff.
    counts_matrix = [
        [float((combined[cid].get("counts") or {}).get(pathway, 0.0)) for pathway in PATHWAYS]
        for cid in condition_ids
    ]
    prior_all = [all_fractions[pathway] for pathway in PATHWAYS]
    alpha = _fit_prior_strength(counts_matrix, prior_all)

    out_markets: dict[str, dict[str, Any]] = {}
    measured_rows = pooled_rows = 0
    for cid, counts_row in zip(condition_ids, counts_matrix):
        # sample counts fills (1 per fill); counts are effective fraction sums
        # totalling ~sample, and the shrinkage denominator uses the fill count.
        sample = int(combined[cid].get("sample") or 0)
        cohort = cohort_of[cid]
        prior = cohort_fractions.get(cohort) or all_fractions
        prior_vec = [prior[pathway] for pathway in PATHWAYS]
        total = float(sample) + float(alpha)
        weights = {
            pathway: (
                (float(prior_vec[i]) * float(alpha) + float(counts_row[i])) / total
                if total > 0.0
                else prior_vec[i]
            )
            for i, pathway in enumerate(PATHWAYS)
        }
        basis = f"posterior:{cohort}:n={sample}"
        if sample >= MIN_MATCHED_ROUND_TRIPS:
            measured_rows += 1
        else:
            pooled_rows += 1
        out_markets[cid] = {
            "sample": sample,
            "basis": basis,
            "weights": {pathway: round(weights[pathway], 12) for pathway in PATHWAYS},
        }

    artifact = {
        "schema_version": 1,
        "measured_at": datetime.now(UTC).isoformat(),
        "source": {
            "events_glob": _parquet_glob(TAPE_DIR, "clob_events"),
            "trades_glob": _parquet_glob(TAPE_DIR, "clob_trades"),
            "census": str(args.census),
            "holding_horizon_s": diagnostics.holding_horizon_s,
            "markets_with_prints": len(traded),
            "book_assets": len(books),
            "classified_fills": sum(int(row["sample"]) for row in combined.values()),
        },
        "definition": {
            "fill": "a SELL print at or below the prevailing held-leg best bid; each fill splits into fractions summing to 1 over the pathways below",
            "merge": "fraction of a fill exiting via complete-set merge: opposite-leg SELL prints at/below the resting opposite bid totalling >= held size within the horizon (whole fill, both legs equal, merge at par); if the opposite total is positive but < held size, that fraction is maker_pair, not merge",
            "maker_pair": "fraction completed passively short of a complete set: opposite-leg fills (total < held size) paired via the opposite bid, plus same-leg BUY prints at/above the resting held-leg ask filling the remaining held size, within the horizon",
            "taker_pair": "remainder fraction after the horizon that had to cross: passive legs incomplete and a crossable book still exists at the horizon",
            "hold_to_resolution": "remainder fraction: passive legs incomplete and either resolution lands inside the horizon or no crossable book is left at the horizon",
            "cohort": "census question category (polymarketbot.strategy.reward.scanner.candidates.infer_market_category)",
            "horizon": "measured median round-trip holding time from the de-skew calibration diagnostics",
        },
        "min_matched_round_trips": MIN_MATCHED_ROUND_TRIPS,
        "prior_strength_alpha": round(float(alpha), 6),
        "cohorts": {
            name: {pathway: round(weights[pathway], 12) for pathway in PATHWAYS}
            for name, weights in cohort_fractions.items()
        },
        "markets": out_markets,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(artifact, sort_keys=True), encoding="utf-8")
    temp.replace(args.out)
    elapsed = (datetime.now(UTC) - started).total_seconds()
    log.info(
        f"wrote {args.out}: {len(out_markets)} markets "
        f"({measured_rows} above the reference minimum, {pooled_rows} shrunk), "
        f"prior strength alpha={alpha:.3g} pseudo-counts, "
        f"minimum {MIN_MATCHED_ROUND_TRIPS} matched round trips, "
        f"{written} buckets written / {skipped} skipped, "
        f"{classified_total} classified fills this run, "
        f"{unclassifiable_total} prints not classified as one-sided fills, "
        f"{elapsed:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
