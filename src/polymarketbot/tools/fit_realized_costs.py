"""Fit realized de-skew costs from our own fill ledgers (paper + live).

The modeled pathway costs in
:mod:`polymarketbot.strategy.reward.deskew_cost` are book/markout algebra.
This fit measures what our exits actually cost, cash-for-cash, by matching
round trips in the databases we ourselves wrote:

* sources (read-only): every ``data/*.db`` SQLite ledger (paper engine and
  live store share the schema) -- ``fills`` (executions), ``deskew_events``
  (route labels; size-0 ``PASSIVE_FADE`` rows are quote fades, not
  executions, and are never counted as fills) and ``ctf_merges`` (actual
  complete-set merges, used for the merge route and its gas);
* matching: fills are replayed per condition in timestamp order and matched
  FIFO, like the pathways replay but on *our* fills -- a closing fill first
  reverses a same-token lot, else a BUY on the opposite token completes the
  set against a long lot on the held token. A match must land within
  ``MATCH_WINDOW_S`` (24 h, the patience replay horizon; the 376 s pathways
  horizon is a median, and realized holds are deliberately waited out per
  the patience curve) of its entry; older lots expire unmatched. Partial
  fills split, so matched shares never exceed either leg;
* route: a matched ``ctf_merges`` row (or a ``SYNTHETIC_MERGE`` deskew event)
  on the completion -> ``merge``; a maker exit fill -> ``maker_pair``; a
  taker exit fill (the ``DIRECT_CROSS`` shape) -> ``taker_pair``.

Realized cost per share (USD; positive = cash lost):

* same-token reversal: ``-(entry_cash + exit_cash) / shares`` where a fill's
  cash is ``-/+ price*size - fee_usd + maker_rebate_usd``;
* pair completion: the same plus the $1.00 complete-set proceeds, plus any
  measured merge gas (``usdc_gross - net_cash`` per set) on a merge match.

That is ``(entry proceeds - exit proceeds) / shares`` in cash terms and it
includes entry edge and drift during the hold -- deliberately not the
modeled mid-relative algebra. Per-market means are shrunk toward their
cohort cell (then the pooled cell) with pseudo-count ``SHRINKAGE_K`` round
trips: ``cost = (n*raw + K*parent) / (n+K)``. Basis labels: ``realized``
when the cell's own ``n >= MIN_REALIZED_N`` (5, the consumer preference
threshold in :mod:`deskew_cost`), ``shrunk`` when only a parent cell carries
data, ``none`` when nothing realized exists at any level (cost ``null``).
Zero realized round trips is a valid, honest result: the tool still writes
the artifact with every route ``none`` and the modeled pricing stands.

Writes ``data/derived/realized_costs.json``::

    {markets: {condition_id: {cohort, fills,
                   routes: {route: {cost_cents_per_share,
                                    raw_cost_cents_per_share,
                                    parent_cost_cents_per_share,
                                    n, shares, basis}}}},
     cohorts: {cohort: {route: {...}}},
     pooled:  {route: {...}}}

Usage
-----
    uv run python -m polymarketbot.tools.fit_realized_costs
    uv run python -m polymarketbot.tools.fit_realized_costs --db data/real_money_trading.db
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.deskew_cost import MIN_REALIZED_N
from polymarketbot.strategy.reward.scanner.candidates import infer_market_category

log = get_logger("fit_realized_costs")

REALIZED_COSTS_ARTIFACT = Path("data/derived/realized_costs.json")
CENSUS_ARTIFACT = Path("data/derived/reward_market_measurements.json")

#: Routes priced from realized round trips (hold_to_resolution stays modeled:
#: an unresolved leg has no exit fill to realize).
ROUTES: tuple[str, ...] = ("maker_pair", "taker_pair", "merge")

#: Shrinkage pseudo-count, in round trips: a market cell's cost is
#: ``(n*raw + K*parent)/(n+K)`` toward its cohort (then pooled) parent.
SHRINKAGE_K = 5.0

#: Entry->exit match window (see module docstring): the 24 h patience
#: replay horizon, overridable per run and recorded in the artifact.
MATCH_WINDOW_S = 86_400.0

_TOL = 1e-9


def _cohort_of(row: dict[str, Any]) -> str:
    """Same cohort derivation as ``fit_patience`` (carried, else inferred)."""
    carried = str(row.get("category") or "").strip()
    if carried:
        return carried
    return infer_market_category(str(row.get("question") or "")) or "pooled"


def _load_census_cohorts(path: Path) -> dict[str, str]:
    """condition_id -> cohort. Missing/unusable census degrades to pooled."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        candidates = payload.get("candidates")
        if not isinstance(candidates, list):
            raise TypeError("no candidates list")
    except (OSError, TypeError, ValueError) as exc:
        log.warning(f"census {path} unusable ({exc}); all cohorts pooled")
        return {}
    cohorts = {
        str(row["condition_id"]): _cohort_of(row)
        for row in candidates
        if isinstance(row, dict) and row.get("condition_id")
    }
    log.info(f"census: {len(cohorts)} markets with cohorts")
    return cohorts


def _finite(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}


def _read_ledger(path: Path) -> dict[str, Any]:
    """One ledger's executions/labels/merges, read-only. Missing tables skip."""
    out: dict[str, Any] = {
        "path": str(path),
        "fills": [],
        "synthetic_merge_ts": defaultdict(list),
        "merges": [],
        "deskew_events_read": 0,
        "invalid_skipped": 0,
    }
    try:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        log.warning(f"{path}: cannot open read-only ({exc}); skipped")
        return out
    try:
        tables = {
            str(r[0])
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "fills" in tables:
            cols = _table_columns(conn, "fills")
            ts_col = "timestamp" if "timestamp" in cols else "ts"
            wanted = [
                c
                for c in (
                    "fill_key",
                    "fill_id",
                    ts_col,
                    "condition_id",
                    "token_side",
                    "side",
                    "price",
                    "size",
                    "is_maker",
                    "liquidity_type",
                    "fee_usd",
                    "maker_rebate_usd",
                )
                if c in cols
            ]
            for raw in conn.execute(f"SELECT {', '.join(wanted)} FROM fills"):
                row = dict(zip(wanted, raw, strict=True))
                ts = _finite(row.get(ts_col))
                price = _finite(row.get("price"))
                size = _finite(row.get("size"))
                token = str(row.get("token_side") or "").upper()
                side = str(row.get("side") or "").upper()
                cid = str(row.get("condition_id") or "")
                if (
                    ts is None
                    or price is None
                    or size is None
                    or size <= _TOL
                    or not 0.0 < price < 1.0
                    or token not in ("YES", "NO")
                    or side not in ("BUY", "SELL")
                    or not cid
                ):
                    out["invalid_skipped"] += 1
                    continue
                is_maker_raw = row.get("is_maker")
                if is_maker_raw is not None:
                    is_maker = bool(is_maker_raw)
                elif row.get("liquidity_type") is not None:
                    is_maker = str(row["liquidity_type"]).lower() == "maker"
                else:
                    is_maker = False
                fee_ps = (_finite(row.get("fee_usd")) or 0.0) / size
                rebate_ps = (_finite(row.get("maker_rebate_usd")) or 0.0) / size
                cash_ps = (
                    (-price if side == "BUY" else price) - fee_ps + rebate_ps
                )
                out["fills"].append(
                    {
                        "ts": ts,
                        "condition_id": cid,
                        "token_side": token,
                        "side": side,
                        "price": price,
                        "size": size,
                        "is_maker": is_maker,
                        "cash_ps": cash_ps,
                        "dedupe_key": str(
                            row.get("fill_key")
                            or row.get("fill_id")
                            or f"{cid}|{ts}|{token}|{side}|{price}|{size}"
                        ),
                    }
                )
        if "deskew_events" in tables:
            for ts, cid, pathway in conn.execute(
                "SELECT timestamp, condition_id, pathway FROM deskew_events"
            ):
                out["deskew_events_read"] += 1
                parsed = _finite(ts)
                if parsed is not None and str(pathway).upper() == "SYNTHETIC_MERGE":
                    out["synthetic_merge_ts"][str(cid)].append(parsed)
        if "ctf_merges" in tables:
            for ts, cid, sets, gross, net in conn.execute(
                "SELECT timestamp, condition_id, complete_sets, usdc_gross, "
                "net_cash FROM ctf_merges"
            ):
                parsed_ts = _finite(ts)
                parsed_sets = _finite(sets)
                if parsed_ts is None or parsed_sets is None or parsed_sets <= _TOL:
                    continue
                gas_total = max(
                    0.0, (_finite(gross) or 0.0) - (_finite(net) or 0.0)
                )
                out["merges"].append(
                    {
                        "ts": parsed_ts,
                        "condition_id": str(cid),
                        "sets": parsed_sets,
                        "remaining_sets": parsed_sets,
                        "gas_ps": gas_total / parsed_sets,
                    }
                )
    except sqlite3.Error as exc:
        log.warning(f"{path}: ledger read failed ({exc}); partial data kept")
    finally:
        conn.close()
    return out


def _pick_lot(
    lots: list[dict[str, Any]], fill: dict[str, Any], window_s: float
) -> tuple[dict[str, Any] | None, int]:
    """Earliest live lot this fill closes; expired lots drop out of ``lots``.

    Same-token opposite-side lots first; a BUY with no same-token cover
    completes the set against an opposite-token long lot.
    """
    candidates = [
        lot
        for lot in lots
        if lot["token_side"] == fill["token_side"] and lot["side"] != fill["side"]
    ]
    if not candidates and fill["side"] == "BUY":
        candidates = [
            lot
            for lot in lots
            if lot["token_side"] != fill["token_side"] and lot["side"] == "BUY"
        ]
    expired = 0
    for lot in list(candidates):
        if fill["ts"] - lot["ts"] > window_s:
            lots.remove(lot)
            expired += 1
            continue
        if lot["ts"] <= fill["ts"]:
            return lot, expired
    return None, expired

def _match_round_trips(
    fills: list[dict[str, Any]],
    merge_rows: list[dict[str, Any]],
    synthetic_ts: dict[str, list[float]],
    window_s: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """FIFO-match executions into round-trip segments (see module docstring)."""
    segments: list[dict[str, Any]] = []
    expired = 0
    by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fill in fills:
        by_condition[fill["condition_id"]].append(fill)
    merges_by_condition: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(merge_rows, key=lambda r: r["ts"]):
        merges_by_condition[row["condition_id"]].append(row)

    for cid, cond_fills in by_condition.items():
        lots: list[dict[str, Any]] = []  # FIFO open lots for this condition


        for fill in cond_fills:
            remaining_q = float(fill["size"])
            while remaining_q > _TOL:
                lot, dropped = _pick_lot(lots, fill, window_s)
                expired += dropped
                if lot is None:
                    break
                matched = min(remaining_q, float(lot["remaining"]))
                pair_completion = lot["token_side"] != fill["token_side"]
                gas_ps = 0.0
                route: str
                if pair_completion:
                    route = "maker_pair" if fill["is_maker"] else "taker_pair"
                    for merge_row in merges_by_condition.get(cid, []):
                        if (
                            merge_row["remaining_sets"] > _TOL
                            and fill["ts"] - _TOL <= merge_row["ts"] <= fill["ts"] + window_s
                        ):
                            taken = min(matched, float(merge_row["remaining_sets"]))
                            merge_row["remaining_sets"] -= taken
                            gas_ps = float(merge_row["gas_ps"]) * (taken / matched)
                            route = "merge"
                            break
                    if route != "merge" and any(
                        lot["ts"] - _TOL <= ts <= fill["ts"] + window_s
                        for ts in synthetic_ts.get(cid, [])
                    ):
                        route = "merge"
                    cost_ps = -(lot["cash_ps"] + fill["cash_ps"] + 1.0) + gas_ps
                else:
                    route = "maker_pair" if fill["is_maker"] else "taker_pair"
                    cost_ps = -(lot["cash_ps"] + fill["cash_ps"])
                segments.append(
                    {
                        "condition_id": cid,
                        "route": route,
                        "cost_ps": cost_ps,
                        "shares": matched,
                        "entry_ts": lot["ts"],
                        "exit_ts": fill["ts"],
                    }
                )
                lot["remaining"] -= matched
                remaining_q -= matched
                if lot["remaining"] <= _TOL:
                    lots.remove(lot)
            if remaining_q > _TOL:
                lots.append(
                    {
                        "token_side": fill["token_side"],
                        "side": fill["side"],
                        "remaining": remaining_q,
                        "cash_ps": fill["cash_ps"],
                        "ts": fill["ts"],
                    }
                )
        expired += len(lots)  # still-open lots never exited inside the ledger
    return segments, {"expired_or_open_lots": expired}


def _raw_cell(segments: list[dict[str, Any]]) -> dict[str, Any]:
    shares = sum(float(s["shares"]) for s in segments)
    cost_cents = (
        sum(float(s["cost_ps"]) * float(s["shares"]) for s in segments) / shares * 100.0
        if shares > _TOL
        else None
    )
    return {"n": len(segments), "shares": shares, "cost_cents": cost_cents}


def _shrunk_cell(
    raw: dict[str, Any], parent: dict[str, Any] | None, parent_level: str
) -> dict[str, Any]:
    """Partial-pooling cell: own mean shrunk toward the parent cell's mean."""
    parent_cost = parent["cost_cents"] if parent else None
    n = int(raw["n"])
    if n >= MIN_REALIZED_N:
        basis = "realized"
    elif parent_cost is not None:
        basis = "shrunk"
    elif n > 0:
        basis = "shrunk"  # own data only; no parent exists to shrink toward
    else:
        basis = "none"
    if raw["cost_cents"] is not None and parent_cost is not None:
        cost = (n * float(raw["cost_cents"]) + SHRINKAGE_K * float(parent_cost)) / (
            n + SHRINKAGE_K
        )
    elif raw["cost_cents"] is not None:
        cost = float(raw["cost_cents"])
    else:
        cost = parent_cost
    return {
        "cost_cents_per_share": round(float(cost), 10) if cost is not None else None,
        "raw_cost_cents_per_share": (
            round(float(raw["cost_cents"]), 10) if raw["cost_cents"] is not None else None
        ),
        "parent_cost_cents_per_share": (
            round(float(parent_cost), 10) if parent_cost is not None else None
        ),
        "parent_level": parent_level if parent_cost is not None else None,
        "n": n,
        "shares": round(float(raw["shares"]), 10),
        "basis": basis,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db",
        action="append",
        type=Path,
        default=None,
        help="ledger(s) to read (default: every data/*.db)",
    )
    parser.add_argument("--census", type=Path, default=CENSUS_ARTIFACT)
    parser.add_argument("--out", type=Path, default=REALIZED_COSTS_ARTIFACT)
    parser.add_argument(
        "--window-seconds",
        type=float,
        default=MATCH_WINDOW_S,
        help=f"entry->exit match window (default {MATCH_WINDOW_S:g}s)",
    )
    args = parser.parse_args(argv)
    started = datetime.now(UTC)
    window_s = float(args.window_seconds)
    if not math.isfinite(window_s) or window_s <= 0.0:
        raise SystemExit(f"--window-seconds must be positive, got {window_s!r}")

    db_paths = args.db or sorted(Path("data").glob("*.db"))
    cohorts_of = _load_census_cohorts(args.census)

    all_fills: list[dict[str, Any]] = []
    all_merges: list[dict[str, Any]] = []
    synthetic_ts: dict[str, list[float]] = defaultdict(list)
    sources: list[dict[str, Any]] = []
    invalid_skipped = 0
    for db_path in db_paths:
        ledger = _read_ledger(db_path)
        all_fills.extend(ledger["fills"])
        all_merges.extend(ledger["merges"])
        for cid, stamps in ledger["synthetic_merge_ts"].items():
            synthetic_ts[cid].extend(stamps)
        invalid_skipped += int(ledger["invalid_skipped"])
        sources.append(
            {
                "path": str(db_path),
                "fills_read": len(ledger["fills"]),
                "deskew_events_read": int(ledger["deskew_events_read"]),
                "ctf_merges_read": len(ledger["merges"]),
            }
        )
    # The same execution can be snapshotted into several ledger copies;
    # dedupe on the venue fill key before matching (first copy wins).
    seen: set[str] = set()
    fills: list[dict[str, Any]] = []
    for fill in sorted(all_fills, key=lambda f: (f["ts"], f["condition_id"])):
        if fill["dedupe_key"] in seen:
            continue
        seen.add(fill["dedupe_key"])
        fills.append(fill)

    segments, match_stats = _match_round_trips(
        fills, all_merges, synthetic_ts, window_s
    )
    for segment in segments:
        segment["cohort"] = cohorts_of.get(segment["condition_id"], "pooled")

    fills_by_market: dict[str, int] = defaultdict(int)
    for fill in fills:
        fills_by_market[fill["condition_id"]] += 1

    pooled_raw = {
        route: _raw_cell([s for s in segments if s["route"] == route])
        for route in ROUTES
    }
    pooled_cells = {
        route: _shrunk_cell(raw, None, "none") for route, raw in pooled_raw.items()
    }

    cohort_names = sorted({s["cohort"] for s in segments})
    cohort_cells: dict[str, dict[str, Any]] = {}
    cohort_raw: dict[str, dict[str, dict[str, Any]]] = {}
    for cohort in cohort_names:
        cohort_raw[cohort] = {
            route: _raw_cell(
                [
                    s
                    for s in segments
                    if s["route"] == route and s["cohort"] == cohort
                ]
            )
            for route in ROUTES
        }
        cohort_cells[cohort] = {
            route: _shrunk_cell(raw, pooled_raw[route], "pooled")
            for route, raw in cohort_raw[cohort].items()
        }

    market_cells: dict[str, Any] = {}
    for cid in sorted(fills_by_market):
        cohort = cohorts_of.get(cid, "pooled")
        routes: dict[str, Any] = {}
        for route in ROUTES:
            raw = _raw_cell(
                [
                    s
                    for s in segments
                    if s["route"] == route and s["condition_id"] == cid
                ]
            )
            parent = (
                cohort_raw.get(cohort, {}).get(route)
                if cohort in cohort_raw
                else None
            )
            if parent is not None and parent["n"] > 0:
                routes[route] = _shrunk_cell(raw, parent, "cohort")
            else:
                routes[route] = _shrunk_cell(raw, pooled_raw[route], "pooled")
        market_cells[cid] = {
            "cohort": cohort,
            "fills": fills_by_market[cid],
            "routes": routes,
        }

    by_route = {
        route: sum(1 for s in segments if s["route"] == route) for route in ROUTES
    }
    artifact = {
        "schema_version": 1,
        "measured_at": datetime.now(UTC).isoformat(),
        "basis": (
            "realized round trips from our fill ledgers, FIFO-matched per "
            "condition within the match window; per-market cost shrunk toward "
            "cohort then pooled with pseudo-count k round trips; basis "
            "realized requires n>=5 own round trips (consumer threshold), "
            "shrunk carries a parent cell, none means no realized data"
        ),
        "shrinkage_k": SHRINKAGE_K,
        "min_realized_n": MIN_REALIZED_N,
        "match_window_s": window_s,
        "routes": list(ROUTES),
        "sources": {
            "databases": sources,
            "fills_total_deduped": len(fills),
            "invalid_fills_skipped": invalid_skipped,
            "round_trips_total": len(segments),
            "round_trips_by_route": by_route,
            "expired_or_open_lots": match_stats["expired_or_open_lots"],
            "census": str(args.census),
        },
        "definition": {
            "same_token_reversal_cost_usd_per_share": (
                "-(entry_cash + exit_cash)/shares; fill cash = "
                "-/+price*size - fee_usd + maker_rebate_usd"
            ),
            "pair_completion_cost_usd_per_share": (
                "same-token formula plus $1.00 complete-set proceeds, plus "
                "measured merge gas per set when a ctf_merges row matches"
            ),
            "route_merge": "matched ctf_merges row or SYNTHETIC_MERGE deskew event on the completion",
            "route_maker_pair": "maker exit fill (passive completion)",
            "route_taker_pair": "taker exit fill (crossed completion)",
            "cost_cents_per_share": "shares-weighted mean over round trips, shrunk (n*raw + k*parent)/(n+k)",
            "cohort": "census category when carried, else infer_market_category(question), else pooled; markets absent from the census are pooled",
        },
        "pooled": pooled_cells,
        "cohorts": cohort_cells,
        "markets": market_cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp.json")
    temp.write_text(json.dumps(artifact, sort_keys=True), encoding="utf-8")
    temp.replace(args.out)
    elapsed = (datetime.now(UTC) - started).total_seconds()
    log.info(
        f"realized costs: {len(fills)} fills deduped from {len(db_paths)} "
        f"ledger(s), {len(segments)} matched round trips by route {by_route}, "
        f"{match_stats['expired_or_open_lots']} expired/open lots; "
        f"wrote {args.out} ({elapsed:.1f}s)"
    )
    for route in ROUTES:
        cell = pooled_cells[route]
        log.info(
            f"realized pooled {route}: cost_cents_per_share="
            f"{cell['cost_cents_per_share']} n={cell['n']} basis={cell['basis']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
