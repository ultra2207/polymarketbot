"""Expected 24 h fill loss per market, measured by replaying the print tape.

This is the estimator the live sizing needs and the book-snapshot markout cannot
produce: the tape holds 30+ days of prints for ~6,000 markets, while the live
book tape holds hours. The replay is explicit about every assumption:

* a bid rests at the day's median print price (the touch proxy the backfill
  supports; no book, so the quote is a measured price, not an invented spread);
* it fills on a SELL print at or below that quote with size >= the market's
  ``max(5, rewards_min_size)`` flow, which is the queue-free upper bound;
* after a fill the position is marked at the first print at or after the
  holding horizon; loss per share is ``quote - mark`` for a bid, so a price fall
  is positive loss;
* loss/day = fills/day x mean loss per fill, with the daily distribution
  reported (p10/p50/p90) instead of a single point.

Outputs
-------
* ``data/derived/market_fill_loss_24h.json`` - per market: fills/day, mean loss
  per fill (cents/share) at 1-24 h, expected loss/day, daily quantiles, days.
* additive merge into ``data/derived/ctf_maker_markout.json`` - cells at the
  horizons the book tape cannot measure (1 h..24 h) carrying
  ``basis = "print_replay"``; book-measured cells at short horizons are kept.

Every number is measured on the tape; a market without enough prints is absent,
never zero-filled.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import duckdb

from polymarketbot.logs import get_logger

log = get_logger("tools.markout_from_prints")

ROOT = Path(__file__).resolve().parents[3]
PRINTS = ROOT / "data" / "raw" / "polymarket_history" / "backfill" / "*.parquet"
CENSUS = ROOT / "data" / "derived" / "reward_market_measurements.json"
MARKOUT = ROOT / "data" / "derived" / "ctf_maker_markout.json"
OUT = ROOT / "data" / "derived" / "market_fill_loss_24h.json"

HORIZONS_S = (3600.0, 7200.0, 14400.0, 28800.0, 86400.0)
SECONDS_PER_DAY = 86_400.0


def _flow_by_market() -> dict[str, dict[str, float]]:
    payload = json.loads(CENSUS.read_text(encoding="utf-8"))
    rows = payload.get("candidates") or []
    out: dict[str, dict[str, float]] = {}
    for row in rows:
        cid = str(row.get("condition_id") or "")
        if not cid:
            continue
        min_size = float(row.get("min_size") or 0.0)
        tick = float(row.get("tick_size") or 0.01)
        if min_size <= 0.0 or tick <= 0.0:
            continue
        out[cid] = {"flow": max(5.0, min_size), "tick": tick}
    return out


def _build_fills(con: duckdb.DuckDBPyConnection, flows: dict[str, dict[str, float]]) -> int:
    con.execute("CREATE OR REPLACE TEMP TABLE census(condition_id VARCHAR, flow DOUBLE, tick DOUBLE)")
    con.executemany(
        "INSERT INTO census VALUES (?, ?, ?)",
        [(cid, row["flow"], row["tick"]) for cid, row in flows.items()],
    )
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE prints AS
        SELECT condition_id, timestamp AS ts, price, size, upper(side) AS side
        FROM read_parquet('{PRINTS.as_posix()}')
        WHERE timestamp > 0 AND price > 0 AND price < 1 AND size > 0
    """)
    total = con.execute("SELECT count(*) FROM prints").fetchone()[0]
    con.execute("""
        CREATE OR REPLACE TEMP TABLE mid AS
        SELECT condition_id, CAST(floor(ts / 86400) AS BIGINT) AS day, median(price) AS quote
        FROM prints GROUP BY 1, 2
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE fills AS
        SELECT p.condition_id, p.ts, p.price AS fill_price, m.quote, m.day,
               c.tick, p.size
        FROM prints p
        JOIN mid m ON m.condition_id = p.condition_id
                  AND m.day = CAST(floor(p.ts / 86400) AS BIGINT)
        JOIN census c ON c.condition_id = p.condition_id
        WHERE p.side = 'SELL' AND p.price <= m.quote AND p.size >= c.flow
    """)
    n = con.execute("SELECT count(*) FROM fills").fetchone()[0]
    log.info(f"prints={total:,} fills(SELL<=median, size>=flow)={n:,}")
    return n


def _mark(con: duckdb.DuckDBPyConnection, horizon_s: float) -> int:
    """Attach the first print at/after fill+horizon to every fill, return rows."""
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE marked AS
        SELECT f.condition_id, f.day, f.tick, f.quote, f.fill_price,
               nxt.price AS mark_price, f.ts AS fill_ts, nxt.ts AS mark_ts
        FROM fills f
        ASOF JOIN prints nxt
          ON nxt.condition_id = f.condition_id
         AND nxt.ts >= f.ts + {horizon_s}
    """)
    # ASOF returns at most one mark; a fill with no print after the horizon is
    # dropped by the join and is not counted as a zero-loss fill.
    n = con.execute("SELECT count(*) FROM marked").fetchone()[0]
    log.info(f"horizon={horizon_s:.0f}s marked={n:,}")
    return n


def _cells(con: duckdb.DuckDBPyConnection, horizon_s: float) -> list[dict[str, Any]]:
    rows = con.execute("""
        WITH per AS (
            SELECT tick, quote - mark_price AS loss
            FROM marked WHERE mark_price IS NOT NULL
        ),
        q AS (
            SELECT tick, quantile_cont(loss, 0.95) AS q95 FROM per GROUP BY tick
        )
        SELECT p.tick, count(*) AS fills,
               avg(p.loss) AS mean_loss,
               (SELECT avg(loss) FROM per x WHERE x.tick = p.tick AND x.loss >= q.q95) AS cvar95,
               sqrt(coalesce(var_samp(p.loss), 0.0)) AS sd, q.q95
        FROM per p JOIN q ON q.tick = p.tick
        GROUP BY p.tick, q.q95
        HAVING count(*) >= 5
    """).fetchall()
    out = []
    for tick, fills, mean_loss, cvar95, sd, q95 in rows:
        out.append(
            {
                "horizon_s": float(horizon_s),
                "tick": float(tick),
                "fills": int(fills),
                "mean_markout_usd_per_share": float(mean_loss),
                "cvar95_markout_usd_per_share": (
                    float(cvar95) if cvar95 is not None else None
                ),
                "q95_markout_usd_per_share": float(q95),
                "stderr_markout_usd_per_share": (
                    float(sd) / math.sqrt(int(fills)) if fills else None
                ),
                "basis": "print_replay",
            }
        )
    return out


def _per_market(con: duckdb.DuckDBPyConnection) -> dict[str, dict[str, Any]]:
    days = con.execute("""
        SELECT condition_id, day, count(*) AS fills,
               avg(quote - mark_price) AS mean_loss,
               sum(quote - mark_price) AS loss
        FROM marked
        WHERE mark_price IS NOT NULL
        GROUP BY 1, 2
    """).fetchall()
    acc: dict[str, list[tuple[int, int, float, float]]] = {}
    for cid, day, fills, mean_loss, loss in days:
        acc.setdefault(cid, []).append((int(day), int(fills), float(mean_loss), float(loss)))
    out: dict[str, dict[str, Any]] = {}
    for cid, rows in acc.items():
        rows.sort()
        losses = sorted(r[3] for r in rows)

        def _q(p: float, vals: list[float] = losses) -> float:
            return vals[min(len(vals) - 1, max(0, int(p * (len(vals) - 1))))]
        total_fills = sum(r[1] for r in rows)
        out[cid] = {
            "days": len(losses),
            "fills_day": total_fills / len(losses),
            "loss_day_usd": sum(losses) / len(losses),
            "loss_day_p10_usd": _q(0.10),
            "loss_day_p50_usd": _q(0.50),
            "loss_day_p90_usd": _q(0.90),
            "mean_loss_per_fill_usd": (sum(losses) / total_fills) if total_fills else None,
            "fill_days": sum(1 for r in rows if r[1] > 0),
        }
    return out


def _validation(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Last-day holdout per market: prior-days mean loss vs the last day's loss."""
    rows = con.execute("""
        SELECT condition_id, day, count(*) AS fills, sum(quote - mark_price) AS loss
        FROM marked WHERE mark_price IS NOT NULL GROUP BY 1, 2
    """).fetchall()
    acc: dict[str, list[tuple[int, int, float]]] = {}
    for cid, day, fills, loss in rows:
        acc.setdefault(cid, []).append((int(day), int(fills), float(loss)))
    covered = tested = 0
    ratios: list[float] = []
    ae = 0.0
    for cid, seq in acc.items():
        seq.sort()
        if len(seq) < 3:
            continue
        train = seq[:-1]
        pred = sum(r[2] for r in train) / len(train)
        observed = seq[-1][2]
        tested += 1
        ae += abs(pred - observed)
        if pred > 0:
            ratios.append(observed / pred)
            if 0.0 <= observed <= pred * 3.0:
                covered += 1
    ratios.sort()

    def _rq(p: float) -> float | None:
        if not ratios:
            return None
        return ratios[min(len(ratios) - 1, max(0, int(p * (len(ratios) - 1))))]

    return {
        "markets": tested,
        "mae_usd_day": (ae / tested) if tested else None,
        "coverage_0_3x": (covered / len(ratios)) if ratios else None,
        "ratio_p05": _rq(0.05),
        "ratio_p50": _rq(0.50),
        "ratio_p95": _rq(0.95),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--horizons", nargs="*", type=float, default=list(HORIZONS_S))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    started = time.time()
    flows = _flow_by_market()
    log.info(f"census markets with flow: {len(flows):,}")
    con = duckdb.connect()
    n_fills = _build_fills(con, flows)
    if n_fills == 0:
        log.warning("no fills; nothing measured")
        return 1
    merged_cells: list[dict[str, Any]] = []
    for horizon in args.horizons:
        if _mark(con, float(horizon)) == 0:
            continue
        cells = _cells(con, float(horizon))
        log.info(
            f"horizon={horizon:.0f}s cells={len(cells)} "
            + " ".join(
                f"tick={c['tick']:.3f} fills={c['fills']} mean={c['mean_markout_usd_per_share']:+.5f} cvar95={c['cvar95_markout_usd_per_share']:+.5f}"
                for c in cells
            )
        )
        merged_cells.extend(cells)
    per_market = _per_market(con)
    validation = _validation(con)
    log.info(f"per-market rows: {len(per_market):,} validation: {validation}")

    # merge additive cells into the markout artifact: only horizons the book
    # tape could not measure, and never overwrite a measured book cell.
    payload: dict[str, Any] = {"cells": [], "definition": {}}
    try:
        payload = json.loads(MARKOUT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    keyed = {
        (float(c.get("horizon_s") or 0.0), float(c.get("tick") or 0.0)): c
        for c in payload.get("cells") or []
        if c.get("mean_markout_usd_per_share") is not None
    }
    for cell in merged_cells:
        key = (cell["horizon_s"], cell["tick"])
        if key in keyed and keyed[key].get("basis") != "print_replay":
            continue
        keyed[key] = cell
    payload["cells"] = [keyed[k] for k in sorted(keyed)]
    payload.setdefault("definition", {})
    payload["definition"]["print_replay"] = {
        "placement": "a bid at the day's median print price",
        "fill": "a SELL print at or below the quote with size >= max(5, rewards_min_size)",
        "markout": "quote - the first print price at or after fill + horizon, USDC per share",
        "queue": "queue-free upper bound",
    }
    payload["last_merge"] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "source": "print_replay",
        "horizons": list(args.horizons),
    }
    # Atomic publish (tmp + replace in the target's directory): the daemon
    # writes complete artifacts only, so a kill mid-write leaves the previous
    # complete markout readable instead of a truncated half-write.
    markout_tmp = MARKOUT.with_name(f".{MARKOUT.name}.tmp")
    markout_tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    markout_tmp.replace(MARKOUT)
    log.info(f"markout artifact merged: {len(payload['cells'])} cells -> {MARKOUT}")

    out_path = Path(args.out)
    out_tmp = out_path.with_name(f".{out_path.name}.tmp")
    out_tmp.write_text(
        json.dumps(
            {
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "horizons_s": list(args.horizons),
                "validation": validation,
                "markets": per_market,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    out_tmp.replace(out_path)
    log.info(f"per-market loss artifact written: {len(per_market):,} markets in {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
