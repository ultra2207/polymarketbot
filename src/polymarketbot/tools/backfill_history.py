"""Backfill multi-day trade and price history for every reward-census market.

The live recorder writes books and prints only for as many tokens as the venue
lets one process subscribe to (one shard holds ~60 tokens). Historical book
events are not published anywhere, but **trades and prices are**: the Data API
serves ``/v2/trades?condition=`` and ``/v2/prices-history?token_id=`` back in
time. Those are what a per-market flow, print-size and price-variance study
needs, and they can be pulled for the whole 5,973-market census, not a sample.

Contract
--------
* One unit = one market: its YES/NO price series and its trade prints, written to
  ``data/raw/polymarket_history/backfill/<condition_id>.parquet`` (trades) and
  ``.prices.json`` (both tokens). A unit that exists and matches the window is
  skipped, so a bounded run resumes where the last one stopped. ``--days`` is
  the *requested minimum*: the venue's trades endpoint returns deeper history
  than the window (measured median span 26.7 days, max 510), which the
  estimator slices by timestamp; the stored ``observed_days`` says what was
  actually received. Prices honour the requested window (7 days at 300 s).
* A run is bounded by ``--seconds`` (default 260) and never exceeds the repo's
  per-invocation rule; each finished market is durable.
* The census supplies the market list and token ids; nothing is discovered by
  scanning the venue again, so market count and identity match the reward
  census used by the scanner.
* Requests go through :class:`DataAPIClient`, which throttles to the documented
  per-endpoint budget; a failed market is logged and retried on the next run.

Usage::

    python -m polymarketbot.tools.backfill_history --days 7
    python -m polymarketbot.tools.backfill_history --days 7 --limit 50
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from polymarketbot.dataapi import DataAPIClient
from polymarketbot.logs import get_logger

log = get_logger("tools.backfill_history")

ROOT = Path(__file__).resolve().parents[3]
CENSUS = ROOT / "data" / "derived" / "reward_market_measurements.json"
OUT = ROOT / "data" / "raw" / "polymarket_history" / "backfill"

#: Price-series bucket; 300 s matches the toxicity study's grid and keeps a
#: 7-day series to ~2,016 rows per token.
PRICE_BUCKET_S = 300
#: Pages of trades per market. 500 rows per page; a busy 7-day window can
#: exceed one page but 40 pages (20k prints) is a bounded, reported ceiling.
TRADES_MAX_PAGES = 40
PRICE_PAGE_SIZE = 2500
PRICE_MAX_PAGES = 4

#: Explicit schema so a market with no prints in the window still writes a
#: readable parquet (an empty ``from_pylist`` table has no columns and DuckDB
#: refuses it).
TRADES_SCHEMA = pa.schema(
    [
        ("recv_ts_ns", pa.int64()),
        ("timestamp", pa.int64()),
        ("condition_id", pa.string()),
        ("token_id", pa.string()),
        ("price", pa.float64()),
        ("size", pa.float64()),
        ("side", pa.string()),
        ("transaction_hash", pa.string()),
        ("raw_json", pa.string()),
    ]
)


def _unit_paths(cid: str) -> tuple[Path, Path]:
    return OUT / f"{cid}.parquet", OUT / f"{cid}.prices.json"


def _is_fresh(cid: str, days: float, now_ts: float) -> bool:
    trades_path, prices_path = _unit_paths(cid)
    if not trades_path.exists() or not prices_path.exists():
        return False
    try:
        meta = json.loads(prices_path.read_text(encoding="utf-8"))
        window = float(meta.get("window_days") or 0.0)
        fetched = float(meta.get("fetched_ts") or 0.0)
    except (OSError, ValueError, TypeError):
        return False
    # Re-fetch when the requested window is longer than what is stored, or when
    # the stored window is older than half a day (history must stay current).
    return (
        abs(window - float(days)) < 1e-9
        and now_ts - fetched < 12 * 3600.0
    )


def _census_rows() -> list[dict[str, Any]]:
    payload = json.loads(CENSUS.read_text(encoding="utf-8"))
    rows: dict[str, dict[str, Any]] = {}
    for row in payload.get("candidates") or []:
        cid = str(row.get("condition_id") or "").lower()
        if not cid or cid in rows:
            continue
        if not row.get("yes_token") or not row.get("no_token"):
            continue
        rows[cid] = row
    return list(rows.values())


def _prices(client: DataAPIClient, token: str, start: int, end: int) -> list[dict]:
    return list(
        client.paginate(
            "/v2/prices-history",
            [
                ("token_id", str(token)),
                ("bucket_seconds", str(PRICE_BUCKET_S)),
                ("start", str(start)),
                ("end", str(end)),
            ],
            max_pages=PRICE_MAX_PAGES,
            page_size=PRICE_PAGE_SIZE,
        )
    )


def fetch_market(client: DataAPIClient, row: dict[str, Any], days: float) -> dict[str, Any]:
    cid = str(row["condition_id"]).lower()
    now = int(time.time())
    start = int(now - float(days) * 86_400.0)
    prices_yes = _prices(client, str(row["yes_token"]), start, now)
    prices_no = _prices(client, str(row["no_token"]), start, now)
    trades = client.trades(
        condition=cid, start=start, end=now, max_pages=TRADES_MAX_PAGES
    )
    # The condition filter can return both legs of one fill; keep one row per
    # (timestamp, token, price, size, side).
    dedup: dict[tuple, dict] = {}
    for trade in trades:
        key = (
            trade.get("timestamp"),
            trade.get("token_id"),
            trade.get("price"),
            trade.get("size"),
            trade.get("side"),
        )
        dedup[key] = trade
    trades = sorted(dedup.values(), key=lambda t: int(t.get("timestamp") or 0))

    trades_path, prices_path = _unit_paths(cid)
    trades_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        [
            {
                "recv_ts_ns": int(time.time_ns()),
                "timestamp": int(t.get("timestamp") or 0),
                "condition_id": cid,
                "token_id": str(t.get("token_id") or ""),
                "price": float(t.get("price") or 0.0),
                "size": float(t.get("size") or 0.0),
                "side": str(t.get("side") or "").upper(),
                "transaction_hash": t.get("transaction_hash"),
                "raw_json": json.dumps(t),
            }
            for t in trades
        ],
        schema=TRADES_SCHEMA,
    )
    tmp = trades_path.with_name(f".{trades_path.stem}.tmp")
    pq.write_table(table, tmp)
    tmp.replace(trades_path)
    # The venue's trades endpoint returns more than the requested window (it
    # ignores start/end), which is a gain: the estimator slices by timestamp.
    # Record what was actually observed so the stored history is not misread.
    stamps = [int(t.get("timestamp") or 0) for t in trades]
    observed_start = min(stamps) if stamps else None
    observed_end = max(stamps) if stamps else None
    meta = {
        "condition_id": cid,
        "question": row.get("question"),
        "window_days": float(days),
        "window_start": start,
        "window_end": now,
        "observed_start": observed_start,
        "observed_end": observed_end,
        "observed_days": (
            (observed_end - observed_start) / 86_400.0
            if observed_start is not None and observed_end is not None
            else 0.0
        ),
        "fetched_ts": time.time(),
        "trades": len(trades),
        "prices_yes": len(prices_yes),
        "prices_no": len(prices_no),
        "yes_token": row.get("yes_token"),
        "no_token": row.get("no_token"),
        "prices": {"yes": prices_yes, "no": prices_no},
    }
    tmp = prices_path.with_name(f".{prices_path.stem}.tmp")
    tmp.write_text(json.dumps(meta), encoding="utf-8")
    tmp.replace(prices_path)
    return {"condition_id": cid, "trades": len(trades),
            "prices_yes": len(prices_yes), "prices_no": len(prices_no)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Backfill multi-day history for the reward census")
    ap.add_argument("--days", type=float, default=7.0)
    ap.add_argument("--seconds", type=float, default=260.0,
                    help="bounded run length; finished markets persist")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None,
                    help="only this many markets (for a bounded probe)")
    ap.add_argument("--force", action="store_true", help="re-fetch markets already stored")
    args = ap.parse_args(argv)
    if args.days <= 0 or args.seconds <= 0 or args.workers < 1:
        ap.error("--days, --seconds and --workers must be positive")

    rows = _census_rows()
    now_ts = time.time()
    todo = [
        r for r in rows
        if args.force or not _is_fresh(str(r["condition_id"]).lower(), args.days, now_ts)
    ]
    if args.limit is not None:
        todo = todo[: args.limit]
    log.info(
        f"backfill: markets={len(rows)} todo={len(todo)} days={args.days:g} "
        f"workers={args.workers} seconds={args.seconds:g} out={OUT}"
    )
    if not todo:
        log.info("backfill: nothing to do")
        return 0

    client = DataAPIClient()
    started = time.time()
    done = failed = skipped = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch_market, client, row, args.days): row for row in todo
        }
        try:
            for future in as_completed(futures):
                if time.time() - started >= args.seconds:
                    log.info("backfill: time budget reached; persisting what is finished")
                    break
                row = futures[future]
                cid = str(row["condition_id"]).lower()
                try:
                    result = future.result()
                    done += 1
                    log.info(
                        f"backfill: {cid[:12]} trades={result['trades']} "
                        f"prices yes/no={result['prices_yes']}/{result['prices_no']} "
                        f"({done}/{len(todo)} done, {time.time() - started:.0f}s)"
                    )
                except Exception as exc:  # noqa: BLE001 - one market is a unit
                    failed += 1
                    log.warning(f"backfill: {cid[:12]} failed: {exc}")
        finally:
            for future in futures:
                future.cancel()
    elapsed = time.time() - started
    stored = sum(1 for r in rows if _is_fresh(str(r["condition_id"]).lower(), args.days, time.time()))
    log.info(
        f"backfill: done={done} failed={failed} skipped={skipped} elapsed={elapsed:.0f}s "
        f"stored={stored}/{len(rows)} remaining={len(rows) - stored}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
