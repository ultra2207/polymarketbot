"""Tape loading: reward universe, prints, book snapshots, mid series."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow.compute as pc

from polymarketbot.logs import get_logger
from polymarketbot.tools.tape_reader import read_tape

from .config import CENSUS
from .numeric import _levels

log = get_logger("fit_queue_model")

def load_universe() -> dict[str, dict[str, Any]]:
    """Rewarded, active markets from the census snapshot, keyed by condition."""
    universe: dict[str, dict[str, Any]] = {}
    malformed = 0
    if not CENSUS.exists():
        raise FileNotFoundError(f"reward universe census missing: {CENSUS}")
    with CENSUS.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                malformed += 1
                continue
            rewards = record.get("clobRewards") or []
            rate = sum(
                float(campaign.get("rewardsDailyRate") or 0.0)
                for campaign in rewards
                if isinstance(campaign, dict)
            )
            if rate <= 0.0 or not record.get("acceptingOrders", True):
                continue
            try:
                tokens = json.loads(record.get("clobTokenIds") or "[]")
                prices = json.loads(record.get("outcomePrices") or "[]")
            except ValueError:
                continue
            if len(tokens) != 2:
                continue
            try:
                tick = float(record.get("orderPriceMinTickSize") or 0.0)
                min_size = float(record.get("rewardsMinSize") or 0.0)
                max_spread = float(record.get("rewardsMaxSpread") or 0.0)
            except (TypeError, ValueError):
                continue
            if tick <= 0.0 or min_size <= 0.0 or max_spread <= 0.0:
                continue
            universe[str(record["conditionId"])] = {
                "rate": rate,
                "tokens": [str(t) for t in tokens],
                "prices": [float(p) for p in prices] if len(prices) == 2 else None,
                "tick": tick,
                "min_size": min_size,
                "max_spread": max_spread,
            }
    log.info(
        f"universe: {len(universe)} rewarded active markets "
        f"(${sum(v['rate'] for v in universe.values()):,.0f}/day), "
        f"{malformed} malformed census line(s) skipped"
    )
    return universe


def load_prints(files: list[Path]) -> dict[str, Any]:
    """Prints indexed by asset and by (asset, price) for the replay."""
    table = read_tape(
        files,
        columns=["recv_ts_ns", "condition_id", "asset_id", "price", "size", "side"],
    )
    rows = table.to_pylist()
    by_asset: dict[str, list[tuple[float, float, float, str]]] = {}
    for row in rows:
        try:
            ts = int(row["recv_ts_ns"]) / 1e9
            price = float(row["price"])
            size = float(row["size"])
        except (TypeError, ValueError):
            continue
        asset = row.get("asset_id")
        if not asset or not (0.0 < price < 1.0) or size <= 0.0:
            continue
        by_asset.setdefault(str(asset), []).append(
            (ts, price, size, str(row.get("side") or ""))
        )
    for prints in by_asset.values():
        prints.sort(key=lambda item: item[0])
    log.info(
        f"prints: {len(rows):,} rows -> {len(by_asset):,} assets, "
        f"{sum(len(v) for v in by_asset.values()):,} usable prints"
    )
    return {"rows": len(rows), "by_asset": by_asset}


def load_books(files: list[Path]) -> dict[str, Any]:
    """Full book snapshots and best-bid/ask updates, materialised as ladders."""
    table = read_tape(
        files,
        columns=[
            "recv_ts_ns",
            "asset_id",
            "event_type",
            "bids",
            "asks",
            "best_bid",
            "best_ask",
        ],
    )
    books = table.filter(pc.equal(table.column("event_type"), "book"))
    quotes = table.filter(pc.equal(table.column("event_type"), "best_bid_ask"))
    log.info(
        f"events: {table.num_rows:,} rows -> {books.num_rows:,} book snapshots, "
        f"{quotes.num_rows:,} best-bid/ask updates"
    )

    book_rows: dict[str, list[tuple[float, list[tuple[float, float]], list[tuple[float, float]]]]] = {}
    for row in books.to_pylist():
        asset = row.get("asset_id")
        if not asset:
            continue
        bids = _levels(row.get("bids"), side="BID")
        asks = _levels(row.get("asks"), side="ASK")
        if not bids and not asks:
            continue
        book_rows.setdefault(str(asset), []).append(
            (int(row["recv_ts_ns"]) / 1e9, bids, asks)
        )
    for snaps in book_rows.values():
        snaps.sort(key=lambda item: item[0])

    quote_rows: dict[str, list[tuple[float, float, float]]] = {}
    for row in quotes.to_pylist():
        asset = row.get("asset_id")
        if not asset:
            continue
        try:
            bid = float(row["best_bid"])
            ask = float(row["best_ask"])
        except (TypeError, ValueError):
            continue
        if not (0.0 < bid < ask < 1.0):
            continue
        quote_rows.setdefault(str(asset), []).append(
            (int(row["recv_ts_ns"]) / 1e9, bid, ask)
        )
    for rows_ in quote_rows.values():
        rows_.sort(key=lambda item: item[0])

    log.info(
        f"books: {len(book_rows):,} assets with snapshots, "
        f"{len(quote_rows):,} assets with best quotes"
    )
    return {
        "rows": table.num_rows,
        "book_rows": book_rows,
        "quote_rows": quote_rows,
        "book_count": books.num_rows,
        "quote_count": quotes.num_rows,
    }


def mid_series(books: dict[str, Any]) -> dict[str, list[tuple[float, float]]]:
    """Per-asset sorted ``(ts, mid)`` from best quotes, falling back to books."""
    series: dict[str, list[tuple[float, float]]] = {}
    for asset, rows_ in books["quote_rows"].items():
        points = [(ts, (bid + ask) * 0.5) for ts, bid, ask in rows_]
        if points:
            series[asset] = points
    for asset, snaps in books["book_rows"].items():
        if asset in series:
            continue
        points = []
        for ts, bids, asks in snaps:
            if bids and asks:
                bid, ask = bids[0][0], asks[0][0]
                if 0.0 < bid < ask < 1.0:
                    points.append((ts, (bid + ask) * 0.5))
        if points:
            series[asset] = points
    return series


def _mid_at(series: list[tuple[float, float]] | None, ts: float) -> float | None:
    """Last mid at or before ``ts`` (``None`` when the series has no such point)."""
    if not series:
        return None
    lo, hi = 0, len(series)
    while lo < hi:
        middle = (lo + hi) // 2
        if series[middle][0] <= ts:
            lo = middle + 1
        else:
            hi = middle
    return series[lo - 1][1] if lo else None


def _latest_partition(files: list[Path]) -> str:
    names = [path.parent.parent.name for path in files]
    with_date = [name for name in names if name.startswith("date=")]
    return max(with_date).split("=", 1)[1]
