"""Emergency flat: cancel every resting order and sell every open position.

Run it after a crash, a stuck switch, or when the live bot must stop holding
risk with no supervision:

    uv run python -m polymarketbot.live.fixer              # inspect only (default)
    uv run python -m polymarketbot.live.fixer --execute    # cancel + sell (asks)

What it does, in order:

1. Reads ``GET /data/orders`` and cancels every resting order (``DELETE
   /cancel-all``), then re-reads to confirm none remains. A cancel is only
   reported done when the venue's own read shows zero orders.
2. Reads the wallet's open positions from the Data API and classifies each:
   sellable (live book with a bid), redeemable (resolved, no CLOB exit), or
   dust below the venue floor. Redeemable and dust positions are reported with
   their value; the tool never invents a price for them.
3. For each sellable position, sells the whole size with a marketable SELL
   limit at the displayed best bid, floored to the venue (5 shares / $1 / 2dp),
   re-reading the book each pass and only walking strictly deeper than a price
   already swept. It re-reads positions after each pass and stops when flat.
4. Prints a final verdict: orders left, positions left, and whether the wallet
   is flat.

It is deliberately separate from the trading engine: no state, no database, no
supervisor. The CLOB client is the same one the live runner uses, so the
credential, order-version and signing paths are identical.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from typing import Any

from polymarketbot.dataapi import DataAPIClient
from polymarketbot.logs import get_logger
from polymarketbot.strategy.sizing import (
    CLOB_MIN_ORDER_NOTIONAL_USD,
    CLOB_MIN_ORDER_SHARES,
)
from polymarketbot.strategy.venue.clob.auth import ClobAuthCredentials
from polymarketbot.strategy.venue.clob.client import LiveClobClient
from polymarketbot.strategy.venue.clob.common import ClobAPIError

log = get_logger(__name__)

_MIN_SIZE = float(CLOB_MIN_ORDER_SHARES)
_MIN_NOTIONAL = float(CLOB_MIN_ORDER_NOTIONAL_USD)


def _lot(size: float) -> float:
    """Floor to the venue's 0.01-share grid without float drift."""
    return math.floor(float(size) * 100.0 + 1e-9) / 100.0


def _bid_depth(
    book: dict[str, Any], *, below: float | None = None
) -> list[tuple[float, float]]:
    """Displayed bid levels ``(price, size)``, deepest strictly below ``below``."""
    levels: list[tuple[float, float]] = []
    for raw in book.get("bids") or []:
        try:
            price = float(raw.get("price"))
            size = float(raw.get("size"))
        except (TypeError, ValueError, AttributeError):
            continue
        if not (0.0 < price < 1.0) or size <= 0.0:
            continue
        if below is not None and price >= float(below) - 1e-9:
            continue
        levels.append((price, size))
    levels.sort(key=lambda item: item[0], reverse=True)
    return levels


def _positions(address: str) -> list[dict[str, Any]]:
    rows = DataAPIClient().positions(address)
    out: list[dict[str, Any]] = []
    for row in rows:
        try:
            size = float(row.get("current_size") or 0.0)
        except (TypeError, ValueError):
            size = 0.0
        if size <= 0.0:
            continue
        out.append(row)
    return out


def _describe(row: dict[str, Any]) -> str:
    return (
        f"{row.get('outcome') or '?'} {_lot(row.get('current_size') or 0.0):.2f} sh "
        f"@ ~${float(row.get('current_price') or 0.0):.3f} "
        f"({row.get('status') or 'OPEN'}) {str(row.get('title') or '')[:60]}"
    )


def _cancel_orders(client: LiveClobClient) -> list[dict[str, Any]]:
    try:
        orders = client.get_open_orders()
    except ClobAPIError as exc:
        log.error(f"cannot read open orders: {exc}")
        return []
    if not orders:
        log.info("[FIXER] no resting orders")
        return []
    log.info(f"[FIXER] cancelling {len(orders)} resting order(s)")
    for order in orders:
        log.info(
            f"  - {str(order.get('id') or order.get('orderID') or '')[:18]} "
            f"{order.get('side')} {order.get('size')} @ ${order.get('price')}"
        )
    if not client.cancel_all_orders():
        log.error("[FIXER] cancel-all was not confirmed by the venue")
        return orders
    try:
        left = client.get_open_orders()
    except ClobAPIError as exc:
        log.error(f"[FIXER] cannot confirm the cancellation (read failed): {exc}")
        return orders
    if left:
        log.error(f"[FIXER] {len(left)} order(s) STILL RESTING after cancel-all")
    else:
        log.info("[FIXER] confirmed: the venue reports no resting orders")
    return left


def _sell_position(
    client: LiveClobClient, row: dict[str, Any], *, below: float | None
) -> tuple[str, float | None, float]:
    """One marketable SELL pass. Returns (status, swept_price, shares_emitted)."""
    token_id = str(row.get("token_id") or "")
    size = _lot(row.get("current_size") or 0.0)
    if not token_id or size <= 0.0:
        return "skip", None, 0.0
    if size + 1e-9 < _MIN_SIZE:
        return f"dust: {size:.2f} sh below the {_MIN_SIZE:.0f}-share floor", None, 0.0
    try:
        book = client.get_order_book(token_id)
    except ClobAPIError as exc:
        return f"book read failed: {exc}", None, 0.0
    depth = _bid_depth(book, below=below)
    if not depth:
        return "no displayed bid to sell into", None, 0.0
    price = depth[0][0]
    if size * price + 1e-9 < _MIN_NOTIONAL:
        return (
            f"notional ${size * price:.4f} below the ${_MIN_NOTIONAL:.2f} floor",
            None,
            0.0,
        )
    tick = 0.01
    getter = getattr(client, "get_tick_size", None)
    if callable(getter):
        try:
            tick = float(getter(token_id))
        except Exception as exc:  # noqa: BLE001 - fall back to the widest grid
            log.warning(f"[FIXER] tick read failed for {token_id[:12]}: {exc}")
    price = round(math.floor(price / tick + 1e-9) * tick, 6)
    price = min(max(price, tick), 1.0 - tick)
    neg = None
    neg_getter = getattr(client, "get_neg_risk", None)
    if callable(neg_getter):
        try:
            neg = bool(neg_getter(token_id))
        except Exception:  # noqa: BLE001 - place_order defaults to its own read
            neg = None
    result = client.place_order(
        token_id=token_id,
        side="SELL",
        price=price,
        size=size,
        tick_size=tick,
        neg_risk=neg,
        order_type="GTC",
    )
    if not result.success:
        return f"venue rejected: {result.error_message}", price, 0.0
    log.info(
        f"[FIXER] SELL {size:.2f} @ ${price:.4f} -> order "
        f"{result.order_id[:18]} ({result.status})"
    )
    return "submitted", price, size


def _flat_loop(
    client: LiveClobClient,
    address: str,
    *,
    passes: int,
    wait_s: float,
    execute: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sold: list[dict[str, Any]] = []
    carried: list[dict[str, Any]] = []
    swept: dict[str, float] = {}
    for attempt in range(1, max(1, passes) + 1):
        rows = _positions(address)
        if not rows:
            log.info("[FIXER] flat: no open positions")
            return sold, carried
        if attempt > 1:
            log.info(f"[FIXER] pass {attempt}: {len(rows)} position(s) still open")
        for row in rows:
            token = str(row.get("token_id") or "")
            label = _describe(row)
            if bool(row.get("redeemable")):
                # A resolved position has no CLOB exit; redeeming it is the
                # CTF path, not a sell. Report it instead of pricing a book.
                log.info(f"[FIXER] redeemable (not sellable): {label}")
                carried.append({"row": row, "reason": "redeemable"})
                continue
            if not execute:
                log.info(f"[FIXER] would sell {label}")
                continue
            status, price, emitted = _sell_position(client, row, below=swept.get(token))
            if status == "submitted" and price is not None:
                swept[token] = price
                sold.append({"row": row, "price": price, "size": emitted})
                log.info(f"[FIXER] {label}: {status} {emitted:.2f} @ ${price:.4f}")
            else:
                log.warning(f"[FIXER] {label}: {status}")
                carried.append({"row": row, "reason": status})
        if not execute:
            return sold, carried
        if attempt < passes:
            # One measured flight plus a fill window; re-read the wallet after.
            time.sleep(max(0.5, float(wait_s)))
    return sold, carried


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Cancel every resting Polymarket order and sell every open position. "
            "Inspection only unless --execute is passed."
        )
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="place the sells and cancellations (default: print the plan only)",
    )
    parser.add_argument(
        "--yes", action="store_true", help="skip the interactive confirmation"
    )
    parser.add_argument(
        "--passes", type=int, default=3, help="sell/ re-read passes (default 3)"
    )
    parser.add_argument(
        "--wait",
        type=float,
        default=4.0,
        help="seconds between fill attempts before re-reading positions (default 4s)",
    )
    args = parser.parse_args(argv)

    credentials = ClobAuthCredentials.from_env()
    address = credentials.wallet_address or credentials.address
    if not address:
        log.error("[FIXER] no wallet address in the environment")
        return 2
    client = LiveClobClient(credentials)
    if client.dry_run:
        log.error(
            "[FIXER] the CLOB client is in dry-run (credentials incomplete); "
            "refusing to report a flat it cannot execute"
        )
        return 2

    mode = "EXECUTE" if args.execute else "INSPECT"
    log.info(f"[FIXER] mode={mode} wallet={address}")

    resting = _cancel_orders(client) if args.execute else client.get_open_orders()
    if not args.execute and resting:
        log.info(f"[FIXER] {len(resting)} resting order(s) would be cancelled")

    if args.execute and not args.yes:
        answer = input(
            f"Cancel {len(resting)} order(s) and sell every open position in "
            f"{address}? [y/N] "
        ).strip().lower()
        if answer not in ("y", "yes"):
            log.info("[FIXER] aborted by the operator; nothing was sold")
            return 1

    sold, carried = _flat_loop(
        client, address, passes=args.passes, wait_s=args.wait, execute=args.execute
    )

    rows = _positions(address)
    redeemable = [r for r in rows if bool(r.get("redeemable"))]
    open_rows = [
        r
        for r in rows
        if not bool(r.get("redeemable"))
        and float(r.get("current_size") or 0.0) > 0.0
    ]
    if redeemable:
        log.info(
            f"[FIXER] {len(redeemable)} redeemable position(s) cannot be sold on the "
            "CLOB; redeem them through the CTF path:"
        )
        for row in redeemable:
            log.info(f"  - {_describe(row)}")
    if args.execute:
        verdict = "FLAT" if not open_rows and not resting else "NOT FLAT"
    else:
        verdict = "INSPECT ONLY"
    log.log("NOTIFY", 
        f"[FIXER] verdict={verdict} open_positions={len(open_rows)} "
        f"redeemable={len(redeemable)} sold={len(sold)} carried={len(carried)}"
    )
    print(
        json.dumps(
            {
                "mode": mode,
                "wallet": address,
                "verdict": verdict,
                "open_positions": [
                    {
                        "title": r.get("title"),
                        "outcome": r.get("outcome"),
                        "size": r.get("current_size"),
                        "price": r.get("current_price"),
                        "status": r.get("status"),
                    }
                    for r in open_rows
                ],
                "redeemable": [
                    {
                        "title": r.get("title"),
                        "size": r.get("current_size"),
                        "value": r.get("current_value"),
                    }
                    for r in redeemable
                ],
                "sold": [{"size": s["size"], "price": s["price"]} for s in sold],
            },
            indent=1,
        )
    )
    return 0 if verdict in ("FLAT", "INSPECT ONLY") else 3


if __name__ == "__main__":
    sys.exit(main())
