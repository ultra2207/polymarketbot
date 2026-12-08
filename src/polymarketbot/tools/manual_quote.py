"""Manual two-sided quote helper for inspecting live CLOB orders in the UI.

Usage:
    # Preview passive two-sided quotes without placing orders:
    uv run python -m polymarketbot.tools.manual_quote place \
        --condition-id <cid> --offset-cents 4.0

    # Place them live (post-only, equal shares, clearing $5 venue minimum):
    uv run python -m polymarketbot.tools.manual_quote place \
        --condition-id <cid> --offset-cents 4.0 --live --yes

    # Inspect open orders and balance:
    uv run python -m polymarketbot.tools.manual_quote status

    # Cancel all open orders (gasless, free):
    uv run python -m polymarketbot.tools.manual_quote cancel-all --live --yes
"""

from __future__ import annotations

import argparse
import math
from typing import Any

from polymarketbot.dataapi import DataAPIClient
from polymarketbot.gamma import GammaClient
from polymarketbot.logs import get_logger
from polymarketbot.net import install_doh_fallback
from polymarketbot.strategy.venue.clob.client import LiveClobClient

log = get_logger("manual_quote")


def _round_down_tick(price: float, tick: float) -> float:
    steps = math.floor((price + 1e-12) / tick)
    return round(max(tick, min(1.0 - tick, steps * tick)), 6)


def _best_bid_ask(book: dict[str, Any]) -> tuple[float | None, float | None]:
    bids = book.get("bids") or []
    asks = book.get("asks") or []
    bb = max((float(b["price"]) for b in bids if "price" in b), default=None)
    ba = min((float(a["price"]) for a in asks if "price" in a), default=None)
    return bb, ba


def _resolve_market(condition_id: str) -> dict[str, Any]:
    gamma = GammaClient()
    rows = gamma.get("/markets", params={"condition_ids": condition_id})
    if isinstance(rows, list) and rows:
        return rows[0]
    raise RuntimeError(f"Market {condition_id} not found on Gamma")


def _cmd_status(args: argparse.Namespace) -> int:
    clob = LiveClobClient(dry_run=False)
    bal = clob.get_balance()
    orders = clob.get_open_orders()
    log.info(
        f"Balance: available=${bal['available']:.4f} pUSD | locked=${bal['locked']:.4f} pUSD"
    )
    log.info(f"Open orders: {len(orders)}")
    for o in orders:
        log.info(
            f"  {o.get('id')} | {o.get('side')} {o.get('original_size')} @ ${o.get('price')} "
            f"(matched={o.get('size_matched', 0)}) asset={str(o.get('asset_id', ''))[:16]}..."
        )
    try:
        positions = DataAPIClient().positions(user=clob.maker_address)
    except Exception as exc:  # noqa: BLE001
        log.warning(f"Positions lookup failed: {exc}")
        positions = []
    log.info(f"Open positions: {len(positions)}")
    for p in positions:
        sz = p.get("current_size") if p.get("current_size") is not None else p.get("size")
        avg = p.get("avg_price") if p.get("avg_price") is not None else p.get("avgPrice")
        cur = p.get("current_price") if p.get("current_price") is not None else p.get("curPrice")
        pnl = p.get("total_pnl") if p.get("total_pnl") is not None else p.get("unrealized_pnl")
        pnl_str = f" pnl=${pnl}" if pnl is not None else ""
        log.info(
            f"  {p.get('title', '')[:40]} | {p.get('outcome')} | "
            f"size={sz} avg=${avg} cur=${cur}{pnl_str}"
        )
    return 0


def _cmd_place(args: argparse.Namespace) -> int:
    live = bool(args.live and args.yes)
    if args.live and not args.yes:
        log.error("Refusing --live without --yes.")
        return 1

    clob = LiveClobClient(dry_run=not live)
    market = _resolve_market(args.condition_id)
    import json

    tokens = market.get("clobTokenIds")
    if isinstance(tokens, str):
        tokens = json.loads(tokens)
    outcomes = market.get("outcomes")
    if isinstance(outcomes, str):
        outcomes = json.loads(outcomes)
    if not isinstance(tokens, list) or len(tokens) != 2:
        raise RuntimeError(f"Expected 2 tokens for {args.condition_id}, got {tokens!r}")

    yes_token, no_token = str(tokens[0]), str(tokens[1])
    yes_label = str(outcomes[0]) if isinstance(outcomes, list) and len(outcomes) == 2 else "YES"
    no_label = str(outcomes[1]) if isinstance(outcomes, list) and len(outcomes) == 2 else "NO"

    tick = float(market.get("orderPriceMinTickSize") or clob.get_tick_size(yes_token) or 0.01)
    min_usd = float(market.get("orderMinSize") or 5.0)
    neg_risk = bool(market.get("negRisk", False))

    yes_book = clob.get_order_book(yes_token)
    no_book = clob.get_order_book(no_token)
    bb_yes, ba_yes = _best_bid_ask(yes_book)
    bb_no, ba_no = _best_bid_ask(no_book)
    if bb_yes is None or bb_no is None:
        raise RuntimeError(f"Missing best bids on {args.condition_id}: yes={bb_yes} no={bb_no}")

    offset = float(args.offset_cents) / 100.0
    p_yes = _round_down_tick(bb_yes - offset, tick)
    p_no = _round_down_tick(bb_no - offset, tick)

    min_shares = math.ceil((min_usd / min(p_yes, p_no)) * 100.0) / 100.0
    shares = float(args.shares) if args.shares is not None else min_shares
    if shares < min_shares:
        log.warning(f"Requested {shares} sh < venue $5 min ({min_shares:.2f} sh); raising to {min_shares:.2f} sh")
        shares = min_shares

    log.info(f"Market: {market.get('question')} ({args.condition_id}) neg_risk={neg_risk} tick={tick}")
    log.info(f"Book top: {yes_label} bid={bb_yes} ask={ba_yes} | {no_label} bid={bb_no} ask={ba_no}")
    log.info(
        f"Planned quotes ({'LIVE' if live else 'DRY-RUN'}): "
        f"BUY {shares:.2f} {yes_label} @ ${p_yes:.4f} (${shares * p_yes:.2f}) + "
        f"BUY {shares:.2f} {no_label} @ ${p_no:.4f} (${shares * p_no:.2f}) | "
        f"Total=${shares * (p_yes + p_no):.2f}"
    )

    r_yes = clob.place_order(
        token_id=yes_token,
        side="BUY",
        price=p_yes,
        size=shares,
        tick_size=tick,
        neg_risk=neg_risk,
        min_order_usd=min_usd,
        post_only=True,
    )
    r_no = clob.place_order(
        token_id=no_token,
        side="BUY",
        price=p_no,
        size=shares,
        tick_size=tick,
        neg_risk=neg_risk,
        min_order_usd=min_usd,
        post_only=True,
    )
    log.info(f"{yes_label} order: success={r_yes.success} id={r_yes.order_id} status={r_yes.status} err={r_yes.error_message}")
    log.info(f"{no_label} order: success={r_no.success} id={r_no.order_id} status={r_no.status} err={r_no.error_message}")
    return 0 if (r_yes.success and r_no.success) else 1


def _cmd_cancel_all(args: argparse.Namespace) -> int:
    live = bool(args.live and args.yes)
    if args.live and not args.yes:
        log.error("Refusing --live without --yes.")
        return 1
    clob = LiveClobClient(dry_run=not live)
    ok = clob.cancel_all_orders()
    remaining = clob.get_open_orders() if live else []
    log.info(f"cancel_all ok={ok}; remaining open orders={len(remaining)}")
    return 0 if (ok and len(remaining) == 0) else 1


def _cmd_rewards(args: argparse.Namespace) -> int:
    clob = LiveClobClient(dry_run=False)
    total = clob.get_rewards_for_date(args.date) if args.date else clob.get_total_rewards()
    daily = clob.get_daily_rewards(args.date)
    log.info(
        f"Date {daily.get('date')}: rewards=${daily.get('daily_rewards_usd', 0.0):.4f} "
        f"| rebates=${daily.get('daily_rebates_usd', 0.0):.4f} "
        f"| total=${total.get('total_rewards_usd', daily.get('daily_combined_usd', 0.0)):.4f}"
    )
    for row in daily.get("market_breakdown") or []:
        log.info(f"  market={row}")
    return 0


def main(argv: list[str] | None = None) -> int:
    install_doh_fallback()
    ap = argparse.ArgumentParser(description="Manual two-sided quote & cancel helper")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show CLOB balance and open orders")

    p_place = sub.add_parser("place", help="Place a passive two-sided quote")
    p_place.add_argument("--condition-id", required=True)
    p_place.add_argument("--offset-cents", type=float, default=4.0, help="cents below best bid")
    p_place.add_argument("--shares", type=float, default=None, help="equal shares per leg (default: min clearing $5/leg)")
    p_place.add_argument("--live", action="store_true")
    p_place.add_argument("--yes", action="store_true")

    p_cancel = sub.add_parser("cancel-all", help="Cancel all open CLOB orders")
    p_cancel.add_argument("--live", action="store_true")
    p_cancel.add_argument("--yes", action="store_true")

    p_rewards = sub.add_parser("rewards", help="Show accrued CLOB rewards and maker rebates")
    p_rewards.add_argument("--date", default=None, help="UTC date YYYY-MM-DD (default: today)")

    args = ap.parse_args(argv)
    if args.cmd == "status":
        return _cmd_status(args)
    if args.cmd == "place":
        return _cmd_place(args)
    if args.cmd == "rewards":
        return _cmd_rewards(args)
    return _cmd_cancel_all(args)


if __name__ == "__main__":
    raise SystemExit(main())
