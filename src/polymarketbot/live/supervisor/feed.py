"""WebSocket plumbing, book seeding, and the do-not-quote-before-WS gate."""

from __future__ import annotations

import asyncio
import signal
import time
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any

from polymarketbot.live.supervisor.helpers import (
    _close_engine_quietly,
    _thread_optional,
)
from polymarketbot.live.supervisor.markets import _format_open_order_ids
from polymarketbot.logs import get_logger

if TYPE_CHECKING:  # the run record only appears in annotations
    from polymarketbot.live.supervisor.context import RunContext

log = get_logger("real_money_trader")


async def venue_call(ctx: RunContext, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Await a blocking venue call on the dedicated venue pool.

    Order/fill sync and quote evaluation must never queue behind background work
    (a scan was measured at 9-46 s) on the shared default pool, which is
    ``min(32, cpu+4)`` = 5 workers on this 1-CPU box.  ``loop.py`` installs the
    pool and documents its size; when none is installed (tests, one-shot
    callers) this degrades to ``asyncio.to_thread``.
    """
    pool = getattr(ctx, "venue_pool", None)
    if pool is None:
        return await asyncio.to_thread(fn, *args, **kwargs)
    return await asyncio.get_running_loop().run_in_executor(
        pool, partial(fn, *args, **kwargs)
    )


def create_feed(ctx: RunContext) -> None:
    """Construct the live market feed this run subscribes to."""
    ctx.feed = ctx.deps.feed_cls(fallback_poll_interval=2.0)


def _slot_engines(ctx: RunContext) -> list[Any]:
    slots = getattr(ctx, "slots", None)
    if slots:
        return [s.engine for s in slots]
    return [ctx.engine] if ctx.engine is not None else []


def sync_feed_token_map(ctx: RunContext) -> None:
    """Refresh ``asset_id -> (engine, side)`` routing and feed subscriptions."""
    token_map: dict[str, tuple[Any, str]] = {}
    for eng in _slot_engines(ctx):
        y = getattr(eng, "asset_id_yes", None)
        n = getattr(eng, "asset_id_no", None)
        if y:
            token_map[str(y)] = (eng, "YES")
            ctx.feed.subscribe(str(y))
        if n:
            token_map[str(n)] = (eng, "NO")
            ctx.feed.subscribe(str(n))
    ctx._feed_token_map = token_map


def wire_feed(ctx: RunContext) -> None:
    """Route book and trade callbacks into the engine(s) and subscribe all tokens."""

    def _lookup(asset_id: Any) -> tuple[Any, str] | None:
        if getattr(ctx, "slots", None):
            return ctx._feed_token_map.get(str(asset_id))
        if asset_id == ctx.engine.asset_id_yes:
            return ctx.engine, "YES"
        if asset_id == ctx.engine.asset_id_no:
            return ctx.engine, "NO"
        return None

    def on_book(snapshot: Any) -> None:
        venue_state = getattr(ctx.clob_client, "state", None)
        if venue_state is not None and hasattr(venue_state, "on_book"):
            venue_state.on_book(snapshot.asset_id, snapshot.bids, snapshot.asks)
        target = _lookup(snapshot.asset_id)
        if target is not None:
            eng, token = target
            eng.on_book_update(token, snapshot.bids, snapshot.asks)

    def on_trade(trade: Any) -> None:
        venue_state = getattr(ctx.clob_client, "state", None)
        if venue_state is not None and hasattr(venue_state, "on_trade"):
            venue_state.on_trade(trade.asset_id, trade.price, trade.size, trade.side, trade.timestamp)
        target = _lookup(trade.asset_id)
        if target is not None:
            eng, token = target
            eng.on_trade_update(token, trade.price, trade.size, trade.side, trade.timestamp)

    ctx.feed.add_book_listener(on_book)
    ctx.feed.add_trade_listener(on_trade)
    if getattr(ctx, "slots", None):
        sync_feed_token_map(ctx)
    else:
        ctx.feed.subscribe(ctx.market["token_yes"])
        ctx.feed.subscribe(ctx.market["token_no"])


async def seed_books(ctx: RunContext) -> None:
    """Seed the books concurrently with REST marks while quoting stays disabled."""
    # Seed the books with REST marks, but do NOT quote yet: the engine must not
    # place an order before the WebSocket session is up.
    slots = getattr(ctx, "slots", None)
    pairs_spec: list[tuple[Any, str, str]] = (
        [(s.engine, s.market["token_yes"], s.market["token_no"]) for s in slots]
        if slots
        else [(ctx.engine, ctx.market["token_yes"], ctx.market["token_no"])]
    )
    for eng, _, _ in pairs_spec:
        eng.trading_enabled = False

    async def _fetch_book(eng: Any, label: str, token: str) -> tuple[Any, str, Any]:
        try:
            snap = await asyncio.to_thread(ctx.feed.get_book_sync, token)
            return eng, label, snap
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning(f"Initial {label} book sync failed: {exc}")
            return eng, label, None

    tasks = []
    for eng, tok_y, tok_n in pairs_spec:
        tasks.append(_fetch_book(eng, "YES", tok_y))
        tasks.append(_fetch_book(eng, "NO", tok_n))
    results = await asyncio.gather(*tasks)
    venue_state = getattr(ctx.clob_client, "state", None)
    for eng, label, snapshot in results:
        if snapshot is not None and (snapshot.bids or snapshot.asks):
            if venue_state is not None and hasattr(venue_state, "on_book"):
                venue_state.on_book(snapshot.asset_id, snapshot.bids, snapshot.asks)
            await asyncio.to_thread(eng.on_book_update, label, snapshot.bids, snapshot.asks)


async def finalize_equity_baseline(ctx: RunContext) -> int | None:
    """Re-baseline equity once the books are seeded and before the first quote."""
    engines = _slot_engines(ctx)
    for eng in engines:
        finalize_baseline = getattr(eng, "finalize_initial_baseline", None)
        if callable(finalize_baseline) and not finalize_baseline():
            log.critical(
                "Refusing to quote: the initial equity baseline could not be finalized "
                "(inventory is held but a fresh book or cost basis is unavailable)."
            )
            for cleanup in engines:
                await _close_engine_quietly(cleanup)
            return 2
    if getattr(ctx, "portfolio", None) is not None:
        ctx.portfolio.initial_equity_usd = None
        ctx.portfolio.get_portfolio_telemetry()
    return None


def install_signal_handlers(ctx: RunContext) -> None:
    """Stop the loop on SIGTERM, or on a second SIGINT within 5 seconds.

    A single Ctrl+C is caught and warned only — exiting a live session
    on one stray interrupt (terminal copy, accidental keypress) costs
    the book's quoting continuity. SIGTERM (service stop) exits
    immediately as before. The handler must not touch the network.
    """
    first_sigint = {"ts": 0.0}

    def handle_signal(signum: int, _frame: Any) -> None:
        # Signal handlers must not touch the network or SQLite.
        if signum == signal.SIGINT:
            now = time.monotonic()
            if now - first_sigint["ts"] > 5.0:
                first_sigint["ts"] = now
                log.warning(
                    "Ctrl+C received — trading continues. "
                    "Press Ctrl+C again within 5 seconds to shut down."
                )
                return
        log.info("Shutdown signal received; stopping the supervision loop.")
        ctx.running = False

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, handle_signal)
        except (ValueError, TypeError, OSError):
            pass


async def start_and_enable(ctx: RunContext) -> None:
    """Start the feed and enable quoting only if the WebSocket is already up."""
    await ctx.feed.start()
    try:
        ws_ready = bool(ctx.feed.is_ws_connected)
    except Exception as exc:  # noqa: BLE001 - a liveness probe must not stop the loop
        ws_ready = False
        log.warning(f"Could not read feed connection state: {exc}")
    ctx.awaiting_ws_ready = not ws_ready
    if ws_ready:
        log.info("[STARTUP] WebSocket connected; engine quoting enabled.")
        now = time.time()
        slots = getattr(ctx, "slots", None)
        engines = (
            [s.engine for s in slots if not s.draining and not s.market_halt_done]
            if slots
            else [ctx.engine]
        )
        for eng in engines:
            eng.trading_enabled = True
            try:
                await venue_call(ctx, eng.evaluate_quotes, now)
            except Exception as exc:  # noqa: BLE001 - first quote eval failure retries on tick
                log.error(f"Initial quote evaluation failed: {exc}")
        ctx.last_quote_eval = now
    else:
        # INFO, not WARNING: the gate below (await_ws_ready) holds quoting
        # until the session is up, so a not-yet-connected feed at startup is
        # the normal 1-2s race, not a fault (measured 2026-12-13).
        log.info(
            "[STARTUP] WebSocket is not connected yet; engine stays disabled "
            "until the session is up."
        )


async def check_liveness(ctx: RunContext, now: float) -> bool:
    """Halt on a stale feed, resume when it recovers, and keep books current."""
    # -- Feed liveness -------------------------------------------------
    try:
        feed_stale = ctx.feed.is_stale(ctx.args.max_feed_staleness)
    except Exception as exc:  # noqa: BLE001 - a liveness probe must not stop the loop
        feed_stale = False
        log.warning(f"Feed staleness check failed: {exc}")
    slots = getattr(ctx, "slots", None)
    active_engines = (
        [s.engine for s in slots if not s.draining and not s.market_halt_done]
        if slots
        else [ctx.engine]
    )
    if not feed_stale:
        for eng in active_engines:
            refresh_liveness = getattr(eng, "refresh_book_liveness", None)
            if callable(refresh_liveness):
                refresh_liveness(now)
        if (now - ctx.last_quote_eval) >= 5.0:
            to_eval = [eng for eng in active_engines if eng.trading_enabled]
            if to_eval:
                if len(to_eval) == 1:
                    eng = to_eval[0]
                    try:
                        await venue_call(ctx, eng.evaluate_quotes, now)
                    except Exception as exc:  # noqa: BLE001 - one failed tick must not stop the loop
                        log.error(f"Periodic quote evaluation failed: {exc}")
                else:
                    sem = asyncio.Semaphore(16)

                    async def _eval_one(eng: Any) -> None:
                        async with sem:
                            try:
                                await venue_call(ctx, eng.evaluate_quotes, now)
                            except Exception as exc:  # noqa: BLE001 - one failed tick must not stop the loop
                                log.error(f"Periodic quote evaluation failed: {exc}")

                    await asyncio.gather(*[_eval_one(eng) for eng in to_eval])
                ctx.last_quote_eval = now
    if feed_stale and any(e.trading_enabled for e in active_engines) and not ctx.feed_halt_active:
        for eng in active_engines:
            if eng.trading_enabled:
                eng.halt_trading("feed stale", cancel=False)
        ctx.feed_halt_active = True
        market_param = None if len(active_engines) > 1 else ctx.market["condition_id"]
        resting = await _thread_optional(
            "Open-order read after stale-feed halt",
            ctx.clob_client.get_open_orders,
            market=market_param,
        )
        log.critical(
            f"[FEED STALE] No frame for >{ctx.args.max_feed_staleness:.1f}s. Quoting halted. "
            "DELIBERATE: cancel=False, so RESTING ORDERS REMAIN LIVE ON THE VENUE. "
            f"Open order ids: {_format_open_order_ids(resting)}. "
            "They stay exposed until the feed recovers or an operator cancels them."
        )
    elif not feed_stale and ctx.feed_halt_active:
        for eng in active_engines:
            halt_reason = getattr(eng, "halt_reason", None)
            if halt_reason in (None, "", "feed stale"):
                resume = getattr(eng, "resume_trading", None)
                if callable(resume):
                    if resume():
                        log.log("NOTIFY", "[FEED RECOVERED] Quoting resumed.")
                    else:
                        log.warning(
                            "[FEED RECOVERED] The engine refused to resume; a risk "
                            "breaker or kill switch is still active."
                        )
                else:
                    eng.trading_enabled = True
                    log.log("NOTIFY", "[FEED RECOVERED] Quoting resumed.")
            else:
                log.warning(f"[FEED RECOVERED] Quoting stays halted for another reason: {halt_reason}")
        ctx.feed_halt_active = False
    return feed_stale


async def await_ws_ready(ctx: RunContext) -> None:
    # Startup gate: enable quoting only once the WebSocket is actually up.
    if ctx.awaiting_ws_ready:
        if ctx.market_halt_done:
            ctx.awaiting_ws_ready = False
        else:
            try:
                ws_connected = bool(ctx.feed.is_ws_connected)
            except Exception:  # noqa: BLE001 - a liveness probe must not stop the loop
                ws_connected = False
            if ws_connected:
                slots = getattr(ctx, "slots", None)
                engines = (
                    [s.engine for s in slots if not s.draining and not s.market_halt_done]
                    if slots
                    else [ctx.engine]
                )
                now = time.time()
                for eng in engines:
                    eng.trading_enabled = True
                    refresh_liveness = getattr(eng, "refresh_book_liveness", None)
                    if callable(refresh_liveness):
                        refresh_liveness(now)
                    try:
                        await venue_call(ctx, eng.evaluate_quotes, now)
                    except Exception as exc:  # noqa: BLE001 - first quote eval failure retries on tick
                        log.error(f"Initial quote evaluation failed: {exc}")
                ctx.last_quote_eval = now
                ctx.awaiting_ws_ready = False
                log.info("[STARTUP] WebSocket connected; engine quoting enabled.")
