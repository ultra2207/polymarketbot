"""WebSocket lifecycle: subscriptions, reconnect backoff, REST fallback."""

from __future__ import annotations

import asyncio
import json
import random
import time

import websockets
from websockets.exceptions import ConnectionClosedOK, WebSocketException

from polymarketbot.logs import get_logger

logger = get_logger("trading.feed")

# CLOB public rate budget: 1,500 ``GET /book`` calls per 10 s window per IP
# (docs/polymarket-mechanics.md, "Rate limits (per IP, 10 s windows)").  The
# fallback sweep paces launches at that documented rate instead of sleeping
# 0.1 s per token, which made a 200-token sweep cost >= 20 s of pacing alone on
# top of ~60 s of serial round trips.
CLOB_BOOK_REQUESTS_PER_WINDOW = 1_500
CLOB_RATE_WINDOW_S = 10.0
BOOK_REQUESTS_PER_SECOND = CLOB_BOOK_REQUESTS_PER_WINDOW / CLOB_RATE_WINDOW_S
FALLBACK_LAUNCH_INTERVAL_S = 1.0 / BOOK_REQUESTS_PER_SECOND

# In-flight ceiling for the sweep, derived from the same budget: saturating
# 150 req/s at the measured CLOB p50 (183.71 ms) needs 27.6 concurrent reads,
# so 32 covers a slower tail.  The launch pacing, not the semaphore, is what
# keeps the sweep inside the rate budget.
FALLBACK_MAX_INFLIGHT = 32


class _ConnectionMixin:
    """The socket worker, its heartbeat and the REST fallback poller."""

    # -------------------------------------------------------------------------
    # WebSocket Message Handling
    # -------------------------------------------------------------------------
    async def _send_subscription(self, token_ids: list[str]) -> None:
        """Send subscription payload over active WebSocket."""
        if not self._active_ws or not token_ids:
            return
        # The venue rejects any unknown field on the market channel with
        # 1008 (policy violation), which produced a reconnect storm: send the
        # documented frame only.
        payload = {
            "assets_ids": token_ids,
            "type": "market",
            # Documented market-channel flag, and the only observed switch that
            # delivers `last_trade_price`: with it absent the socket receives
            # books and price changes but ~4 prints/hour instead of ~1,000.
            # It is not the source of the 1008s (they persist without it).
            "custom_feature_enabled": True,
        }
        try:
            await self._active_ws.send(json.dumps(payload))
            logger.debug(f"Sent WebSocket subscription for {len(token_ids)} token(s).")
        except (OSError, WebSocketException) as exc:
            logger.warning(f"Failed to send WS subscription payload: {exc}")

    # -------------------------------------------------------------------------
    # Resilient WebSocket Worker with Backoff
    # -------------------------------------------------------------------------
    async def _ws_loop(self) -> None:
        """Long-running WebSocket loop featuring automatic reconnection and exponential backoff."""
        reconnect_delay = self.initial_reconnect_delay

        while self._running:
            try:
                logger.info(f"Connecting to Polymarket CLOB WebSocket: {self.ws_url}")
                async with websockets.connect(
                    self.ws_url,
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=5,
                ) as ws:
                    self._active_ws = ws
                    self._ws_connected = True
                    self._last_ws_message_time = time.time()
                    # No data has arrived on this connection yet: keep the REST
                    # fallback engaged until the first parsed frame re-seeds it.
                    self._last_ws_data_time = 0.0
                    # Deltas received after a gap cannot be applied to depth that
                    # accumulated before it. Drop the books and let the exchange's
                    # first `book` frame re-seed them.
                    self._clear_books()
                    logger.info("Polymarket CLOB WebSocket connected successfully.")

                    # Subscribe to all current tokens
                    if self._subscribed_tokens:
                        await self._send_subscription(list(self._subscribed_tokens))

                    # Start application-level heartbeat task (Polymarket requires text frame "PING" every 10s)
                    async def _heartbeat_worker() -> None:
                        while self._running and self._ws_connected and self._active_ws is ws:
                            await asyncio.sleep(8.0)
                            try:
                                await ws.send("PING")
                            except (OSError, WebSocketException):
                                break

                    hb_task = asyncio.create_task(_heartbeat_worker(), name="CLOB-WS-Heartbeat")

                    try:
                        while self._running:
                            try:
                                msg = await asyncio.wait_for(ws.recv(), timeout=20.0)
                                try:
                                    await self._process_ws_payload(msg)
                                except Exception as _proc_exc:  # noqa: BLE001 - one bad frame must not kill the socket
                                    logger.warning(
                                        f"CLOB WebSocket frame dropped (processing failed: {_proc_exc}); connection kept"
                                    )
                                    continue
                                # Reset the backoff only when the venue actually
                                # delivers a frame, never on a bare connect: a
                                # rejected subscription must back off instead of
                                # reconnecting every ~1.2 s.
                                reconnect_delay = self.initial_reconnect_delay
                            except TimeoutError:
                                # Re-verify connection with explicit ping
                                try:
                                    await ws.send("PING")
                                except (OSError, WebSocketException):
                                    break
                    finally:
                        hb_task.cancel()

            except asyncio.CancelledError:
                break
            except ConnectionClosedOK:
                # Clean venue-initiated close (1000) — measured 2026-12-13 as
                # the supervisor restart closing the feed. Not an error; same
                # backoff as a drop, but logged at INFO without the WARNING.
                self._ws_connected = False
                self._active_ws = None
                jitter = random.uniform(0.1, 0.5)
                wait_time = min(reconnect_delay + jitter, self.max_reconnect_delay)
                logger.info(
                    f"CLOB WebSocket closed cleanly by venue. Reconnecting in {wait_time:.1f}s (REST fallback active)..."
                )
                reconnect_delay = min(reconnect_delay * self.backoff_factor, self.max_reconnect_delay)
                try:
                    await asyncio.sleep(wait_time)
                except asyncio.CancelledError:
                    break
            except Exception as exc:  # noqa: BLE001 - reconnect loop: any failure must not stop the feed
                self._ws_connected = False
                self._active_ws = None
                jitter = random.uniform(0.1, 0.5)
                wait_time = min(reconnect_delay + jitter, self.max_reconnect_delay)
                logger.warning(
                    f"CLOB WebSocket connection dropped ({exc}). Reconnecting in {wait_time:.1f}s (REST fallback active)..."
                )
                reconnect_delay = min(reconnect_delay * self.backoff_factor, self.max_reconnect_delay)
                try:
                    await asyncio.sleep(wait_time)
                except asyncio.CancelledError:
                    break
            finally:
                self._ws_connected = False
                self._active_ws = None

    # -------------------------------------------------------------------------
    # REST Fallback Polling Worker
    # -------------------------------------------------------------------------
    async def _fallback_poll_loop(self) -> None:
        """Periodic background task that polls REST snapshots when WebSocket drops."""
        while self._running:
            try:
                await asyncio.sleep(self.fallback_poll_interval)
                if not self._running:
                    break

                # A socket that only answers PONGs is not delivering books, so
                # liveness is measured from the last parsed data frame.
                ws_healthy = self._ws_connected and (
                    time.time() - self._last_ws_data_time < 30.0
                )
                desynced = list(getattr(self, "_desync_assets", ()))
                if ws_healthy and not desynced:
                    continue

                # Re-seed the books a dropped delta left incomplete, and poll
                # everything when the socket is not delivering data at all.
                tokens_to_poll = desynced if ws_healthy else list(self._subscribed_tokens)
                if not tokens_to_poll:
                    continue
                await self._sweep_books(tokens_to_poll, resync_only=ws_healthy)

            except asyncio.CancelledError:
                break
            except Exception as exc:  # noqa: BLE001 - fallback poller: any failure must not stop the feed
                logger.error(f"Error in REST fallback polling loop: {exc}")
                await asyncio.sleep(self.fallback_poll_interval)

    async def _sweep_books(self, tokens: list[str], *, resync_only: bool) -> int:
        """Fetch every token's book concurrently, bounded by the /book rate budget.

        Returns the number of books dispatched.  Launches are paced at the
        documented budget and at most ``FALLBACK_MAX_INFLIGHT`` requests are in
        flight, so a full 200-token sweep completes in a few seconds instead of
        the minutes a serial ``await fetch_book`` + 0.1 s sleep per token took.
        """
        sem = asyncio.Semaphore(FALLBACK_MAX_INFLIGHT)
        dispatched = 0
        failures = 0
        started = time.monotonic()

        async def _poll(tok: str) -> None:
            nonlocal dispatched, failures
            async with sem:
                if not self._running:
                    return
                try:
                    snapshot = await self.fetch_book(tok)
                except Exception as exc:  # noqa: BLE001 - one token must not abort the sweep
                    failures += 1
                    logger.debug(f"REST fallback fetch failed for {tok[:12]}: {exc}")
                    return
            if snapshot:
                await self._dispatch_book(snapshot)
                if resync_only:
                    self._desync_assets.discard(tok)
                dispatched += 1
            else:
                failures += 1

        tasks: list[asyncio.Task[None]] = []
        loop = asyncio.get_running_loop()
        # Absolute launch schedule: a per-launch relative sleep accumulates the
        # platform timer granularity (~15.6 ms on Windows) and would pace far
        # below the venue budget; this sleeps only while ahead of schedule.
        next_launch = loop.time()
        try:
            for tok in tokens:
                if not self._running:
                    break
                tasks.append(asyncio.create_task(_poll(tok)))
                next_launch += FALLBACK_LAUNCH_INTERVAL_S
                delay = next_launch - loop.time()
                if delay > 0.0:
                    # Courteous pacing at the venue's own /book budget: 150 req/s.
                    await asyncio.sleep(delay)
        except asyncio.CancelledError:
            for pending in tasks:
                pending.cancel()
            raise
        if tasks:
            await asyncio.gather(*tasks)
        elapsed = time.monotonic() - started
        if not resync_only:
            logger.debug(
                f"REST fallback swept {len(tokens)} token(s) in {elapsed:.1f}s "
                f"({dispatched} book(s), {failures} failed)."
            )
        elif failures:
            logger.debug(f"REST fallback resync: {failures}/{len(tokens)} token(s) failed.")
        return dispatched
