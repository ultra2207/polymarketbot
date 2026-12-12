"""Feed and market event ingestion."""

from __future__ import annotations

import math
import time
import uuid
from typing import Any

from polymarketbot.live.engine.markout import RealMoneyFillRecord
from polymarketbot.logs import get_logger

logger = get_logger("real_money_engine")


class FeedMixin:
    """L2 book, trade print and book-liveness ingestion."""

    def on_book_update(
        self,
        token_side: str,
        bids: list[Any],
        asks: list[Any],
        timestamp: float | None = None,
    ) -> None:
        """Process incoming L2 order book updates from LivePolymarketFeed."""
        ts = timestamp or time.time()
        tok = str(token_side).upper()

        def _get_price(lvl: Any) -> float:
            if hasattr(lvl, "price"):
                return float(lvl.price)
            if isinstance(lvl, dict):
                return float(lvl.get("price", 0.0) or 0.0)
            return float(lvl[0]) if isinstance(lvl, (list, tuple)) else 0.0

        def _get_size(lvl: Any) -> float | None:
            raw: Any = None
            if hasattr(lvl, "size"):
                raw = lvl.size
            elif isinstance(lvl, dict):
                raw = lvl.get("size")
            elif isinstance(lvl, (list, tuple)) and len(lvl) > 1:
                raw = lvl[1]
            if raw is None:
                return None
            try:
                value = float(raw)
            except (TypeError, ValueError):
                return None
            # A missing size must not become a fabricated depth: the queue
            # model would read it as shares resting in front of us.
            return value if math.isfinite(value) and value >= 0.0 else None

        if bids:
            self._best_bids[tok] = max(_get_price(b) for b in bids)
        if asks:
            self._best_asks[tok] = min(_get_price(a) for a in asks)
        self._book_ts[tok] = float(ts)

        # Raw depth feeds the unified risk engine's L3 queue reconstruction.
        # Normalise every level to ``(price, size)`` once; the engine and the
        # quote path both consume this shape.
        bids_depth = [
            (price, size)
            for price, size in ((_get_price(b), _get_size(b)) for b in bids)
            if size is not None
        ]
        asks_depth = [
            (price, size)
            for price, size in ((_get_price(a), _get_size(a)) for a in asks)
            if size is not None
        ]
        self._book_depth[tok] = (bids_depth, asks_depth)
        token_id = self.asset_id_yes if tok == "YES" else self.asset_id_no
        tape = getattr(self, "kyle_tape", None)
        if tape is not None:
            # The impact regression's mid is the observed touch; a one-sided
            # book stays out of it, exactly like a missing mid on the tape.
            tape.on_book(
                token_id,
                self._best_bids.get(tok),
                self._best_asks.get(tok),
                float(ts),
            )
        # Output tape for Kyle seeding: top-of-book on touch change only
        # (recorder queue never blocks; drops are counted there).
        _touch = (self._best_bids.get(tok), self._best_asks.get(tok))
        _tape_touch = getattr(self, "_tape_touch", None)
        if _tape_touch is None:
            self._tape_touch = _tape_touch = {}
        if _tape_touch.get(tok) != _touch:
            _tape_touch[tok] = _touch
            self._emit_event(
                "book_top",
                {
                    "token_id": str(token_id),
                    "condition_id": str(self.condition_id or ""),
                    "best_bid": _touch[0],
                    "best_ask": _touch[1],
                    "ts": float(ts),
                },
            )
        try:
            self.micro_risk.on_book(token_id, bids_depth, asks_depth, float(ts))
            self._risk_book_blind = False
        except Exception as e:  # noqa: BLE001 - risk telemetry must never block the book
            # First failure per outage at NOTIFY (console); repeats stay
            # DEBUG so a blind risk engine cannot flood the terminal.
            if not getattr(self, "_risk_book_blind", False):
                self._risk_book_blind = True
                logger.log("NOTIFY", f"Unified risk engine book update: {e}")
            else:
                logger.debug(f"Unified risk engine book update: {e}")

        # Price-jump detection uses external book mids (excluding our own
        # resting quotes so tightening a thin spread does not trip a cooldown).
        mid = self._external_mid_excluding_own_quotes(tok)
        if mid is not None:
            asset_id = self.asset_id_yes if tok == "YES" else self.asset_id_no
            try:
                # ``update_market_price`` logs the single jump-breaker event
                # when one fires; the cooldown itself needs no second line.
                self.risk_manager.update_market_price(
                    asset_id=asset_id,
                    condition_id=self.condition_id,
                    mid_price=mid,
                    timestamp=ts,
                )
            except Exception as e:  # noqa: BLE001 - telemetry must never block quoting
                logger.warning(f"Failed to record mid price for {asset_id}: {e}")

        # Circuit breaker / risk halt guard
        if self.risk_manager.portfolio_state.is_halted or self.risk_manager.portfolio_state.kill_switch_active:
            if self.active_quotes:
                self.cancel_all_quotes()
            return
        if self.market_closed or (
            not self.trading_enabled and not getattr(self, "drain_halt", False)
        ):
            return

        # Re-evaluate quotes. During a drain halt only the Tier-2 inventory
        # exit inside this call can act (``evaluate_quotes`` gates the maker
        # quoting on ``trading_enabled``), so a halted slot is never stranded
        # with inventory it can no longer cross.
        self.evaluate_quotes(timestamp=ts)

    def _external_mid_excluding_own_quotes(self, token_side: str) -> float | None:
        """Compute fresh mid excluding our direct and mirrored resting quotes."""
        tok = str(token_side).upper()
        partner = "NO" if tok == "YES" else "YES"
        if not self.has_fresh_book(tok):
            return None
        bids_depth, asks_depth = self._book_depth.get(tok, ([], []))
        active = getattr(self, "active_quotes", {}) or {}

        own_bids: list[tuple[float, float]] = []
        own_asks: list[tuple[float, float]] = []
        direct_bid = active.get(f"BUY_{tok}")
        if isinstance(direct_bid, dict) and direct_bid.get("price") is not None and direct_bid.get("size") is not None:
            own_bids.append((float(direct_bid["price"]), float(direct_bid["size"])))
        direct_ask = active.get(f"SELL_{tok}")
        if isinstance(direct_ask, dict) and direct_ask.get("price") is not None and direct_ask.get("size") is not None:
            own_asks.append((float(direct_ask["price"]), float(direct_ask["size"])))
        # Polymarket's binary CLOB mirrors BUY on the complementary token as a SELL at (1 - price).
        partner_bid = active.get(f"BUY_{partner}")
        if isinstance(partner_bid, dict) and partner_bid.get("price") is not None and partner_bid.get("size") is not None:
            mirrored_ask_px = 1.0 - float(partner_bid["price"])
            if 0.0 < mirrored_ask_px < 1.0:
                own_asks.append((mirrored_ask_px, float(partner_bid["size"])))

        min_qual_size = max(0.0, float(getattr(self, "rewards_min_size", 0.0) or 0.0))

        def _ext_best(
            levels: list[tuple[float, float]],
            own_orders: list[tuple[float, float]],
            fallback: float | None,
            *,
            is_bid: bool,
        ) -> float | None:
            if not levels:
                return None if own_orders else fallback
            rem_orders = [[px, sz] for px, sz in own_orders if sz > 0.0]
            kept: list[tuple[float, float]] = []
            for px, sz in levels:
                rem = float(sz)
                px_f = float(px)
                for pair in rem_orders:
                    if pair[1] > 1e-9 and abs(px_f - pair[0]) <= 1e-6:
                        used = min(rem, pair[1])
                        rem -= used
                        pair[1] -= used
                if rem > 1e-6:
                    kept.append((px_f, rem))
            if not kept:
                return None
            ordered = sorted(kept, key=lambda item: item[0], reverse=is_bid)
            if min_qual_size > 0.0:
                cum = 0.0
                for px_f, rem in ordered:
                    cum += rem
                    if cum >= min_qual_size - 1e-9:
                        return px_f
            return ordered[0][0]

        ext_bid = _ext_best(bids_depth, own_bids, self._best_bids.get(tok), is_bid=True)
        ext_ask = _ext_best(asks_depth, own_asks, self._best_asks.get(tok), is_bid=False)
        if ext_bid is None or ext_ask is None:
            return None
        if not (0.0 < ext_bid < 1.0 and 0.0 < ext_ask < 1.0 and ext_bid <= ext_ask):
            return None
        mid = (ext_bid + ext_ask) / 2.0
        return mid if 0.0 < mid < 1.0 else None

    def refresh_book_liveness(self, timestamp: float | None = None) -> None:
        """Mark known books current while the feed connection is alive.

        The CLOB stream sends a book only when it changes, so a quiet market can
        go many minutes without a frame while its snapshot is still the current
        book. Staleness therefore tracks feed liveness, not frame recency; a book
        that has never been received stays stale.
        """
        ts = float(timestamp or time.time())
        for tok in ("YES", "NO"):
            if (
                tok in self._best_bids
                and tok in self._best_asks
                and self._best_bids[tok] > 0.0
                and self._best_asks[tok] > 0.0
            ):
                self._book_ts[tok] = ts

    def on_trade_update(
        self,
        token_side: str,
        trade_price: float,
        trade_size: float,
        trade_side: str,
        timestamp: float | None = None,
    ) -> None:
        """Process a public trade print. Live fills are reconciled from the CLOB, not inferred here."""
        ts = timestamp or time.time()
        tok = str(token_side).upper()
        self.risk_manager.record_heartbeat(ts)

        # Public prints advance the L3 queue reconstruction in every mode: in
        # live mode they are the only evidence of how much of the queue ahead of
        # us has traded, and they never fill our resting orders themselves.
        token_id = self.asset_id_yes if tok == "YES" else self.asset_id_no
        tape = getattr(self, "kyle_tape", None)
        if tape is not None:
            # Signed notional of the public print: ``trade_side`` is the taker's
            # side, so BUY lifts the offer (+) and SELL hits the bid (-).
            tape.on_trade(token_id, trade_price, trade_size, trade_side, float(ts))
        # Output tape: every public print, for Kyle seeding at next deploy.
        self._emit_event(
            "market_trade",
            {
                "token_id": str(token_id),
                "condition_id": str(self.condition_id or ""),
                "price": float(trade_price),
                "size": float(trade_size),
                "side": str(trade_side).upper(),
                "ts": float(ts),
            },
        )
        try:
            self.micro_risk.on_trade(
                token_id,
                float(trade_price),
                float(trade_size),
                str(trade_side).upper(),
                float(ts),
            )
            self._risk_trade_blind = False
        except Exception as e:  # noqa: BLE001 - risk telemetry must never block trades
            # First failure per outage at NOTIFY (console); repeats stay
            # DEBUG so a blind risk engine cannot flood the terminal.
            if not getattr(self, "_risk_trade_blind", False):
                self._risk_trade_blind = True
                logger.log("NOTIFY", f"Unified risk engine trade update: {e}")
            else:
                logger.debug(f"Unified risk engine trade update: {e}")

        if not self.dry_run:
            # Public prints between third parties do not fill our resting orders.
            return
        if not self.trading_enabled or self.market_closed:
            return

        # DRY-RUN / SIMULATED MODE ONLY: match public prints against mock quotes.
        taker_side = str(trade_side).upper()
        for qid, qdata in list(self.active_quotes.items()):
            if qdata.get("token_side") != tok:
                continue
            side = str(qdata.get("side", "")).upper()
            quote_price = float(qdata.get("price", 0.0) or 0.0)
            quote_size = float(qdata.get("size", 0.0) or 0.0)
            matched = float(qdata.get("size_matched", 0.0) or 0.0)
            remaining = quote_size - matched
            if remaining <= 1e-9:
                self._discard_dry_run_quote(qid)
                continue

            crossed = (
                side == "BUY"
                and taker_side == "SELL"
                and trade_price <= quote_price
            ) or (
                side == "SELL"
                and taker_side == "BUY"
                and trade_price >= quote_price
            )
            if not crossed:
                continue

            fill_size = min(remaining, float(trade_size))
            if fill_size <= 1e-9:
                continue
            rebate = self._maker_rebate(fill_size, quote_price)
            fill_rec = RealMoneyFillRecord(
                fill_id=str(uuid.uuid4())[:8],
                timestamp=ts,
                condition_id=self.condition_id,
                token_side=tok,
                side=side,
                fill_price=quote_price,
                fill_size=fill_size,
                is_maker=True,
                order_id=qdata.get("order_id", ""),
                notes="Simulated maker fill matched against market trade (Dry-Run)",
                maker_rebate_usd=rebate,
            )
            self.fills_history.append(fill_rec)
            self._apply_fill(
                tok, side, fill_size, quote_price, ts=ts, is_taker=False, maker_rebate_usd=rebate
            )
            qdata["size_matched"] = matched + fill_size
            if quote_size - qdata["size_matched"] <= 1e-9:
                self._discard_dry_run_quote(qid)
            self.evaluate_quotes(timestamp=ts)
            self.flush_ledger()

    def _discard_dry_run_quote(self, qid: str) -> None:
        """Remove a fully simulated quote and its mock CLOB order."""
        qdata = self.active_quotes.pop(qid, None)
        if not qdata:
            return
        self._release_reserved_cash(qdata)
        order_id = str(qdata.get("order_id", "") or "")
        if order_id:
            self.clob_client.cancel_order(order_id)
