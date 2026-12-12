"""Exchange order-field parsing and open-order reconciliation."""

from __future__ import annotations

import time
import uuid
from datetime import datetime
from typing import Any

from polymarketbot.live.engine.markout import RealMoneyFillRecord
from polymarketbot.logs import get_logger
from polymarketbot.strategy.venue.clob import ClobAPIError

logger = get_logger("real_money_engine")

# Venue statuses that mean the order will never trade again.
_CANCEL_STATUSES = frozenset({"CANCELED", "CANCELLED", "CANCELED_MARKET_RESOLVED"})
_TERMINAL_STATUSES = _CANCEL_STATUSES | {"MATCHED", "INVALID"}

# Placement outcomes that do not prove the order was never accepted. A timed
# out POST (status_code 0) or a 5xx may have landed; treating either as a clean
# failure is what orphaned orders and then duplicated them.
UNKNOWN_PLACEMENT_STATUSES = frozenset({"NETWORK_ERROR"})


class OrderSyncMixin:
    """Reconcile resting orders strictly against exchange facts."""

    @staticmethod
    def _order_id_of(ord_info: Any) -> str:
        if not isinstance(ord_info, dict):
            return ""
        return str(
            ord_info.get("id")
            or ord_info.get("orderID")
            or ord_info.get("order_id")
            or ""
        )

    def _order_matches_market(self, ord_info: Any) -> bool:
        if not isinstance(ord_info, dict):
            return False
        market = ord_info.get("market")
        return not market or str(market) == self.condition_id

    @staticmethod
    def _order_matched_size(ord_info: Any) -> float | None:
        """Matched size from the order record, or ``None`` when it is unreadable.

        ``None`` is not zero: an unparseable or absent field used to become 0.0,
        which made the fill delta ``max(0, 0 - already)`` — the fill vanished,
        and a terminal status then dropped the order from tracking.
        """
        if not isinstance(ord_info, dict):
            return None
        for key in ("size_matched", "sizeMatched", "matched_size"):
            value = ord_info.get(key)
            if value not in (None, ""):
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return None
        return None

    @staticmethod
    def _order_original_size(ord_info: Any) -> float | None:
        """Original order size, or ``None`` when the record does not carry one."""
        if not isinstance(ord_info, dict):
            return None
        for key in ("original_size", "originalSize", "size", "original_amount"):
            value = ord_info.get(key)
            if value not in (None, ""):
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return None
        return None

    @staticmethod
    def _order_price(ord_info: Any) -> float | None:
        if not isinstance(ord_info, dict):
            return None
        for key in ("price", "avg_price"):
            value = ord_info.get(key)
            if value not in (None, ""):
                try:
                    parsed = float(value)
                except (TypeError, ValueError):
                    return None
                return parsed if 0.0 < parsed < 1.0 else None
        return None

    @staticmethod
    def _order_status(ord_info: Any) -> str:
        if not isinstance(ord_info, dict):
            return ""
        return str(ord_info.get("status", "") or "").upper()

    def _order_is_cancelled(self, ord_info: Any) -> bool:
        """True when the venue record states this order was cancelled."""
        return self._order_status(ord_info) in _CANCEL_STATUSES

    # ------------------------------------------------------------------
    # Unconfirmed placements: a POST whose response never arrived
    # ------------------------------------------------------------------
    def _pending_orders(self) -> dict[str, dict[str, Any]]:
        """Orders submitted with an unknown outcome, keyed by client order id.

        In memory on purpose: a restart cancels every order the venue still
        lists (``reconcile_startup``) before any quoting resumes, so a pending
        record cannot outlive the order it describes in a way that matters.
        """
        pending = getattr(self, "pending_orders", None)
        if pending is None:
            pending = {}
            self.pending_orders = pending
        return pending

    @staticmethod
    def _order_asset_id(ord_info: Any) -> str:
        if not isinstance(ord_info, dict):
            return ""
        for key in ("asset_id", "assetId", "token_id", "tokenId"):
            value = ord_info.get(key)
            if value not in (None, ""):
                return str(value)
        return ""

    @staticmethod
    def _order_side(ord_info: Any) -> str:
        if not isinstance(ord_info, dict):
            return ""
        return str(ord_info.get("side", "") or "").upper()

    @staticmethod
    def _epoch_of(value: Any) -> float | None:
        """Epoch seconds of a venue timestamp (numeric, ms, or ISO-8601), else None."""
        if value in (None, ""):
            return None
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = float(value)
        else:
            text = str(value).strip()
            try:
                number = float(text)
            except ValueError:
                try:
                    number = datetime.fromisoformat(
                        text.replace("Z", "+00:00")
                    ).timestamp()
                except ValueError:
                    return None
        # CLOB reports epoch milliseconds in several payloads.
        if number > 1e11:
            number /= 1000.0
        return number

    def _track_unknown_placement(
        self,
        *,
        qid: str,
        token_id: str,
        token_side: str,
        side: str,
        price: float,
        size: float,
        ts: float,
        status: str,
        detail: str,
    ) -> str:
        """Record a placement whose outcome is unknown and reserve its collateral.

        The venue may be resting this order. Tracking it under a client order
        id blocks a re-place of the same quote, lets every later sync adopt the
        order (or book its fill) once it can be identified at the venue, and
        keeps the reserved cash out of the free balance in the meantime.
        """
        rtt_fn = getattr(self, "_venue_rtt_s", None)
        try:
            rtt_s = float(rtt_fn() or 0.0) if callable(rtt_fn) else 0.0
        except (TypeError, ValueError):
            rtt_s = 0.0
        coid = f"coid-{uuid.uuid4().hex[:16]}"
        lands_at = float(ts) + max(0.0, rtt_s)
        self._pending_orders()[coid] = {
            "client_order_id": coid,
            "quote_id": str(qid),
            "order_id": "",
            "market": self.condition_id,
            "token_id": str(token_id),
            "token_side": str(token_side).upper(),
            "side": str(side).upper(),
            "price": float(price),
            "size": float(size),
            "size_matched": 0.0,
            "submitted_ts": float(ts),
            "lands_at": lands_at,
            "status": "UNKNOWN",
            "is_taker": False,
            "is_dry_run": False,
        }
        if str(side).upper() == "BUY":
            self._reserve_cash_for_buy(float(size), float(price))
        logger.error(
            f"Placement outcome unknown ({status}): {qid} {side} {size:.2f} @ "
            f"${price:.4f} is tracked as {coid} until the venue can be read; "
            f"no re-place of {qid} until then. {detail}"
        )
        emit = getattr(self, "_emit_event", None)
        if callable(emit):
            emit(
                "order_unknown",
                {
                    "client_order_id": coid,
                    "quote_id": str(qid),
                    "asset_id": str(token_id),
                    "side": str(side).upper(),
                    "price": float(price),
                    "size": float(size),
                    "status": str(status),
                },
            )
        return coid

    def _pending_intent_matches(self, pending: dict[str, Any], ord_info: Any) -> bool:
        """True when an open-order record describes the order that never answered."""
        if not isinstance(ord_info, dict):
            return False
        if self._order_asset_id(ord_info) != str(pending.get("token_id", "")):
            return False
        if self._order_side(ord_info) != str(pending.get("side", "")).upper():
            return False
        price = self._order_price(ord_info)
        if price is None or abs(price - float(pending.get("price", 0.0))) > 1e-9:
            return False
        original = self._order_original_size(ord_info)
        if original is None or abs(original - float(pending.get("size", 0.0))) > 1e-9:
            return False
        return True

    def _market_trades(self) -> list[dict[str, Any]] | None:
        """This account's trades in the market, or ``None`` when unreadable."""
        fetch = getattr(self.clob_client, "get_trades", None)
        if not callable(fetch):
            return None
        try:
            trades = fetch(market=self.condition_id)
        except ClobAPIError as e:
            logger.warning(f"Trade history read failed during order resolution: {e}")
            return None
        if not isinstance(trades, list):
            return None
        return [t for t in trades if isinstance(t, dict)]

    def _venue_lists_open_order(self, order_id: str) -> bool | None:
        """Whether the per-market open-order listing contains ``order_id``.

        ``None`` when the listing is unreadable — unknown is never treated
        as absent. This is the authoritative open check the get_order
        search is not: a just-placed order can be missing from the search
        for seconds while the listing already carries it (2026-12-12 live:
        two orders resolved "venue-cancelled" 1-2s after placement were
        still live at shutdown and needed manual cancel).
        """
        fetch = getattr(self.clob_client, "get_open_orders", None)
        if not callable(fetch):
            return None
        try:
            open_orders = fetch(market=self.condition_id)
        except ClobAPIError as e:
            logger.warning(f"Open-order read failed during order resolution: {e}")
            return None
        if not isinstance(open_orders, list):
            return None
        return any(self._order_id_of(o) == order_id for o in open_orders)

    def _book_pending_trade_fills(
        self,
        coid: str,
        pending: dict[str, Any],
        trades: list[dict[str, Any]] | None,
        claimed: set[str],
        ts: float,
    ) -> tuple[RealMoneyFillRecord | None, bool]:
        """Book a fill the venue reports for an unconfirmed order.

        Returns ``(fill_record_or_None, fully_filled)``. Only maker orders in
        the trade's ``maker_orders`` list whose price equals the submitted
        intent, and whose id this engine does not already track, are claimed:
        a trade is the venue's own proof that the order existed.
        """
        if trades is None:
            return None, False
        submitted = float(pending.get("submitted_ts", 0.0))
        intent_price = float(pending.get("price", 0.0))
        intent_size = float(pending.get("size", 0.0))
        known_id = str(pending.get("order_id", "") or "")
        # One order can fill across several prints: sum this order's matched
        # amount per maker order id rather than taking the largest single print.
        totals: dict[str, float] = {}
        for trade in trades:
            matched_at = self._epoch_of(
                trade.get("match_time") or trade.get("matchTime") or trade.get("timestamp")
            )
            if matched_at is None or matched_at + 1e-9 < submitted:
                continue
            trade_asset = self._order_asset_id(trade)
            if trade_asset and trade_asset != str(pending.get("token_id", "")):
                continue
            makers = trade.get("maker_orders") or trade.get("makerOrders") or []
            if not isinstance(makers, list):
                continue
            for maker in makers:
                if not isinstance(maker, dict):
                    continue
                order_id = str(
                    maker.get("order_id")
                    or maker.get("orderID")
                    or maker.get("orderId")
                    or ""
                )
                if not order_id:
                    continue
                if known_id:
                    if order_id != known_id:
                        continue
                elif order_id in claimed:
                    continue
                try:
                    price = float(maker.get("price"))
                    amount = float(
                        maker.get("matched_amount")
                        or maker.get("matchedAmount")
                        or maker.get("size")
                        or 0.0
                    )
                except (TypeError, ValueError):
                    continue
                if abs(price - intent_price) > 1e-9 or amount <= 0.0:
                    continue
                totals[order_id] = totals.get(order_id, 0.0) + amount
        candidates = {
            order_id: total
            for order_id, total in totals.items()
            if total <= intent_size + 1e-9
        }
        if known_id:
            order_id = known_id if known_id in candidates else ""
        else:
            order_id = max(candidates, key=candidates.get) if candidates else ""
        if not order_id:
            return None, False
        cumulative = candidates[order_id]
        if not known_id:
            pending["order_id"] = order_id
            claimed.add(order_id)
        already = float(pending.get("size_matched", 0.0) or 0.0)
        delta = min(cumulative - already, intent_size - already)
        fill_record: RealMoneyFillRecord | None = None
        if delta > 1e-9:
            fill_record = self._book_exchange_fill(
                pending,
                str(pending.get("token_side", "")).upper(),
                str(pending.get("side", "")).upper(),
                delta,
                intent_price,
                False,
                ts,
                "unconfirmed placement filled at the venue",
            )
            pending["size_matched"] = already + delta
        fully_filled = float(pending.get("size_matched", 0.0)) >= intent_size - 1e-9
        logger.info(
            f"Unconfirmed order {pending.get('client_order_id', coid)} resolved at the "
            f"venue as {order_id}: {pending.get('size_matched', 0.0):.2f}/"
            f"{intent_size:.2f} shares matched"
        )
        return fill_record, fully_filled

    def _adopt_pending_order(
        self,
        coid: str,
        pending: dict[str, Any],
        ord_info: dict[str, Any],
        ts: float,
    ) -> RealMoneyFillRecord | None:
        """Promote an unconfirmed placement to a tracked quote (or cancel a duplicate)."""
        order_id = self._order_id_of(ord_info)
        qid = str(pending.get("quote_id", "") or "")
        pending_map = self._pending_orders()
        if not order_id or not qid:
            return None
        existing = self.active_quotes.get(qid)
        if existing and str(existing.get("order_id", "") or "") not in ("", order_id):
            # A different order already occupies this quote: the unconfirmed
            # POST produced a duplicate. Cancel the orphan, keep the tracked one.
            logger.warning(
                f"Unconfirmed placement {coid} appeared as duplicate order {order_id} "
                f"for {qid}; cancelling the orphan and keeping "
                f"{existing.get('order_id')}"
            )
            try:
                if self.clob_client.cancel_order(order_id):
                    self._mark_order_cancel_acked(order_id)
            except ClobAPIError as e:
                logger.warning(f"Cancel of duplicate orphan {order_id} failed: {e}")
            self._release_reserved_cash(pending)
            pending_map.pop(coid, None)
            return None
        pending["order_id"] = order_id
        pending["status"] = "LIVE"
        fill_record, _unreadable, terminal = self._reconcile_order_from_record(
            pending, ord_info, ts, "unconfirmed placement identified at the venue"
        )
        pending_map.pop(coid, None)
        self.active_quotes[qid] = {
            "quote_id": qid,
            "order_id": order_id,
            "market": self.condition_id,
            "token_side": str(pending.get("token_side", "")).upper(),
            "side": str(pending.get("side", "")).upper(),
            "price": float(pending.get("price", 0.0)),
            "size": float(pending.get("size", 0.0)),
            "size_matched": float(pending.get("size_matched", 0.0) or 0.0),
            "queue_ahead": 0.0,
            "score": 0.0,
            "v_queue": 0.0,
            "timestamp": float(pending.get("submitted_ts", ts)),
            "status": "LIVE",
            "is_dry_run": False,
            "is_taker": False,
        }
        logger.info(
            f"Unconfirmed placement {coid} adopted as order {order_id} for {qid} "
            f"({self.active_quotes[qid]['size_matched']:.2f}/"
            f"{float(pending.get('size', 0.0)):.2f} shares matched)"
        )
        if terminal:
            self._release_reserved_cash(pending)
            self.mark_quote_row(
                qid,
                "FILLED"
                if float(pending.get("size_matched", 0.0))
                >= float(pending.get("size", 0.0)) - 1e-9
                else "CLOSED",
            )
            self.active_quotes.pop(qid, None)
            self._note_tracked_order_resolved()
        else:
            persist = getattr(self, "_persist_quote_row", None)
            if callable(persist):
                persist(qid, float(pending.get("submitted_ts", ts)))
        return fill_record

    def _resolve_pending_orders(
        self,
        ts: float,
        open_orders: list[dict[str, Any]] | None = None,
    ) -> list[RealMoneyFillRecord]:
        """Reconcile every unconfirmed placement against venue facts.

        A pending order is resolved by identifying it in the open-order list
        (adopt it), by finding its fill in this account's trade history (book
        it), or — only after its measured flight has elapsed and both venue
        reads show nothing — by concluding the POST never landed. Any failed
        or incomplete venue read leaves it pending: fail closed.
        """
        pending_map = self._pending_orders()
        if not pending_map:
            return []
        if open_orders is None:
            try:
                open_orders = self.clob_client.get_open_orders(
                    market=self.condition_id
                )
            except ClobAPIError as e:
                logger.warning(f"Unconfirmed-order reconciliation skipped: {e}")
                return []
        trades: list[dict[str, Any]] | None = None
        trades_read = False
        open_by_id = {
            self._order_id_of(ord_info): ord_info
            for ord_info in open_orders
            if self._order_id_of(ord_info)
        }
        claimed = {
            str(q.get("order_id", "") or "")
            for q in self.active_quotes.values()
            if q.get("order_id")
        }
        claimed |= {
            str(p.get("order_id", "") or "")
            for p in pending_map.values()
            if p.get("order_id")
        }
        fills: list[RealMoneyFillRecord] = []
        for coid, pending in list(pending_map.items()):
            match = None
            known_id = str(pending.get("order_id", "") or "")
            if known_id:
                match = open_by_id.get(known_id)
            else:
                match = next(
                    (
                        ord_info
                        for ord_info in open_orders
                        if self._order_id_of(ord_info)
                        and self._order_id_of(ord_info) not in claimed
                        and self._order_matches_market(ord_info)
                        and self._pending_intent_matches(pending, ord_info)
                    ),
                    None,
                )
            if match is not None:
                claimed.add(self._order_id_of(match))
                record = self._adopt_pending_order(coid, pending, match, ts)
                if record is not None:
                    fills.append(record)
                continue
            if not trades_read:
                trades = self._market_trades()
                trades_read = True
            record, fully_filled = self._book_pending_trade_fills(
                coid, pending, trades, claimed, ts
            )
            if record is not None:
                fills.append(record)
            if fully_filled and pending.get("order_id"):
                self._release_reserved_cash(pending)
                pending_map.pop(coid, None)
                emit = getattr(self, "_emit_event", None)
                if callable(emit):
                    emit(
                        "order_unknown_resolved",
                        {
                            "client_order_id": coid,
                            "order_id": pending.get("order_id"),
                            "outcome": "FILLED",
                        },
                    )
                continue
            if (
                pending.get("order_id")
                or trades is None
                or ts < float(pending.get("lands_at", ts))
            ):
                continue
            # The flight elapsed and both the open list and the trade history
            # are readable and empty for this intent: the POST never landed.
            self._release_reserved_cash(pending)
            pending_map.pop(coid, None)
            logger.warning(
                f"Unconfirmed placement {coid} for {pending.get('quote_id')} never "
                "appeared in the open-order list or the trade history after its "
                "measured flight; releasing it as not placed"
            )
            emit = getattr(self, "_emit_event", None)
            if callable(emit):
                emit(
                    "order_unknown_resolved",
                    {
                        "client_order_id": coid,
                        "order_id": "",
                        "outcome": "NOT_PLACED",
                    },
                )
        return fills

    def _mark_order_cancel_acked(self, order_id: str) -> None:
        """Remember that the venue acknowledged cancelling ``order_id``.

        A cancelled order can leave the open list while ``get_order`` no longer
        returns a record (a misbehaving or in-memory venue). Without this mark
        the next sync cannot tell that disappearance from an unexplained
        orphan and logs a false CRITICAL.
        """
        oid = str(order_id or "")
        if not oid:
            return
        acked = getattr(self, "_cancel_acked_order_ids", None)
        if acked is None:
            acked = set()
            self._cancel_acked_order_ids = acked
        acked.add(oid)

    def _order_cancel_acked(self, order_id: str) -> bool:
        oid = str(order_id or "")
        return bool(oid) and oid in getattr(self, "_cancel_acked_order_ids", ())

    def _cancel_recorded(self, qdata: dict[str, Any]) -> bool:
        """True when this quote carries a local cancellation acknowledgement/request."""
        order_id = str(qdata.get("order_id", "") or "")
        if self._order_cancel_acked(order_id):
            return True
        if qdata.get("cancel_acked") or qdata.get("cancel_requested"):
            return True
        # ``CANCELLING`` is set when the venue did not confirm a cancel; the
        # order leaving the open list without a record confirms it is gone.
        return str(qdata.get("status", "") or "").upper() == "CANCELLING"

    def _note_tracked_order_resolved(self) -> None:
        """Flag the loop when the last tracked quote resolves mid-drain.

        Finalize retries otherwise wait for the next cadence pass after
        the venue record catches up (2026-12-12 live: 54s dead wait with
        the slot already tracked-empty and flat). Consumed once by the
        loop gate (``pop_drain_finalize_kick``); gated on drain state so
        ordinary fills on a quoting engine never trigger rescans.
        """
        if not self.active_quotes and (
            bool(getattr(self, "_rotation_pending", False))
            or bool(getattr(self, "drain_halt", False))
        ):
            self._drain_finalize_kick = True

    def pop_drain_finalize_kick(self) -> bool:
        kicked = bool(getattr(self, "_drain_finalize_kick", False))
        self._drain_finalize_kick = False
        return kicked

    def _drop_cancelled_order(
        self,
        qid: str,
        qdata: dict[str, Any],
        order_id: str,
        reason: str,
        *,
        booked_fill: bool = False,
    ) -> None:
        """Remove a cancelled order from tracking without inferring a fill."""
        self._release_reserved_cash(qdata)
        self.mark_quote_row(qid, "CANCELLED")
        self.active_quotes.pop(qid, None)
        self._note_tracked_order_resolved()
        token_side = str(qdata.get("token_side", "")).upper()
        self.micro_risk.on_cancel(
            self.asset_id_yes if token_side == "YES" else self.asset_id_no,
            order_id,
        )
        fill_note = "partial fill booked" if booked_fill else "no fill booked"
        logger.info(
            f"Order {order_id} resolved cancelled ({reason}); "
            f"removed from tracking, {fill_note}"
        )

    def _reconcile_order_from_record(
        self,
        qdata: dict[str, Any],
        ord_info: dict[str, Any],
        ts: float,
        note: str,
    ) -> tuple[RealMoneyFillRecord | None, bool, bool]:
        """Reconcile one venue order dict against ``qdata``.

        Returns ``(fill_record_or_None, unreadable, is_terminal)``.
        """
        if not self._order_matches_market(ord_info):
            return None, True, False
        current_matched = self._order_matched_size(ord_info)
        if current_matched is None:
            return None, True, False

        quote_size = float(qdata.get("size", 0.0) or 0.0)
        quote_price = float(qdata.get("price", 0.0) or 0.0)
        side = str(qdata.get("side", "BUY")).upper()
        tok = str(qdata.get("token_side", "YES")).upper()
        prev_matched = float(qdata.get("size_matched", 0.0) or 0.0)
        is_taker = bool(qdata.get("is_taker", False))

        status = self._order_status(ord_info)
        exchange_price = self._order_price(ord_info)
        if exchange_price is None:
            exchange_price = quote_price
        original_size = self._order_original_size(ord_info)
        if original_size is None or original_size <= 0.0:
            original_size = quote_size
        delta = min(
            max(0.0, current_matched - prev_matched),
            max(0.0, original_size - prev_matched),
        )
        fill_record: RealMoneyFillRecord | None = None
        if delta > 1e-9 and 0.0 < exchange_price < 1.0:
            fill_record = self._book_exchange_fill(
                qdata, tok, side, delta, exchange_price, is_taker, ts, note
            )
        qdata["size_matched"] = max(prev_matched, current_matched)

        is_terminal = (
            status in _TERMINAL_STATUSES
            or current_matched >= original_size - 1e-9
            or float(qdata.get("size_matched", prev_matched)) >= quote_size - 1e-9
        )
        return fill_record, False, is_terminal

    def _reconcile_missing_order_before_drop(
        self,
        qdata: dict[str, Any],
        ts: float,
        note: str,
    ) -> tuple[RealMoneyFillRecord | None, bool]:
        """In live mode, read an order via ``get_order`` before dropping it so partial/full fills are never lost."""
        if getattr(self, "dry_run", True):
            return None, False
        order_id = str(qdata.get("order_id", "") or "")
        if not order_id:
            return None, False
        try:
            ord_info = self.clob_client.get_order(order_id)
        except ClobAPIError as e:
            logger.debug(f"Final order lookup for {order_id} failed ({e})")
            return None, False
        if not isinstance(ord_info, dict):
            # This helper only runs while an order is being cleared; a venue
            # that dropped the record has still acknowledged it is no longer
            # open, so a later sync must not report it as an unexplained
            # orphan.
            qdata["cancel_requested"] = True
            return None, False
        if self._order_is_cancelled(ord_info):
            self._mark_order_cancel_acked(order_id)
            qdata["cancel_acked"] = True
        fill_record, _unreadable, is_terminal = self._reconcile_order_from_record(
            qdata, ord_info, ts, note
        )
        return fill_record, is_terminal

    def sync_live_orders_and_fills(self, timestamp: float | None = None) -> list[RealMoneyFillRecord]:
        """Reconcile resting orders and fills strictly against confirmed exchange facts.

        A failed open-order query changes nothing. An order absent from the open
        list is never assumed filled: its status and final ``size_matched`` are
        read with ``get_order`` and only that delta is booked, at the exchange's
        own price.

        The venue reads (one open-order query plus one ``get_order`` per order
        that left the list) run **outside** the engine lock: quoting on the
        feed thread must not wait behind them. State is then mutated under the
        lock, and a quote that was replaced while the reads were in flight is
        skipped (its result is stale).
        """
        ts = timestamp or time.time()
        new_fills: list[RealMoneyFillRecord] = []

        with self._lock:
            snapshot = list(self.active_quotes.items())

        try:
            open_orders_list = self.clob_client.get_open_orders(market=self.condition_id)
        except ClobAPIError as e:
            logger.error(
                f"Open-order reconciliation aborted with no state change: {e}"
            )
            return new_fills

        open_orders_by_id: dict[str, dict[str, Any]] = {}
        for ord_info in open_orders_list:
            order_id = self._order_id_of(ord_info)
            if order_id:
                open_orders_by_id[order_id] = ord_info

        # Read phase: resolve, outside the lock, what the venue says about each
        # tracked order. ``missing`` means it left the open list.
        resolutions: list[tuple[str, dict[str, Any], Any, bool]] = []
        for qid, qdata in snapshot:
            order_id = str(qdata.get("order_id", "") or "")
            if not order_id:
                continue
            if order_id in open_orders_by_id:
                resolutions.append((qid, qdata, open_orders_by_id[order_id], False))
                continue
            try:
                ord_info = self.clob_client.get_order(order_id)
            except ClobAPIError as e:
                logger.warning(
                    f"Cannot resolve order {order_id} that left the open list ({e}); "
                    "keeping it tracked with no fill booked"
                )
                continue
            resolutions.append((qid, qdata, ord_info, True))

        with self._lock:
            # Unconfirmed placements are resolved first: an order whose POST
            # never answered may be resting or already filled, and its fill is
            # real. Their fills join this sync's output.
            new_fills.extend(self._resolve_pending_orders(ts, open_orders_list))

            for qid, qdata, ord_info, missing in resolutions:
                if self.active_quotes.get(qid) is not qdata:
                    # Replaced or cancelled while the venue reads were in
                    # flight: this result no longer describes the tracked order.
                    continue
                if missing:
                    self._apply_resolved_order(qid, qdata, ord_info, ts, new_fills)
                else:
                    self._apply_open_order(qid, qdata, ord_info, ts, new_fills)

            self.locked_cash = self._compute_locked_cash()
            if new_fills:
                self.flush_ledger()

        # A fill that completed a set asked for a merge while this method held
        # the lock; run it now, outside the critical section.
        if new_fills:
            try:
                self.run_pending_ctf_merge()
            except Exception as exc:  # noqa: BLE001 - a merge failure must not lose the fill
                logger.error(f"Deferred CTF merge after a fill failed: {exc}")

        return new_fills

    def _apply_open_order(
        self,
        qid: str,
        qdata: dict[str, Any],
        live_ord: dict[str, Any],
        ts: float,
        new_fills: list[RealMoneyFillRecord],
    ) -> None:
        """Apply one open-list record to a tracked quote (lock held)."""
        order_id = str(qdata.get("order_id", "") or "")
        quote_size = float(qdata.get("size", 0.0) or 0.0)
        if not self._order_matches_market(live_ord):
            logger.warning(
                f"Order {order_id} returned for a different market; skipping it"
            )
            return
        fill_rec, unreadable, is_terminal = self._reconcile_order_from_record(
            qdata, live_ord, ts, "order still open"
        )
        if unreadable:
            logger.warning(
                f"Order {order_id} carries an unreadable size_matched "
                f"({live_ord.get('size_matched')!r}); keeping it tracked and "
                "booking no fill until the venue reports a usable figure"
            )
            return
        if fill_rec is not None:
            new_fills.append(fill_rec)
        if is_terminal:
            self._release_reserved_cash(qdata)
            self.mark_quote_row(
                qid,
                "FILLED"
                if float(qdata.get("size_matched", 0.0)) >= quote_size - 1e-9
                else "CLOSED",
            )
            self.active_quotes.pop(qid, None)
            self._note_tracked_order_resolved()
            tok_side = str(qdata.get("token_side", "")).upper()
            self.micro_risk.on_cancel(
                self.asset_id_yes if tok_side == "YES" else self.asset_id_no,
                order_id,
            )

    def _apply_resolved_order(
        self,
        qid: str,
        qdata: dict[str, Any],
        ord_info: Any,
        ts: float,
        new_fills: list[RealMoneyFillRecord],
    ) -> None:
        """Apply one final ``get_order`` record to a tracked quote (lock held)."""
        order_id = str(qdata.get("order_id", "") or "")
        quote_size = float(qdata.get("size", 0.0) or 0.0)
        if ord_info is None:
            if self._cancel_recorded(qdata):
                self._drop_cancelled_order(
                    qid,
                    qdata,
                    order_id,
                    "cancelled locally, venue record unavailable",
                )
                return
            # get_order only searches the OPEN list, so every departed order
            # lands here — filled, or killed by the venue (e.g. a post-only
            # quote crossed during its latency flight: accepted, then gone
            # within a second, 2026-12-12 live). Trades are the venue's fill
            # proof: book any matched amount they show for this order; with
            # no matching trades it never filled and is gone for good, so
            # drop it instead of tracking a phantom forever (which repeated
            # a CRITICAL every sync pass and kept its cash locked).
            trades = self._market_trades()
            if trades is None:
                if not qdata.get("_orphan_warned"):
                    qdata["_orphan_warned"] = True
                    logger.warning(
                        f"Order {order_id} left the open list with no venue record "
                        "and trades are unreadable; keeping it tracked until resolved"
                    )
                return
            filled_total = 0.0
            fill_price = float(qdata.get("price", 0.0) or 0.0)
            for trade in trades:
                makers = trade.get("maker_orders") or trade.get("makerOrders") or []
                if not isinstance(makers, list):
                    continue
                for maker in makers:
                    if not isinstance(maker, dict):
                        continue
                    if (
                        str(
                            maker.get("order_id")
                            or maker.get("orderID")
                            or maker.get("orderId")
                            or ""
                        )
                        != order_id
                    ):
                        continue
                    try:
                        amount = float(
                            maker.get("matched_amount")
                            or maker.get("matchedAmount")
                            or maker.get("size")
                            or 0.0
                        )
                        mprice = float(maker.get("price") or fill_price)
                    except (TypeError, ValueError):
                        continue
                    if amount > 0.0:
                        filled_total += amount
                        fill_price = mprice
            fill_rec = None
            prev_matched = float(qdata.get("size_matched", 0.0) or 0.0)
            delta = min(
                max(0.0, filled_total - prev_matched),
                max(0.0, quote_size - prev_matched),
            )
            if delta > 1e-9 and 0.0 < fill_price < 1.0:
                fill_rec = self._book_exchange_fill(
                    qdata,
                    str(qdata.get("token_side", "YES")).upper(),
                    str(qdata.get("side", "BUY")).upper(),
                    delta,
                    fill_price,
                    bool(qdata.get("is_taker", False)),
                    ts,
                    "trades record for departed order",
                )
                new_fills.append(fill_rec)
                qdata["size_matched"] = prev_matched + delta
            if quote_size > 0.0 and prev_matched + delta >= quote_size - 1e-9:
                self._release_reserved_cash(qdata)
                self.mark_quote_row(qid, "FILLED")
                self.active_quotes.pop(qid, None)
                self._note_tracked_order_resolved()
                tok_side = str(qdata.get("token_side", "")).upper()
                self.micro_risk.on_cancel(
                    self.asset_id_yes if tok_side == "YES" else self.asset_id_no,
                    order_id,
                )
                logger.info(
                    f"Order {order_id} resolved filled from trades "
                    f"({prev_matched + delta:.2f}/{quote_size:.2f} shares)"
                )
                return
            listed_open = self._venue_lists_open_order(order_id)
            if listed_open is not False:
                # Live on the venue (search indexing lag) or the listing
                # is unreadable: never drop on absent evidence. Any
                # partial fill above is booked; the remainder (or the
                # whole order) stays tracked until positively resolved.
                if not qdata.get("_orphan_warned"):
                    qdata["_orphan_warned"] = True
                    logger.warning(
                        f"Order {order_id} absent from get_order search with no "
                        f"matching trades but venue listing "
                        f"{'still lists it open' if listed_open else 'is unreadable'}; "
                        "keeping it tracked until positively resolved"
                    )
                return
            self._drop_cancelled_order(
                qid,
                qdata,
                order_id,
                "venue carries no record and no matching trades "
                "(venue-cancelled/killed)",
                booked_fill=fill_rec is not None,
            )
            return
        if not self._order_matches_market(ord_info):
            logger.warning(
                f"Resolved order {order_id} belongs to a different market; skipping it"
            )
            return

        fill_rec, unreadable, is_terminal = self._reconcile_order_from_record(
            qdata, ord_info, ts, "final order state"
        )
        if unreadable:
            logger.warning(
                f"Resolved order {order_id} carries an unreadable size_matched "
                f"({ord_info.get('size_matched')!r}); keeping it tracked and "
                "booking no fill until the venue reports a usable figure"
            )
            return
        if fill_rec is not None:
            new_fills.append(fill_rec)

        if is_terminal and self._order_is_cancelled(ord_info):
            self._mark_order_cancel_acked(order_id)
            self._drop_cancelled_order(
                qid,
                qdata,
                order_id,
                "venue record says cancelled",
                booked_fill=fill_rec is not None,
            )
            return

        if is_terminal:
            self._release_reserved_cash(qdata)
            self.mark_quote_row(
                qid,
                "FILLED"
                if float(qdata.get("size_matched", 0.0)) >= quote_size - 1e-9
                else "CLOSED",
            )
            self.active_quotes.pop(qid, None)
            self._note_tracked_order_resolved()
            tok_side = str(qdata.get("token_side", "")).upper()
            self.micro_risk.on_cancel(
                self.asset_id_yes if tok_side == "YES" else self.asset_id_no,
                order_id,
            )
