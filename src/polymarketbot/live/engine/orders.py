"""Exchange order-field parsing and open-order reconciliation."""

from __future__ import annotations

import time
from typing import Any

from polymarketbot.live.engine.markout import RealMoneyFillRecord
from polymarketbot.logs import get_logger
from polymarketbot.strategy.venue.clob import ClobAPIError

logger = get_logger("real_money_engine")

# Venue statuses that mean the order will never trade again.
_CANCEL_STATUSES = frozenset({"CANCELED", "CANCELLED", "CANCELED_MARKET_RESOLVED"})
_TERMINAL_STATUSES = _CANCEL_STATUSES | {"MATCHED", "INVALID"}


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
        own price. Thread-safe for the feed thread.
        """
        ts = timestamp or time.time()
        new_fills: list[RealMoneyFillRecord] = []

        with self._lock:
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

            for qid, qdata in list(self.active_quotes.items()):
                order_id = str(qdata.get("order_id", "") or "")
                if not order_id:
                    continue

                quote_size = float(qdata.get("size", 0.0) or 0.0)

                if order_id in open_orders_by_id:
                    live_ord = open_orders_by_id[order_id]
                    if not self._order_matches_market(live_ord):
                        logger.warning(
                            f"Order {order_id} returned for a different market; skipping it"
                        )
                        continue
                    fill_rec, unreadable, is_terminal = self._reconcile_order_from_record(
                        qdata, live_ord, ts, "order still open"
                    )
                    if unreadable:
                        logger.warning(
                            f"Order {order_id} carries an unreadable size_matched "
                            f"({live_ord.get('size_matched')!r}); keeping it tracked and "
                            "booking no fill until the venue reports a usable figure"
                        )
                        continue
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
                        tok_side = str(qdata.get("token_side", "")).upper()
                        self.micro_risk.on_cancel(
                            self.asset_id_yes if tok_side == "YES" else self.asset_id_no,
                            order_id,
                        )
                    continue

                # Absent from the open list: never infer a fill. Read the order.
                try:
                    ord_info = self.clob_client.get_order(order_id)
                except ClobAPIError as e:
                    logger.warning(
                        f"Cannot resolve order {order_id} that left the open list ({e}); "
                        "keeping it tracked with no fill booked"
                    )
                    continue
                if ord_info is None:
                    if self._cancel_recorded(qdata):
                        self._drop_cancelled_order(
                            qid,
                            qdata,
                            order_id,
                            "cancelled locally, venue record unavailable",
                        )
                        continue
                    logger.critical(
                        f"Order {order_id} left the open list with no cancellation record and "
                        "the venue returned no record; keeping it tracked, no fill booked"
                    )
                    continue
                if not self._order_matches_market(ord_info):
                    logger.warning(
                        f"Resolved order {order_id} belongs to a different market; skipping it"
                    )
                    continue

                fill_rec, unreadable, is_terminal = self._reconcile_order_from_record(
                    qdata, ord_info, ts, "final order state"
                )
                if unreadable:
                    logger.warning(
                        f"Resolved order {order_id} carries an unreadable size_matched "
                        f"({ord_info.get('size_matched')!r}); keeping it tracked and "
                        "booking no fill until the venue reports a usable figure"
                    )
                    continue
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
                    continue

                if is_terminal:
                    self._release_reserved_cash(qdata)
                    self.mark_quote_row(
                        qid,
                        "FILLED"
                        if float(qdata.get("size_matched", 0.0)) >= quote_size - 1e-9
                        else "CLOSED",
                    )
                    self.active_quotes.pop(qid, None)
                    tok_side = str(qdata.get("token_side", "")).upper()
                    self.micro_risk.on_cancel(
                        self.asset_id_yes if tok_side == "YES" else self.asset_id_no,
                        order_id,
                    )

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
