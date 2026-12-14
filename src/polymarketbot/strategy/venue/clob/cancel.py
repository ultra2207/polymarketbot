"""Resting order cancellation."""

from __future__ import annotations

import json
import time
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.venue.clob.common import ClobAPIError

logger = get_logger("clob_client")


class CancelMixin:
    """Single and bulk order cancellation."""

    def _cancel_flight_s(self) -> float | None:
        """Measured CLOB round trip (seconds) a cancel must pay, or ``None``.

        The cancel lands at the venue after this round trip, and the resting
        order stays live and fillable for its whole duration. Until the venue
        has been timed, the landing cannot be placed in time, so callers must
        refuse to treat the cancel as landed rather than assume zero latency.
        The persisted ``data/derived/clob_rtt.json`` p50 is never used: it is a
        different process's sample from a different network.
        """
        value = getattr(self, "last_clob_rtt_ms", None)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
            probe = getattr(self, "measure_clob_rtt_ms", None)
            value = probe() if callable(probe) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            return None
        return float(value) / 1000.0

    def _wait_cancel_landing(self, flight_s: float, started: float) -> None:
        """Sleep the unpaid remainder of one measured cancel flight."""
        remaining = flight_s - (time.perf_counter() - started)
        if remaining > 0.0:
            time.sleep(remaining)


    @staticmethod
    def _cancel_confirmed(order_id: str, body: Any) -> bool:
        """True only when the venue's cancellation result names this order.

        ``DELETE /order`` answers ``200 OK`` with ``{"canceled": [...],
        "not_canceled": {id: reason}}``; a 2xx alone does not mean the order is
        gone (``order already matched`` is the common case). An absent or
        unparseable result is *not* a confirmation.
        """
        if not isinstance(body, dict):
            logger.warning(f"Cancel of {order_id} returned no cancellation result: {body!r}")
            return False
        canceled = body.get("canceled")
        if isinstance(canceled, (list, tuple)):
            ids = {str(item) for item in canceled}
            if order_id in ids:
                return True
        not_canceled = body.get("not_canceled")
        if isinstance(not_canceled, dict):
            reason = not_canceled.get(order_id)
            if reason is not None:
                # Already-matched / already-canceled is the desired end state
                # reached by a fill or a racing cancel — informational, not a
                # failure. Anything else stays a warning.
                _reason_txt = str(reason).lower()
                if "already matched" in _reason_txt or "already canceled" in _reason_txt:
                    logger.info(f"Cancel of {order_id} not applied: {reason}")
                else:
                    logger.warning(f"Cancel of {order_id} was not applied: {reason}")
                return False
        logger.warning(f"Cancel result for {order_id} did not confirm the order: {body!r}")
        return False

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an individual resting order by order ID.

        Returns True only when the venue confirms the cancellation in its
        ``canceled`` list. False on an empty id, a transport error, a non-2xx,
        or a 2xx whose body reports the order as not canceled.
        """
        if not order_id:
            return False

        if self.dry_run:
            logger.info(f"[DRY-RUN] Simulated CLOB DELETE /order | Cancelled order {order_id}")
            if self.self_trade_guard is not None:
                self.self_trade_guard.unregister_maker_order(order_id)
            self._mock_orders.pop(order_id, None)
            return True

        path = "/order"
        payload = json.dumps({"orderID": order_id})
        flight_s = self._cancel_flight_s()
        if flight_s is None:
            logger.error(
                f"Cancel of order {order_id} refused: the CLOB round trip is "
                "unmeasured (GET /time has not answered), so the cancel cannot be "
                "timed; the order is still live and remains tracked"
            )
            return False
        started = time.perf_counter()
        try:
            body = self._request("DELETE", path, body=payload)
        except ClobAPIError as e:
            logger.error(f"Failed to cancel order {order_id}: {e}")
            return False
        # The order is fillable until the cancel reaches the venue: only claim
        # the outcome once that flight has been paid.
        self._wait_cancel_landing(flight_s, started)
        confirmed = self._cancel_confirmed(order_id, body)

        if confirmed and self.self_trade_guard is not None:
            self.self_trade_guard.unregister_maker_order(order_id)
        return confirmed

    def cancel_all_orders(self) -> bool:
        """Cancel all resting orders for the authenticated account.

        Returns False on any failure (transport error or non-2xx). The wash-trade
        guard is cleared only after the venue confirms, so a failed cancel-all
        cannot hide resting orders from it.
        """
        if self.dry_run:
            count = len(self._mock_orders)
            self._mock_orders.clear()
            if self.self_trade_guard is not None:
                self.self_trade_guard.clear()
            logger.info(f"[DRY-RUN] Simulated CLOB DELETE /cancel-all | Cleared {count} resting orders.")
            return True

        try:
            flight_s = self._cancel_flight_s()
            if flight_s is None:
                logger.error(
                    "Cancelling all orders refused: the CLOB round trip is "
                    "unmeasured (GET /time has not answered), so the cancels "
                    "cannot be timed; every resting order is still live"
                )
                return False
            started = time.perf_counter()
            self._request("DELETE", "/cancel-all")
            self._wait_cancel_landing(flight_s, started)
        except ClobAPIError as e:
            logger.error(f"Failed to cancel all orders: {e}")
            return False
        confirmed = True

        if confirmed and self.self_trade_guard is not None:
            self.self_trade_guard.clear()
        return confirmed
