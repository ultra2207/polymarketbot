"""Maker quote placement and cancellation."""

from __future__ import annotations

import math
import time
import zlib
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.live.engine.orders import UNKNOWN_PLACEMENT_STATUSES
from polymarketbot.strategy.reward.scoring import (
    order_spread_cents,
    quadratic_order_score,
)
from polymarketbot.strategy.sizing import minimum_pair_shares
from polymarketbot.strategy.venue.clob import ClobAPIError
from polymarketbot.strategy.venue.clob.ticks import CLOB_MIN_ORDER_NOTIONAL_USD

logger = get_logger("real_money_engine")


def _venue_buy_headroom_usd(clob_client: Any) -> float | None:
    """BUY headroom exactly as the venue computes it for order admission.

    The venue rejects a BUY when active + matched + new original sizes
    exceed its balance field (measured 2026-12-13: balance $28.03, open
    BUY originals $27.73, new order $7.37 -> HTTP 400 "not enough
    balance/allowance", headroom $0.30) — while local sizing against the
    $36.99 cap happily emitted the order. Headroom here is therefore
    ``balance - sum(price * original_size)`` over open BUY orders (the
    original size includes the matched portion, matching the venue's
    active+matched accounting). ``None`` when the balance is unreadable;
    an open-orders failure degrades to the raw balance as an upper bound.
    """
    try:
        available = float(clob_client.get_balance()["available"])
    except Exception:  # noqa: BLE001 - unreadable: caller proceeds, venue arbitrates
        return None
    try:
        orders = clob_client.get_open_orders() or []
    except Exception:  # noqa: BLE001 - upper-bound fallback
        return available
    locked = 0.0
    for order in orders:
        if not isinstance(order, dict):
            continue
        if str(order.get("side") or "").upper() != "BUY":
            continue
        size = (
            order.get("original_size")
            or order.get("originalSize")
            or order.get("size")
            or 0
        )
        try:
            locked += float(size) * float(order.get("price") or 0.0)
        except (TypeError, ValueError):
            continue
    return available - locked


class QuoteMixin:
    """Quote lifecycle on the live CLOB."""

    def _venue_rtt_s(self) -> float | None:
        """Measured CLOB round trip in seconds for a maker action, or ``None``.

        Sources, in order: the last place/cancel flight this engine actually
        measured, then the client's own ``GET /time`` sample
        (``last_clob_rtt_ms``), then a fresh ``GET /time`` probe on the client.
        The realized flight is preferred because every action refreshes it,
        while the probe sample is only taken when nothing is measured yet. The
        persisted ``data/derived/clob_rtt.json`` p50 is deliberately not used:
        it is a different process's sample from a different network, not this
        venue's round trip now.

        An adapter that exposes no measurement at all (an offline/replay venue
        double) has no flight to pay and returns ``0.0``; a real client that
        cannot be measured returns ``None`` and the caller refuses the action.
        """
        client = getattr(self, "clob_client", None)
        if getattr(self, "dry_run", True) or getattr(client, "dry_run", False):
            # A simulated venue has no wire to pay a round trip on.
            return 0.0
        probe = getattr(client, "measure_clob_rtt_ms", None)
        has_sample_surface = hasattr(client, "last_clob_rtt_ms")
        if not callable(probe) and not has_sample_surface:
            return 0.0

        for value in (
            getattr(self, "_last_clob_rtt_ms", None),
            getattr(client, "last_clob_rtt_ms", None),
        ):
            seconds = self._rtt_seconds(value)
            if seconds is not None:
                return seconds
        if callable(probe):
            try:
                seconds = self._rtt_seconds(probe())
            except Exception as e:  # noqa: BLE001 - a failed probe means unmeasured
                logger.warning(f"CLOB round-trip measurement failed: {e}")
                seconds = None
            if seconds is not None:
                return seconds
        return None

    @staticmethod
    def _rtt_seconds(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        number = float(value)
        return number / 1000.0 if number > 0.0 else None

    def _wait_venue_flight(self, remaining_s: float) -> None:
        """Sleep the unpaid remainder of one measured venue flight.

        A synchronous POST already spends most of the round trip; what this
        pays is the part of the measured flight the response did not cover, so
        the next venue read observes the state that exists at landing time.
        """
        if remaining_s > 0.0:
            time.sleep(remaining_s)

    def _read_order_at_landing(self, order_id: str) -> dict[str, Any] | None:
        """Read one order once its flight has elapsed, or ``None`` if unreadable."""
        reader = getattr(self.clob_client, "get_order", None)
        if not callable(reader):
            return None
        try:
            info = reader(str(order_id))
        except ClobAPIError as e:
            logger.warning(f"Landing re-read of order {order_id} failed: {e}")
            return None
        return info if isinstance(info, dict) else None

    def _persist_quote_row(self, qid: str, ts: float) -> None:
        """Persist the ``LIVE`` row for a quote now resting at the venue."""
        qdata = self.active_quotes.get(qid)
        if not qdata:
            return
        with self._write_transaction() as cur:
            cur.execute(
                """
                INSERT INTO active_quotes (
                    timestamp, quote_id, condition_id, token_side, side, price, size, queue_ahead, score, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    qid,
                    self.condition_id,
                    str(qdata.get("token_side", "")),
                    str(qdata.get("side", "")),
                    float(qdata.get("price", 0.0)),
                    float(qdata.get("size", 0.0)),
                    float(qdata.get("queue_ahead", 0.0) or 0.0),
                    float(qdata.get("score", 0.0) or 0.0),
                    "LIVE",
                ),
            )

    def _pending_quote_blocked(self, qid: str, ts: float) -> bool:
        """True when an unconfirmed placement still owns ``qid``.

        A POST whose response never arrived may be resting right now. Placing
        again before it is resolved is how one quote becomes two orders, so the
        venue is re-read first and the re-place is refused until it answers.
        """
        pending_of = getattr(self, "_pending_orders", None)
        if not callable(pending_of):
            return False
        pending = pending_of()
        if not any(str(p.get("quote_id", "")) == qid for p in pending.values()):
            return False
        resolve = getattr(self, "_resolve_pending_orders", None)
        if callable(resolve):
            resolve(ts)
        still_pending = any(
            str(p.get("quote_id", "")) == qid for p in pending.values()
        )
        if still_pending:
            logger.warning(
                f"Quote {qid} refused: an earlier placement is still unconfirmed at "
                "the venue; not placing a duplicate"
            )
        return still_pending

    def _set_quote(
        self,
        token_side: str,
        quote_side: str,
        price: float,
        size: float,
        ts: float,
    ) -> None:
        """Place or update a live signed maker limit order on Polymarket CLOB."""
        tok = str(token_side).upper()
        side = str(quote_side).upper()
        qid = f"{side}_{tok}"

        if not self.trading_enabled or self.market_closed:
            logger.debug(f"Quote {qid} suppressed: trading_enabled={self.trading_enabled} closed={self.market_closed}")
            return
        if not self.has_fresh_book(tok):
            logger.debug(f"Quote {qid} suppressed: no fresh {tok} book")
            return

        requested_price = float(price)
        requested_size = float(size)
        if requested_size <= 0.0 or not (0.0 < requested_price < 1.0):
            logger.warning(f"Quote {qid} rejected before placement: price={requested_price} size={requested_size}")
            return
        if self._pending_quote_blocked(qid, ts):
            return
        price = self.round_quote_price(requested_price, tok)
        token_id = self.asset_id_yes if tok == "YES" else self.asset_id_no

        # Master risk check: position, notional, cash, inventory and toxicity caps.
        token_pos = self.shares_yes if tok == "YES" else self.shares_no
        token_avg = self.avg_cost_yes if tok == "YES" else self.avg_cost_no
        token_mid = self._fresh_mid(tok)
        if token_mid is None:
            # A limit price is not a mid. Without a fresh book the risk check,
            # the reward score and every mid-relative distance are unmeasured,
            # so the quote is refused rather than priced against itself.
            logger.warning(
                f"Quote {qid} refused: no fresh {tok} mid (book missing or stale); "
                "the limit price is not a mid"
            )
            self._cancel_quote(qid)
            return
        # Final placement gate: queue-aware pricing (band check + post-only
        # validity) against the book the order is actually placed against,
        # so a target computed one tick earlier cannot land crossed or
        # out of band. Head-of-market placement is the operator's rule;
        # this gate no longer forces behind-the-touch joining.
        queue_price = self._queue_aware_quote_price(
            tok, side, price, mid=token_mid, size=requested_size
        )
        if queue_price is None:
            # Rate-limited like the risk-block warning below: a persistently
            # out-of-band book otherwise re-warns every evaluation tick
            # (measured 2026-12-13: pairs of warnings every ~5s for minutes).
            _last_q_refusal_ts = float(
                getattr(self, "_last_queue_refusal_ts", 0.0) or 0.0
            )
            _last_q_refusal_qid = getattr(self, "_last_queue_refusal_qid", None)
            if ts - _last_q_refusal_ts >= 30.0 or _last_q_refusal_qid != qid:
                self._last_queue_refusal_ts = ts
                self._last_queue_refusal_qid = qid
                logger.warning(
                    f"Quote {qid} refused: queue-aware pricing returned no "
                    "band-scoring price (behind-touch price is outside the "
                    "reward band; resting it would score $0)"
                )
            else:
                logger.debug(
                    f"Quote {qid} refused: queue-aware pricing returned no "
                    "band-scoring price (behind-touch price is outside the "
                    "reward band; resting it would score $0)"
                )
            self._cancel_quote(qid)
            return
        price = self.round_quote_price(queue_price, tok)
        existing = self.active_quotes.get(qid)
        replaceable_lock = 0.0
        if (
            side == "BUY"
            and existing
            and str(existing.get("side", "")).upper() == "BUY"
        ):
            ex_sz = float(existing.get("size", 0.0) or 0.0)
            ex_matched = float(existing.get("size_matched", 0.0) or 0.0)
            ex_px = float(existing.get("price", 0.0) or 0.0)
            replaceable_lock = max(0.0, ex_sz - ex_matched) * ex_px

        available_cash = self.get_cash() + replaceable_lock
        enforce_budget_cap = (
            (not self.dry_run)
            or getattr(self, "max_budget", None) is not None
            or float(getattr(self, "budget_pct", 1.0) or 1.0) < 1.0
        )
        if side == "BUY" and enforce_budget_cap:
            inv_cost = (
                max(0.0, float(self.shares_yes)) * float(self.avg_cost_yes)
                + max(0.0, float(self.shares_no)) * float(self.avg_cost_no)
            )
            other_locked = max(0.0, self.get_locked_cash() - replaceable_lock)
            cap_override = getattr(self, "_dynamic_budget_cap", None)
            if cap_override is not None:
                # realized_pnl is already net of fees.
                pnl_delta = float(self.realized_pnl) - float(
                    getattr(self, "_dynamic_pnl_baseline", 0.0) or 0.0
                )
                cap_base = float(cap_override) + pnl_delta
            else:
                cap_base = float(self.initial_cash) + float(self.realized_pnl)
            cap_headroom = max(0.0, cap_base - inv_cost - other_locked)
            available_cash = min(available_cash, cap_headroom)

        allowed, reason, approved_size, approved_price = self.risk_manager.validate_quote(
            asset_id=token_id,
            condition_id=self.condition_id,
            side=side,
            price=price,
            size=requested_size,
            current_pos_shares=token_pos,
            current_pos_cost=abs(token_pos * token_avg),
            current_portfolio_inventory_usd=self._inventory_value(),
            current_cash_usd=available_cash,
            mid_price=token_mid,
            tick_size=self.tick_size,
            timestamp=ts,
            event_id=self.event_id,
            current_event_inventory_usd=self._inventory_value(),
            current_event_cost=abs(token_pos * token_avg),
            # The values above are this engine's slice. The provider supplies
            # the wallet-level portfolio and event aggregates from every slot,
            # and the gate takes the tighter of the two, so a correlated event
            # cannot spend its cap once per outcome.
            inventory_provider=self,
        )
        if not allowed:
            if ts - self._last_risk_block_ts >= 30.0:
                self._last_risk_block_ts = ts
                logger.warning(f"Risk rejected quote {qid}: {reason}")
            else:
                logger.debug(f"Risk rejected quote {qid}: {reason}")
            self._emit_event(
                "risk_blocked",
                {
                    "asset_id": token_id,
                    "side": side,
                    "price": price,
                    "requested_size": requested_size,
                    "reason": reason,
                },
            )
            self._cancel_quote(qid)
            return
        price = self.round_quote_price(approved_price, tok)
        # Shares are fractional at 2 decimal places (12.34 valid, 12.345 not).
        # This is the last quantization before the venue.
        requested_size = math.floor(float(approved_size) * 100.0 + 1e-6) / 100.0
        min_order_shares = float(getattr(self, "min_order_usd", 0.0) or 0.0)
        # The CLOB order floor: 5 shares AND $1.00 notional on this leg. The
        # reward campaign's rewards_min_size is a scoring threshold, not an
        # order floor; a smaller resting quote is still a valid order.
        floor_shares = minimum_pair_shares(
            rewards_min_size=float(self.rewards_min_size),
            min_order_usd=min_order_shares,
            leg_prices=[price],
        )
        below_min_usd = floor_shares > 0 and requested_size + 1e-9 < floor_shares
        if below_min_usd and floor_shares * price <= float(getattr(self, "cash", 0.0) or 0.0):
            # Position-aware sizing after a one-sided fill shrank this leg a
            # hair under the pair floor (measured 2026-12-13: 18.81sh vs the
            # 20sh floor, refusing the completing quote while 40 YES sat held).
            # Free cash covers the floor notional, so snap up to the floor
            # instead of cancelling the pair and stranding the held leg.
            requested_size = floor_shares
            below_min_usd = False
        if below_min_usd:
            reason_code = "ORDER_MIN_NOTIONAL"
            self._min_size_refusal_reason = reason_code
            # A slice below the venue lot is a slot-capital failure, not a
            # pricing wobble. On a flat slot: at most one detection per market,
            # then rotate. With inventory still on the book, only this leg is
            # cancelled - the de-skew path still needs to run and flatten.
            flat = (
                abs(float(getattr(self, "shares_yes", 0.0) or 0.0)) < 1e-6
                and abs(float(getattr(self, "shares_no", 0.0) or 0.0)) < 1e-6
            )
            self._min_size_suppressed = True
            self._quote_floor_unfunded = True
            if flat:
                self._min_size_rotation_pending = True
            suppress_ts = getattr(self, "_market_suppress_timestamps", None)
            if suppress_ts is not None:
                suppress_ts.append(float(ts))
            self._emit_event(
                "min_size_refusal",
                {
                    "asset_id": token_id,
                    "side": side,
                    "price": price,
                    "requested_size": requested_size,
                    "floor_shares": floor_shares,
                    "reason": reason_code,
                },
            )
            if not bool(getattr(self, "_min_size_refusal_logged", False)):
                self._min_size_refusal_logged = True
                logger.warning(
                    f"Quote {qid} for {self.condition_id[:12]} cannot be quoted: "
                    f"size {requested_size:.2f} shares is below the "
                    f"CLOB floor {floor_shares:.2f} shares "
                    f"(min_order_size={min_order_shares:.0f} shares, "
                    f"leg price {price:.4f}; "
                    f"reason={reason_code}); cancelling the pair and rotating the slot"
                )
            # No quote from this slot can clear the floor, and a half pair is a
            # directional bet: cancel every leg and wait for rescue/rotation.
            for leg in ("BUY_YES", "BUY_NO", "SELL_YES", "SELL_NO"):
                self._cancel_quote(leg)
            return

        existing = self.active_quotes.get(qid)
        if existing and str(existing.get("status", "")).upper() == "CANCELLING":
            # The previous cancel was never confirmed: reconcile first in case it filled,
            # or retry cancel before sending a replacement.
            if not self._try_clear_existing_quote(qid, existing, token_id, ts, "retry cancel state", emit_event=False):
                old_oid = str(existing.get("order_id", "") or "")
                logger.warning(
                    f"Quote {qid} order {old_oid} is still un-cancelled; retrying the "
                    "cancel and sending no replacement this tick"
                )
                return
            existing = None
        if existing and (
            abs(float(existing.get("price", 0.0)) - price) < 1e-9
            and abs(float(existing.get("size", 0.0)) - requested_size) < 1e-6
        ):
            # Price and size unchanged: hold position unless EV-positive back-of-queue reset triggers.
            if not self._should_requeue_to_back(
                qid=qid,
                existing=existing,
                tok=tok,
                side=side,
                price=price,
                requested_size=requested_size,
                token_mid=token_mid,
                ts=ts,
            ):
                return

        pre_available: float | None = None
        if (
            not self.dry_run
            and side == "BUY"
            and self._locked_already_in_balance is None
        ):
            try:
                pre_available = float(self.clob_client.get_balance()["available"])
            except (ClobAPIError, KeyError, TypeError, ValueError) as e:
                logger.warning(f"Could not read pre-placement collateral for locked calibration: {e}")

        # Cancel previous resting order if modifying price or size. Never place a
        # replacement while the old order's cancel is unconfirmed.
        was_replacement = bool(existing and existing.get("order_id"))
        if was_replacement:
            old_oid = str(existing["order_id"])
            prev_matched = float(existing.get("size_matched", 0.0) or 0.0)
            if not self._try_clear_existing_quote(qid, existing, token_id, ts, "replace-cancel order state", emit_event=False):
                logger.warning(
                    f"Cancel of {qid} order {old_oid} not confirmed; refusing to stack a replacement"
                )
                return
            # If the old order actually filled while we tried to replace it, abort this
            # stale quote evaluation so the next tick prices with updated inventory!
            if float(existing.get("size_matched", 0.0) or 0.0) > prev_matched + 1e-9:
                return

        # A maker action must pay a measured round trip before it can be
        # treated as landed. Unmeasured is refused, never executed at 0 ms.
        venue_rtt_s = self._venue_rtt_s()
        if venue_rtt_s is None:
            logger.error(
                f"Quote {qid} refused: the CLOB round trip is unmeasured "
                "(GET /time has not answered); a maker order cannot be landed "
                "at zero latency"
            )
            self._emit_event(
                "venue_rtt_unmeasured",
                {"quote_id": qid, "asset_id": token_id, "action": "place"},
            )
            return

        if side == "BUY" and not self.dry_run:
            # Venue-headroom guard: local sizing runs against this slot's
            # cap, but the venue admits BUYs against wallet-wide headroom
            # (balance less every slot's open BUY originals). Sizing stale
            # by one fill/settlement then produced repeated HTTP 400
            # balance rejections (measured 2026-12-13). Resize the leg to
            # the affordable share count when it still clears the floor
            # (a partial completion beats an unpaired residual); refuse
            # locally only below the floor, rate-limited like the risk gate.
            if ts < float(getattr(self, "_buy_balance_blocked_until", 0.0) or 0.0):
                logger.debug(
                    f"Quote {qid} suppressed: venue balance settlement "
                    "window still open after a balance rejection"
                )
                # Cancel (don't just untrack) any resting predecessor: a
                # popped-but-live order at a stale price blocks the fade
                # sell via self-trade protection (measured 2026-12-13).
                self._cancel_quote(qid)
                return
            _headroom = _venue_buy_headroom_usd(self.clob_client)
            _required = float(requested_size) * float(price)
            if _headroom is not None and _required > _headroom + 1e-9:
                _affordable = (
                    math.floor(_headroom / float(price) * 100.0) / 100.0
                    if float(price) > 0.0
                    else 0.0
                )
                if _affordable + 1e-9 >= floor_shares and _affordable > 0.0:
                    logger.info(
                        f"Quote {qid} resized to venue headroom: "
                        f"{requested_size:.2f} -> {_affordable:.2f} shares "
                        f"(order ${_required:.2f} > headroom ${_headroom:.2f})"
                    )
                    requested_size = _affordable
                else:
                    _last_hr_ts = float(
                        getattr(self, "_last_headroom_refusal_ts", 0.0) or 0.0
                    )
                    _last_hr_qid = getattr(
                        self, "_last_headroom_refusal_qid", None
                    )
                    if ts - _last_hr_ts >= 30.0 or _last_hr_qid != qid:
                        self._last_headroom_refusal_ts = ts
                        self._last_headroom_refusal_qid = qid
                        logger.warning(
                            f"Quote {qid} refused locally: order ${_required:.2f} exceeds "
                            f"venue BUY headroom ${_headroom:.2f} (balance less open BUY "
                            "original sizes); waiting for settlement/cancel release"
                        )
                    else:
                        logger.debug(
                            f"Quote {qid} refused locally: order ${_required:.2f} exceeds "
                            f"venue BUY headroom ${_headroom:.2f}"
                        )
                    self._cancel_quote(qid)
                    return

        if (
            side == "SELL"
            and not self.dry_run
            and ts
            < float(getattr(self, "_sell_balance_blocked_until", 0.0) or 0.0)
        ):
            logger.debug(
                f"Quote {qid} suppressed: venue balance settlement window "
                "still open after a balance rejection"
            )
            return

        # Self-cross guard: never place through our own resting opposite
        # quote on the same token. A stale BUY left above a crashed book
        # (its reprices failing on balance/band) otherwise STP-blocks the
        # fade sell that would exit the position (measured 2026-12-13:
        # SELL YES @ $0.0910 blocked by own BUY @ $0.2720). Cancel it first.
        _own_cross_qid = f"BUY_{tok}" if side == "SELL" else f"SELL_{tok}"
        _own_cross = self.active_quotes.get(_own_cross_qid)
        if _own_cross and str(_own_cross.get("order_id") or ""):
            _own_px = float(_own_cross.get("price") or 0.0)
            if (side == "SELL" and _own_px >= price - 1e-12) or (
                side == "BUY" and _own_px <= price + 1e-12
            ):
                self._cancel_quote(_own_cross_qid)

        place_started = time.perf_counter()
        res = self.clob_client.place_order(
            token_id=token_id,
            side=side,
            price=price,
            size=requested_size,
            tick_size=self.tick_size,
            neg_risk=self.neg_risk,
            fee_rate_bps=self.fee_rate_bps,
            min_order_usd=CLOB_MIN_ORDER_NOTIONAL_USD,
            post_only=True,
        )
        place_elapsed_s = time.perf_counter() - place_started
        place_rtt_ms = place_elapsed_s * 1000.0

        if not res.success and "crosses book" in str(
            getattr(res, "error_message", "") or ""
        ):
            # The ask/bid moved through our price during the flight (in a
            # one-tick volatile book this is the common case, not a pricing
            # error: the price was valid when the guard read the book).
            # Reprice against the fresh book and retry in the same tick,
            # bounded; the next evaluation tick only sees a failure if the
            # book is still moving faster than the retry reads.
            for _retry in range(2):
                # Reprice from the venue's REST book, not the engine cache:
                # the cache is what lagged the ask through our price in the
                # first place (measured 2026-12-13: repeated crosses in a
                # 1-tick esports book while cache-read retries also crossed).
                _rest_price: float | None = None
                if not self.dry_run:
                    try:
                        _book = self.clob_client.get_order_book(token_id) or {}
                    except Exception:  # noqa: BLE001 - fall back to cache path
                        _book = {}
                    _tick_q = (
                        float(getattr(self, "quote_tick_size", 0.0) or 0.0)
                        or float(getattr(self, "tick_size", 0.0) or 0.0)
                        or 0.001
                    )
                    if side == "BUY":
                        _asks = [
                            float(a.get("price") or 0.0)
                            for a in (_book.get("asks") or [])
                            if float(a.get("price") or 0.0) > 0
                        ]
                        if _asks:
                            _rest_price = self.round_quote_price(
                                min(_asks) - _tick_q, tok
                            )
                    else:
                        _bids = [
                            float(b.get("price") or 0.0)
                            for b in (_book.get("bids") or [])
                            if float(b.get("price") or 0.0) > 0
                        ]
                        if _bids:
                            _rest_price = self.round_quote_price(
                                max(_bids) + _tick_q, tok
                            )
                if _rest_price is not None:
                    price = _rest_price
                else:
                    _fresh_mid = self._fresh_mid(tok)
                    if _fresh_mid is None:
                        break
                    _repriced = self._queue_aware_quote_price(
                        tok, side, price, mid=_fresh_mid, size=requested_size
                    )
                    if _repriced is None:
                        break
                    price = self.round_quote_price(_repriced, tok)
                place_started = time.perf_counter()
                res = self.clob_client.place_order(
                    token_id=token_id,
                    side=side,
                    price=price,
                    size=requested_size,
                    tick_size=self.tick_size,
                    neg_risk=self.neg_risk,
                    fee_rate_bps=self.fee_rate_bps,
                    min_order_usd=CLOB_MIN_ORDER_NOTIONAL_USD,
                    post_only=True,
                )
                place_elapsed_s = time.perf_counter() - place_started
                place_rtt_ms = place_elapsed_s * 1000.0
                if res.success or "crosses book" not in str(
                    getattr(res, "error_message", "") or ""
                ):
                    break

        if not res.success:
            if "not enough balance" in str(
                getattr(res, "error_message", "") or ""
            ):
                # Settlement window: the venue counts just-matched fills
                # against remaining balance until they settle (~seconds to
                # ~20s measured; SELLs read balance 0 until the bought
                # shares settle). Suppress attempts on that side meanwhile
                # instead of paying a venue round trip per tick to re-learn it.
                if side == "SELL":
                    self._sell_balance_blocked_until = float(ts) + 10.0
                else:
                    self._buy_balance_blocked_until = float(ts) + 10.0
            unknown = getattr(res, "status", "") in UNKNOWN_PLACEMENT_STATUSES
            if unknown:
                self._track_unknown_placement(
                    qid=qid,
                    token_id=token_id,
                    token_side=tok,
                    side=side,
                    price=price,
                    size=requested_size,
                    ts=ts,
                    status=str(getattr(res, "status", "") or "UNKNOWN"),
                    detail=str(res.error_message or ""),
                )
            elif "crosses book" in str(getattr(res, "error_message", "") or ""):
                # Still crossing after bounded fresh-book retries: rate-limit
                # the warning (a falling book otherwise re-warns per tick).
                _last_cross_ts = float(
                    getattr(self, "_last_cross_reject_ts", 0.0) or 0.0
                )
                if ts - _last_cross_ts >= 30.0:
                    self._last_cross_reject_ts = ts
                    logger.warning(
                        f"Failed to place live CLOB quote {qid}: {res.error_message}"
                    )
                else:
                    logger.debug(
                        f"Failed to place live CLOB quote {qid}: {res.error_message}"
                    )
            else:
                logger.warning(f"Failed to place live CLOB quote {qid}: {res.error_message}")
            self.active_quotes.pop(qid, None)
            return

        # A confirmed POST measured one real round trip on this venue; a timed
        # out one only measured the client's own timeout, so it is not stored.
        if place_rtt_ms > 0.0:
            self._last_clob_rtt_ms = place_rtt_ms

        self._reserve_cash_for_buy(requested_size, price)

        # Pay the unpaid remainder of the measured flight before reading the
        # venue again: the state that exists at landing is the state that counts.
        self._wait_venue_flight(max(0.0, venue_rtt_s - place_elapsed_s))

        if pre_available is not None and not self.dry_run:
            try:
                post_available = float(self.clob_client.get_balance()["available"])
            except (ClobAPIError, KeyError, TypeError, ValueError) as e:
                logger.warning(f"Locked-cash calibration read failed after placement: {e}")
            else:
                expected_reserve = requested_size * price
                # Which accounting mode the endpoint reports is decided by
                # comparing the observed decrease to the reserve this order
                # placed, not by a hand-set 50 % threshold: the reserve either
                # left the free balance or it did not. A decrease in between
                # (another fill or cancel moved the balance in the same window)
                # measures nothing, so the mode stays uncalibrated.
                if expected_reserve <= 0.0:
                    observed_ratio = 0.0
                else:
                    observed_ratio = (pre_available - post_available) / expected_reserve
                if observed_ratio >= 0.99:
                    self._locked_already_in_balance = False
                elif observed_ratio <= 0.01:
                    self._locked_already_in_balance = True
                else:
                    logger.warning(
                        f"Locked-cash calibration inconclusive: free balance moved "
                        f"{observed_ratio * 100:.1f}% of the ${expected_reserve:.4f} reserve "
                        "placed; leaving the accounting mode uncalibrated"
                    )
                if self._locked_already_in_balance is True:
                    # The endpoint includes the reserve, so undo the local
                    # reservation made while the mode was still unknown.
                    self.cash += expected_reserve
                coord = getattr(self, "_portfolio_coordinator", None)
                if coord is not None:
                    coord.on_locked_mode_calibrated(
                        self._locked_already_in_balance, expected_reserve
                    )
                logger.info(
                    f"Locked-cash calibration: available {pre_available:.4f} -> {post_available:.4f} "
                    f"after BUY {requested_size:.2f}@{price:.4f}; balance "
                    f"{'INCLUDES' if self._locked_already_in_balance else 'EXCLUDES'} locked collateral"
                )

        # Track the L3 queue position this order lands in, from the last book.
        # ``on_entry`` snapshots the measured size resting ahead of us at this
        # price; that is this quote's real queue-ahead, so it is persisted
        # instead of reporting an unmeasured 0.0. A disabled gate returns None
        # (no calibration = nothing measured) and stays at 0.0.
        measured_queue_ahead = 0.0
        depth_bids, depth_asks = self._book_depth.get(tok, ([], []))
        try:
            entry = self.micro_risk.on_entry(
                str(res.order_id),
                token_id,
                side,
                price,
                requested_size,
                ts,
                bids=depth_bids,
                asks=depth_asks,
            )
            if entry is not None:
                measured_queue_ahead = float(entry.ahead_at_entry)
        except Exception as e:  # noqa: BLE001 - risk telemetry must never block a live order
            logger.warning(f"Unified risk engine entry record failed for {qid}: {e}")

        # Score quote for rewards. With no book there is no mid to score against;
        # the quote is still recorded, with a zero (unmeasured) score.
        b_tok, a_tok = self.get_best_bid_ask(tok)
        score = 0.0
        v_queue_value = 0.0
        if b_tok is not None and a_tok is not None:
            mid_tok = (b_tok + a_tok) / 2.0
            # The distance the venue scores from (``s``) is signed by side: a bid
            # at or above the mid, and an ask at or below it, sit at s = 0 and
            # score full, not at the absolute distance. Same function the paper
            # pillar scores with.
            spread_cents = order_spread_cents(price, mid_tok, side)
            score = quadratic_order_score(
                max_spread_cents=self.rewards_max_spread,
                spread_cents=spread_cents,
                size=requested_size,
                min_size=self.rewards_min_size,
            )

            if self.migration_engine is not None:
                vq_res = self.migration_engine.queue_model.evaluate_queue_value(
                    quote_size=requested_size,
                    queue_ahead=measured_queue_ahead,
                    half_spread_cents=max(0.1, spread_cents),
                    token_mid_price=mid_tok,
                )
                v_queue_value = vq_res.net_queue_value_usd

        self.active_quotes[qid] = {
            "quote_id": qid,
            "order_id": res.order_id,
            "market": self.condition_id,
            "token_side": tok,
            "side": side,
            "price": price,
            "size": requested_size,
            "size_matched": 0.0,
            "queue_ahead": round(measured_queue_ahead, 6),
            "score": round(score, 4),
            "v_queue": round(v_queue_value, 4),
            "timestamp": ts,
            "status": "LIVE",
            "is_dry_run": res.is_dry_run,
            "is_taker": False,
        }

        self.locked_cash = self._compute_locked_cash()
        if was_replacement and hasattr(self, "_market_reprice_timestamps"):
            self._market_reprice_timestamps.append(float(ts))
        self._emit_event(
            "quote_placed",
            {
                "quote_id": qid,
                "order_id": res.order_id,
                "asset_id": token_id,
                "side": side,
                "price": price,
                "size": requested_size,
                "queue_ahead": round(measured_queue_ahead, 6),
                "dry_run": bool(res.is_dry_run),
                "place_rtt_ms": round(place_rtt_ms, 3),
            },
        )

        # Persist the quote before the landing re-read: the ledger records the
        # order even when it fills inside its own flight.
        self._persist_quote_row(qid, ts)

        # Landing re-read: book any fill that already happened during the
        # flight at the venue's own price, and do not leave a phantom resting
        # quote behind for an order that filled immediately.
        landing = self._read_order_at_landing(str(res.order_id))
        if landing is not None:
            fill_rec, _unreadable, _terminal = self._reconcile_order_from_record(
                self.active_quotes[qid], landing, ts, "landing re-read"
            )
            if fill_rec is not None:
                self.flush_ledger()
            matched = float(self.active_quotes[qid].get("size_matched", 0.0) or 0.0)
            if matched >= requested_size - 1e-9:
                self._release_reserved_cash(self.active_quotes[qid])
                self.mark_quote_row(qid, "FILLED")
                self.active_quotes.pop(qid, None)
                self.micro_risk.on_cancel(token_id, str(res.order_id))
                self.locked_cash = self._compute_locked_cash()
        return

    def _should_requeue_to_back(
        self,
        *,
        qid: str,
        existing: dict[str, Any],
        tok: str,
        side: str,
        price: float,
        requested_size: float,
        token_mid: float,
        ts: float,
    ) -> bool:
        """Return True when resetting a front-exposed order behind ``q_behind`` clears reset cost."""
        mig = getattr(self, "migration_engine", None)
        queue_fn = getattr(getattr(self, "micro_risk", None), "queue_progress", None)
        oid = str(existing.get("order_id") or "")
        if mig is None or queue_fn is None or not oid:
            return False
        prog = queue_fn(oid)
        if prog is None:
            return False

        behind_first = getattr(self, "_behind_first_seen_ts", None)
        if behind_first is None:
            behind_first = {}
            self._behind_first_seen_ts = behind_first
        last_requeue = getattr(self, "_last_back_requeue_ts", None)
        if last_requeue is None:
            last_requeue = {}
            self._last_back_requeue_ts = last_requeue

        behind = max(0.0, float(prog.level_size) - float(prog.ahead) - float(requested_size))
        if behind + 1e-6 < float(requested_size):
            behind_first.pop(qid, None)
            return False
        if qid not in behind_first:
            behind_first[qid] = float(ts)
        behind_persistence_s = max(0.0, float(ts) - float(behind_first[qid]))

        raw_rtt_ms = getattr(getattr(self, "clob_client", None), "last_clob_rtt_ms", None)
        if raw_rtt_ms is None:
            raw_rtt_ms = getattr(self, "_last_clob_rtt_ms", None)
        try:
            rtt_s = float(raw_rtt_ms) / 1000.0 if raw_rtt_ms is not None else None
        except (TypeError, ValueError):
            rtt_s = None

        adverse_loss: float | None = None
        micro_risk = getattr(self, "micro_risk", None)
        markout_tbl = getattr(micro_risk, "_markout", None)
        if markout_tbl is not None and hasattr(markout_tbl, "markout"):
            tick = float(getattr(self, "tick_size", 0.0) or 0.0)
            if tick > 0.0:
                horizon_pref = getattr(micro_risk, "horizon_seconds", None)
                m_val = markout_tbl.markout(float(horizon_pref), tick) if horizon_pref is not None else None
                if m_val is None and hasattr(markout_tbl, "supported_horizons"):
                    horizons = markout_tbl.supported_horizons(tick)
                    if horizons:
                        m_val = markout_tbl.markout(float(horizons[-1]), tick)
                if m_val is not None:
                    # MakerMarkout stores adverse drift paid after a fill as a positive number.
                    adverse_loss = max(0.0, float(m_val))

        half_spread_cents = max(0.0, float(order_spread_cents(price, token_mid, side)))
        try:
            daily_rate = float(self.get_current_daily_yield() or 0.0)
        except Exception:
            daily_rate = 0.0
        if daily_rate <= 0.0:
            daily_rate = float(getattr(self, "daily_reward_rate", 0.0) or 0.0)

        order_age_s = max(0.0, float(ts) - float(existing.get("timestamp", ts)))
        last_req_ts = last_requeue.get(qid)
        since_req_s = order_age_s if last_req_ts is None else max(0.0, float(ts) - float(last_req_ts))
        jitter_s = (zlib.crc32(f"{self.condition_id}:{qid}".encode()) % 3500) / 1000.0

        decision = mig.queue_model.evaluate_back_requeue(
            quote_size=requested_size,
            ahead_now=float(prog.ahead),
            initial_ahead=float(prog.initial_ahead),
            level_size=float(prog.level_size),
            half_spread_cents=half_spread_cents,
            daily_reward_rate_usd=daily_rate,
            rtt_seconds=rtt_s,
            order_age_seconds=order_age_s,
            time_since_last_requeue_seconds=since_req_s,
            behind_persistence_seconds=behind_persistence_s,
            adverse_loss_per_share_usd=adverse_loss,
            jitter_seconds=jitter_s,
        )
        if not decision.should_requeue:
            return False

        last_requeue[qid] = float(ts)
        behind_first.pop(qid, None)
        logger.info(
            f"[QUEUE REQUEUE] {qid}: ahead {decision.ahead_now:.1f}->{decision.ahead_after:.1f} "
            f"(behind={decision.behind_now:.1f}, saved=${decision.expected_saved_loss_usd:.5f} "
            f"> reset=${decision.reset_cost_usd:.5f})"
        )
        return True

    def _try_clear_existing_quote(
        self,
        qid: str,
        quote_data: dict[str, Any],
        token_id: str,
        ts: float,
        note: str,
        *,
        emit_event: bool = True,
    ) -> bool:
        """Cancel ``quote_data`` and reconcile any partial/full fill before removing it."""
        order_id = str(quote_data.get("order_id", "") or "")
        if not order_id:
            self.active_quotes.pop(qid, None)
            return True
        cancel_rtt_s = self._venue_rtt_s()
        if cancel_rtt_s is None:
            logger.error(
                f"Cancel of {qid} order {order_id} refused: the CLOB round trip is "
                "unmeasured, so the cancel's landing cannot be timed; keeping the "
                "order tracked and fillable"
            )
            self._emit_event(
                "venue_rtt_unmeasured",
                {"quote_id": qid, "order_id": order_id, "action": "cancel"},
            )
            return False
        cancel_started = time.perf_counter()
        cancelled = self.clob_client.cancel_order(order_id)
        cancel_elapsed_s = time.perf_counter() - cancel_started
        cancel_rtt_ms = cancel_elapsed_s * 1000.0
        if cancel_rtt_ms > 0.0:
            self._last_clob_rtt_ms = cancel_rtt_ms
        # The resting order stays live and fillable for the whole flight; read
        # it only once that flight has been paid.
        self._wait_venue_flight(max(0.0, cancel_rtt_s - cancel_elapsed_s))
        reconciled_fill = None
        is_terminal = False
        if hasattr(self, "_reconcile_missing_order_before_drop"):
            reconciled_fill, is_terminal = self._reconcile_missing_order_before_drop(
                quote_data, ts, note
            )
        if reconciled_fill is not None:
            self.flush_ledger()
        if cancelled or is_terminal:
            self._release_reserved_cash(quote_data)
            self.mark_quote_row(qid, "FILLED" if (is_terminal and not cancelled) else "CANCELLED")
            self.active_quotes.pop(qid, None)
            if token_id:
                self.micro_risk.on_cancel(token_id, order_id)
            self.locked_cash = self._compute_locked_cash()
            if emit_event:
                self._emit_event(
                    "quote_cancelled",
                    {
                        "quote_id": qid,
                        "order_id": order_id,
                        "asset_id": quote_data.get("token_side"),
                        "cancel_rtt_ms": round(cancel_rtt_ms, 3),
                    },
                )
            return True
        quote_data["status"] = "CANCELLING"
        return False

    def _cancel_quote(self, qid: str) -> None:
        """Cancel one resting quote, removing it from local state only on confirmation."""
        quote_data = self.active_quotes.get(qid)
        if not quote_data:
            return
        token_side = str(quote_data.get("token_side", "")).upper()
        token_id = (
            self.asset_id_yes
            if token_side == "YES"
            else (self.asset_id_no if token_side == "NO" else "")
        )
        order_id = str(quote_data.get("order_id", "") or "")
        if not self._try_clear_existing_quote(
            qid, quote_data, token_id, time.time(), "pre-cancel order state", emit_event=True
        ):
            logger.warning(f"Cancel of order {order_id} ({qid}) was not confirmed; keeping local tracking")
