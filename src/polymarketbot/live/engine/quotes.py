"""Maker quote placement and cancellation."""

from __future__ import annotations

import math
import time
import zlib
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.scoring import (
    order_spread_cents,
    quadratic_order_score,
)
from polymarketbot.strategy.sizing import minimum_pair_shares
from polymarketbot.strategy.venue.clob import ClobAPIError

logger = get_logger("real_money_engine")


class QuoteMixin:
    """Quote lifecycle on the live CLOB."""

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
        # Shares are whole units. The risk manager may return a fractional
        # approval (e.g. 19.68 from a cash ratio); flooring here is the last
        # integer conversion before the venue, so a float artefact becomes 19
        # and is then refused deliberately below the rewards minimum rather
        # than silently suppressed at the venue layer.
        requested_size = float(math.floor(float(approved_size) + 1e-9))
        min_order_usd = float(getattr(self, "min_order_usd", 0.0) or 0.0)
        # The integer, per-leg floor: n >= rewards_min_size and n * price >=
        # the venue's per-order notional on this leg. The requested count is
        # floored once, so a fractional approval (19.68) becomes 19 and is
        # refused here only if the whole-share floor genuinely cannot be met.
        floor_shares = minimum_pair_shares(
            rewards_min_size=float(self.rewards_min_size),
            min_order_usd=min_order_usd,
            leg_prices=[price],
        )
        below_min_shares = requested_size + 1e-9 < math.ceil(
            float(self.rewards_min_size) - 1e-9
        )
        below_min_usd = floor_shares > 0 and requested_size + 1e-9 < floor_shares
        if below_min_usd:
            reason_code = "REWARD_MIN_SIZE" if below_min_shares else "ORDER_MIN_NOTIONAL"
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
                    f"integer size {requested_size:.0f} shares is below the "
                    f"whole-share floor {floor_shares} "
                    f"(rewards_min_size={self.rewards_min_size:.2f}, "
                    f"min_order_usd=${min_order_usd:.2f}, leg price {price:.4f}; "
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

        place_started = time.perf_counter()
        res = self.clob_client.place_order(
            token_id=token_id,
            side=side,
            price=price,
            size=requested_size,
            tick_size=self.tick_size,
            neg_risk=self.neg_risk,
            fee_rate_bps=self.fee_rate_bps,
            min_order_usd=self.min_order_usd,
            post_only=True,
        )
        place_rtt_ms = (time.perf_counter() - place_started) * 1000.0

        if not res.success:
            logger.warning(f"Failed to place live CLOB quote {qid}: {res.error_message}")
            self.active_quotes.pop(qid, None)
            return

        self._reserve_cash_for_buy(requested_size, price)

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

        # Persist quote to SQLite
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
                    tok,
                    side,
                    price,
                    requested_size,
                    round(measured_queue_ahead, 6),
                    score,
                    "LIVE",
                ),
            )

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
        cancel_started = time.perf_counter()
        cancelled = self.clob_client.cancel_order(order_id)
        cancel_rtt_ms = (time.perf_counter() - cancel_started) * 1000.0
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
