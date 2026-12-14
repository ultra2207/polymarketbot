"""Fees, marketable pricing and Tier 2 de-skew execution."""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path

from polymarketbot.fees import FeeScheduleUnreadable, maker_fee_rebate, taker_fee
from polymarketbot.live.engine.lifecycle import venue_lot_shares
from polymarketbot.live.engine.markout import RealMoneyFillRecord
from polymarketbot.logs import get_logger
from polymarketbot.strategy.onchain.ctf import load_measured_block_interval_s
from polymarketbot.strategy.reward.deskew import DeSkewDecision, DeSkewPathway
from polymarketbot.strategy.sizing import (
    CLOB_MIN_ORDER_NOTIONAL_USD,
    CLOB_MIN_ORDER_SHARES,
)

logger = get_logger("real_money_engine")

# The same persisted measurements the rest of the stack prices flights with.
CLOB_RTT_PATH = Path("data/derived/clob_rtt.json")
LOCAL_LATENCY_PATH = Path("data/derived/local_latency.json")


def persisted_clob_rtt_s() -> float | None:
    """Persisted CLOB round trip p50, or ``None`` when nothing was measured.

    ``clob_rtt.json`` is the latency probe's own sample; ``local_latency.json``
    is its full report, whose ``clob_time`` endpoint is the legacy reading.
    """
    try:
        payload = json.loads(CLOB_RTT_PATH.read_text(encoding="utf-8"))
        p50_ms = payload.get("p50_ms")
        if isinstance(p50_ms, (int, float)) and float(p50_ms) > 0.0:
            return float(p50_ms) / 1000.0
    except (OSError, ValueError, TypeError):
        pass
    try:
        payload = json.loads(LOCAL_LATENCY_PATH.read_text(encoding="utf-8"))
        endpoints = payload.get("endpoints") or {}
        ms = (endpoints.get("clob_time") or {}).get("ttfb_p50_ms")
        if isinstance(ms, (int, float)) and float(ms) > 0.0:
            return float(ms) / 1000.0
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return None


@dataclass(frozen=True)
class Tier2Flight:
    """The measured intervals a Tier-2 order is in flight for, in seconds.

    ``total_s`` is exactly what was slept: the CLOB round trip, the venue's
    published taker hold, and (for a synthetic merge) the Polygon block
    interval. Keeping the parts is what lets the flight log be checked against
    the sleeps instead of restating a single number.
    """

    clob_rtt_s: float
    taker_delay_s: float
    block_s: float = 0.0

    @property
    def total_s(self) -> float:
        return self.clob_rtt_s + self.taker_delay_s + self.block_s


class DeskewMixin:
    """Tier 2 emergency de-skew and the fee helpers it uses."""

    def _taker_fee(self, size: float, price: float) -> float:
        """Exchange taker fee for a fill, from this market's measured schedule."""
        if size <= 0.0 or price <= 0.0:
            return 0.0
        schedule = getattr(self, "fee_schedule", None)
        if schedule is None:
            raise FeeScheduleUnreadable(
                "no fee schedule on the engine; refusing to price a taker fill as free"
            )
        return taker_fee(size, price, schedule)

    def _maker_rebate(self, size: float, price: float) -> float:
        """Exchange maker rebate for a resting maker fill.

        The venue rebate rate is the schedule's ``rebate_rate``; a caller may
        pass a measured override. There is no percentage default.
        """
        if size <= 0.0 or price <= 0.0:
            return 0.0
        schedule = getattr(self, "fee_schedule", None)
        if schedule is None:
            raise FeeScheduleUnreadable(
                "no fee schedule on the engine; refusing to book a maker rebate"
            )
        return maker_fee_rebate(
            price,
            size,
            schedule,
            maker_rebate_share_pct=getattr(self, "maker_rebate_share_pct", None),
        )

    def _measured_clob_rtt_s(self) -> float | None:
        """This engine's own flight, the client's sample, or a fresh probe.

        The persisted ``data/derived/clob_rtt.json`` p50 is not a substitute:
        it is a different process's sample on a different network. A dry-run
        adapter has no wire to pay, so it is zero; a live client that exposes no
        usable measurement returns ``None`` and the cross is refused rather than
        executed at zero latency.

        A simulated venue publishes the flight it is going to simulate, so that
        sample wins there; the engine's own landing time is the fallback and, on
        a live venue, the primary. Both are written only by a confirmed venue
        action: a place the venue rejected never landed and its wall time is not
        a round trip.
        """
        client = getattr(self, "clob_client", None)
        if getattr(self, "dry_run", True) or getattr(client, "dry_run", False):
            return 0.0
        # This engine's own landing time is only written by a *confirmed*
        # placement (a place the venue rejected has paid no round trip), and a
        # simulated venue publishes the flight it is going to simulate. Read
        # that one first for a simulated venue: run 2026-12-10 20:37 logged
        # 5909 "0.000s measured landing time" flights inside six seconds because
        # a rejected place overwrote the engine's sample with its own
        # sub-millisecond local time.
        own = self._rtt_seconds(getattr(self, "_last_clob_rtt_ms", None))
        venue = self._rtt_seconds(getattr(client, "last_clob_rtt_ms", None))
        if getattr(client, "is_simulated", False) is True:
            if venue is not None:
                return venue
            if own is not None:
                return own
        else:
            if own is not None:
                return own
            if venue is not None:
                return venue
        probe = getattr(client, "measure_clob_rtt_ms", None)
        if callable(probe):
            try:
                seconds = self._rtt_seconds(probe())
            except Exception as exc:  # noqa: BLE001 - a failed probe is unmeasured
                logger.warning(f"CLOB round-trip measurement failed: {exc}")
                seconds = None
            if seconds is not None:
                return seconds
        return None

    @staticmethod
    def _rtt_seconds(value: object) -> float | None:
        """Positive measured milliseconds as seconds, or ``None``."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        milliseconds = float(value)
        if not math.isfinite(milliseconds) or milliseconds <= 0.0:
            return None
        return milliseconds / 1000.0

    def _taker_delay_s(self) -> float:
        """Published taker hold this market applies to a marketable order, or 0.

        The venue holds a marketable order (250 ms on selected crypto/finance
        up-down markets, ``site/concepts/order-lifecycle.md``) and the order is
        not cancellable while it is in flight, so the landing decision has to
        wait for it as well as the round trip. The client read resolves an
        unpublished duration to that documented protocol hold
        (``reads.ITODE_TAKER_HOLD_S``); a client still returning
        ``(True, None)`` refuses the cross — treating it as zero was the
        fabricated latency this engine no longer allows.
        """
        read = getattr(self.clob_client, "get_taker_delay_s", None)
        if not callable(read):
            return 0.0
        applies, delay_s = read(self.condition_id)
        if applies and delay_s is None:
            logger.error(
                f"Tier 2 cross refused: {self.condition_id[:12]} applies a taker delay "
                "but publishes no duration"
            )
            raise ValueError("taker delay applies but is unmeasured")
        return float(delay_s or 0.0)

    def _await_tier2_landing(
        self, pathway: DeSkewPathway, *, purpose: str = "the cross is priced"
    ) -> Tier2Flight | None:
        """Pay the measured flight before the cross can land; ``None`` = refused.

        A taker order changes nothing at decision time: it first travels the
        measured CLOB round trip. A synthetic merge also waits for the measured
        Polygon block interval, because the merge is an on-chain call. An
        unmeasured flight refuses the cross instead of executing it at 0 ms.

        ``purpose`` names what the pause is paid for. The shutdown flatten also
        pays a CLOB round trip to re-read a book - that is not a cross, and
        logging it as one put three phantom "Tier 2 flight" lines in run 4
        (2026-12-10 04:29-05:33, which placed no order at all).
        """
        rtt = self._measured_clob_rtt_s()
        if rtt is None or (float(rtt) <= 0.0 and not getattr(self, "dry_run", False)):
            logger.error(
                "Tier 2 cross refused: no measured CLOB round trip "
                f"({CLOB_RTT_PATH} / {LOCAL_LATENCY_PATH} carry no p50)"
                if rtt is None
                else "Tier 2 cross refused: the measured CLOB round trip is "
                "0.000s, so the cross cannot be given a landing time"
            )
            return None
        try:
            hold = self._taker_delay_s()
        except ValueError:
            return None
        block = 0.0
        if pathway == DeSkewPathway.SYNTHETIC_MERGE:
            measured_block = load_measured_block_interval_s()
            if measured_block is None:
                logger.error(
                    "Tier 2 synthetic merge refused: the Polygon block interval is "
                    "unmeasured, so the merge cannot be given a landing time"
                )
                return None
            block = float(measured_block)
        # Every interval was measured before the first sleep, so a refused
        # cross never pays part of a flight it will not take.
        time.sleep(float(rtt))
        if hold > 0.0:
            time.sleep(hold)
        if block > 0.0:
            time.sleep(block)
        flight = Tier2Flight(clob_rtt_s=float(rtt), taker_delay_s=hold, block_s=block)
        # This is the pause paid *before* anything is sent, so the line must not
        # read as a submission. Run 2026-12-09 09:57:57 logged five of these in
        # one second (five engines flattening in parallel, one 0.188 s pause
        # each) and the wording made them look like five simultaneous orders;
        # the actual submit/fill is logged by the caller after ``place_order``.
        logger.info(
            f"Tier 2 flight ({pathway.value}): paying {flight.total_s:.3f}s measured "
            f"landing time before {purpose} "
            f"(clob rtt {flight.clob_rtt_s:.3f}s + taker delay {flight.taker_delay_s:.3f}s "
            f"+ block {flight.block_s:.3f}s = {flight.total_s:.3f}s)"
        )
        return flight

    def _marketable_price(self, token_side: str, side: str) -> float | None:
        bid, ask = self.get_best_bid_ask(token_side)
        price = ask if str(side).upper() == "BUY" else bid
        if price is None or not (0.0 < price < 1.0):
            return None
        return price

    def _max_cross_spread(self) -> float:
        """Widest displayed spread a DIRECT_CROSS SELL may cross into.

        The venue's paying band for this market, floored at 5¢: crossing a
        wider book than the band the pool pays inside spends more spread than
        the accrual the exit protects. Shared by the pre-flight gate and the
        landing re-check so both read one bound.

        TEST-ONLY: a pinned-basket run may pin
        ``_test_max_cross_spread_override`` on the engine (see
        ``--test-max-cross-spread``) to force every cross through the
        pre-flight defer path; production engines never carry it.
        """
        override = getattr(self, "_test_max_cross_spread_override", None)
        if override is not None:
            return float(override)
        return max(0.05, float(getattr(self, "rewards_max_spread", 4.5)) / 100.0)

    def _executable_spread(self, token_side: str) -> float:
        """Two-sided spread at decision time, or ``0.0`` when no full book."""
        read = getattr(self, "get_best_bid_ask", None)
        if not callable(read):
            return 0.0
        try:
            bid, ask = read(token_side)
        except (AttributeError, TypeError, ValueError):
            return 0.0
        if bid is None or ask is None:
            return 0.0
        return max(0.0, float(ask) - float(bid))

    def _displayed_executable_depth(
        self, target_token: str, target_side: str, price: float
    ) -> float | None:
        """Shares displayed at or better than the executable price.

        ``None`` means this engine carries no depth snapshot for the token. The
        live feed writes ``_book_depth`` with the same snapshot that stamps
        book freshness, so a live cross always has one; a stub engine that only
        seeded ``_best_bids`` cannot prove any depth and is bounded by its own
        fitted quote size instead of an invented number.
        """
        tok = str(target_token).upper()
        side = str(target_side).upper()
        bids, asks = (getattr(self, "_book_depth", {}) or {}).get(tok, ([], []))
        levels = bids if side == "SELL" else asks
        if not levels:
            return None
        tick = max(0.0, float(getattr(self, "tick_size", 0.0) or 0.0))
        tolerance = max(1e-9, tick / 2.0)
        depth = 0.0
        for level in levels:
            try:
                level_price = float(level[0])
                level_size = float(level[1])
            except (TypeError, ValueError, IndexError):
                continue
            if not (math.isfinite(level_price) and math.isfinite(level_size)):
                continue
            if level_size <= 0.0:
                continue
            at_executable = (
                side == "SELL" and level_price >= float(price) - tolerance
            ) or (
                side == "BUY" and level_price <= float(price) + tolerance
            )
            if at_executable:
                depth += level_size
        return depth

    def _taker_cross_plan(
        self, target_size: float, target_token: str, target_side: str, price: float
    ) -> tuple[float, float, str | None]:
        """``(size, limit_price, refusal)`` for a Tier-2 taker sweep.

        A taker order is a sweep, not a single hit on the touch: every level at
        or better than the limit the order is placed at gets matched, so the
        size the book can absorb is the cumulative displayed depth inside the
        measured band, and the limit is the deepest level that depth needs.
        Capping the order at the size resting *at the touch* was run 6's
        sub-minimum chunk (2026-12-10 12:07-12:11: "Tier 2 size bounded by
        displayed depth: target 1306.06 -> 5.00 SELL YES @ $0.315", then "Tier 2
        taker order rejected: below min_order_usd" on $1.58 of notional).

        ``price`` stays the touch: it is the slippage and cash measurement. The
        returned limit is what the order must be placed at, and the notional at
        that limit is the venue's own ``min_order_usd`` test - a cross that
        cannot clear it is refused here, before any flight is paid, instead of
        being sent for the venue to reject. ``None`` depth keeps an oversized
        order from firing into an unmeasured book.
        """
        size = max(0.0, float(target_size))
        touch = float(price)
        side = str(target_side).upper()
        token = str(target_token).upper()
        if size <= 0.0:
            return 0.0, touch, "no size left for the Tier 2 cross"
        depth = self._displayed_executable_depth(target_token, target_side, touch)
        if depth is None:
            quote_size = max(0.0, float(getattr(self, "quote_size", 0.0) or 0.0))
            if quote_size <= 0.0:
                return 0.0, touch, (
                    f"displayed depth at ${touch:.3f} is unmeasured and the "
                    "engine carries no fitted quote size to bound the cross"
                )
            if size > quote_size + 1e-9:
                return 0.0, touch, (
                    f"displayed depth at ${touch:.3f} is unmeasured and "
                    f"{size:.2f} shares exceed the fitted quote size {quote_size:.2f}"
                )
            return size, touch, None
        if depth <= 0.0:
            return 0.0, touch, (
                f"no displayed depth at the executable ${touch:.3f} "
                f"for {side} {token}"
            )
        tick = max(1e-6, float(getattr(self, "tick_size", 0.0) or 0.0))
        tolerance = max(1e-9, tick / 2.0)
        # Never walk further than one measured reward-band width past the touch:
        # the same band the shutdown flatten exits inside, so no price is
        # invented and the sweep cannot dump through an empty vacuum.
        band = max(
            0.05, float(getattr(self, "rewards_max_spread", 4.5) or 4.5) / 100.0
        )
        bids, asks = (getattr(self, "_book_depth", {}) or {}).get(token, ([], []))
        levels = bids if side == "SELL" else asks
        walked: list[tuple[float, float]] = []
        for level in levels:
            try:
                level_price = float(level[0])
                level_size = float(level[1])
            except (TypeError, ValueError, IndexError):
                continue
            if not (math.isfinite(level_price) and math.isfinite(level_size)):
                continue
            if level_size <= 0.0:
                continue
            if side == "SELL":
                in_band = touch - band - tolerance <= level_price <= touch + tolerance
            else:
                in_band = touch - tolerance <= level_price <= touch + band + tolerance
            if in_band:
                walked.append((level_price, level_size))
        walked.sort(key=lambda lv: -lv[0] if side == "SELL" else lv[0])
        absorbed = 0.0
        limit_price = touch
        for level_price, level_size in walked:
            absorbed += level_size
            limit_price = level_price
            if absorbed >= size - 1e-9:
                break
        absorbed = min(size, absorbed)
        if absorbed <= 0.0:
            return 0.0, touch, (
                f"no displayed depth at the executable ${touch:.3f} "
                f"for {side} {token}"
            )
        # The limit stays the displayed level price: it is already a marketable
        # value the venue accepts, and re-gridding it to the tick would move the
        # limit off the level the sweep has to match.
        limit_price = float(limit_price)
        # ``min_order_usd`` is the legacy attribute name for the venue's
        # published ``orderMinSize``, a SHARE count (Gamma publishes 5), not
        # dollars. The venue enforces both a share floor and a $1 notional
        # floor per order, so check the sweep against each in its own unit.
        published_shares = float(getattr(self, "min_order_usd", 0.0) or 0.0)
        min_order_shares = max(CLOB_MIN_ORDER_SHARES, published_shares)
        notional = absorbed * limit_price
        if absorbed + 1e-9 < min_order_shares:
            return 0.0, limit_price, (
                f"displayed depth {absorbed:.2f} shares is below the venue "
                f"minimum {min_order_shares:.2f} shares; no cross clears it"
            )
        if notional + 1e-9 < CLOB_MIN_ORDER_NOTIONAL_USD:
            return 0.0, limit_price, (
                f"displayed depth {absorbed:.2f} @ ${limit_price:.3f} = "
                f"${notional:.4f} notional is below the ${CLOB_MIN_ORDER_NOTIONAL_USD:.2f} "
                "venue minimum; no cross can clear it"
            )
        if absorbed < size - 1e-9:
            logger.warning(
                f"Tier 2 sweep bounded by displayed depth: target {size:.2f} -> "
                f"{absorbed:.2f} {side} {token} @ limit ${limit_price:.3f}"
            )
        return absorbed, limit_price, None

    def _landing_slippage_refusal(
        self,
        decision_price: float,
        landing_price: float,
        target_side: str,
        decision_spread: float,
        *,
        at_landing: bool = True,
    ) -> str | None:
        """Refuse a cross whose landing price moved past its measured slippage.

        Measured slippage is the decision-time half-spread plus the market's
        taker fee per share. A taker order that lands further against the
        decision than that has paid more than the edge it was routed on.
        """
        price = float(decision_price)
        side = str(target_side).upper()
        adverse = (
            price - float(landing_price)
            if side == "SELL"
            else float(landing_price) - price
        )
        fee_per_share = 0.0
        schedule = getattr(self, "fee_schedule", None)
        if schedule is not None and float(getattr(schedule, "rate", 0.0) or 0.0) > 0.0:
            fee_per_share = (
                float(schedule.rate)
                * ((price * (1.0 - price)) ** float(getattr(schedule, "exponent", 1.0)))
            )
        allowed = max(0.0, float(decision_spread)) / 2.0 + fee_per_share
        if adverse > allowed + 1e-9:
            where = " at landing" if at_landing else ""
            return (
                f"landing{where} moved {adverse * 100.0:.3f}c/sh against the "
                f"{side} past measured slippage {allowed * 100.0:.3f}c/sh "
                "(decision half-spread + taker fee)"
            )
        return None

    def _deskew_order_filled_size(self, order: dict) -> float:
        """Actual shares booked/size-matched for a Tier-2 deskew order."""
        order_id = str(order.get("order_id", "") or "")
        filled = 0.0
        for record in getattr(self, "fills_history", []) or []:
            if order_id and str(getattr(record, "order_id", "") or "") == order_id:
                filled += float(getattr(record, "fill_size", 0.0) or 0.0)
        qid = str(order.get("quote_id", "") or "")
        tracked = (getattr(self, "active_quotes", {}) or {}).get(qid) if qid else None
        if tracked is not None and str(tracked.get("order_id", "")) == order_id:
            filled = max(filled, float(tracked.get("size_matched", 0.0) or 0.0))
        filled = max(filled, float(order.get("filled", 0.0) or 0.0))
        return filled

    def _tier2_target_size(
        self, decision: DeSkewDecision, target_token: str, target_side: str
    ) -> float:
        """De-skew cross size after every cap the live order must respect.

        Shared by the live and dry-run paths so the simulated cross cannot book
        a size the live engine would have clamped away.

        The cross is an emergency inventory exit, so its size is the inventory
        the optimizer sized, bounded only by measured and configured limits: the
        displayed depth the sweep can walk (:meth:`_taker_cross_plan`, applied by
        the caller), the configured quote-size and inventory caps,
        and the shares actually owned when shorting is disabled. A multiple of
        the resting quote size is deliberately *not* one of them: a one-sided
        11255-share fill on 2026-12-10 was clamped to two quotes per 30 s
        attempt, an hour of crossings for inventory that had to leave at once.
        """
        target_size = max(0.0, float(decision.target_size))
        max_quote_shares = float(
            getattr(self.risk_manager.config, "max_quote_size_shares", 0.0) or 0.0
        )
        if max_quote_shares > 0.0:
            target_size = min(target_size, max_quote_shares)
        if target_side == "SELL" and not bool(
            getattr(self.risk_manager.config, "allow_short", False)
        ):
            owned = self.shares_yes if target_token == "YES" else self.shares_no
            target_size = min(target_size, max(0.0, owned))
        if getattr(self, "_rotation_pending", False):
            # Per-share rotation clock (operator-stated 2026-12-12): while
            # this slot rotates out, a cross may only exit shares whose
            # fill lot is mature (>=300s); immature tranches stay under
            # de-skew and exit as each lot matures. New LR investment is
            # already halted by the rotation trigger.
            held_token = (
                target_token
                if target_side == "SELL"
                else ("NO" if str(target_token).upper() == "YES" else "YES")
            )
            mature_fn = getattr(self, "_mature_lot_qty", None)
            if callable(mature_fn):
                target_size = min(
                    target_size,
                    max(0.0, float(mature_fn(held_token, time.time()))),
                )
        return target_size

    def _cancel_replaced_tier2_quotes(self, target_token: str, target_side: str) -> float:
        """Cancel the resting BUY quotes a Tier-2 BUY cross replaces on this market.

        The cross takes the place of this engine's own bids on the market - the
        same-token bid and the opposite-leg bid the cross completes - so the
        collateral those bids reserve is capital the cross recycles, not new
        capital. Only a confirmed cancellation releases it (``_cancel_quote``
        leaves an unconfirmed order tracked), and the caller must re-read the
        buy headroom afterwards. Returns the notional released.
        """
        if str(target_side).upper() != "BUY":
            return 0.0
        market = str(getattr(self, "condition_id", "") or "")
        replaced: list[str] = []
        for qid, qdata in list(self.active_quotes.items()):
            if str(qdata.get("side", "")).upper() != "BUY":
                continue
            if bool(qdata.get("is_taker", False)):
                continue
            quote_market = str(qdata.get("market", market) or "")
            if market and quote_market and quote_market != market:
                continue
            replaced.append(str(qid))
        released = 0.0
        for qid in replaced:
            qdata = self.active_quotes.get(qid) or {}
            remaining = max(
                0.0, float(qdata.get("size", 0.0) or 0.0) - float(qdata.get("size_matched", 0.0) or 0.0)
            )
            price = float(qdata.get("price", 0.0) or 0.0)
            self._cancel_quote(qid)
            if qid not in self.active_quotes and remaining > 0.0 and 0.0 < price < 1.0:
                released += remaining * price
        if replaced:
            logger.warning(
                f"Tier 2 {target_side} {target_token} cross replaces {len(replaced)} "
                f"resting BUY quote(s) on {market[:12]}: ${released:.4f} collateral released"
            )
        return released

    def _taker_buy_headroom(
        self, target_token: str, target_size: float, target_price: float
    ) -> float:
        """Spendable notional for a taker BUY, pair completion included.

        The coordinator charges a slice for inventory already spent *and* for
        the new leg; a cross that completes a one-sided pair must instead be
        funded like what it is: it releases the basis of the shares it pairs
        and only the unhedged remainder consumes slice cash, still capped by
        the venue's free collateral and the portfolio cap. Without a
        coordinator, the engine's own free cash is the bound.
        """
        coordinator = getattr(self, "_portfolio_coordinator", None)
        headroom = getattr(coordinator, "pair_completion_headroom", None)
        if callable(headroom):
            return float(headroom(self, target_token, target_size, target_price))
        return float(self.get_cash())

    def _taker_buy_headroom_parts(
        self, target_token: str, target_size: float, target_price: float
    ) -> dict[str, float] | None:
        """Each bound behind :meth:`_taker_buy_headroom`, or ``None`` if unmeasured."""
        coordinator = getattr(self, "_portfolio_coordinator", None)
        parts = getattr(coordinator, "pair_completion_headroom_parts", None)
        if not callable(parts):
            return None
        try:
            return parts(self, target_token, target_size, target_price)
        except (AttributeError, TypeError, ValueError):
            return None

    def _taker_risk_refusal(
        self, target_token: str, target_side: str, target_size: float, target_price: float
    ) -> str | None:
        """Capital/position approval for the Tier-2 taker leg.

        The maker path runs ``RiskManager.validate_quote``; the deskew cross
        does not place a resting quote, so the micro/queue gate does not apply,
        but the hard capital and position limits still do. A BUY can only spend
        cash that exists, and it cannot push the token or portfolio past the
        configured cost caps (the caps are already a refusal, not a resize, so
        the emergency exit size is never silently changed).

        A BUY that pairs existing opposite inventory is a complete set worth
        par, not new directional exposure: the shares it matches leave the
        measured inventory at the basis they were bought for, and only the
        unhedged remainder adds its price to the cap.
        """
        state = getattr(self.risk_manager, "portfolio_state", None)
        if bool(getattr(self.risk_manager, "kill_switch_active", False)) or bool(
            getattr(state, "is_halted", False)
        ):
            return "risk manager is halted or kill-switched"
        if target_side != "BUY":
            return None
        notional = float(target_size) * float(target_price)
        free_cash = self._taker_buy_headroom(target_token, target_size, target_price)
        if notional > free_cash + 1e-9:
            parts = self._taker_buy_headroom_parts(target_token, target_size, target_price)
            if parts is not None:
                # Say which bound actually bound it. Run 2026-12-09 04:40-04:53
                # logged "exceeds free cash $0.0000" while the wallet held ~$500
                # of free collateral: the zero was an exhausted slice, and the
                # venue balance was never read.
                return (
                    f"taker BUY ${notional:.4f} exceeds slice headroom "
                    f"${free_cash:.4f} (slice ${parts['slice']:.4f}, portfolio "
                    f"${parts['portfolio']:.4f}, venue free cash "
                    f"${parts['venue_free']:.4f})"
                )
            return f"taker BUY ${notional:.4f} exceeds free cash ${free_cash:.4f}"
        cfg = self.risk_manager.config
        owned = float(getattr(self, "shares_yes" if target_token == "YES" else "shares_no", 0.0) or 0.0)
        avg = float(getattr(self, "avg_cost_yes" if target_token == "YES" else "avg_cost_no", 0.0) or 0.0)
        opposite = "NO" if target_token == "YES" else "YES"
        owned_opposite = float(
            getattr(self, "shares_no" if opposite == "NO" else "shares_yes", 0.0) or 0.0
        )
        avg_opposite = float(
            getattr(self, "avg_cost_no" if opposite == "NO" else "avg_cost_yes", 0.0) or 0.0
        )
        matched = min(float(target_size), max(0.0, owned_opposite))
        unhedged = max(0.0, float(target_size) - matched)
        # The matched shares complete a held set: their purchase price is not
        # charged again (only the unhedged remainder adds directional cost).
        token_cost = max(0.0, owned) * avg + (unhedged * float(target_price))
        token_cap = getattr(cfg, "max_position_cost_per_market", None)
        if token_cap is not None and token_cost > float(token_cap) + 1e-9:
            return (
                f"taker BUY would take {target_token} cost to ${token_cost:.2f} "
                f"(cap ${float(token_cap):.2f})"
            )
        portfolio_cap = getattr(cfg, "max_portfolio_inventory_usd", None)
        if portfolio_cap is not None:
            # The engine's inventory is this market's inventory. The matched
            # opposite shares become a complete set, so only the unhedged
            # remainder adds to the directional inventory the cap bounds.
            after = max(
                0.0, float(self._inventory_value()) - matched * max(0.0, avg_opposite)
            ) + (unhedged * float(target_price))
            if after > float(portfolio_cap) + 1e-9:
                return (
                    f"taker BUY would take inventory to ${after:.2f} "
                    f"(cap ${float(portfolio_cap):.2f})"
                )
        return None

    def _tier2_refusal_interval_s(self) -> float:
        """Quiet period for a repeated refusal: the deskew re-attempt interval.

        A refused cross is retried on every quote tick otherwise, which logged
        the same decision twelve times in six seconds. The measured re-attempt
        interval already sets how often the deskew may act, so it also sets how
        often the identical refusal may be reported.
        """
        return max(0.0, float(getattr(self, "deskew_min_interval_s", 0.0) or 0.0))

    @staticmethod
    def _tier2_refusal_kind(refusal: str) -> str:
        """Stable reason class for a refusal, without the changing dollar value."""
        text = refusal.lower()
        if "kill-switched" in text or "halted" in text:
            return "risk_halt"
        if "free cash" in text:
            return "free_cash"
        if "min_order_usd" in text:
            return "below_venue_min"
        if "depth" in text:
            return "displayed_depth"
        if "slippage" in text:
            return "landing_slippage"
        if "spread" in text:
            return "wide_spread"
        if "savings" in text:
            return "negative_savings"
        if "inventory" in text:
            return "portfolio_inventory"
        return "market_cost"

    def _tier2_refusal_buckets(self, size: float, price: float) -> tuple[int, int]:
        """Whole-share and tick buckets: a book or size change is a new decision."""
        tick = float(getattr(self, "tick_size", 0.0) or 0.0)
        price_bucket = round(float(price) / tick) if tick > 0.0 else 0
        return round(float(size)), price_bucket

    def _tier2_refusal_suppressed(self, ts: float, size: float, price: float) -> bool:
        """Whether this exact refused decision was already reported this interval."""
        attempt = getattr(self, "_tier2_refusal_attempt", None)
        interval = self._tier2_refusal_interval_s()
        if attempt is None or interval <= 0.0:
            return False
        market, size_bucket, price_bucket, attempted_ts = attempt
        if market != str(getattr(self, "condition_id", "") or ""):
            return False
        wanted = self._tier2_refusal_buckets(size, price)
        return wanted == (size_bucket, price_bucket) and (ts - attempted_ts) < interval

    def _record_tier2_refusal(
        self, refusal: str, size: float, price: float, ts: float, *, at_landing: bool = False
    ) -> None:
        """Remember the refused decision and log it once per measured interval."""
        market = str(getattr(self, "condition_id", "") or "")
        size_bucket, price_bucket = self._tier2_refusal_buckets(size, price)
        self._tier2_refusal_attempt = (market, size_bucket, price_bucket, ts)
        logs = getattr(self, "_tier2_refusal_logs", None)
        if logs is None:
            logs = {}
            self._tier2_refusal_logs = logs
        # Price bucket deliberately excluded: in a moving book the price
        # changes every tick, so including it defeated the interval dedup
        # and re-warned the identical refusal per tick (measured 2026-12-13).
        key = (market, self._tier2_refusal_kind(refusal), size_bucket)
        last = logs.get(key)
        interval = self._tier2_refusal_interval_s()
        if last is not None and interval > 0.0 and (ts - last) < interval:
            return
        logs[key] = ts
        suffix = " at landing" if at_landing else ""
        logger.warning(f"Tier 2 de-skew refused{suffix}: {refusal}")

    def _record_deskew_attempt(
        self,
        decision: DeSkewDecision,
        ts: float,
        *,
        outcome: str,
        price: float,
        size: float,
    ) -> None:
        """Persist one Tier-2 attempt or landing to ``deskew_events``.

        Only an executed cross used to be written here, so a run whose de-skew
        never landed left the table empty: on 2026-12-10 three Tier-2 flights
        were paid at 01:22:55/56 and the landings were refused, which wrote
        nothing, and the 53 minutes of one-sided inventory before them wrote
        nothing either. The attempt and its landing outcome are the audit trail
        the de-skew is judged on, so each is written with the price and size it
        was decided at and the outcome it reached.
        """
        self._record_deskew_event(
            replace(
                decision,
                target_price=float(price),
                target_size=float(size),
                reason=f"{outcome} | {decision.reason}",
            ),
            ts,
        )

    def _execute_tier2_taker_deskew(self, decision: DeSkewDecision, ts: float) -> bool:
        """Execute Tier 2 emergency cross-spread taker execution on CLOB.

        Returns ``True`` if handled (or suppressed by cooldown/caps), or
        ``False`` when an empty bid-ask vacuum makes crossing destructive so
        the caller can fall back to passive de-skew.
        """
        target_token = str(decision.target_token).upper()
        target_side = str(decision.action_side).upper()
        if target_token not in ("YES", "NO") or target_side not in ("BUY", "SELL"):
            return True

        # Dust residual: a sub-minimum remainder left by a rounded fill
        # (measured 2026-12-13: 0.01sh after a 14.70/14.71 Tier-2 fill) can
        # never clear the $1 taker notional floor, so every retry is a
        # guaranteed refusal. Carry it (debug) instead of looping.
        if (
            float(decision.target_size) * float(decision.target_price)
            < CLOB_MIN_ORDER_NOTIONAL_USD
            and float(decision.target_size) < CLOB_MIN_ORDER_SHARES
        ):
            logger.debug(
                f"Tier 2 de-skew skipped: dust residual "
                f"{float(decision.target_size):.2f} {target_token} below venue "
                "minimums; carried"
            )
            return True

        # A cross that loses to holding is never executable, even if a stale
        # or externally supplied decision reaches the live path. The optimizer
        # already selects HOLD in that case; this is the execution-side guard.
        savings = float(decision.synthetic_savings_cents)
        if savings < 0.0:
            self._record_tier2_refusal(
                f"optimizer savings {savings:.3f}c/sh is negative versus holding; "
                "refusing the Tier 2 cross",
                float(decision.target_size),
                float(decision.target_price),
                ts,
            )
            return True

        if self.dry_run:
            self._execute_tier2_dry_run(decision, ts)
            return True

        if self.market_closed or (
            not self.trading_enabled and not getattr(self, "drain_halt", False)
        ):
            # A silent skip here is what made the 2026-12-10 drain opaque: the
            # emergency exit returned without a line, so the only trace of the
            # one-sided inventory was the shutdown flatten. Say it once per
            # state change; the exit itself still waits for trading to return.
            state = (
                f"trading_enabled={bool(self.trading_enabled)} "
                f"market_closed={bool(self.market_closed)} "
                f"drain_halt={bool(getattr(self, 'drain_halt', False))}"
                f" ({getattr(self, 'halt_reason', None)})"
            )
            if getattr(self, "_tier2_disabled_state", None) != state:
                self._tier2_disabled_state = state
                logger.warning(
                    f"Tier 2 de-skew skipped for {self.condition_id[:12]}: {state}; "
                    f"{target_token} inventory stays open until the next tick"
                )
            return True
        if not self.has_fresh_book(target_token):
            logger.warning(
                f"Tier 2 de-skew skipped for {self.condition_id[:12]}: {target_token} book is stale"
            )
            return True

        # Never stack taker orders: resolve the in-flight one first.
        residual_cap: float | None = None
        if self._deskew_order is not None:
            order = self._deskew_order
            age = ts - float(order.get("timestamp", 0.0) or 0.0)
            if age < self.deskew_min_interval_s:
                return True
            qid = str(order.get("quote_id", "") or "")
            order_id = str(order.get("order_id", "") or "")
            tracked = self.active_quotes.get(qid)
            if tracked is not None and str(tracked.get("order_id", "")) == order_id:
                self.sync_live_orders_and_fills(timestamp=ts)
                tracked = self.active_quotes.get(qid)
            if tracked is not None and str(tracked.get("order_id", "")) == order_id:
                # Still open. Keep the venue's matched-size count, and after
                # the retry interval cancel the unexecuted remainder rather
                # than leaving half an emergency exit resting unattended.
                matched = float(tracked.get("size_matched", 0.0) or 0.0)
                order["filled"] = max(float(order.get("filled", 0.0) or 0.0), matched)
                remaining = max(0.0, float(order.get("size", 0.0) or 0.0) - float(order["filled"]))
                if remaining > 1e-9:
                    self._cancel_quote(qid)
                    if qid in self.active_quotes:
                        logger.warning(
                            f"Tier 2 de-skew remainder {remaining:.2f} {target_token} "
                            "kept tracked: the venue did not confirm the cancel"
                        )
                        return True
            # Terminal, or the remainder was cancelled: reconcile the actual
            # fill once so no emergency exit is silently half-executed.
            target_before = float(order.get("target_size", order.get("size", 0.0)) or 0.0)
            filled = self._deskew_order_filled_size(order)
            residual = max(0.0, target_before - filled)
            logger.warning(
                f"Tier 2 de-skew fill reconciled: filled {filled:.2f} / target "
                f"{target_before:.2f} {target_side} {target_token}, residual "
                f"{residual:.2f}"
            )
            self._deskew_order = None
            if residual <= 1e-9:
                self._last_deskew_attempt_ts = ts
                return True
            residual_cap = residual

        if ts - self._last_deskew_attempt_ts < self.deskew_min_interval_s:
            return True

        marketable = self._marketable_price(target_token, target_side)
        if marketable is None:
            logger.warning(f"Tier 2 de-skew skipped: no valid {target_side} price for {target_token}")
            return True
        target_price = self.round_quote_price(marketable, target_token)
        decision_spread = self._executable_spread(target_token)

        target_size = self._tier2_target_size(decision, target_token, target_side)
        if residual_cap is not None:
            target_size = min(target_size, residual_cap)
        if target_size <= 0.0:
            logger.warning(
                f"Tier 2 de-skew skipped: size after caps is {target_size:.4f} for {target_token}"
            )
            return True
        target_size, _decision_limit, depth_refusal = self._taker_cross_plan(
            target_size, target_token, target_side, target_price
        )
        if depth_refusal is not None:
            self._record_tier2_refusal(depth_refusal, target_size, target_price, ts)
            return True

        # The same refused decision was retried on every quote tick. Suppress it
        # until the book price or the size actually changes, and until the
        # deskew re-attempt interval has elapsed; otherwise the gate is only
        # re-evaluated to emit another identical warning.
        if self._tier2_refusal_suppressed(ts, target_size, target_price):
            return True

        # Approve the cross before paying the measured flight. Sleeping the
        # ~1.6 s flight first meant every capital refusal still cost that sleep
        # on every quote tick. A Tier-2 BUY cross replaces this engine's own
        # bids on the market (the same-token bid and the opposite leg it
        # completes) by design, so they are cancelled unconditionally: their
        # reserved collateral is recycled capital, and a bid left resting after
        # the cross completes the pair fills again as a fresh one-sided
        # position. Run 7 (2026-12-10 12:47): the hedge bought YES 1,302 @
        # 0.2272, the resting YES bid stayed and filled 1,262 @ 0.233 six
        # seconds later, and the forced exit at 0.222 cost ~$15. The headroom is
        # recomputed by the gate below, after the cancellations have released
        # into the venue free balance.
        if target_side == "BUY":
            self._cancel_replaced_tier2_quotes(target_token, target_side)
        refusal = self._taker_risk_refusal(
            target_token, target_side, target_size, target_price
        )
        if refusal is not None:
            self._record_tier2_refusal(refusal, target_size, target_price, ts)
            return True

        # Pre-flight spread gate: a book already wider than the cross band at
        # decision time will still be wider at landing, so deferring here
        # saves the measured flight the landing check used to pay before
        # refusing (three paid flights in 0.52s on 2026-12-12). The landing
        # re-check below stays the guard for books that widen in flight.
        # Both defer paths arm the refusal suppression and the re-attempt
        # interval, so the next tick does not re-decide the same refusal.
        if decision.pathway == DeSkewPathway.DIRECT_CROSS and target_side == "SELL":
            _b_pre, _a_pre = self.get_best_bid_ask(target_token)
            if _b_pre is not None and _a_pre is not None:
                _spread_pre = float(_a_pre) - float(_b_pre)
                _max_cross_pre = self._max_cross_spread()
                if _spread_pre > _max_cross_pre + 1e-9:
                    _refusal_pre = (
                        f"spread ${_spread_pre:.3f} exceeds max cross "
                        f"spread ${_max_cross_pre:.3f}"
                    )
                    self._record_tier2_refusal(
                        _refusal_pre, target_size, target_price, ts
                    )
                    self._last_deskew_attempt_ts = ts
                    self._record_deskew_attempt(
                        decision,
                        ts,
                        outcome=(
                            f"deferred pre-flight: {_refusal_pre}, "
                            "passive fade instead"
                        ),
                        price=target_price,
                        size=target_size,
                    )
                    return False

        # The taker leg cannot land at decision time: pay the measured flight,
        # then price against the book that exists on arrival. The approval is
        # re-taken at that landing price and size; it never re-sleeps.
        flight = self._await_tier2_landing(decision.pathway)
        if flight is None:
            self._record_deskew_attempt(
                decision,
                ts,
                outcome="attempt refused: no measured landing time",
                price=target_price,
                size=target_size,
            )
            return True
        flight_s = flight.total_s
        landing_ts = ts + flight_s
        landing_price = self._marketable_price(target_token, target_side)
        if landing_price is None:
            self._record_deskew_attempt(
                decision,
                landing_ts,
                outcome=f"landing refused: no valid {target_side} price for {target_token}",
                price=target_price,
                size=target_size,
            )
            logger.warning(
                f"Tier 2 de-skew skipped: {target_token} book has no valid "
                f"{target_side} price at landing"
            )
            return True
        slippage_refusal = self._landing_slippage_refusal(
            target_price, landing_price, target_side, decision_spread
        )
        if slippage_refusal is not None:
            self._record_deskew_attempt(
                decision,
                landing_ts,
                outcome=f"landing refused: {slippage_refusal}",
                price=landing_price,
                size=target_size,
            )
            self._record_tier2_refusal(
                slippage_refusal, target_size, landing_price, ts, at_landing=True
            )
            return True
        # Never market-dump into an empty spread vacuum (e.g., $0.04 bid vs $0.39 ask);
        # defer to the passive Tier-1 fade instead. The defer arms the same
        # refusal suppression and re-attempt interval as every other landing
        # refusal: unarmed, the next tick re-paid the full flight and
        # re-refused on the identical spread.
        if decision.pathway == DeSkewPathway.DIRECT_CROSS and target_side == "SELL":
            b_now, a_now = self.get_best_bid_ask(target_token)
            if b_now is not None and a_now is not None:
                spread_now = float(a_now) - float(b_now)
                max_cross_spread = self._max_cross_spread()
                if spread_now > max_cross_spread + 1e-9:
                    self._record_tier2_refusal(
                        f"spread ${spread_now:.3f} exceeds max cross "
                        f"spread ${max_cross_spread:.3f} at landing",
                        target_size,
                        landing_price,
                        ts,
                        at_landing=True,
                    )
                    self._last_deskew_attempt_ts = landing_ts
                    self._record_deskew_attempt(
                        decision,
                        landing_ts,
                        outcome=(
                            f"landing deferred: spread ${spread_now:.3f} > "
                            f"${max_cross_spread:.3f}, passive fade instead"
                        ),
                        price=landing_price,
                        size=target_size,
                    )
                    return False
        target_price = self.round_quote_price(landing_price, target_token)

        intended_size = self._tier2_target_size(decision, target_token, target_side)
        if residual_cap is not None:
            intended_size = min(intended_size, residual_cap)
        # Cross only the uncompleted remainder: passive fills landed during
        # the measured flight shrink the one-sided position, and the decision
        # size was struck before them. Cap at the position as it stands now.
        _shares_yes = getattr(self, "shares_yes", None)
        _shares_no = getattr(self, "shares_no", None)
        if _shares_yes is not None and _shares_no is not None:
            _current_net = abs(float(_shares_yes) - float(_shares_no))
            intended_size = min(intended_size, _current_net)
        if intended_size <= 0.0:
            logger.warning(
                f"Tier 2 de-skew skipped: size after caps at landing is "
                f"{intended_size:.4f} for {target_token}"
            )
            return True
        target_size, cross_limit, depth_refusal = self._taker_cross_plan(
            intended_size, target_token, target_side, target_price
        )
        if depth_refusal is not None:
            self._record_deskew_attempt(
                decision,
                landing_ts,
                outcome=f"landing refused: {depth_refusal}",
                price=target_price,
                size=intended_size,
            )
            self._record_tier2_refusal(
                depth_refusal, intended_size, target_price, ts, at_landing=True
            )
            return True
        # The order is placed at the sweep's limit - the deepest level the
        # residual needs - so the venue matches every level above it. The touch
        # stays what the slippage and sizing gates measured.
        target_price = cross_limit
        refusal = self._taker_risk_refusal(
            target_token, target_side, target_size, target_price
        )
        if refusal is not None:
            self._record_deskew_attempt(
                decision,
                landing_ts,
                outcome=f"landing refused: {refusal}",
                price=target_price,
                size=target_size,
            )
            self._record_tier2_refusal(
                refusal, target_size, target_price, ts, at_landing=True
            )
            return True

        if target_side == "BUY":
            # The venue emits size on a 0.01-share grid. A hedge leg it floors
            # a hair below the paired balance leaves the remainder unpaired and
            # unmargeable (run 5: NO 0.01 on two markets). Snap BUY up to the
            # grid point: the extra shares merge to the set value at par. A
            # SELL never rounds up past the shares it owns.
            target_size = venue_lot_shares(target_size, round_up=True)

        self._record_deskew_attempt(
            decision,
            landing_ts,
            outcome=f"cross approved after the {flight_s:.3f}s measured flight",
            price=target_price,
            size=target_size,
        )
        taker_fee = self._taker_fee(target_size, target_price)
        logger.info(
            f"REAL TRADER: EXECUTING TIER 2 EMERGENCY DE-SKEW ({decision.pathway.value}): "
            f"{target_side} {target_size:.2f} {target_token} @ ${target_price:.3f} | "
            f"optimizer savings {decision.synthetic_savings_cents:.3f}c | "
            f"market taker fee ${taker_fee:.4f} (rate {self.fee_schedule.rate}) | "
            f"flight {flight_s:.3f}s | {decision.reason}"
        )

        token_id = self.asset_id_yes if target_token == "YES" else self.asset_id_no
        # The cross replaces both passive deskew options: pull the resting
        # sell of the held leg (BUY cross) or the completing opposite bid
        # (SELL cross) so neither can also fill against the crossed remainder.
        _opposite = "NO" if target_token == "YES" else "YES"
        if target_side == "BUY":
            self._cancel_quote(f"SELL_{_opposite}")
            # Our own resting SELL on the SAME token is what a BUY cross
            # matches; leaving it live self-trades. Measured 2026-12-13:
            # the SELL cross crossed our resting BUY_YES and the venue STP-
            # rejected 12 attempts over 30s before one landed.
            self._cancel_quote(f"SELL_{target_token}")
        else:
            self._cancel_quote(f"BUY_{_opposite}")
            self._cancel_quote(f"BUY_{target_token}")
        # A cancel is only complete once it lands; placing inside its flight
        # still crosses the resting quote. Pay the measured flight again
        # after the cancels so they are venue-effective before the cross.
        time.sleep(float(flight_s))
        # Confirm our own crossing quotes are actually gone before placing:
        # a slept flight is not proof (measured 2026-12-13: the SELL cross
        # was STP-blocked twice by our still-resting BUY_NO @ $0.53 that the
        # fade was supposed to have pulled). Sync until they clear
        # (bounded); if they persist, abort this attempt instead of paying
        # a venue STP rejection for it.
        _block_qids = (
            (f"SELL_{target_token}", f"SELL_{_opposite}")
            if target_side == "BUY"
            else (f"BUY_{target_token}", f"BUY_{_opposite}")
        )

        def _own_blockers() -> list[str]:
            return [
                q
                for q in _block_qids
                if q in self.active_quotes
                and str(self.active_quotes[q].get("order_id") or "")
            ]

        _clear_deadline = time.monotonic() + 2.0
        _blockers = _own_blockers()
        while _blockers and time.monotonic() < _clear_deadline:
            self.sync_live_orders_and_fills(timestamp=ts)
            time.sleep(0.05)
            _blockers = _own_blockers()
        if _blockers:
            self._record_deskew_attempt(
                decision,
                landing_ts,
                outcome=(
                    "cross aborted: own resting "
                    f"{'/'.join(_blockers)} still live after cancel "
                    "(self-trade guard would block the cross)"
                ),
                price=target_price,
                size=target_size,
            )
            return True
        if target_side == "BUY" and not self.dry_run:
            # Same venue-headroom arithmetic as the maker gate: a BUY cross
            # sized on local cash goes stale by exactly the fills/settlements
            # in flight and draws a venue HTTP 400 balance rejection instead.
            from polymarketbot.live.engine.quotes import (
                _venue_buy_headroom_usd,
            )

            _headroom = _venue_buy_headroom_usd(self.clob_client)
            _required = float(target_size) * float(target_price)
            if _headroom is not None and _required > _headroom + 1e-9:
                self._record_deskew_attempt(
                    decision,
                    landing_ts,
                    outcome=(
                        f"cross aborted: order ${_required:.2f} exceeds venue "
                        f"BUY headroom ${_headroom:.2f} (local refusal, no "
                        "venue round trip spent)"
                    ),
                    price=target_price,
                    size=target_size,
                )
                return True
        place_started = time.perf_counter()
        res = self.clob_client.place_order(
            token_id=token_id,
            side=target_side,
            price=target_price,
            size=target_size,
            tick_size=self.tick_size,
            neg_risk=self.neg_risk,
            fee_rate_bps=self.fee_rate_bps,
            min_order_usd=CLOB_MIN_ORDER_NOTIONAL_USD,
            post_only=False,
        )
        place_elapsed_ms = (time.perf_counter() - place_started) * 1000.0
        if res.success:
            # A rejected POST never landed; its wall time is the venue's local
            # refusal latency, not the round trip a cross has to price.
            self._last_clob_rtt_ms = place_elapsed_ms
            logger.warning(
                f"Tier 2 landing: venue accepted {target_side} {target_size:.2f} "
                f"{target_token} @ ${target_price:.3f} after the {flight_s:.3f}s flight | "
                f"place rtt {place_elapsed_ms:.1f}ms | order {res.order_id}"
            )
        self._last_deskew_attempt_ts = landing_ts
        if not res.success:
            self._record_deskew_attempt(
                decision,
                landing_ts,
                outcome=f"landing rejected by the venue: {res.error_message}",
                price=target_price,
                size=target_size,
            )
            logger.warning(f"Tier 2 taker order rejected: {res.error_message}")
            self._deskew_order = None
            return True

        if str(target_side).upper() == "BUY":
            # A taker SELL delivers collateral, it does not spend it; reserving
            # its notional would drive an unfunded slot's cash negative on the
            # very exit that is meant to raise cash.
            self._reserve_cash_for_buy(target_size, target_price)

        qid = f"DESKEW_{target_token}_{int(landing_ts * 1000)}"
        self.active_quotes[qid] = {
            "quote_id": qid,
            "order_id": res.order_id,
            "market": self.condition_id,
            "token_side": target_token,
            "side": target_side,
            "price": target_price,
            "size": target_size,
            "size_matched": 0.0,
            "queue_ahead": 0.0,
            "score": 0.0,
            "v_queue": 0.0,
            "timestamp": landing_ts,
            "status": "LIVE",
            "is_dry_run": res.is_dry_run,
            "is_taker": True,
            "decision_target_price": float(decision.target_price),
        }
        self._deskew_order = {
            "quote_id": qid,
            "order_id": res.order_id,
            "timestamp": landing_ts,
            "price": target_price,
            "size": target_size,
            "target_size": intended_size,
            "filled": 0.0,
            "token_side": target_token,
            "side": target_side,
        }
        self.locked_cash = self._compute_locked_cash()
        return True

    def _execute_tier2_dry_run(self, decision: DeSkewDecision, ts: float) -> None:
        """Simulated tier-2 cross for dry-run only: books the modelled fill."""
        target_token = str(decision.target_token).upper()
        target_side = str(decision.action_side).upper()
        intended_size = self._tier2_target_size(decision, target_token, target_side)
        if intended_size <= 0.0:
            return
        decision_price = self._marketable_price(target_token, target_side)
        if decision_price is None:
            return
        decision_spread = self._executable_spread(target_token)
        target_size, _decision_limit, refusal = self._taker_cross_plan(
            intended_size, target_token, target_side, decision_price
        )
        if refusal is not None or target_size <= 0.0:
            return
        # Simulated or not, the cross has to travel: pay the same measured
        # flight and re-read the book that exists on arrival.
        flight = self._await_tier2_landing(decision.pathway)
        if flight is None:
            return
        flight_s = flight.total_s
        landing_ts = ts + flight_s
        landing_price = self._marketable_price(target_token, target_side)
        price = landing_price if landing_price is not None else float(decision.target_price)
        target_price = self.round_quote_price(price, target_token)
        if not (0.0 < target_price < 1.0):
            return
        slippage_refusal = self._landing_slippage_refusal(
            self.round_quote_price(decision_price, target_token),
            price,
            target_side,
            decision_spread,
        )
        if slippage_refusal is not None:
            logger.warning(f"[DRY-RUN] Tier 2 cross refused: {slippage_refusal}")
            return
        target_size, cross_limit, refusal = self._taker_cross_plan(
            intended_size, target_token, target_side, target_price
        )
        if refusal is not None or target_size <= 0.0:
            logger.warning(
                f"[DRY-RUN] Tier 2 cross refused: {refusal or 'no executable depth'}"
            )
            return
        # The simulated cross is booked at the sweep's limit, the worst price it
        # can pay, exactly like the live order it models.
        target_price = cross_limit
        if target_side == "BUY":
            target_size = venue_lot_shares(target_size, round_up=True)
        self._record_deskew_attempt(
            decision,
            landing_ts,
            outcome=f"simulated cross after the {flight_s:.3f}s measured flight (dry-run)",
            price=target_price,
            size=target_size,
        )
        logger.warning(
            f"[DRY-RUN] TIER 2 EMERGENCY DE-SKEW ({decision.pathway.value}): "
            f"{target_side} {target_size:.2f} {target_token} @ ${target_price:.3f} | "
            f"flight {flight_s:.3f}s | {decision.reason}"
        )
        fill_rec = RealMoneyFillRecord(
            fill_id=str(uuid.uuid4())[:8],
            timestamp=landing_ts,
            condition_id=self.condition_id,
            token_side=target_token,
            side=target_side,
            fill_price=target_price,
            fill_size=target_size,
            is_maker=False,
            order_id="",
            notes=f"Simulated Tier 2 Taker Fill ({decision.pathway.value}, Dry-Run)",
        )
        self.fills_history.append(fill_rec)
        shares_attr = "shares_yes" if target_token == "YES" else "shares_no"
        shares_before = float(getattr(self, shares_attr, 0.0) or 0.0)
        realized_before = float(self.realized_pnl)
        taker_fee = self._taker_fee(target_size, target_price)
        self._apply_fill(
            target_token,
            target_side,
            target_size,
            target_price,
            fee_usd=taker_fee,
            ts=landing_ts,
            is_taker=True,
        )
        fill_key = f"{fill_rec.fill_id}:{float(landing_ts):.3f}:{target_price:.6f}:{target_size:.6f}"
        self._record_fill_observation(
            fill_key=fill_key,
            ts=landing_ts,
            tok=target_token,
            side=target_side,
            price=target_price,
            size=target_size,
            is_maker=False,
            order_id="",
            fee_usd=taker_fee,
            realized_pnl=float(self.realized_pnl) - realized_before,
            note=fill_rec.notes,
        )
        self._insert_rebalance_row(
            pathway=f"TIER2_{decision.pathway.value}",
            ts=landing_ts,
            crossed_cents=abs(target_price - float(decision.target_price)) * 100.0,
            taker_fee_usd=float(taker_fee),
            inventory_before=shares_before,
            inventory_after=float(getattr(self, shares_attr, 0.0) or 0.0),
            note="simulated tier2 cross (dry-run)",
        )
        if decision.pathway == DeSkewPathway.SYNTHETIC_MERGE:
            self.trigger_ctf_merge()
