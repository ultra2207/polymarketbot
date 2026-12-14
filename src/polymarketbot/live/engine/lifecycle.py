"""Engine lifecycle: cancel-all, halt/resume, quote sizing and shutdown."""

from __future__ import annotations

import math
import sqlite3
import time
from typing import Any

from polymarketbot.live.engine.orders import UNKNOWN_PLACEMENT_STATUSES
from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.deskew import DeSkewDecision, DeSkewPathway
from polymarketbot.strategy.reward.deskew_cost import hold_to_boundary_cents
from polymarketbot.strategy.sizing import (
    CLOB_MIN_ORDER_NOTIONAL_USD,
    CLOB_MIN_ORDER_SHARES,
)
from polymarketbot.strategy.venue.clob import ClobAPIError

logger = get_logger("real_money_engine")


def venue_lot_shares(shares: float, *, round_up: bool = False) -> float:
    """``shares`` expressed on the venue's 0.01-share order grid.

    Float share arithmetic leaves a 2 dp balance a hair below its own grid
    point (``152.92 * 100`` is ``15291.999999999998``), so a bare floor drops a
    whole lot and strands the remainder the venue will not sell: run 5
    (2026-12-10 05:51-06:56) ended with NO 0.01 on two markets exactly that
    way. Only representation error is absorbed (a grid point missed by less
    than a millionth of a lot); a genuine fraction of a lot is still floored.

    ``round_up`` snaps a hedge BUY to the grid point above the balance, because
    the extra shares merge back to the set value at par, while a SELL must
    never round up past the shares it owns.
    """
    lots = max(0.0, float(shares)) * 100.0
    nearest = math.floor(lots + 0.5)
    if lots - nearest >= -1e-6:
        snapped = nearest
    else:
        snapped = math.ceil(lots) if round_up else math.floor(lots)
    return round(snapped / 100.0, 2)


class LifecycleMixin:
    """Trading and process lifecycle."""

    def cancel_all_quotes(self) -> bool:
        """Cancel every resting order and verify the venue reports none left.

        Orders are removed from local state only after the venue verification
        confirms they are gone. Failed or unverified cancels stay tracked with
        ``status='CANCELLING'``. Returns True only when the venue reports no
        order left for this market.
        """
        reconciled_fills: list[Any] = []
        with self._lock:
            now = time.time()
            # A cancel changes venue state only after the measured round trip, so
            # the whole batch is gated on one measured flight: an unmeasured
            # flight refuses (every order stays tracked and fillable), and the
            # open-order read below runs only once the flight has been paid.
            cancel_rtt_s = self._venue_rtt_s()
            if cancel_rtt_s is None:
                logger.error(
                    "Cancel-all refused: the CLOB round trip is unmeasured, so a "
                    "cancel's landing cannot be timed; keeping every order tracked "
                    "and fillable"
                )
                self._emit_event("venue_rtt_unmeasured", {"action": "cancel_all"})
                for qdata in self.active_quotes.values():
                    if qdata.get("order_id"):
                        qdata["status"] = "CANCELLING"
                self.locked_cash = self._compute_locked_cash()
                return False
            cancel_started = time.perf_counter()
            cancelled_any = False
            for qid, qdata in list(self.active_quotes.items()):
                order_id = str(qdata.get("order_id", "") or "")
                if not order_id:
                    self.active_quotes.pop(qid, None)
                    continue
                cancelled_any = True
                if not self.clob_client.cancel_order(order_id):
                    qdata["status"] = "CANCELLING"
            cancel_elapsed_s = time.perf_counter() - cancel_started
            if cancelled_any and cancel_elapsed_s > 0.0:
                # Only a batch that actually reached the venue measured a round
                # trip; an empty batch's wall time is loop overhead.
                self._last_clob_rtt_ms = cancel_elapsed_s * 1000.0
            # The cancels are still in flight for the rest of the measured round
            # trip; read the venue only after it has been paid.
            self._wait_venue_flight(max(0.0, cancel_rtt_s - cancel_elapsed_s))

            def _read_open_ids() -> set[str] | None:
                try:
                    listed = self.clob_client.get_open_orders(
                        market=self.condition_id
                    )
                except ClobAPIError as e:
                    logger.error(
                        f"Could not verify cancellations with the venue ({e}); "
                        "keeping local quote state"
                    )
                    return None
                return {
                    oid
                    for oid in (self._order_id_of(o) for o in listed)
                    if oid
                }

            def _fail_unverified() -> bool:
                for qdata in self.active_quotes.values():
                    if qdata.get("order_id"):
                        qdata["status"] = "CANCELLING"
                self.locked_cash = self._compute_locked_cash()
                return False

            remaining_ids = _read_open_ids()
            if remaining_ids is None:
                return _fail_unverified()
            if remaining_ids:
                # The listing can carry orders local tracking no longer
                # holds (resolved away during search indexing lag,
                # 2026-12-12 live: two such orders blocked drain and
                # shutdown for 15+ min) — those were never
                # cancel-attempted above. Cancel every listed id by
                # number, pay one more measured flight, and re-read:
                # confirmation must be against a listing we actively
                # tried to empty.
                round_started = time.perf_counter()
                for oid in sorted(remaining_ids):
                    try:
                        self.clob_client.cancel_order(oid)
                    except Exception:  # noqa: BLE001 - the re-read below decides
                        pass
                self._wait_venue_flight(
                    max(0.0, cancel_rtt_s - (time.perf_counter() - round_started))
                )
                reread_ids = _read_open_ids()
                if reread_ids is None:
                    return _fail_unverified()
                remaining_ids = reread_ids
            for qid, qdata in list(self.active_quotes.items()):
                order_id = str(qdata.get("order_id", "") or "")
                if order_id and order_id in remaining_ids:
                    qdata["status"] = "CANCELLING"
                else:
                    if hasattr(self, "_reconcile_missing_order_before_drop"):
                        fill_rec, _ = self._reconcile_missing_order_before_drop(
                            qdata, now, "cancel-all final order state"
                        )
                        if fill_rec is not None:
                            reconciled_fills.append(fill_rec)
                    self._release_reserved_cash(qdata)
                    self.active_quotes.pop(qid, None)
                    # The queue record must die with the order, or a later
                    # re-place at the same price inherits a cancelled order's
                    # queue position.
                    side = str(qdata.get("token_side", "")).upper()
                    self.micro_risk.on_cancel(
                        self.asset_id_yes if side == "YES" else self.asset_id_no,
                        order_id,
                    )
            self.locked_cash = self._compute_locked_cash()
            if reconciled_fills:
                self.flush_ledger()
            confirmed = not remaining_ids
            if confirmed:
                logger.info("All resting quotes confirmed cancelled by the venue")
            else:
                logger.warning(
                    f"Venue still lists {len(remaining_ids)} order(s) after cancel-all: {sorted(remaining_ids)}"
                )
        if reconciled_fills:
            try:
                self.run_pending_ctf_merge()
            except Exception as exc:  # noqa: BLE001 - a merge failure must not lose the fill
                logger.error(f"Deferred CTF merge after cancel-all fill failed: {exc}")
        return confirmed

    def evaluate_quotes(self, timestamp: float | None = None) -> None:
        """Serialize quoting against fill/reconcile threads (RLock, re-entrant).

        Two refusals happen before any quote is priced:

        * the book snapshot this tick would quote from is older than the
          engine's own reprice interval (the mark has already moved);
        * the quote distance is unmeasured, so there is no defensible price.
        """
        with self._lock:
            ts = timestamp if timestamp is not None else time.time()
            if self.spread_offset_cents is None:
                logger.warning(
                    "Quoting skipped: spread_offset_cents is unmeasured "
                    f"(condition {self.condition_id[:12]})"
                )
                return
            age = self.quote_book_age_seconds(ts)
            max_age = (
                float(self.book_max_age_s())
                if hasattr(self, "book_max_age_s")
                else float(self.min_reprice_interval_s)
            )
            if age is None or age > max_age:
                logger.warning(
                    f"Quoting skipped for {self.condition_id[:12]}: book snapshot "
                    f"{'missing' if age is None else f'{age:.2f}s old'} exceeds "
                    f"book max age ({max_age:.2f}s)"
                )
                return
            super().evaluate_quotes(ts)

    def halt_trading(self, reason: str, cancel: bool = True) -> None:
        """Disable quoting and record why; by default also cancel resting orders.

        This is an operator/reconnect gate, not a loss breaker: it deliberately
        does not touch ``risk_manager.is_halted``, which stays reserved for
        permanent daily-loss/drawdown/kill-switch state.
        """
        self.trading_enabled = False
        self.halt_reason = str(reason)
        # A drain halt keeps resting orders live and only stops new quoting, so
        # the inventory exit still has to be reachable from it.
        self.drain_halt = not cancel
        if not cancel:
            # Routine lifecycle drain (cooldown, crowding rotation, budget rebalance);
            # reserve CRITICAL for permanent risk-breaker or reconnect halts.
            logger.info(f"Trading disabled for drain: {reason}")
            logger.debug("Resting orders remain live during graceful drain (cancel=False)")
        else:
            logger.warning(f"Trading halted: {reason}")
            self.cancel_all_quotes()

    def resume_trading(self) -> bool:
        """Clear an engine halt; refuse while a risk breaker or kill switch is active."""
        state = self.risk_manager.portfolio_state
        if state.is_halted or state.kill_switch_active:
            logger.error(
                "Resume refused: risk manager is "
                f"{'halted' if state.is_halted else 'kill-switched'}"
            )
            return False
        self.trading_enabled = True
        self.halt_reason = None
        self.drain_halt = False
        logger.info("Trading resumed")
        return True

    def flatten_inventory(
        self,
        *,
        deadline_ts: float | None = None,
    ) -> dict[str, Any]:
        """Remove directional inventory at shutdown and report what remains.

        Runs after every resting quote is cancelled. Complete sets are merged
        first through the engine's measured settlement path (the paper venue
        uses its own simulated merge). One-sided shares are then sold with a
        marketable limit sized to the displayed bid depth at the live book: the
        exit pays the same measured CLOB flight as every other taker action and
        prices nothing itself. A stale or empty book refuses the exit and the
        residual is reported; a fill is only ever what the venue record reports.

        ``deadline_ts`` is a ``time.monotonic()`` bound for *starting* work and
        for the read/plan phase. Once an exit order is submitted the chain is
        allowed to land and reconcile; a deadline that passes mid-chain is
        reported as a refusal before submission, never as a fabricated fill.

        Returns one per-market report with merged sets, filled shares, realized
        shutdown cost (spread + taker fees), and the residual.
        """
        report: dict[str, Any] = {
            "condition_id": self.condition_id,
            "merged_sets": 0.0,
            "exit_attempts": 0,
            "budget_s": 0.0,
            "filled_yes": 0.0,
            "filled_no": 0.0,
            "proceeds_usd": 0.0,
            "spread_cost_usd": 0.0,
            "fee_usd": 0.0,
            "realized_cost_usd": 0.0,
            "residual_yes": 0.0,
            "residual_no": 0.0,
            "carried_shares": 0.0,
            "carried_usd": 0.0,
            "carried_resolution": "",
            "reasons": [],
            # The displayed bid depth each measured exit actually swept, top
            # level first: "exact residual and the levels walked" is what the
            # supervisor's exit-code-3 line reports.
            "levels_walked": [],
        }

        with self._lock:
            complete_sets = min(float(self.shares_yes), float(self.shares_no))
        if complete_sets > 1e-12:
            if self._flatten_deadline_reached(deadline_ts):
                report["reasons"].append(
                    f"merge not started: flatten deadline reached; "
                    f"{complete_sets:.2f} complete sets left at par"
                )
            else:
                merge_result = None
                try:
                    # At shutdown every complete set is retired, including a
                    # pair too small for the running merge threshold: the
                    # threshold guards routine merges, not the final flatten.
                    merge_result = self.trigger_ctf_merge(force=True)
                except Exception as exc:  # noqa: BLE001 - flattening must continue past a merge failure
                    report["reasons"].append(f"complete-set merge failed: {exc}")
                if merge_result is not None and merge_result.success:
                    report["merged_sets"] = float(merge_result.complete_sets_merged)
                else:
                    report["reasons"].append(
                        f"{complete_sets:.2f} complete sets left at par (merge not confirmed)"
                    )

        for token_side in ("YES", "NO"):
            with self._lock:
                owned = float(self.shares_yes if token_side == "YES" else self.shares_no)
                opposite = float(self.shares_no if token_side == "YES" else self.shares_yes)
            if owned - opposite <= 1e-12:
                continue
            self._flatten_one_sided(token_side, report, deadline_ts)

        with self._lock:
            report["residual_yes"] = float(self.shares_yes)
            report["residual_no"] = float(self.shares_no)
        report["realized_cost_usd"] = float(report["spread_cost_usd"]) + float(
            report["fee_usd"]
        )
        with self._lock:
            direction = abs(float(self.shares_yes) - float(self.shares_no))
            pairs_left = min(float(self.shares_yes), float(self.shares_no))
        report["flat"] = direction <= 1e-9 and pairs_left <= 1e-9
        # Below the venue minimum a leg cannot be sold, and an unpaired leg
        # cannot be merged, so the residual is carried with an explicit
        # resolution path instead of being reported as unhandled inventory.
        report["carried"] = bool(
            (not report["flat"]) and float(report.get("carried_shares") or 0.0) > 0.0
        )
        report["directional_shares"] = direction
        report["complete_sets_left"] = pairs_left
        summary = (
            f"[SHUTDOWN] Flatten {self.condition_id[:12]}: "
            f"merged {report['merged_sets']:.2f} sets | "
            f"sold {report['filled_yes']:.2f} YES / {report['filled_no']:.2f} NO "
            f"for ${report['proceeds_usd']:.2f} in {report['exit_attempts']} exit(s), "
            f"flight {report['budget_s']:.3f}s | "
            f"cost spread ${report['spread_cost_usd']:.4f} + fees ${report['fee_usd']:.4f} "
            f"= ${report['realized_cost_usd']:.4f} | residual YES "
            f"{report['residual_yes']:.2f} NO {report['residual_no']:.2f}"
            + (
                " | levels walked: " + "; ".join(report["levels_walked"])
                if report.get("levels_walked")
                else " | levels walked: none"
            )
            + (
                f" | carried below the venue minimum ${float(report['carried_usd']):.4f}"
                if report["carried"]
                else ""
            )
        )
        if report["flat"]:
            logger.info(summary)
        else:
            logger.warning(summary)
        for reason in report["reasons"]:
            logger.warning(f"[SHUTDOWN] Flatten {self.condition_id[:12]}: {reason}")
        return report

    @staticmethod
    def _flatten_deadline_reached(deadline_ts: float | None) -> bool:
        """True when the supervisor's monotonic flatten deadline has passed."""
        return deadline_ts is not None and time.monotonic() >= float(deadline_ts)

    @staticmethod
    def _flatten_patience_s(deadline_ts: float | None) -> float:
        """Seconds left to wait for the displayed book to come inside the tail.

        ``deadline_ts`` bounds *patience*, not the exit. The measured markout
        tail is the cost of holding the inventory for one horizon, so it is
        worth waiting that long for the displayed bid to improve; once the
        budget is spent the residual is sold at the displayed book. Refusing
        instead converts a bounded crossing cost (2-10 c/share measured) into an
        unbounded hold to resolution (up to 100 c/share).

        ``None`` means the caller supplied no wait budget, so the exit is taken
        on the first priced plan.
        """
        if deadline_ts is None:
            return 0.0
        return max(0.0, float(deadline_ts) - time.monotonic())

    def _flatten_one_sided(
        self,
        token_side: str,
        report: dict[str, Any],
        deadline_ts: float | None = None,
    ) -> None:
        """Market-exit one side while the residual is sellable and depth exists.

        There is no attempt-count cap. Every pass pays its own measured flight
        and book refresh, so the supervisor's measured ``deadline_ts`` bounds
        the chain. The loop ends when the residual reaches zero, its notional no
        longer clears the venue minimum at the displayed bid, the displayed book
        has no level left to walk, or the measured budget is spent; the last
        three leave a refusal reason naming the bound and the shares left.

        Each pass sweeps the displayed bid book down to the deepest level the
        residual needs (``_displayed_exit_plan``), so one measured exit consumes
        every displayed level inside the band instead of one level per flight.
        The deepest price it swept becomes ``below_price`` for the next pass: a
        SELL limit at ``p`` matches every bid at or above ``p``, so those levels
        are exhausted and are never priced again. Run 2026-12-10 20:37 repeated
        SELL 45.00 YES @ $0.600 five times against a frozen snapshot; the
        residual it left (35.19) was the run's exit-code-3 cause.

        ``deadline_ts`` also bounds the wait for a cross inside the measured
        markout tail. It never bounds the exit itself: once the wait is spent
        the residual is sold at the displayed book. Run 2026-12-10 17:09 is the
        counter-example that motivated this - a 9.8c cross against a 6.5c tail
        was refused, which left 232.88 NO shares to resolution (up to 100c).
        """
        tok = str(token_side).upper()
        waited_for_tail = False
        _waited_wide = False
        # The bound is the deskew model's hold-to-resolution pathway cost: the
        # measured adverse markout from the exit calibration at this market's
        # real remaining life. The reset-distance markout is not used. It is
        # resolved once per side, not per re-plan.
        resolution_ts = getattr(self, "resolution_ts", None)
        tau_hours = (
            max(0.0, (float(resolution_ts) - time.time()) / 3_600.0)
            if resolution_ts is not None
            else None
        )
        if tau_hours is not None and tau_hours <= 0.0:
            tau_hours = None
        # Deepest displayed price this side has already swept. ``None`` on the
        # first pass: nothing is exhausted yet.
        below_price: float | None = None
        report.setdefault("levels_walked", [])
        walk: list[str] = report["levels_walked"]
        while True:
            with self._lock:
                owned = float(self.shares_yes if tok == "YES" else self.shares_no)
                opposite = float(self.shares_no if tok == "YES" else self.shares_yes)
            remaining = max(0.0, owned - opposite)
            if remaining <= 1e-9:
                return
            # The measured budget bounds *starting* a later sweep, never the
            # first one and never an exit already priced: run 2026-12-09
            # 11:16:02 refused 13.59 sellable YES to a budget check inside the
            # read/plan phase. A sweep that cannot start is reported, and the
            # supervisor turns that residual into exit code 3 instead of a
            # silent "not confirmed safe".
            if below_price is not None and self._flatten_deadline_reached(deadline_ts):
                self._record_flatten_refusal(
                    tok,
                    remaining,
                    report,
                    f"{tok} exit stopped: the measured flatten budget is spent "
                    f"after {len(walk)} level(s) ("
                    + ", ".join(walk)
                    + f"); {remaining:.2f} shares left",
                )
                return
            # A WS-fed snapshot older than the reprice bound is not evidence
            # that the market is gone: refresh both tokens over REST before
            # refusing the residual.
            refresh_reason = self._ensure_fresh_flatten_book(tok, report)
            if refresh_reason is not None:
                self._record_flatten_refusal(
                    tok,
                    remaining,
                    report,
                    f"{tok} exit refused: {refresh_reason}; "
                    f"{remaining:.2f} shares left",
                )
                return
            # A residual too small for either venue floor cannot produce a
            # placeable order, so do not pay a flight to discover it. The floors
            # are the published minimum SHARE count (``orderMinSize``: 5 shares,
            # never dollars) and the $1.00 per-leg notional. ``min_order_usd``
            # carries that published share count, so it is compared in shares -
            # comparing a $3.60 residual against "5" as dollars refused a
            # sellable exit.
            min_shares = max(
                CLOB_MIN_ORDER_SHARES, float(getattr(self, "min_order_usd", 0.0) or 0.0)
            )
            bid, _ask = self.get_best_bid_ask(tok)
            if bid is not None and 0.0 < float(bid) < 1.0:
                notional = remaining * float(bid)
            else:
                notional = 0.0
            if remaining + 1e-9 < min_shares or (
                bid is not None
                and 0.0 < float(bid) < 1.0
                and notional + 1e-9 < CLOB_MIN_ORDER_NOTIONAL_USD
            ):
                bound = (
                    f"min_order_usd {min_shares:.2f} shares"
                    if remaining + 1e-9 < min_shares
                    else f"${CLOB_MIN_ORDER_NOTIONAL_USD:.2f} per-leg notional"
                )
                self._carry_sub_minimum_residual(
                    tok,
                    remaining,
                    float(bid) if bid is not None else 0.0,
                    bound,
                    report,
                )
                return
            # The marketable exit cannot land at decision time: pay the measured
            # CLOB flight, then price against the book that exists on arrival.
            flight = self._await_tier2_landing(DeSkewPathway.DIRECT_CROSS)
            if flight is None:
                bid_now, _ask_now = self.get_best_bid_ask(tok)
                self._record_flatten_cross(
                    tok,
                    remaining,
                    float(bid_now) if bid_now is not None else 0.0,
                    time.time(),
                    "shutdown flatten refused: no measured CLOB flight",
                )
                report["reasons"].append(
                    f"{tok} exit refused: no measured flight; {remaining:.2f} shares left"
                )
                return
            report["budget_s"] = float(report["budget_s"]) + float(flight.total_s)
            # Re-read after every landing: the snapshot the previous sweep was
            # priced against is not evidence of the depth that is left.
            if below_price is not None:
                refresh_reason = self._refresh_flatten_books(report)
                if refresh_reason is not None:
                    self._record_flatten_refusal(
                        tok,
                        remaining,
                        report,
                        f"{tok} exit refused: {refresh_reason} after the flight; "
                        f"{remaining:.2f} shares left",
                    )
                    return
            else:
                refresh_reason = self._ensure_fresh_flatten_book(tok, report)
                if refresh_reason is not None:
                    self._record_flatten_refusal(
                        tok,
                        remaining,
                        report,
                        f"{tok} exit refused: {refresh_reason} after the flight; "
                        f"{remaining:.2f} shares left",
                    )
                    return
            plan, walked, reason = self._displayed_exit_plan(
                tok, remaining, report, below_price=below_price
            )
            if plan is None:
                self._record_flatten_refusal(
                    tok, remaining, report, f"{reason}; {remaining:.2f} shares left"
                )
                return
            limit_price, size, mid = plan
            # The bound is the deskew model's cost of *holding* the inventory
            # to resolution, from the exit calibration at the market's real
            # remaining life. It is the same pathway model the quote decision
            # prices. A 5 s markout cell does not describe a multi-day hold, and
            # the reset-distance markout is no longer used.
            #
            # 2026-12-10 17:09: the flatten sold 232.88 NO at 0.5917 against a
            # 0.69 mid (9.8c) when the measured worst markout was 6.5c, and the
            # check then refused every cross above the tail. Refusing is not a
            # cheaper exit: it carries the position to resolution, where the
            # loss is bounded by 100c, against a 2-10c measured crossing cost.
            patience_s = self._flatten_patience_s(deadline_ts)
            # Wide-spread carry (operator directive 2026-12-13, superseding
            # the tail-only guard below): a forced shutdown cross into a
            # book wider than the deskew max-cross band dumps the residual
            # at any modelled hold cost (measured 2026-12-13: $0.449 spread,
            # sold @ $0.220 for a $5.76 cost while the tail bound allowed it).
            # By default (--shutdown-flatten-cross to allow) such residuals
            # are carried after the patience budget, not crossed.
            _bid_w, _ask_w = self.get_best_bid_ask(tok)
            _spread_w = (
                float(_ask_w) - float(_bid_w)
                if _bid_w is not None and _ask_w is not None
                else None
            )
            _max_cross_w = (
                float(self._max_cross_spread())
                if callable(getattr(self, "_max_cross_spread", None))
                else 0.05
            )
            if (
                _spread_w is not None
                and _spread_w > _max_cross_w + 1e-9
                and not bool(
                    getattr(self, "_shutdown_flatten_cross_allowed", False)
                )
            ):
                if patience_s > 0.0 and not _waited_wide:
                    _waited_wide = True
                    self._record_flatten_refusal(
                        tok,
                        remaining,
                        report,
                        f"{tok} exit waiting: displayed spread "
                        f"${_spread_w:.3f} wider than ${_max_cross_w:.3f} "
                        "max-cross band; waiting for the book to narrow "
                        f"inside the flatten budget ({patience_s:.3f}s left)",
                    )
                    continue
                self._carry_cross_disabled_residual(
                    tok,
                    remaining,
                    float(limit_price),
                    f"{tok} exit refused: displayed spread "
                    f"${_spread_w:.3f} wider than ${_max_cross_w:.3f} "
                    "max-cross band and shutdown cross-spread selling is "
                    "disabled by default (--shutdown-flatten-cross to "
                    f"allow); {remaining:.2f} shares carried",
                    report,
                )
                return
            tail_cents, tail_reason = hold_to_boundary_cents(
                avg_price=float(mid),
                tau_hours=tau_hours,
            )
            cross_cents = max(0.0, (float(mid) - float(limit_price)) * 100.0)
            if tail_cents is not None and cross_cents > tail_cents + 1e-9:
                if patience_s > 0.0:
                    # Waiting is not refusing: pay one more measured flight to
                    # re-read the book inside the remaining budget, then re-plan.
                    # The measured flight paces the loop, so the wait cannot
                    # busy-spin the venue.
                    if not waited_for_tail:
                        waited_for_tail = True
                        self._record_flatten_refusal(
                            tok,
                            remaining,
                            report,
                            f"{tok} exit waiting: cross {cross_cents:.2f}c exceeds "
                            f"the measured deskew hold-to-resolution cost "
                            f"{tail_cents:.2f}c at {tau_hours:.3f}h to the "
                            f"resolution boundary; "
                            f"{patience_s:.3f}s of flatten budget left to cross "
                            "inside it",
                        )
                    continue
                if not bool(getattr(self, "_shutdown_flatten_cross_allowed", False)):
                    # Default (operator directive 2026-12-13): do not dump the
                    # residual across a spread wider than holding it costs.
                    # Carry it with a recorded resolution path; the next
                    # startup's orphan flatten/de-skew re-evaluates against a
                    # fresh book. --shutdown-flatten-cross restores the forced
                    # exit for operators who prefer bounded immediate loss.
                    self._carry_cross_disabled_residual(
                        tok,
                        remaining,
                        float(limit_price),
                        f"{tok} exit refused: cross {cross_cents:.2f}c exceeds "
                        f"the measured hold-to-resolution cost {tail_cents:.2f}c "
                        f"at {tau_hours:.3f}h to the resolution boundary and "
                        "shutdown cross-spread selling is disabled by default "
                        f"(--shutdown-flatten-cross to allow); {remaining:.2f} shares left",
                        report,
                    )
                    return
                report["reasons"].append(
                    f"{tok} exit crosses {cross_cents:.2f}c against the measured "
                    f"deskew hold-to-resolution cost {tail_cents:.2f}c at "
                    f"{tau_hours:.3f}h to the resolution boundary and the flatten "
                    "budget is spent: the residual is sold rather than carrying "
                    f"{remaining:.2f} shares to resolution"
                )
            elif tail_cents is None:
                if not bool(getattr(self, "_shutdown_flatten_cross_allowed", False)):
                    self._carry_cross_disabled_residual(
                        tok,
                        remaining,
                        float(limit_price),
                        f"{tok} exit refused: hold-cost bound unmeasured "
                        f"({tail_reason}) and shutdown cross-spread selling is "
                        "disabled by default (--shutdown-flatten-cross to "
                        f"allow); {remaining:.2f} shares left",
                        report,
                    )
                    return
                report["reasons"].append(
                    f"{tok} exit bound unmeasured: {tail_reason}; the residual is "
                    f"sold rather than carrying {remaining:.2f} shares to "
                    "resolution"
                )
            # The deadline bounds *patience*, not submission. This plan was
            # already paid for (a book refresh and a measured flight), the order
            # is submitted immediately, and the supervisor deliberately lets a
            # started chain land and reconcile - so refusing here could only
            # leave a sellable position unsubmitted. Run 2026-12-09 11:16:02
            # held 13.59 YES at $0.51 for exactly this reason:
            # "YES exit not submitted: flatten deadline reached during read/plan".
            report["exit_attempts"] = int(report["exit_attempts"]) + 1
            walk.append(
                " ".join(
                    f"${price:.3f}x{take:.2f}" for price, take in walked
                )
                + f" @ limit ${limit_price:.3f}"
            )
            filled, avg_price, fee = self._execute_flatten_exit(
                tok, size, limit_price, report
            )
            if filled <= 1e-9:
                # The venue reports nothing above this limit: every level the
                # plan walked is exhausted, so the next pass must not price it
                # again.
                below_price = limit_price
                report["reasons"].append(
                    f"{tok} exit refused: the venue filled nothing at "
                    f"${limit_price:.3f}; {remaining:.2f} shares left"
                )
                return
            # A SELL limit at ``p`` matched every displayed level at or above
            # ``p``. A full request consumed them all; a partial fill ran out
            # partway, so only the levels strictly above the volume-weighted
            # fill price are certainly gone and the fill-price level may still
            # hold size.
            if filled >= size - 1e-9:
                below_price = limit_price
            else:
                below_price = float(avg_price)
            if tok == "YES":
                report["filled_yes"] = float(report["filled_yes"]) + filled
            else:
                report["filled_no"] = float(report["filled_no"]) + filled
            report["proceeds_usd"] = float(report["proceeds_usd"]) + filled * avg_price
            report["spread_cost_usd"] = float(report["spread_cost_usd"]) + max(
                0.0, (float(mid) - float(avg_price)) * float(filled)
            )
            report["fee_usd"] = float(report["fee_usd"]) + float(fee)
            if filled < size - 1e-9:
                report["reasons"].append(
                    f"{tok} exit absorbed {filled:.2f} of {size:.2f} displayed shares"
                )

    def _record_flatten_refusal(
        self,
        token_side: str,
        shares: float,
        report: dict[str, Any],
        reason: str,
    ) -> None:
        """Record a shutdown flatten refusal in ``deskew_events`` and the report.

        Every refusal used to live only in the log line: run 5's sub-minimum
        residual was invisible to the audit table the de-skew is judged on. The
        venue outcome belongs next to every other Tier-2 attempt.
        """
        bid, _ask = self.get_best_bid_ask(token_side)
        self._record_flatten_cross(
            token_side,
            float(shares),
            float(bid) if bid is not None else 0.0,
            time.time(),
            reason,
        )
        report["reasons"].append(reason)

    def _carry_sub_minimum_residual(
        self,
        token_side: str,
        shares: float,
        bid: float,
        bound: str,
        report: dict[str, Any],
    ) -> None:
        """Attribute a below-venue-minimum residual to the protocol path.

        The venue refuses any order below either floor: the published minimum
        share count (``orderMinSize``) and the $1.00 per-leg notional. ``bound``
        names the floor that refused this residual. A leg like run 5's NO 0.01
        can never leave on the CLOB; it is written to ``deskew_events`` with the
        venue bound that refuses it and carried as a known sub-minimum balance
        with its resolution path, never as an unhandled open-inventory error and
        never silently.
        """
        tok = str(token_side).upper()
        notional = float(shares) * float(bid)
        with self._lock:
            opposite = float(self.shares_no if tok == "YES" else self.shares_yes)
        if opposite > 0.0:
            resolution = (
                "pair it with the opposite leg and merge the complete sets "
                "through the CTF merge path at par"
            )
        else:
            resolution = (
                "redeem it through the CTF redeem path once the market resolves; "
                "no CLOB order clears a sub-minimum leg"
            )
        refusal = (
            f"{tok} exit refused: residual {float(shares):.2f} shares "
            f"(${notional:.4f} at displayed bid ${float(bid):.3f}) is below the "
            f"venue minimum ({bound}); {float(shares):.2f} shares left"
        )
        report["reasons"].append(refusal)
        report["reasons"].append(
            f"{tok} residual carried below the venue minimum with a resolution "
            f"path: {resolution}"
        )
        self._record_flatten_cross(
            tok,
            float(shares),
            float(bid),
            time.time(),
            f"shutdown flatten refused the sub-minimum residual and carried it "
            f"below the venue minimum | {refusal} | resolution: {resolution}",
        )
        report["carried_shares"] = float(report.get("carried_shares", 0.0)) + float(shares)
        report["carried_usd"] = float(report.get("carried_usd", 0.0)) + notional
        report["carried_resolution"] = resolution

    def _carry_cross_disabled_residual(
        self,
        token_side: str,
        shares: float,
        price: float,
        reason: str,
        report: dict[str, Any],
    ) -> None:
        """Carry a residual instead of forced-crossing it at shutdown.

        Shutdown cross-spread selling is opt-in (``--shutdown-flatten-cross``);
        by default a residual whose exit cross exceeds the measured
        hold-to-resolution cost (or whose bound is unmeasured) is carried
        with an explicit resolution path and a deskew_events row, never
        dumped into a wide book by the emergency exit (measured 2026-12-13:
        a $0.100-spread forced sale cost $3.20 on 37.01 shares that the
        deskew path had refused to cross 18s earlier).
        """
        tok = str(token_side).upper()
        notional = float(shares) * float(price)
        resolution = (
            "carried to the next startup, where orphan flatten/de-skew "
            "re-evaluates it against a fresh book; redeem through the CTF "
            "path at resolution if still held"
        )
        report["reasons"].append(reason)
        report["reasons"].append(
            f"{tok} residual carried with a resolution path: {resolution}"
        )
        self._record_flatten_cross(
            tok,
            float(shares),
            float(price),
            time.time(),
            f"shutdown flatten refused the forced cross and carried the residual | {reason} | resolution: {resolution}",
        )
        report["carried_shares"] = float(report.get("carried_shares", 0.0)) + float(shares)
        report["carried_usd"] = float(report.get("carried_usd", 0.0)) + notional
        report["carried_resolution"] = resolution

    def _ensure_fresh_flatten_book(
        self, token_side: str, report: dict[str, Any]
    ) -> str | None:
        """Fresh snapshot for ``token_side``, refreshing both tokens over REST.

        Returns ``None`` when a usable snapshot exists, otherwise the refusal
        reason. A stale WS snapshot is not a refusal by itself: the REST read
        is the fallback, and only its failure (or a still-empty book) leaves
        the residual.
        """
        if self.has_fresh_book(token_side):
            return None
        return self._refresh_flatten_books(report)

    def _refresh_flatten_books(self, report: dict[str, Any]) -> str | None:
        """Fetch both outcome tokens' L2 books through the CLOB REST read path.

        The snapshot is an action like any other: it pays the engine's measured
        CLOB flight before it lands. ``get_order_book`` already runs through the
        venue client's own request timeout and measured read-retry policy (a
        bounded retry count with measured backoff), so the fetch cannot hang.
        A failed read is returned as a documented refusal with the error; no
        price is derived from a partial payload.
        """
        reader = getattr(self.clob_client, "get_order_book", None)
        if not callable(reader):
            return "book refresh unavailable: the venue client exposes no REST book read"
        flight = self._await_tier2_landing(
            DeSkewPathway.DIRECT_CROSS, purpose="the book is re-read"
        )
        if flight is None:
            return "book refresh refused: no measured CLOB flight"
        report["budget_s"] = float(report["budget_s"]) + float(flight.total_s)
        failures: list[str] = []
        for token_side, token_id in (("YES", self.asset_id_yes), ("NO", self.asset_id_no)):
            try:
                payload = reader(token_id)
            except Exception as exc:  # noqa: BLE001 - a failed read leaves the residual
                failures.append(f"{token_side} read failed: {exc}")
                continue
            if not isinstance(payload, dict):
                failures.append(
                    f"{token_side} read returned {type(payload).__name__}, not a book object"
                )
                continue
            bids = payload.get("bids")
            asks = payload.get("asks")
            if not isinstance(bids, list) or not isinstance(asks, list):
                failures.append(f"{token_side} book payload has no bids/asks lists")
                continue
            self.on_book_update(token_side, bids, asks, timestamp=time.time())
            logger.info(
                f"[SHUTDOWN] Flatten {self.condition_id[:12]}: refreshed "
                f"{token_side} book over REST ({len(bids)} bid / {len(asks)} ask levels)"
            )
        if failures:
            return "book refresh failed (" + "; ".join(failures) + ")"
        if not (self.has_fresh_book("YES") and self.has_fresh_book("NO")):
            return "book refresh did not produce a fresh snapshot"
        return None

    def _displayed_exit_plan(
        self,
        token_side: str,
        max_size: float,
        report: dict[str, Any] | None = None,
        *,
        below_price: float | None = None,
    ) -> tuple[tuple[float, float, float] | None, list[tuple[float, float]], str | None]:
        """Live-book exit plan: ``((limit_price, size, mid), walked, reason)``.

        The limit price is the deepest displayed bid level needed to absorb
        ``max_size`` and never walks further than one measured reward-band width
        below the best bid, so no price is invented and the exit cannot dump
        through an empty vacuum. ``walked`` is the displayed depth the sweep
        consumes, top level first: it is the audit trail of which levels the
        exit actually sold into, and of what is left below them.

        ``below_price`` is the deepest price an earlier sweep on this side
        already consumed. A SELL limit at ``p`` matches every bid at or above
        ``p``, so those levels are gone for good; a re-plan may only walk
        strictly deeper. Without it a static book (a frozen snapshot, or an
        unchanged paper book) was priced again and again at the same exhausted
        price: run 2026-12-10 20:37 submitted SELL 45.00 YES @ $0.600 five
        times, at 4c/share, instead of one sweep across the displayed levels.

        A wide displayed spread is *not* a refusal here. Run evidence
        (2026-12-09 09:57:57): ``YES exit refused: spread $0.247 > $0.050``
        left 73 YES plus 20 YES of another market open at shutdown - the band
        is the market's *reward-eligibility* width, not an execution limit, and
        refusing to liquidate an exit-level position to protect it is the wrong
        trade. The exit still only sells into displayed bids, at displayed
        prices, and the spread it pays is reported as realized cost.
        """
        tok = str(token_side).upper()
        comp = "NO" if tok == "YES" else "YES"
        # A binary market's depth is shared: a displayed bid for this token at
        # ``p`` is an ask for the complement at ``1 - p`` with the same size.
        # ``get_best_bid_ask`` already cross-infers the touch from the
        # complement, so the band math must mirror the complementary ask depth
        # the same way. Without this, a book that only arrived on the other
        # token shows a best bid with zero parsed levels and refuses a sellable
        # residual (run 2026-12-09 13:56:32: 1330 YES, bid $0.210, 0 levels).
        levels = list(self._book_depth.get(tok, ([], []))[0])
        mirrored = False
        if not levels:
            comp_asks = self._book_depth.get(comp, ([], []))[1]
            levels = [
                (round(1.0 - float(price), 6), float(size))
                for price, size in comp_asks
                if 0.0 < float(price) < 1.0 and float(size) > 0.0
            ]
            mirrored = bool(levels)
        bid, ask = self.get_best_bid_ask(tok)
        if levels:
            # The depth is the same book the touch describes; a cross-inferred
            # best bid is rounded to 4 dp, so keep the touch at least at the
            # displayed top level instead of dropping it as "above the bid".
            top_level = max(price for price, _size in levels)
            if bid is None or float(bid) < top_level - 1e-9:
                bid = top_level
        if bid is None or not (0.0 < float(bid) < 1.0):
            return None, [], f"{tok} exit refused: no displayed bid"
        best_bid = float(bid)
        mid = best_bid
        max_cross_spread = max(
            0.05, float(getattr(self, "rewards_max_spread", 4.5) or 4.5) / 100.0
        )
        if ask is not None and 0.0 < float(ask) < 1.0:
            best_ask = float(ask)
            if best_ask <= best_bid:
                return None, [], (
                    f"{tok} exit refused: crossed book "
                    f"(bid ${best_bid:.3f} >= ask ${best_ask:.3f})"
                )
            spread = best_ask - best_bid
            mid = (best_bid + best_ask) / 2.0
            if spread > max_cross_spread + 1e-9 and report is not None:
                note = (
                    f"{tok} exit crosses a displayed spread ${spread:.3f} "
                    f"(bid ${best_bid:.3f} / ask ${best_ask:.3f}) wider than the "
                    f"${max_cross_spread:.3f} depth band; selling into the "
                    "displayed bid instead"
                )
                # The flatten re-plans inside its patience window, so the same
                # book is priced more than once; the reason belongs in the
                # report once, not once per re-plan.
                if note not in report["reasons"]:
                    report["reasons"].append(note)

        floor_price = max(0.0, best_bid - max_cross_spread)
        cumulative = 0.0
        in_band_shares = 0.0
        limit_price = best_bid
        walked: list[tuple[float, float]] = []
        for level in sorted(levels, key=lambda lv: -float(lv[0])):
            try:
                price, size = float(level[0]), float(level[1])
            except (TypeError, ValueError, IndexError):
                continue
            if price < floor_price - 1e-9:
                # Levels are descending: nothing below this can be in band.
                break
            if below_price is not None and price >= float(below_price) - 1e-9:
                # Already consumed by an earlier sweep at this price or above.
                continue
            if price <= 0.0 or price > best_bid + 1e-9 or size <= 0.0:
                continue
            in_band_shares += size
            take = min(size, max(0.0, float(max_size) - cumulative))
            if take > 0.0:
                walked.append((price, take))
            cumulative += size
            limit_price = price
            if cumulative >= float(max_size) - 1e-9:
                break
        size = min(float(max_size), cumulative)
        if size <= 1e-9:
            ask_text = "absent" if ask is None else f"${float(ask):.3f}"
            source = f" mirrored from {comp} asks" if mirrored else ""
            below = (
                ""
                if below_price is None
                else f"; ${float(below_price):.3f} and above already swept"
            )
            return None, [], (
                f"{tok} exit refused: no displayed bid depth at/above "
                f"${floor_price:.3f} (book: bid ${best_bid:.3f} / ask {ask_text}, "
                f"{len(levels)} displayed bid level(s){source}, "
                f"{in_band_shares:.2f} shares inside the band{below})"
            )
        # The venue floors order size to 2 dp; check the notional on the size
        # that will actually be emitted, not the raw displayed depth. The lot
        # grid must absorb float representation: ``152.92 * 100`` is
        # ``15291.999999999998``, so a bare floor emitted 152.91 and stranded
        # 0.01 shares below the venue minimum (run 5, both markets). Never
        # emit more than the protocol holding of the leg.
        size = min(venue_lot_shares(size), venue_lot_shares(float(max_size)))
        if size <= 1e-9:
            return None, [], (
                f"{tok} exit refused: displayed depth is below one venue lot "
                "(0.01 shares)"
            )
        tick = float(getattr(self, "tick_size", 0.01) or 0.01)
        limit_price = round(math.floor(limit_price / tick + 1e-9) * tick, 6)
        limit_price = min(max(limit_price, tick), 1.0 - tick)
        min_shares = max(
            CLOB_MIN_ORDER_SHARES, float(getattr(self, "min_order_usd", 0.0) or 0.0)
        )
        if float(size) + 1e-9 < min_shares:
            return None, [], (
                f"{tok} exit refused: displayed depth {size:.2f} shares is below "
                f"the venue minimum min_order_usd {min_shares:.2f} shares"
            )
        notional = float(size) * float(limit_price)
        if notional + 1e-9 < CLOB_MIN_ORDER_NOTIONAL_USD:
            return None, [], (
                f"{tok} exit refused: displayed depth {size:.2f} @ "
                f"${limit_price:.3f} = ${notional:.4f} notional is below the "
                f"venue minimum ${CLOB_MIN_ORDER_NOTIONAL_USD:.2f} per leg"
            )
        # Report the depth the emitted size actually consumes, not the level
        # tail past the order.
        emitted = float(size)
        trimmed: list[tuple[float, float]] = []
        for level_price, level_size in walked:
            if emitted <= 1e-9:
                break
            take = min(level_size, emitted)
            trimmed.append((float(level_price), float(take)))
            emitted -= take
        return (float(limit_price), float(size), float(mid)), trimmed, None

    def _record_flatten_cross(
        self, token_side: str, size: float, price: float, ts: float, outcome: str
    ) -> None:
        """Persist a shutdown flatten cross like any other Tier-2 attempt.

        The flatten is the emergency exit, so it belongs in ``deskew_events``
        with its outcome. It used to pay a CLOB flight, log it as a Tier-2
        cross, and write nothing: run 2 (2026-12-10 02:51:14) and run 4 both
        ended with zero rows for crosses that did happen or were refused.
        """
        self._record_deskew_attempt(
            DeSkewDecision(
                pathway=DeSkewPathway.DIRECT_CROSS,
                urgency_level="CRITICAL_PANIC",
                target_token=str(token_side).upper(),
                action_side="SELL",
                order_type="MARKET_TAKER",
                target_price=float(price),
                target_size=float(size),
                expected_cost_bps=0.0,
                synthetic_savings_cents=0.0,
                reason=(
                    "shutdown flatten: the residual inventory has to leave "
                    "before the venue closes"
                ),
            ),
            ts,
            outcome=outcome,
            price=price,
            size=size,
        )

    def _execute_flatten_exit(
        self,
        token_side: str,
        size: float,
        limit_price: float,
        report: dict[str, Any],
    ) -> tuple[float, float, float]:
        """Place the marketable exit and book only the venue-reported fill."""
        tok = str(token_side).upper()
        ts = time.time()
        if self.dry_run:
            # A dry-run engine has no venue order path that reports fills; the
            # modelled fill is the paper path this stack already uses.
            fee = self._taker_fee(size, limit_price)
            self._apply_fill(tok, "SELL", size, limit_price, fee_usd=fee, ts=ts, is_taker=True)
            self._record_flatten_cross(
                tok, size, limit_price, ts, "simulated shutdown flatten (dry-run)"
            )
            logger.warning(
                f"[DRY-RUN] Shutdown flatten SELL {size:.2f} {tok} @ "
                f"${limit_price:.3f} | modelled fill"
            )
            return size, limit_price, fee

        token_id = self.asset_id_yes if tok == "YES" else self.asset_id_no
        logger.warning(
            f"[SHUTDOWN] Flatten {self.condition_id[:12]}: submitting SELL "
            f"{size:.2f} {tok} @ ${limit_price:.3f} (book bid at plan)"
        )
        place_started = time.perf_counter()
        res = self.clob_client.place_order(
            token_id=token_id,
            side="SELL",
            price=limit_price,
            size=size,
            tick_size=self.tick_size,
            neg_risk=self.neg_risk,
            fee_rate_bps=self.fee_rate_bps,
            min_order_usd=CLOB_MIN_ORDER_NOTIONAL_USD,
            post_only=False,
        )
        place_elapsed_s = time.perf_counter() - place_started
        if not res.success:
            # A POST that never answered is not a clean failure: the venue may
            # be resting this order. Track it under a client order id so a later
            # sync adopts it (or books its fill), and keep its collateral
            # reserved. Treating it as "nothing happened" produced an untracked
            # live order and a duplicate re-place on the next tick.
            unknown = str(getattr(res, "status", "") or "") in UNKNOWN_PLACEMENT_STATUSES
            if unknown:
                coid = self._track_unknown_placement(
                    qid=f"SHUTDOWN_FLAT_{tok}_{time.time_ns()}",
                    token_id=token_id,
                    token_side=tok,
                    side="SELL",
                    price=limit_price,
                    size=size,
                    ts=ts,
                    status=str(getattr(res, "status", "") or "UNKNOWN"),
                    detail=str(res.error_message or ""),
                )
                self._record_flatten_cross(
                    tok,
                    size,
                    limit_price,
                    ts,
                    f"shutdown flatten outcome unknown at the venue "
                    f"({getattr(res, 'status', '')}); tracked as {coid}",
                )
                report["reasons"].append(
                    f"{tok} exit outcome unknown ({getattr(res, 'status', '')}): "
                    f"{size:.2f} shares at ${limit_price:.3f} are tracked as {coid}; "
                    "the venue must be read before the residual is computed"
                )
                return 0.0, 0.0, 0.0
            self._record_flatten_cross(
                tok,
                size,
                limit_price,
                ts,
                f"shutdown flatten rejected by the venue: {res.error_message}",
            )
            logger.warning(
                f"[SHUTDOWN] Flatten {self.condition_id[:12]}: exit order "
                f"{size:.2f} {tok} @ ${limit_price:.3f} rejected by the venue: "
                f"{res.error_message}"
            )
            return 0.0, 0.0, 0.0
        # A confirmed POST measured one real venue round trip; the cancel and
        # reconcile reads below then see the state that exists at landing. A
        # rejected POST never landed, so its wall time is not a flight and must
        # not overwrite the measurement the next cross prices itself with.
        if res.success and place_elapsed_s > 0.0:
            self._last_clob_rtt_ms = place_elapsed_s * 1000.0
        flight_s = self._venue_rtt_s()
        if flight_s is not None:
            self._wait_venue_flight(max(0.0, flight_s - place_elapsed_s))
        self._record_flatten_cross(tok, size, limit_price, ts, "shutdown flatten approved")

        qid = f"SHUTDOWN_FLAT_{tok}_{time.time_ns()}"
        self.active_quotes[qid] = {
            "quote_id": qid,
            "order_id": res.order_id,
            "market": self.condition_id,
            "token_side": tok,
            "side": "SELL",
            "price": limit_price,
            "size": size,
            "size_matched": 0.0,
            "queue_ahead": 0.0,
            "score": 0.0,
            "v_queue": 0.0,
            "timestamp": ts,
            "status": "LIVE",
            "is_dry_run": res.is_dry_run,
            "is_taker": True,
        }
        booked_before = len(self.fills_history)
        # A marketable order must not survive shutdown as a resting quote. The
        # cancel path reads the venue's own order record, so a partial fill is
        # booked at the venue price and an unfilled remainder is removed; a
        # fill is never inferred from the requested size.
        self._cancel_quote(qid)
        records = [
            record
            for record in self.fills_history[booked_before:]
            if str(record.order_id) == str(res.order_id)
        ]
        filled = sum(float(record.fill_size) for record in records)
        if filled <= 0.0:
            logger.warning(
                f"[SHUTDOWN] Flatten {self.condition_id[:12]}: exit order "
                f"{res.order_id} landed with no venue-reported fill at "
                f"${limit_price:.3f} (requested {size:.2f} {tok})"
            )
            return 0.0, 0.0, 0.0
        proceeds = sum(
            float(record.fill_size) * float(record.fill_price) for record in records
        )
        fee = sum(
            self._taker_fee(float(record.fill_size), float(record.fill_price))
            for record in records
        )
        logger.warning(
            f"[SHUTDOWN] Flatten {self.condition_id[:12]}: exit order "
            f"{res.order_id} landed — venue filled {filled:.2f} {tok} @ "
            f"${proceeds / filled:.4f} for ${proceeds:.4f}, fee ${fee:.4f}"
        )
        if qid in self.active_quotes:
            report["reasons"].append(
                f"{tok} exit order {res.order_id} was not confirmed cancelled; "
                "the remainder may still fill"
            )
        return filled, proceeds / filled, fee

    def update_quote_size(
        self,
        new_quote_size: float,
        timestamp: float | None = None,
        *,
        force: bool = False,
    ) -> bool:
        """Apply sizing update; governor enforces cap/25% hysteresis unless ``force=True``."""
        new_size = float(new_quote_size)
        current = float(self.quote_size)
        if not force:
            max_shares = float(
                getattr(self.risk_manager.config, "max_quote_size_shares", 0.0) or 0.0
            )
            if max_shares > 0.0 and new_size > max_shares:
                logger.warning(
                    f"Governor RESIZE_QUOTE ignored: {new_size:.2f} shares exceeds "
                    f"max_quote_size_shares={max_shares:.2f}"
                )
                return False
            if current > 0.0 and abs(new_size - current) / current < 0.25:
                logger.info(
                    f"Governor RESIZE_QUOTE ignored: {current:.2f} -> {new_size:.2f} shares "
                    "is a <25% change"
                )
                return False
        return super().update_quote_size(new_quote_size, timestamp=timestamp)

    def close(self) -> None:
        """Cancel quotes with venue confirmation, then close persistence."""
        self.settle_pending_paper_accrual()
        try:
            tracker = getattr(self, "_markout_tracker", None)
            if tracker is not None:
                pending = tracker.stop()
                if pending:
                    logger.info(
                        f"Shutdown: {pending} markout horizon(s) not reached; left NULL"
                    )
        except Exception as e:  # noqa: BLE001 - shutdown must reach quote cancellation
            logger.warning(f"Shutdown: markout tracker stop failed: {e}")
        try:
            if getattr(self, "_shutdown_cancel_confirmed", False) and not getattr(self, "active_quotes", {}):
                confirmed = True
            else:
                confirmed = self.cancel_all_quotes()
            if confirmed:
                logger.info("Shutdown: venue confirmed all resting quotes are cancelled")
            else:
                logger.warning(
                    "Shutdown: venue did not confirm that all quotes are cancelled; "
                    "verify open orders before restarting"
                )
        except Exception as e:  # noqa: BLE001 - shutdown must still close persistence
            logger.error(f"Shutdown: quote cancellation failed: {e}")
        try:
            self.flush_wal()
        except Exception as e:  # noqa: BLE001 - shutdown must still close persistence
            logger.warning(f"Shutdown: WAL checkpoint failed: {e}")
        # Serialize connection teardown on the writer lock: closing while an
        # epoch/snapshot writer holds a cursor on this connection is a
        # use-after-close race in CPython sqlite3 (measured process death
        # 2026-12-13 04:11 during a rotation drain, right after the venue
        # cancel confirmations). Swap _conn to None under the lock so late
        # writers fail cleanly via _write_transaction's closed guard.
        try:
            with self._db_write_lock():
                conn, self._conn = self._conn, None
                if conn is not None:
                    conn.close()
        except Exception as e:  # noqa: BLE001 - shutdown must not mask the drain
            logger.log("NOTIFY", f"Shutdown: SQLite close failed: {e}")
