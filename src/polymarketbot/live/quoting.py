"""Quote lifecycle and the two-tier de-skew quote loop.

Mixed into ``BaseMarketMakingEngine``: every method is bound to the engine
instance and mutates its quotes exactly as before, so the tick order is
unchanged by living in a separate module.
"""

from __future__ import annotations

import math
import threading
import time
from datetime import UTC, datetime
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.risk.contracts import RiskAction, RiskDecision
from polymarketbot.strategy.reward.deskew import (
    DeSkewDecision,
    DeSkewPathway,
    DynamicThresholdCalculator,
)
from polymarketbot.strategy.reward.fill_measurement import (
    markout_worst_case_cents,
)
from polymarketbot.strategy.reward.scanner.candidates import infer_market_category
from polymarketbot.strategy.reward.scoring import (
    OrderQuote,
    compute_book_side_scores,
    compute_minimum_score,
    order_spread_cents,
)
from polymarketbot.strategy.sizing import (
    CLOB_MIN_ORDER_NOTIONAL_USD,
    CLOB_MIN_ORDER_SHARES,
    minimum_pair_shares,
)

logger = get_logger("trading.base")

# Live pair lots observed by attached engines, keyed by condition id. The
# allocator's next pass prices an active slot from this observation instead of
# the candidate's stored mid, so a leg resting at the venue tick keeps its
# integer lot (and exchange notional floor) even when the mid looks benign.
_LIVE_PAIR_LOT_LOCK = threading.RLock()
_LIVE_PAIR_LOTS: dict[str, tuple[float, float, float]] = {}

# Front-of-queue decisions already logged, keyed by the measured basis, so a
# tick loop does not re-log the same join every pass.
_FRONT_QUEUE_LOGGED: set[tuple[Any, ...]] = set()


def publish_live_pair_lot(
    condition_id: str,
    *,
    leg_yes: float,
    leg_no: float,
    floor_shares: float,
) -> None:
    """Record the pair lot the quoting layer just priced from the live book."""
    cid = str(condition_id or "")
    yes = float(leg_yes)
    no = float(leg_no)
    floor = round(float(floor_shares), 2)
    if not cid or floor <= 0 or not (0.0 < yes < 1.0 and 0.0 < no < 1.0):
        return
    with _LIVE_PAIR_LOT_LOCK:
        _LIVE_PAIR_LOTS[cid] = (yes, no, floor)


def get_live_pair_lot(condition_id: str) -> tuple[float, float, float] | None:
    """``(leg_yes_price, leg_no_price, floor_shares)`` last seen, or ``None``."""
    cid = str(condition_id or "")
    if not cid:
        return None
    with _LIVE_PAIR_LOT_LOCK:
        return _LIVE_PAIR_LOTS.get(cid)


def clear_live_pair_lots() -> None:
    """Drop all observations (tests, and a fresh session)."""
    with _LIVE_PAIR_LOT_LOCK:
        _LIVE_PAIR_LOTS.clear()


# Unfunded decisions already cancelled/logged, keyed by condition id at the
# market's own tick quantum. The latch lives outside the engine so a rebuilt
# slot (selection, rotation, capital-only rebuild) does not re-log and
# re-cancel the same stable state; a funded tick clears it.
_UNFUNDED_LATCH_LOCK = threading.RLock()
_UNFUNDED_LATCH: dict[str, tuple[float, int]] = {}


def latch_unfunded(
    condition_id: str,
    *,
    floor_shares: float,
    pair_price: float,
    tick: float,
) -> bool:
    """True when this unfunded state is new; False when already latched.

    The key is the 0.01-share floor and the pair price quantized to the venue
    tick, which is the precision the resting order actually uses: float
    drift inside one tick (0.9699999 vs 0.9700001) is one state.
    """
    cid = str(condition_id or "")
    if not cid:
        return True
    floor = round(float(floor_shares), 2)
    price = float(pair_price)
    quantum_tick = float(tick or 0.0)
    quantum = (
        round(price / quantum_tick) if quantum_tick > 0.0 else round(price * 1e6)
    )
    key = (floor, quantum)
    with _UNFUNDED_LATCH_LOCK:
        if _UNFUNDED_LATCH.get(cid) == key:
            return False
        _UNFUNDED_LATCH[cid] = key
        return True


def clear_unfunded_latch(condition_id: str) -> None:
    """Forget the unfunded state for ``condition_id`` (funded tick, tests)."""
    cid = str(condition_id or "")
    with _UNFUNDED_LATCH_LOCK:
        _UNFUNDED_LATCH.pop(cid, None)


def clear_unfunded_latches() -> None:
    """Forget every unfunded state (tests, fresh session)."""
    with _UNFUNDED_LATCH_LOCK:
        _UNFUNDED_LATCH.clear()


def _reservation_price(
    mid_yes: float,
    net_q: float,
    gamma: float,
    days_to_resolution: float,
) -> float:
    """Avellaneda-Stoikov reservation price for the YES leg.

    ``r = mid - q * gamma * sigma^2`` where ``sigma^2`` is the shared
    Wright-Fisher bounded variance (:meth:`DynamicThresholdCalculator.
    calculate_bounded_variance`). ``days_to_resolution`` is the engine's
    remaining life recomputed from the market deadline at this quote, floored
    at the measured reaction time (never at a fabricated hour).
    """
    tau = float(days_to_resolution)
    variance = DynamicThresholdCalculator.calculate_bounded_variance(mid_yes, tau)
    return max(0.01, min(0.99, mid_yes - (net_q * gamma * variance)))


class QuotingMixin:
    """Reprice gate, Q_min scoring, tier-1 fading and neutral maker quoting."""

    def should_reprice(
        self,
        existing: dict | None,
        price: float,
        size: float,
        ts: float,
    ) -> bool:
        """Return True when a resting quote must be cancelled/replaced.

        A missing quote always needs placement. An existing quote is left untouched
        while it is younger than ``min_reprice_interval_s`` and when neither its
        price has moved by more than ``min_reprice_ticks`` ticks nor its size has
        changed materially. This is what stops the cancel/replace storm that
        destroys FIFO queue priority (the actual source of LP income).
        """
        if not existing:
            return True

        tick = self.quote_tick_size if self.quote_tick_size > 0 else 0.001
        last_ts = float(existing.get("timestamp", 0.0) or 0.0)
        if ts - last_ts < self.min_reprice_interval_s:
            return False

        existing_price = float(existing.get("price", 0.0) or 0.0)
        existing_size = float(existing.get("size", 0.0) or 0.0)
        price_moved = abs(float(price) - existing_price)
        size_moved = abs(float(size) - existing_size)
        return not (price_moved <= self.min_reprice_ticks * tick and size_moved < 1e-06)

    def compute_quote_scores(self) -> tuple[float, float, float]:
        """Return ``(q_min, q_one, q_two)`` for the currently resting quotes.

        Uses the official complementary-book scoring with the live YES/NO mids and
        the real max spread / minimum size. Every resting quote is treated as having
        survived the full sampled minute.
        """
        b_yes, a_yes = self.get_best_bid_ask("YES")
        b_no, a_no = self.get_best_bid_ask("NO")
        if b_yes is None or a_yes is None or b_no is None or a_no is None:
            logger.debug(
                f"No complete book for {self.condition_id}; reward score is zero"
            )
            return 0.0, 0.0, 0.0

        mid_yes = (b_yes + a_yes) / 2.0
        mid_no = (b_no + a_no) / 2.0

        yes_quotes: list[OrderQuote] = []
        no_quotes: list[OrderQuote] = []
        for q in self.active_quotes.values():
            price = float(q.get("price", 0.0) or 0.0)
            size = float(q.get("size", 0.0) or 0.0)
            if size <= 0.0 or not (0.0 < price < 1.0):
                continue
            quote = OrderQuote(
                side=str(q.get("side", "BUY")).upper(),
                outcome=str(q.get("token_side", "YES")).upper(),
                price=price,
                size=size,
            )
            if quote.outcome == "NO":
                no_quotes.append(quote)
            else:
                yes_quotes.append(quote)

        q_one_yes, q_two_yes = compute_book_side_scores(
            yes_quotes,
            mid_price_yes=mid_yes,
            max_spread_cents=self.rewards_max_spread,
            min_size=self.rewards_min_size,
        )
        # Passing ``1 - mid_no`` scores the NO book around its own mid (the scorer
        # derives mid_no as ``1 - mid_price_yes``) while keeping the Q1/Q2 mapping.
        q_one_no, q_two_no = compute_book_side_scores(
            no_quotes,
            mid_price_yes=1.0 - mid_no,
            max_spread_cents=self.rewards_max_spread,
            min_size=self.rewards_min_size,
        )

        q_one = q_one_yes + q_one_no
        q_two = q_two_yes + q_two_no
        q_min = compute_minimum_score(q_one=q_one, q_two=q_two, midpoint=mid_yes)
        return q_min, q_one, q_two

    def evaluate_quotes(self, timestamp: float | None = None) -> None:
        """Run 2-Tier Dynamic De-Skewing Optimizer and generate maker quotes."""
        ts = timestamp or time.time()
        pos = self.get_position(self.condition_id)

        # Check master RiskManager halt or kill-switch status
        if self.risk_manager.portfolio_state.is_halted or self.risk_manager.portfolio_state.kill_switch_active:
            if self.active_quotes:
                self.cancel_all_quotes()
            return

        # Immediate Risk Breaker check on current mark-to-market equity
        cash_val = self.get_cash()
        equity_val = self.get_equity()
        self.risk_manager.update_portfolio_pnl(
            current_equity=equity_val,
            realized_pnl=pos.realized_pnl,
            unrealized_pnl=self._unrealized_pnl(),
            current_cash=cash_val,
            timestamp=ts,
        )
        if self.risk_manager.portfolio_state.is_halted or self.risk_manager.portfolio_state.kill_switch_active:
            if self.active_quotes:
                self.cancel_all_quotes()
            return

        # TEST-ONLY (pinned-basket C scenario): simulate the order-floor
        # outcome — slot marked unfunded while carrying inventory — so the
        # force-flatten routing below is exercised deterministically. The
        # floor check itself is proven live code; production engines never
        # carry ``_test_force_unfunded_with_inventory``.
        if getattr(self, "_test_force_unfunded_with_inventory", False):
            _tnet = abs(float(pos.shares_yes) - float(pos.shares_no))
            if _tnet > 1e-12 and not getattr(self, "_test_unfunded_forced", False):
                self._test_unfunded_forced = True
                self._quote_floor_unfunded = True
                self._min_size_rotation_pending = True
                logger.warning(
                    f"TEST BEHAVIOR: simulating unfunded slot with "
                    f"{_tnet:.2f} sh net inventory on "
                    f"{self.condition_id[:12]} (basket C-scenario)"
                )
            elif _tnet <= 1e-12 and getattr(self, "_test_unfunded_forced", False):
                self._test_unfunded_forced = False
                self._quote_floor_unfunded = False
                self._min_size_rotation_pending = False
                clear_unfunded_latch(str(getattr(self, "condition_id", "") or ""))

        # Quote eligibility, not de-skew eligibility. Two states stop the maker
        # quoting and neither may strand inventory: the venue's integer lot
        # cannot be funded by this slot's capital (run 2, 2026-12-10 01:54:56:
        # the latch was set three seconds after a 1220-share NO fill), and a
        # drain halt that keeps resting orders live while new quotes stop. The
        # Tier-2 exit below runs in both; only the maker quoting is gated.
        quotes_funded = bool(getattr(self, "trading_enabled", True)) and not bool(
            getattr(self, "_min_size_rotation_pending", False)
        )

        # ``get_best_bid_ask`` cross-infers a *complete* complementary book but
        # returns nothing when both tokens are one-sided. Read the raw touched
        # sides as a fallback so a live bid is not discarded with the absent ask.
        raw_bids = getattr(self, "_best_bids", {})
        raw_asks = getattr(self, "_best_asks", {})

        def _touched(side: str) -> tuple[float | None, float | None]:
            # Prefer the real observed touch; cross-inference from the partner
            # token is only the fallback when a side was never seen.
            bid = raw_bids.get(side)
            ask = raw_asks.get(side)
            if bid is None or ask is None:
                inferred_bid, inferred_ask = self.get_best_bid_ask(side)
                if bid is None:
                    bid = inferred_bid
                if ask is None:
                    ask = inferred_ask
            return bid, ask

        b_yes, a_yes = _touched("YES")
        b_no, a_no = _touched("NO")
        if b_yes is None and b_no is None:
            logger.debug(
                f"Neither side of {self.condition_id} is touched; skipping quote evaluation"
            )
            return
        # A missing ask is priced at the lowest consistent value: its own live
        # bid, or the binary no-arbitrage floor ``1 - other ask`` when that
        # other ask is real. This keeps the de-skew reachable — a long-NO
        # inventory can still sell into the live NO bid — instead of the
        # invisible all-four-side refusal that held a one-sided position for 53
        # minutes on 2026-12-10.
        observed_a_yes, observed_a_no = a_yes, a_no
        if a_yes is None and b_yes is not None:
            floor = 1.0 - observed_a_no if observed_a_no is not None else b_yes
            a_yes = self.round_quote_price(max(b_yes, floor), "YES")
            logger.info(
                f"[BOOK] {self.condition_id}: YES ask absent; de-skew prices it at "
                f"{a_yes:.4f} (live YES bid {b_yes:.4f})."
            )
        if a_no is None and b_no is not None:
            floor = 1.0 - observed_a_yes if observed_a_yes is not None else b_no
            a_no = self.round_quote_price(max(b_no, floor), "NO")
            logger.info(
                f"[BOOK] {self.condition_id}: NO ask absent; de-skew prices it at "
                f"{a_no:.4f} (live NO bid {b_no:.4f})."
            )
        if b_yes is None or a_yes is None or b_no is None or a_no is None:
            logger.debug(
                f"No priceable book for {self.condition_id}; skipping quote evaluation"
            )
            return
        mid_yes = (b_yes + a_yes) / 2.0

        # Check Price Jump Volatility Circuit Breaker against external mid (excluding our own quotes)
        ext_mid_yes = (
            self._external_mid_excluding_own_quotes("YES")
            if hasattr(self, "_external_mid_excluding_own_quotes")
            else mid_yes
        )
        # The breaker/cooldown suppresses *quote placement*, never the
        # inventory de-skew. Run 5 (2026-12-10 05:56:22 / 05:55:50) returned
        # here on every tick while the cooldown was armed, so the aged NO legs
        # were only crossed 3-4s after expiry (05:59:29, 06:01:19) and drifted
        # ~14c in between. `cooldown_active` gates the quoting paths below.
        cooldown_active = False
        if ext_mid_yes is not None:
            cooldown_active = self._check_volatility_breaker(ext_mid_yes, ts)
        elif ts < getattr(self, "_volatility_cooldown_until", 0.0):
            cooldown_active = True

        # Microstructure signals
        state_yes = self.micro_risk.flow(self.asset_id_yes)
        rolling_ofi = state_yes.ofi_10_events if state_yes else 0.0
        drift_cents = state_yes.drift_cents if state_yes else 0.0

        # Evaluate skew. Without a fitted calibration (or any other measured
        # input the optimizer needs) de-skewing is disabled: quote neutrally
        # rather than calling into ``None`` or pricing a provisional threshold.
        optimizer = self.deskew_optimizer
        if optimizer is None:
            if not self._deskew_skip_logged:
                has_unbalanced_inv = abs(pos.shares_yes - pos.shares_no) > 1e-12
                log_fn = logger.warning if has_unbalanced_inv else logger.debug
                log_fn(
                    f"DEGRADED: de-skew step skipped for {self.condition_id} "
                    "(no optimizer); quoting neutral two-sided"
                )
                self._deskew_skip_logged = True
            if not cooldown_active:
                self._execute_neutral_maker_quoting(mid_yes, b_yes, a_yes, ts)
            return

        # What a pair-completing BUY could actually spend here. The engine's
        # measured headroom credits the basis of the shares the cross pairs off
        # (and the venue free cash), so quoting it as plain slice cash would
        # reject a merge the slot can fund and route an exit that costs more.
        spendable_cash_usd = max(0.0, float(cash_val))
        read_headroom = getattr(self, "_taker_buy_headroom", None)
        net_q = pos.shares_yes - pos.shares_no
        if callable(read_headroom) and abs(net_q) > 0.0:
            buy_token = "YES" if net_q < 0.0 else "NO"
            buy_price = a_yes if buy_token == "YES" else a_no
            spendable_cash_usd = max(
                0.0, float(read_headroom(buy_token, abs(net_q), buy_price))
            )

        # Measured-patience inputs. Hour: UTC hour of this tick's timestamp.
        # Cohort: the engine's real market question/category (threaded at
        # construction / market-switch rebind from the resolved market
        # payload), derived with the same infer_market_category the patience
        # fitter uses. A synthesized placeholder question ("Condition {cid}"
        # / "Market {cid[:12]}", used when the venue payload carried no
        # question) counts as absent: the carried category then answers, and
        # with neither, None lets the fitted pooled|bucket cell answer.
        # Marginal capital rate: the
        # governor's last MILP shadow yield, stored per re-solve cycle as
        # shadow($/$/day) * cycle_s/86400; per hour = per_cycle * 24/cycle_s
        # ($ per $ per hour). Absent a solved cycle it stays None and the
        # patience test charges no opportunity cost (named in its reason).
        _market_question = str(getattr(self, "market_question", None) or "").strip()
        if _market_question in (
            f"Condition {self.condition_id}",
            f"Market {self.condition_id[:12]}",
        ):
            _market_question = ""
        _market_category = str(getattr(self, "market_category", None) or "").strip()
        patience_cohort = (
            infer_market_category(_market_question)
            if _market_question
            else (_market_category or None)
        )
        _governor = getattr(self, "governor", None)
        _hysteresis = getattr(_governor, "last_hysteresis", None)
        _cycle_s = float(getattr(_governor, "re_solve_interval", 0.0) or 0.0)
        _per_cycle = getattr(
            _hysteresis, "marginal_yield_per_capital_per_cycle", None
        )
        capital_marginal_rate_per_hour = (
            float(_per_cycle) * 24.0 / _cycle_s
            if _per_cycle is not None
            and _cycle_s > 0.0
            and math.isfinite(float(_per_cycle))
            and float(_per_cycle) > 0.0
            else None
        )

        # An unfunded slot carrying inventory cannot quote its way out: every
        # pathway below the tier-2 branch needs funded quotes, so a hold or
        # fade decision idles the position indefinitely (2026-12-12: filled
        # 27.25 YES, slot marked unfunded 1s later, position sat 227s after
        # the last tier-2 attempt until shutdown). The slot has already
        # decided it cannot quote this market; that is the same "caller has
        # decided to leave" as a switch migration, so force the cross-family
        # pathways exactly as ``_switch_flatten_required`` does.
        _force_flatten = bool(
            getattr(self, "_switch_flatten_required", False)
        ) or (not quotes_funded and abs(net_q) > 1e-12)

        decision = optimizer.evaluate_skew(
            shares_yes=pos.shares_yes,
            shares_no=pos.shares_no,
            best_bid_yes=b_yes,
            best_ask_yes=a_yes,
            best_bid_no=b_no,
            best_ask_no=a_no,
            holding_time_seconds=self.inventory_age_seconds(ts),
            rolling_ofi=rolling_ofi,
            micro_price_drift_cents=drift_cents,
            time_to_resolution_days=self.resolution_days(ts),
            # An exit that spends cash cannot be taken by a slot that cannot
            # fund it; the optimizer routes the one that can execute.
            spendable_cash_usd=spendable_cash_usd,
            # A decided switch means the capital is leaving this market: the
            # hold branches (which price the passive leg completing) no longer
            # apply, so the residual must cross instead of aging out.
            force_flatten=_force_flatten,
            patience_cohort=patience_cohort,
            patience_condition_id=self.condition_id,
            patience_utc_hour=datetime.fromtimestamp(ts, UTC).hour,
            capital_marginal_rate_per_hour=capital_marginal_rate_per_hour,
        )
        self.latest_deskew_decision = decision

        # Pathway transitions on an inventory-carrying engine are exit-policy
        # changes; log the change itself. Without this line, a decision that
        # silently leaves DIRECT_CROSS is indistinguishable from a dead tick
        # (2026-12-12: attempts stopped with no recorded reason).
        _decision_sig = (decision.pathway.value, str(decision.urgency_level))
        _prev_decision_sig = getattr(self, "_last_deskew_decision_sig", None)
        self._last_deskew_decision_sig = _decision_sig
        if (
            _prev_decision_sig is not None
            and _decision_sig != _prev_decision_sig
            and abs(net_q) > 1e-12
        ):
            logger.log("NOTIFY", 
                f"[DESKEW] {self.condition_id[:12]} pathway "
                f"{_prev_decision_sig[0]}/{_prev_decision_sig[1]} -> "
                f"{_decision_sig[0]}/{_decision_sig[1]} "
                f"(net {net_q:+.2f} sh): {decision.reason}"
            )

        # Tier 2: Emergency Taker. This is the exit for inventory the breaker
        # found already held, so it runs through the cooldown; the fallback
        # quote does not.
        if decision.pathway in (DeSkewPathway.SYNTHETIC_MERGE, DeSkewPathway.DIRECT_CROSS):
            if self._execute_tier2_taker_deskew(decision, ts):
                return
            if quotes_funded and not cooldown_active:
                self._execute_tier1_passive_fade(decision, mid_yes, b_yes, a_yes, ts)
            return

        if cooldown_active:
            # Every pathway below this point places a resting quote; the
            # breaker already cancelled ours and holds them suppressed until
            # the measured cooldown expires. The de-skew above still ran.
            logger.log("NOTIFY", 
                f"[ASYMMETRIC TOXICITY DEFENSE] {self.condition_id}: volatility "
                f"cooldown active; no new quotes ({decision.reason})"
            )
            return

        if not quotes_funded:
            # Every pathway below this point places a resting quote.
            return

        # Tier 1: Passive Avellaneda-Stoikov Quote Fading
        if decision.pathway == DeSkewPathway.PASSIVE_FADE:
            net_q = pos.shares_yes - pos.shares_no
            if abs(net_q) >= optimizer.q_soft:
                self._execute_tier1_passive_fade(decision, mid_yes, b_yes, a_yes, ts)
                return
            logger.debug(
                f"[ASYMMETRIC TOXICITY DEFENSE] {decision.reason} "
                f"(fading {decision.action_side} {decision.target_token})"
            )

        # Neutral Two-Sided Maker Quoting around Mid
        self._execute_neutral_maker_quoting(mid_yes, b_yes, a_yes, ts)

    def _measure_reward_score(self) -> float | None:
        """Current official Q_min score, or None when it cannot be computed.

        ``None`` is the refusal the paper pillar reports for an unmeasured
        book (:func:`polymarketbot.strategy.reward.accrual.measured_accrual`
        returns ``None`` there too). A missing book is missing data: reporting
        it as a measured ``0.0`` would claim the book was read and scored.
        """
        b_yes, a_yes = self.get_best_bid_ask("YES")
        b_no, a_no = self.get_best_bid_ask("NO")
        if b_yes is None or a_yes is None or b_no is None or a_no is None:
            logger.debug(
                f"No complete book for {self.condition_id}; reward Q_min unmeasured"
            )
            return None
        try:
            q_min, _q_one, _q_two = self.compute_quote_scores()
        except Exception as e:  # noqa: BLE001 - measurement must never break quoting
            logger.debug(f"Reward score measurement failed: {e}")
            return None
        value = float(q_min)
        if math.isnan(value) or value in (float("inf"), float("-inf")):
            return None
        return value

    def _execute_tier1_passive_fade(
        self,
        decision: DeSkewDecision,
        mid_yes: float,
        best_bid_yes: float,
        best_ask_yes: float,
        ts: float,
    ) -> None:
        """Tier 1: Avellaneda-Stoikov inventory quote fading.

        The quote mutation itself is unchanged; the reward score is sampled
        immediately before and after so the fading cost (Q_min given up) is
        measured rather than assumed.
        """
        sig = (
            decision.pathway.value,
            str(decision.urgency_level),
            str(decision.target_token),
            str(decision.action_side),
            round(float(decision.target_size), 2),
            str(decision.reason),
        )
        prev_sig = getattr(self, "_last_tier1_deskew_sig", None)
        prev_ts = float(getattr(self, "_last_tier1_deskew_ts", 0.0) or 0.0)
        record_event = (sig != prev_sig) or (float(ts) - prev_ts >= 60.0)
        if record_event:
            self._last_tier1_deskew_sig = sig
            self._last_tier1_deskew_ts = float(ts)
            self._record_deskew_event(decision, ts)
        q_min_before = self._measure_reward_score() if record_event else None
        inventory_before = float(getattr(self, "shares_yes", 0.0)) + float(
            getattr(self, "shares_no", 0.0)
        )

        self._apply_tier1_passive_fade(decision, mid_yes, best_bid_yes, best_ask_yes, ts)

        if record_event:
            q_min_after = self._measure_reward_score()
            inventory_after = float(getattr(self, "shares_yes", 0.0)) + float(
                getattr(self, "shares_no", 0.0)
            )
            if q_min_before is not None and q_min_after is not None:
                reward_score_lost = max(0.0, q_min_before - q_min_after)
                note = (
                    f"tier1 fade; Q_min {q_min_before:.4f} -> {q_min_after:.4f}"
                )
            else:
                reward_score_lost = 0.0
                note = "tier1 fade; reward Q_min not measurable"
            self._insert_rebalance_row(
                pathway=DeSkewPathway.PASSIVE_FADE.value,
                ts=ts,
                reward_score_lost=reward_score_lost,
                inventory_before=inventory_before,
                inventory_after=inventory_after,
                note=note,
            )

    def _apply_tier1_passive_fade(
        self,
        decision: DeSkewDecision,
        mid_yes: float,
        best_bid_yes: float,
        best_ask_yes: float,
        ts: float,
    ) -> None:
        if self.institutional_mode:
            pos = self.get_position(self.condition_id)
            net_q = pos.shares_yes - pos.shares_no
            r_yes = _reservation_price(
                mid_yes, net_q, self.gamma, self.resolution_days(ts)
            )
            offset = self.spread_offset_cents / 100.0
            tick = self.quote_tick_size if self.quote_tick_size > 0 else 0.001
            best_bid_no, best_ask_no = self.get_best_bid_ask("NO")
            if best_ask_no is None:
                logger.debug(
                    f"No NO book for {self.condition_id}; skipping tier-1 fade"
                )
                return
            mid_no = (
                (best_bid_no + best_ask_no) / 2.0
                if best_bid_no is not None
                else None
            )

            if net_q > 0:
                # Long YES -> tighten NO bid to complete sets; fade/widen YES bid
                target_bid_no = self._value_bounded_bid(
                    1.00 - max(best_bid_yes + tick, decision.target_price),
                    "NO",
                    mid=mid_no,
                    own_ask=best_ask_no,
                    tick=tick,
                )
                faded_bid_yes = self.round_quote_price(r_yes - offset - 0.01, "YES")
                faded_bid_yes, target_bid_no = self._clamp_dual_bids_no_cross(
                    faded_bid_yes,
                    target_bid_no,
                    best_bid_yes=best_bid_yes,
                    best_ask_yes=best_ask_yes,
                    best_bid_no=best_bid_no,
                    best_ask_no=best_ask_no,
                    tick=tick,
                )
                # Both passive deskew legs rest at the same size: the one-sided
                # remainder |net_q|. Whichever completes first (BUY NO pair
                # completion or SELL YES exit) closes the skew passively; the
                # uncompleted remainder is crossed at the Tier-2 deadline.
                deskew_size = abs(net_q)
                if (
                    deskew_size + 1e-9 >= CLOB_MIN_ORDER_SHARES
                    and deskew_size * target_bid_no + 1e-9
                    >= CLOB_MIN_ORDER_NOTIONAL_USD
                    and self.should_reprice(self.active_quotes.get("BUY_NO"), target_bid_no, deskew_size, ts)
                ):
                    self._set_quote("NO", "BUY", target_bid_no, deskew_size, ts)
                if self.should_reprice(
                    self.active_quotes.get("BUY_YES"), faded_bid_yes, self.quote_size, ts
                ):
                    self._set_quote("YES", "BUY", faded_bid_yes, self.quote_size, ts)
                # Two-sided deskew: the underweight NO bid works to complete
                # sets while the overweight YES leg is offered back at the ask.
                # Fills on either end move the book toward neutral without
                # paying the spread to cross, which a one-sided fade paid.
                sell_yes = (
                    self.round_quote_price(best_ask_yes, "YES")
                    if best_ask_yes is not None
                    else None
                )
                sell_yes_size = min(
                    float(getattr(self, "shares_yes", 0.0) or 0.0), deskew_size
                )
                if (
                    sell_yes is not None
                    and sell_yes_size + 1e-9 >= CLOB_MIN_ORDER_SHARES
                    and sell_yes_size * sell_yes + 1e-9
                    >= CLOB_MIN_ORDER_NOTIONAL_USD
                    and self.should_reprice(
                        self.active_quotes.get("SELL_YES"), sell_yes, sell_yes_size, ts
                    )
                ):
                    self._set_quote("YES", "SELL", sell_yes, sell_yes_size, ts)
            elif net_q < 0:
                # Long NO -> tighten YES bid to complete sets; fade/widen NO bid
                target_bid_yes = self.round_quote_price(decision.target_price, "YES")
                faded_bid_no = self._value_bounded_bid(
                    1.00 - (r_yes + offset + 0.01),
                    "NO",
                    mid=mid_no,
                    own_ask=best_ask_no,
                    tick=tick,
                )
                target_bid_yes, faded_bid_no = self._clamp_dual_bids_no_cross(
                    target_bid_yes,
                    faded_bid_no,
                    best_bid_yes=best_bid_yes,
                    best_ask_yes=best_ask_yes,
                    best_bid_no=best_bid_no,
                    best_ask_no=best_ask_no,
                    tick=tick,
                )
                deskew_size = abs(net_q)
                if (
                    deskew_size + 1e-9 >= CLOB_MIN_ORDER_SHARES
                    and deskew_size * target_bid_yes + 1e-9
                    >= CLOB_MIN_ORDER_NOTIONAL_USD
                    and self.should_reprice(
                        self.active_quotes.get("BUY_YES"), target_bid_yes, deskew_size, ts
                    )
                ):
                    self._set_quote("YES", "BUY", target_bid_yes, deskew_size, ts)
                if self.should_reprice(
                    self.active_quotes.get("BUY_NO"), faded_bid_no, self.quote_size, ts
                ):
                    self._set_quote("NO", "BUY", faded_bid_no, self.quote_size, ts)
                # Two-sided deskew: BUY YES completes the pair, SELL NO offers
                # the overweight leg back at the ask. Whichever fills first
                # reduces the skew without crossing the spread.
                sell_no = (
                    self.round_quote_price(best_ask_no, "NO")
                    if best_ask_no is not None
                    else None
                )
                sell_no_size = min(
                    float(getattr(self, "shares_no", 0.0) or 0.0), deskew_size
                )
                if (
                    sell_no is not None
                    and sell_no_size + 1e-9 >= CLOB_MIN_ORDER_SHARES
                    and sell_no_size * sell_no + 1e-9
                    >= CLOB_MIN_ORDER_NOTIONAL_USD
                    and self.should_reprice(
                        self.active_quotes.get("SELL_NO"), sell_no, sell_no_size, ts
                    )
                ):
                    self._set_quote("NO", "SELL", sell_no, sell_no_size, ts)
            else:
                self._execute_neutral_maker_quoting(mid_yes, best_bid_yes, best_ask_yes, ts)
                return

            # Keep the deskew offer on the overweight leg; only the opposite
            # (unwanted) sell is pulled.
            self._cancel_quote("SELL_NO" if net_q > 0 else "SELL_YES")
            return

        # Legacy Single-Token Mode: rest BOTH passive deskew options at the
        # same size (the decision's one-sided remainder) - sell the held leg
        # and buy the opposite leg concurrently, never one sequenced after
        # the other. Whichever fills first closes the pair passively; the
        # uncompleted remainder is crossed at the Tier-2 deadline.
        tick = self.quote_tick_size if self.quote_tick_size > 0 else 0.001
        deskew_size = max(0.0, float(decision.target_size))
        best_bid_no, best_ask_no = self.get_best_bid_ask("NO")
        mid_no = (
            (best_bid_no + best_ask_no) / 2.0
            if best_bid_no is not None and best_ask_no is not None
            else None
        )
        if decision.target_token == "YES" and decision.action_side == "SELL":
            faded_ask = max(
                self.round_quote_price(decision.target_price, "YES"),
                self.round_quote_price(best_bid_yes + tick, "YES"),
            )
            owned_yes = float(getattr(self, "shares_yes", 0.0) or 0.0)
            sell_size = min(owned_yes, deskew_size) if owned_yes > 0.0 else deskew_size
            if self.should_reprice(
                self.active_quotes.get("SELL_YES"), faded_ask, sell_size, ts
            ):
                self._set_quote("YES", "SELL", faded_ask, sell_size, ts)
            if mid_no is not None and best_ask_no is not None:
                buy_no = self._value_bounded_bid(
                    1.00 - faded_ask, "NO", mid=mid_no, own_ask=best_ask_no, tick=tick
                )
                if (
                    deskew_size + 1e-9 >= CLOB_MIN_ORDER_SHARES
                    and deskew_size * buy_no + 1e-9 >= CLOB_MIN_ORDER_NOTIONAL_USD
                    and self.should_reprice(
                        self.active_quotes.get("BUY_NO"), buy_no, deskew_size, ts
                    )
                ):
                    self._set_quote("NO", "BUY", buy_no, deskew_size, ts)
            self._cancel_quote("BID_YES")
            self._cancel_quote("BUY_YES")
        elif decision.target_token == "YES" and decision.action_side == "BUY":
            faded_bid = min(
                self.round_quote_price(decision.target_price, "YES"),
                self.round_quote_price(best_ask_yes - tick, "YES"),
            )
            if self.should_reprice(
                self.active_quotes.get("BUY_YES"), faded_bid, deskew_size, ts
            ):
                self._set_quote("YES", "BUY", faded_bid, deskew_size, ts)
            if best_ask_no is not None:
                owned_no = float(getattr(self, "shares_no", 0.0) or 0.0)
                sell_no_size = min(owned_no, deskew_size) if owned_no > 0.0 else deskew_size
                sell_no = self.round_quote_price(best_ask_no, "NO")
                if (
                    sell_no_size + 1e-9 >= CLOB_MIN_ORDER_SHARES
                    and sell_no_size * sell_no + 1e-9 >= CLOB_MIN_ORDER_NOTIONAL_USD
                    and self.should_reprice(
                        self.active_quotes.get("SELL_NO"), sell_no, sell_no_size, ts
                    )
                ):
                    self._set_quote("NO", "SELL", sell_no, sell_no_size, ts)
            self._cancel_quote("ASK_YES")
            self._cancel_quote("SELL_YES")

    def _leg_adverse_flow(self, token_id: str) -> float:
        """Measured adverse-flow intensity on one quote leg, dimensionless.

        ``|drift| / drift threshold`` is the micro-price's displacement in units
        of the threshold it was judged against, and ``|OFI| / OFI threshold``
        the same for order-flow imbalance; both come from the fitted
        microstructure engine, so no coefficient is assumed here. ``0.0`` means
        unmeasured (a disabled gate, or a book that has not printed) and carries
        no asymmetry between the legs.
        """
        engine = getattr(self, "micro_risk", None)
        read = getattr(engine, "flow", None)
        state = read(token_id) if callable(read) else None
        if state is None or not bool(getattr(state, "measured", False)):
            return 0.0
        intensity = 0.0
        for value, threshold in (
            (state.drift_cents, state.drift_threshold_cents),
            (state.ofi_10_events, state.ofi_threshold),
        ):
            try:
                value = float(value)
                threshold = float(threshold)
            except (TypeError, ValueError):
                continue
            if threshold > 0.0 and math.isfinite(value):
                intensity += abs(value) / threshold
        if bool(getattr(state, "is_toxic", False)):
            intensity += 1.0
        return intensity

    def _pair_discount_weights(self) -> tuple[float, float]:
        """How the pair's spread capture is split between the YES and NO buys.

        Each leg gives up one measured half-spread inside its own mid; which
        leg gives up *more* of that capture is the measured adverse-flow
        asymmetry (:meth:`_leg_adverse_flow`), so a leg whose flow is running
        toxic backs away further and the calm leg keeps the queue. The unit
        offset is the no-measurement limit: with both legs equally toxic (or
        unmeasured) the capture splits evenly, which keeps the pair two-sided
        instead of collapsing the discount onto one leg.
        """
        yes = 1.0 + self._leg_adverse_flow(self.asset_id_yes)
        no = 1.0 + self._leg_adverse_flow(self.asset_id_no)
        total = yes + no
        if total <= 0.0:
            return 0.5, 0.5
        return yes / total, no / total

    def _value_bounded_bid(
        self,
        price: float,
        token_side: str,
        *,
        mid: float | None,
        own_ask: float | None,
        tick: float,
    ) -> float:
        """A BUY limit on this token's tick that is never above its own mid.

        A binary share bought above its own mid is bought above fair value, and
        no reward pays for the markout. On 2026-12-10 05:55 the NO buy rested at
        0.664 against a 0.646 NO mid, took 1,348 shares through it, and the
        market re-marked NO to 0.516-0.557. ``own_ask - tick`` keeps the order
        post-only; the mid ceiling keeps the quote inside the half of the book a
        bid belongs to, so a one-sided fill is never immediately under water. A
        quote exactly at the mid is still a maker quote (the mid sits inside the
        spread), so the tick rounding is stepped back only when it would land
        above the mid.
        """
        bounded = float(price)
        if own_ask is not None:
            bounded = min(bounded, float(own_ask) - tick)
        if mid is None:
            return self.round_quote_price(bounded, token_side)
        ceiling = float(mid)
        bounded = min(bounded, ceiling)
        rounded = self.round_quote_price(bounded, token_side)
        if rounded > ceiling + 1e-12:
            rounded = self.round_quote_price(bounded - tick, token_side)
        return rounded

    def _measured_quote_horizon_s(self) -> float | None:
        """The measured horizon the fill/markout side is priced at, or ``None``.

        The micro-risk horizon is the engine's own reprice cadence; the markout
        artifact's nearest measured cell is selected by the estimator itself.
        No value is invented when neither is measured.
        """
        for owner in (getattr(self, "micro_risk", None), self):
            if owner is None:
                continue
            for attr in ("horizon_seconds", "min_reprice_interval_s"):
                try:
                    horizon = float(getattr(owner, attr, None))
                except (TypeError, ValueError):
                    continue
                if horizon > 0.0:
                    return horizon
        return None

    def _front_queue_authorized(
        self,
        *,
        tok: str,
        side: str,
        price: float,
        size: float,
        mid: float,
        best_bid: float | None,
        best_ask: float | None,
    ) -> tuple[bool, dict[str, Any]]:
        """Whether the measured **worst-case** tail pays for a front-of-queue quote.

        A quote that improves the touch has ``queue_ahead == 0``: every seller
        print at its price fills it. The only measured bound for that loss is
        the high quantile of the adverse markout (``markout_worst_case_cents``),
        never CVaR95 - the 2026-12-10 run priced CVaR95 2.53c and crossed out at
        10.5c.

        The budget is measured from the book itself: the round-trip cross cost
        of a filled bid at this touch, ``mid - best_bid`` (equivalently the
        entry edge ``mid - price`` plus the loss ``price - best_bid`` to unwind
        at the bid), for a sell ``best_ask - mid``; plus the reward the market
        publishes over the priced horizon. If the measured worst-case drift is
        inside that cost, the fill's worst outcome is no worse than the unwind
        the book already quotes. When the artifact carries no high quantile the
        gate refuses (the tape cannot support a worst-case bound) and the caller
        joins the existing best bid instead. The basis of every decision is
        logged once.
        """
        tick = 0.0
        for attr in ("tick_size", "quote_tick_size"):
            try:
                candidate = float(getattr(self, attr, 0.0) or 0.0)
            except (TypeError, ValueError):
                candidate = 0.0
            if candidate > 0.0:
                tick = candidate
                break
        horizon = self._measured_quote_horizon_s()
        worst_case = (
            markout_worst_case_cents(tick, horizon) if tick > 0.0 else None
        )
        side_u = str(side).upper()
        if side_u == "BUY":
            edge_c = (float(mid) - float(price)) * 100.0
            cross_c = (
                (float(mid) - float(best_bid)) * 100.0
                if best_bid is not None
                else 0.0
            )
        else:
            edge_c = (float(price) - float(mid)) * 100.0
            cross_c = (
                (float(best_ask) - float(mid)) * 100.0
                if best_ask is not None
                else 0.0
            )
        daily_reward = 0.0
        try:
            daily_reward = float(getattr(self, "daily_reward_rate", 0.0) or 0.0)
        except (TypeError, ValueError):
            daily_reward = 0.0
        reward_c = 0.0
        if daily_reward > 0.0 and size > 0.0 and horizon is not None and horizon > 0.0:
            # The whole published pool attributed to this quote's shares is an
            # upper bound on its reward over the priced horizon; using it only
            # makes the front gate more permissive, never less.
            reward_c = daily_reward * (float(horizon) / 86400.0) / float(size) * 100.0
        budget_c = max(0.0, cross_c) + max(0.0, reward_c)
        allowed = worst_case is not None and worst_case <= budget_c
        basis = {
            "token": str(tok).upper(),
            "side": side_u,
            "front_price": round(float(price), 6),
            "mid": round(float(mid), 6),
            "tick": tick,
            "horizon_s": horizon,
            "worst_case_cents": None if worst_case is None else round(worst_case, 4),
            "edge_cents": round(edge_c, 4),
            "cross_cents": round(cross_c, 4),
            "reward_cents": round(reward_c, 4),
            "budget_cents": round(budget_c, 4),
            "allowed": allowed,
        }
        key = (
            str(getattr(self, "condition_id", "") or ""),
            basis["token"],
            side_u,
            basis["worst_case_cents"],
            basis["budget_cents"],
            allowed,
        )
        if key not in _FRONT_QUEUE_LOGGED:
            _FRONT_QUEUE_LOGGED.add(key)
            if allowed:
                logger.info(
                    f"[QUEUE FRONT] {basis['token']} {side_u} at {price:.4f}: "
                    f"measured worst-case tail {worst_case:.2f}c <= budget "
                    f"{budget_c:.2f}c (cross {cross_c:.2f}c + reward "
                    f"{reward_c:.4f}c; edge {edge_c:.2f}c, tick={tick:g}, "
                    f"horizon={horizon}s); front placement authorized"
                )
            else:
                reason = (
                    "no measured high-quantile tail"
                    if worst_case is None
                    else f"measured worst-case tail {worst_case:.2f}c > budget {budget_c:.2f}c"
                )
                logger.info(
                    f"[QUEUE FRONT] {basis['token']} {side_u} at {price:.4f} refused: "
                    f"{reason} (cross {cross_c:.2f}c + reward {reward_c:.4f}c; "
                    f"edge {edge_c:.2f}c, tick={tick:g}, horizon={horizon}s); "
                    "joining the touch instead"
                )
        return allowed, basis

    def _queue_aware_quote_price(
        self,
        tok: str,
        side: str,
        price: float,
        *,
        mid: float | None = None,
        size: float | None = None,
    ) -> float | None:
        """Rest the quote behind the measured touch, unless the tail pays for the front.

        A buy above the best bid (or a sell below the best ask) becomes the
        front of its queue: ``queue_ahead == 0`` and every print fills it.
        The user's rule is to rest **behind** the existing touch, so such a
        price is replaced by the best bid/ask (joining it, ``queue_ahead > 0``)
        unless ``_front_queue_authorized`` prices the measured worst-case tail
        inside the quote's budget. The joined price must still score - inside
        ``rewards_max_spread`` of the mid - or the quote is refused (``None``)
        rather than placed out of band. A quote already at or behind the touch
        is returned unchanged.
        """
        side_u = str(side).upper()
        tok_u = str(tok).upper()
        requested = float(price)
        rounded = self.round_quote_price(requested, tok_u)
        best_bid, best_ask = self.get_best_bid_ask(tok_u)
        if best_bid is None or best_ask is None:
            return rounded
        mid_value = (
            float(mid)
            if mid is not None
            else (float(best_bid) + float(best_ask)) / 2.0
        )
        if side_u == "BUY":
            if rounded <= float(best_bid) + 1e-12:
                # Behind the touch is not exempt from the reward band: a
                # quote resting >= max_spread from the mid scores exactly
                # zero yet still locks collateral and can fill. Refuse it
                # on the same measured rule as the join-the-touch path
                # below (2026-12-12: zero-score epochs with capital locked).
                try:
                    behind_max_spread = float(getattr(self, "rewards_max_spread", 0.0) or 0.0)
                except (TypeError, ValueError):
                    behind_max_spread = 0.0
                if behind_max_spread > 0.0:
                    behind_distance_c = float(order_spread_cents(rounded, mid_value, side_u))
                    if behind_distance_c >= behind_max_spread - 1e-9:
                        key = (
                            str(getattr(self, "condition_id", "") or ""),
                            tok_u,
                            side_u,
                            "no-band-behind",
                        )
                        if key not in _FRONT_QUEUE_LOGGED:
                            _FRONT_QUEUE_LOGGED.add(key)
                            logger.warning(
                                f"[QUEUE FRONT] {tok_u} {side_u}: behind-touch quote "
                                f"{rounded:.4f} is {behind_distance_c:.2f}c from the mid "
                                f"{mid_value:.4f}, outside the {behind_max_spread:.2f}c "
                                "reward band; refusing instead of resting out of band at $0 score"
                            )
                        return None
                return rounded
            join = float(best_bid)
        elif side_u == "SELL":
            if rounded >= float(best_ask) - 1e-12:
                try:
                    behind_max_spread_s = float(getattr(self, "rewards_max_spread", 0.0) or 0.0)
                except (TypeError, ValueError):
                    behind_max_spread_s = 0.0
                if behind_max_spread_s > 0.0:
                    behind_distance_c_s = float(order_spread_cents(rounded, mid_value, side_u))
                    if behind_distance_c_s >= behind_max_spread_s - 1e-9:
                        key = (
                            str(getattr(self, "condition_id", "") or ""),
                            tok_u,
                            side_u,
                            "no-band-behind",
                        )
                        if key not in _FRONT_QUEUE_LOGGED:
                            _FRONT_QUEUE_LOGGED.add(key)
                            logger.warning(
                                f"[QUEUE FRONT] {tok_u} {side_u}: behind-touch quote "
                                f"{rounded:.4f} is {behind_distance_c_s:.2f}c from the mid "
                                f"{mid_value:.4f}, outside the {behind_max_spread_s:.2f}c "
                                "reward band; refusing instead of resting out of band at $0 score"
                            )
                        return None
                return rounded
            join = float(best_ask)
        else:
            return rounded
        size_value = size if size is not None else getattr(self, "quote_size", 0.0)
        try:
            size_value = float(size_value or 0.0)
        except (TypeError, ValueError):
            size_value = 0.0
        allowed, _basis = self._front_queue_authorized(
            tok=tok_u,
            side=side_u,
            price=rounded,
            size=size_value,
            mid=mid_value,
            best_bid=float(best_bid),
            best_ask=float(best_ask),
        )
        if allowed:
            return rounded
        back = self.round_quote_price(join, tok_u)
        try:
            max_spread = float(getattr(self, "rewards_max_spread", 0.0) or 0.0)
        except (TypeError, ValueError):
            max_spread = 0.0
        distance_c = float(order_spread_cents(back, mid_value, side_u))
        # ``distance == max_spread`` scores exactly zero in the venue's
        # quadratic rule, so the back must sit strictly inside the band to
        # still earn anything; otherwise the quote is refused entirely.
        if max_spread <= 0.0 or distance_c >= max_spread - 1e-9:
            key = (
                str(getattr(self, "condition_id", "") or ""),
                tok_u,
                side_u,
                "no-band",
            )
            if key not in _FRONT_QUEUE_LOGGED:
                _FRONT_QUEUE_LOGGED.add(key)
                logger.warning(
                    f"[QUEUE FRONT] {tok_u} {side_u}: front at {rounded:.4f} refused "
                    f"and back-of-queue {back:.4f} is {distance_c:.2f}c from the "
                    f"mid {mid_value:.4f}, outside the {max_spread:.2f}c reward "
                    "band; refusing the quote instead of resting out of band"
                )
            return None
        key = (
            str(getattr(self, "condition_id", "") or ""),
            tok_u,
            side_u,
            "back",
        )
        if key not in _FRONT_QUEUE_LOGGED:
            _FRONT_QUEUE_LOGGED.add(key)
            logger.info(
                f"[QUEUE FRONT] {tok_u} {side_u}: {rounded:.4f} -> {back:.4f} "
                f"(join the touch, queue_ahead > 0; {distance_c:.2f}c from the "
                f"{mid_value:.4f} mid, inside {max_spread:.2f}c)"
            )
        return back

    def _clamp_dual_bids_no_cross(
        self,
        bid_yes: float,
        bid_no: float,
        *,
        best_bid_yes: float | None,
        best_ask_yes: float,
        best_bid_no: float | None,
        best_ask_no: float,
        tick: float,
    ) -> tuple[float, float]:
        """Ensure neither BUY quote crosses its own ask, mirrored bid, or partner bid."""
        max_yes = self.round_quote_price(best_ask_yes - tick, "YES")
        max_no = self.round_quote_price(best_ask_no - tick, "NO")
        if best_bid_no is not None:
            max_yes = min(max_yes, self.round_quote_price(1.0 - best_bid_no - tick, "YES"))
        if best_bid_yes is not None:
            max_no = min(max_no, self.round_quote_price(1.0 - best_bid_yes - tick, "NO"))
        out_yes = min(bid_yes, max_yes)
        out_no = min(bid_no, max_no)
        # On Polymarket's unified binary CLOB, BUY YES + BUY NO >= 1.00 matches immediately.
        if out_yes + out_no >= 1.0 - 1e-9:
            out_no = min(out_no, self.round_quote_price(1.0 - out_yes - tick, "NO"))
        return out_yes, out_no

    def _execute_neutral_maker_quoting(
        self,
        mid_yes: float,
        best_bid_yes: float,
        best_ask_yes: float,
        ts: float,
    ) -> None:
        """Standard two-sided maker quotes with per-leg microstructure risk decisions."""

        offset = self.spread_offset_cents / 100.0

        bid_offset = offset
        ask_offset = offset
        suppress_bid = False
        suppress_ask = False

        # Replacing a resting order releases its locked collateral, so sizing must use
        # total trading cash (free + locked), never free cash alone. When the
        # slot carries an allocation cap, that cap is the authority: the quote
        # path's placement check enforces it leg by leg, so sizing against the
        # shared wallet would emit a pair the second leg cannot fund and the
        # venue minimum refusal would fire every tick.
        cap_override = getattr(self, "_dynamic_budget_cap", None)
        if cap_override is not None:
            pos = self.get_position(self.condition_id)
            inventory_cost = max(0.0, float(pos.shares_yes)) * float(pos.avg_cost_yes) + max(
                0.0, float(pos.shares_no)
            ) * float(pos.avg_cost_no)
            pnl_delta = float(
                getattr(self, "realized_pnl", pos.realized_pnl) or 0.0
            ) - float(getattr(self, "_dynamic_pnl_baseline", 0.0) or 0.0)
            cash_balance = max(0.0, float(cap_override) + pnl_delta - inventory_cost)
        else:
            cash_balance = self.get_cash() + self.get_locked_cash()
        tick = self.quote_tick_size if self.quote_tick_size > 0 else 0.001

        if self.institutional_mode:
            # Jane Street Institutional Dual-Cash Quoting (BUY YES + BUY NO)
            pos = self.get_position(self.condition_id)
            net_q = pos.shares_yes - pos.shares_no
            r_yes = _reservation_price(
                mid_yes, net_q, self.gamma, self.resolution_days(ts)
            )

            best_bid_no, best_ask_no = self.get_best_bid_ask("NO")
            if best_ask_no is None or best_bid_no is None:
                logger.debug(
                    f"No NO book for {self.condition_id}; skipping neutral quoting"
                )
                return
            # The NO leg is priced against the NO book, not as the complement of
            # the YES ask: its own mid and its own ask are the executable value.
            mid_no = (best_bid_no + best_ask_no) / 2.0
            r_no = _reservation_price(
                mid_no, -net_q, self.gamma, self.resolution_days(ts)
            )

            # Inventory skew is price impact, not a policy constant: one share
            # of unavoidable net inventory moves the price by the reciprocal of
            # the measured size resting at the touch. No depth at the touch means
            # no measured impact, so no skew is applied (and the quote keeps its
            # plain reservation price) instead of using a hand-set 0.0005. Only
            # the leg that grows the net position backs away; the completing leg
            # is already bounded on its own book.
            skew_adj = net_q * self._inventory_impact_per_share("YES")
            # Every leg gives up one measured half-spread inside its own mid and
            # the pair's total capture is *split* between the legs by measured
            # adverse flow. Spending the whole capture on the YES leg left the
            # NO leg at the ``1 - YES ask`` arbitrage ceiling: run 5 rested NO
            # 0.664 against a 0.646 NO mid (and 0.708 against 0.7045), so the
            # market sold NO into the pair above fair value while the YES leg
            # never completed it, and NO re-marked to 0.516-0.557.
            pair_capture = bid_offset + ask_offset
            w_yes, w_no = self._pair_discount_weights()
            yes_capture = pair_capture * w_yes
            no_capture = pair_capture * w_no
            target_bid_yes = self._value_bounded_bid(
                r_yes - yes_capture - max(0.0, skew_adj),
                "YES",
                mid=mid_yes,
                own_ask=best_ask_yes,
                tick=tick,
            )
            target_bid_no = self._value_bounded_bid(
                r_no - no_capture - max(0.0, -skew_adj),
                "NO",
                mid=mid_no,
                own_ask=best_ask_no,
                tick=tick,
            )
            target_bid_yes, target_bid_no = self._clamp_dual_bids_no_cross(
                target_bid_yes,
                target_bid_no,
                best_bid_yes=best_bid_yes,
                best_ask_yes=best_ask_yes,
                best_bid_no=best_bid_no,
                best_ask_no=best_ask_no,
                tick=tick,
            )

            # One engine decides each leg on its own queue position and flow.
            bid_pull, bid_widen_cents, bid_size_mult = self._micro_leg_decision(
                self.asset_id_yes, "BUY", target_bid_yes, mid_yes, ts, "BID YES"
            )
            no_pull, no_widen_cents, no_size_mult = self._micro_leg_decision(
                self.asset_id_no, "BUY", target_bid_no, mid_no, ts, "BID NO"
            )
            suppress_bid = suppress_bid or bid_pull
            suppress_ask = suppress_ask or no_pull
            if bid_widen_cents:
                yes_capture += bid_widen_cents / 100.0
                target_bid_yes = self._value_bounded_bid(
                    r_yes - yes_capture - max(0.0, skew_adj),
                    "YES",
                    mid=mid_yes,
                    own_ask=best_ask_yes,
                    tick=tick,
                )
            if no_widen_cents:
                no_capture += no_widen_cents / 100.0
                target_bid_no = self._value_bounded_bid(
                    r_no - no_capture - max(0.0, -skew_adj),
                    "NO",
                    mid=mid_no,
                    own_ask=best_ask_no,
                    tick=tick,
                )
            target_bid_yes, target_bid_no = self._clamp_dual_bids_no_cross(
                target_bid_yes,
                target_bid_no,
                best_bid_yes=best_bid_yes,
                best_ask_yes=best_ask_yes,
                best_bid_no=best_bid_no,
                best_ask_no=best_ask_no,
                tick=tick,
            )

            # Rest behind the measured touch unless the worst-case tail pays
            # for the front: an improved bid has queue_ahead == 0 and every
            # seller print fills it (2026-12-10: 0.76 against a 0.73 bid, 215
            # shares filled and unwound at a 10.5c cross). ``None`` means the
            # back of the queue cannot score inside the reward band, so the
            # leg is suppressed instead of rested out of band.
            target_bid_yes = self._queue_aware_quote_price(
                "YES", "BUY", target_bid_yes, mid=mid_yes, size=self.quote_size
            )
            if target_bid_yes is None:
                suppress_bid = True
                target_bid_yes = 0.0
            target_bid_no = self._queue_aware_quote_price(
                "NO", "BUY", target_bid_no, mid=mid_no, size=self.quote_size
            )
            if target_bid_no is None:
                suppress_ask = True
                target_bid_no = 0.0

            # Enforce the CLOB order floor at one 0.01-share count: 5 shares
            # AND $1.00 notional on each resting leg. A slice below it cannot
            # be placed, so the slot is marked unfunded instead of emitting a
            # smaller order that would be refused on the next tick.
            active_leg_prices: list[float] = []
            active_price_sum = 0.0
            if not suppress_bid and target_bid_yes > 0.0:
                active_leg_prices.append(target_bid_yes)
                active_price_sum += target_bid_yes
            if not suppress_ask and target_bid_no > 0.0:
                active_leg_prices.append(target_bid_no)
                active_price_sum += target_bid_no

            min_order_usd = float(getattr(self, "min_order_usd", 0.0) or 0.0)
            # Publish the live pair lot before deciding anything: the next MILP
            # pass must see the same prices this tick will rest at, including
            # a leg clamped to the venue tick.
            if target_bid_yes > 0.0 and target_bid_no > 0.0:
                publish_live_pair_lot(
                    str(getattr(self, "condition_id", "") or ""),
                    leg_yes=target_bid_yes,
                    leg_no=target_bid_no,
                    floor_shares=minimum_pair_shares(
                        rewards_min_size=float(self.rewards_min_size),
                        min_order_usd=min_order_usd,
                        leg_prices=[target_bid_yes, target_bid_no],
                    ),
                )
            floor_shares = minimum_pair_shares(
                rewards_min_size=float(self.rewards_min_size),
                min_order_usd=min_order_usd,
                leg_prices=active_leg_prices,
            )
            # Shares are fractional at 2 decimals; this is the cash the slot
            # can actually fund at the live pair price.
            affordable_shares = (
                math.floor(cash_balance / active_price_sum * 100.0 + 1e-6) / 100.0
                if active_price_sum > 0.0
                else 0.0
            )
            configured = max(0.0, math.floor(float(self.quote_size) * 100.0 + 1e-6) / 100.0)
            # A zero active price sum means BOTH legs were refused a
            # band-scoring price (queue-aware veto), not that cash is
            # short: no top-up can fix it, and the slot earns $0 live
            # while the allocator still counts it funded — capital sits
            # free (2026-12-12 paper run: $440 across 7 slots, $791 total
            # idle vs cap). Keep it distinct from the cash order floor so
            # the supervisor drains + excludes the slot instead of the
            # rescue/hold loop.
            no_quotable_legs = active_price_sum <= 0.0
            unfunded = (
                no_quotable_legs
                or affordable_shares + 1e-9 < floor_shares
                or (floor_shares <= 0 and min_order_usd > 0.0)
            )

            if unfunded:
                self._min_size_suppressed = True
                self._quote_floor_unfunded = True
                self._no_quotable_legs = bool(no_quotable_legs)
                # One detection per market: the supervisor tops the slice up to
                # the measured lot or rotates the slot, and no further quote
                # attempt happens until it does.
                self._min_size_rotation_pending = True
                # Keyed on the live lot alone, quantized to the market tick:
                # cash drift and float noise inside a tick do not re-arm, and
                # the latch is module-level so an engine rebuild cannot reset
                # it. Only a genuine floor/price move re-arms.
                floor_key = (round(float(floor_shares), 2), round(float(active_price_sum), 6))
                self._quote_floor_unfunded_key = floor_key
                if not latch_unfunded(
                    str(getattr(self, "condition_id", "") or ""),
                    floor_shares=floor_shares,
                    pair_price=active_price_sum,
                    tick=float(getattr(self, "quote_tick_size", 0.0) or 0.0),
                ):
                    # This exact unfunded state was already cancelled and
                    # logged: do not repeat the cancel/log churn every tick.
                    return
                suppress_ts = getattr(self, "_market_suppress_timestamps", None)
                if suppress_ts is not None:
                    suppress_ts.append(float(ts))
                last_warn = float(getattr(self, "_last_min_size_warn_ts", 0.0) or 0.0)
                if ts - last_warn >= 30.0:
                    self._last_min_size_warn_ts = float(ts)
                    if no_quotable_legs:
                        logger.warning(
                            f"[NO QUOTABLE LEG] Both legs refused a band-scoring price "
                            f"(queue-aware veto) for {self.condition_id}; live yield is $0 "
                            "at any cash level — marking the slot for drain and "
                            "reallocation, cancelling quotes."
                        )
                    else:
                        logger.warning(
                            f"[ORDER FLOOR] Cash ${cash_balance:.2f} funds {affordable_shares:.2f} "
                            f"share(s) at combined price {active_price_sum:.3f}, below the CLOB floor "
                            f"{floor_shares:.2f} (5 shares and $1/leg; "
                            f"min_order_size={min_order_usd:.0f} shares) for {self.condition_id}; "
                            "marking the slot unfunded and cancelling quotes."
                        )
                self._cancel_quote("BUY_YES")
                self._cancel_quote("BUY_NO")
                self._cancel_quote("SELL_YES")
                self._cancel_quote("SELL_NO")
                return
            self._min_size_suppressed = False
            self._quote_floor_unfunded = False
            self._quote_floor_unfunded_key = None
            self._no_quotable_legs = False
            clear_unfunded_latch(str(getattr(self, "condition_id", "") or ""))
            # Never floor below the lot: an affordable count at or above the
            # floor quotes the configured size clamped to [floor, affordable].
            eff_size = float(min(max(configured, floor_shares), affordable_shares))

            # Apply each leg's streak size reduction; a size that no longer
            # clears the CLOB floor is not placeable, so suppress the leg.
            bid_size = math.floor(eff_size * bid_size_mult * 100.0 + 1e-6) / 100.0
            no_size = math.floor(eff_size * no_size_mult * 100.0 + 1e-6) / 100.0
            bid_floor = minimum_pair_shares(
                rewards_min_size=float(self.rewards_min_size),
                min_order_usd=min_order_usd,
                leg_prices=[target_bid_yes],
            )
            no_floor = minimum_pair_shares(
                rewards_min_size=float(self.rewards_min_size),
                min_order_usd=min_order_usd,
                leg_prices=[target_bid_no],
            )
            if not suppress_bid and bid_size + 1e-9 < bid_floor:
                logger.warning(
                    f"[MICRO RISK] BID YES size {bid_size:.2f} < CLOB floor {bid_floor:.2f} "
                    "after the streak reduction; suppressing the leg."
                )
                suppress_bid = True
            if not suppress_ask and no_size + 1e-9 < no_floor:
                logger.warning(
                    f"[MICRO RISK] BID NO size {no_size:.2f} < CLOB floor {no_floor:.2f} "
                    "after the streak reduction; suppressing the leg."
                )
                suppress_ask = True

            # Place quotes or cancel if suppressed. Leave untouched quotes resting so
            # queue priority survives book ticks (reprice gate).
            if not suppress_bid:
                if self.should_reprice(
                    self.active_quotes.get("BUY_YES"), target_bid_yes, bid_size, ts
                ):
                    self._set_quote("YES", "BUY", target_bid_yes, bid_size, ts)
            else:
                self._cancel_quote("BUY_YES")

            if not suppress_ask:
                if self.should_reprice(
                    self.active_quotes.get("BUY_NO"), target_bid_no, no_size, ts
                ):
                    self._set_quote("NO", "BUY", target_bid_no, no_size, ts)
            else:
                self._cancel_quote("BUY_NO")

            self._cancel_quote("SELL_YES")
            self._cancel_quote("SELL_NO")
            return

        # Legacy Single-Token Mode (BUY YES + SELL YES). The per-leg $1
        # notional is enforced by ``_set_quote`` at the resolved price; here
        # only the 5-share CLOB floor is checked.
        if float(self.quote_size) + 1e-9 < 5.0:
            self._min_size_suppressed = True
            self._min_size_rotation_pending = True
            suppress_ts = getattr(self, "_market_suppress_timestamps", None)
            if suppress_ts is not None:
                suppress_ts.append(float(ts))
            last_warn = float(getattr(self, "_last_min_size_warn_ts", 0.0) or 0.0)
            if ts - last_warn >= 30.0:
                self._last_min_size_warn_ts = float(ts)
                logger.warning(
                    f"[REWARDS MIN SIZE] quote_size={self.quote_size:.1f} < min_size="
                    f"{self.rewards_min_size:.1f} for {self.condition_id}; suppressing quotes."
                )
            self._cancel_quote("BUY_YES")
            self._cancel_quote("SELL_YES")
            return
        self._min_size_suppressed = False

        target_bid = min(
            self.round_quote_price(mid_yes - bid_offset, "YES"),
            self.round_quote_price(best_ask_yes - tick, "YES"),
        )
        target_ask = max(
            self.round_quote_price(mid_yes + ask_offset, "YES"),
            self.round_quote_price(best_bid_yes + tick, "YES"),
        )

        # Same mapping as the institutional legs: the engine answers per order.
        bid_pull, bid_widen_cents, bid_size_mult = self._micro_leg_decision(
            self.asset_id_yes, "BUY", target_bid, mid_yes, ts, "BID YES"
        )
        ask_pull, ask_widen_cents, ask_size_mult = self._micro_leg_decision(
            self.asset_id_yes, "SELL", target_ask, mid_yes, ts, "ASK YES"
        )
        suppress_bid = suppress_bid or bid_pull
        suppress_ask = suppress_ask or ask_pull
        if bid_widen_cents:
            bid_offset += bid_widen_cents / 100.0
            target_bid = min(
                self.round_quote_price(mid_yes - bid_offset, "YES"),
                self.round_quote_price(best_ask_yes - tick, "YES"),
            )
        if ask_widen_cents:
            ask_offset += ask_widen_cents / 100.0
            target_ask = max(
                self.round_quote_price(mid_yes + ask_offset, "YES"),
                self.round_quote_price(best_bid_yes + tick, "YES"),
            )

        # Same queue-aware rule as the paired path: join the touch rather than
        # improve it unless the measured worst-case tail pays for the front.
        target_bid = self._queue_aware_quote_price(
            "YES", "BUY", target_bid, mid=mid_yes, size=self.quote_size
        )
        if target_bid is None:
            suppress_bid = True
            target_bid = 0.0
        target_ask = self._queue_aware_quote_price(
            "YES", "SELL", target_ask, mid=mid_yes, size=self.quote_size
        )
        if target_ask is None:
            suppress_ask = True
            target_ask = 0.0

        bid_size = self.quote_size * bid_size_mult
        ask_size = self.quote_size * ask_size_mult
        if not suppress_bid and bid_size + 1e-9 < self.rewards_min_size:
            suppress_bid = True
        if not suppress_ask and ask_size + 1e-9 < self.rewards_min_size:
            suppress_ask = True

        if not suppress_bid:
            if self.should_reprice(
                self.active_quotes.get("BUY_YES"), target_bid, bid_size, ts
            ):
                self._set_quote("YES", "BUY", target_bid, bid_size, ts)
        else:
            self._cancel_quote("BUY_YES")

        if not suppress_ask:
            if self.should_reprice(
                self.active_quotes.get("SELL_YES"), target_ask, ask_size, ts
            ):
                self._set_quote("YES", "SELL", target_ask, ask_size, ts)
        else:
            self._cancel_quote("SELL_YES")

    def _micro_leg_decision(
        self,
        token_id: str,
        side: str,
        price: float,
        mid: float | None,
        ts: float,
        leg: str,
    ) -> tuple[bool, float, float]:
        """Map one unified risk decision onto one quote leg.

        Returns ``(suppress, widen_cents, size_multiplier)``. ``PULL``/
        ``SUPPRESS`` retract the leg immediately (bypassing the reprice gate);
        ``WIDEN`` returns the measured drift so the caller can rerun the leg's
        offset and let the normal reprice gate decide; ``MAINTAIN``/``BLOCK``
        change nothing (capital and breaker gates live in
        :class:`RiskManager`). ``size_multiplier`` is the adverse-fill streak's
        size reduction, which the caller applies to the leg's size.

        Every decision is recorded on the live tape, including ``MAINTAIN``:
        the unmeasured and near-miss decisions are exactly what a post-run
        audit needs to explain why a quote was not pulled.
        """
        decision: RiskDecision = self.micro_risk.evaluate(
            token_id,
            side,
            float(price),
            float(mid if mid is not None else price),
            ts,
        )
        self._emit_event(
            "micro_risk_decision",
            {"token_id": token_id, "leg": leg, **decision.as_record()},
        )
        if decision.action in (RiskAction.PULL, RiskAction.SUPPRESS):
            if hasattr(self, "_market_suppress_timestamps"):
                self._market_suppress_timestamps.append(float(ts))
            logger.warning(f"[MICRO RISK] Pulling {leg} quote: {decision.reason}")
            return True, 0.0, 1.0
        if decision.action is RiskAction.WIDEN:
            logger.warning(
                f"[MICRO RISK] Widening {leg} offset by +{decision.widen_cents:.2f}c: "
                f"{decision.reason}"
            )
            return False, float(decision.widen_cents), float(decision.size_multiplier)
        return False, 0.0, float(decision.size_multiplier)

    def _venue_pair_floor_shares(self) -> float:
        """The venue's 0.01-share order lot for the pair currently rested.

        Computed from the live leg prices by ``minimum_pair_shares`` - the same
        primitive ``live.supervisor.sizing.venue_pair_floor_shares`` wraps - so
        the updater and the quoting loop cannot disagree about the floor.
        """
        prices: list[float] = []
        lot = get_live_pair_lot(str(getattr(self, "condition_id", "") or ""))
        if lot is not None:
            prices = [lot[0], lot[1]]
        else:
            for qid in ("BUY_YES", "BUY_NO"):
                quote = self.active_quotes.get(qid)
                if not quote:
                    continue
                price = float(quote.get("price", 0.0) or 0.0)
                if 0.0 < price < 1.0:
                    prices.append(price)
        return minimum_pair_shares(
            rewards_min_size=float(getattr(self, "rewards_min_size", 0.0) or 0.0),
            min_order_usd=float(getattr(self, "min_order_usd", 0.0) or 0.0),
            leg_prices=prices,
        )

    def update_quote_size(self, new_quote_size: float, timestamp: float | None = None) -> bool:
        """Apply a 0.01-share quote size at or above the venue's order lot."""
        requested = float(new_quote_size)
        floor = max(
            self._venue_pair_floor_shares(),
            float(getattr(self, "rewards_min_size", 0.0) or 0.0),
        )
        # Shares are fractional at 2 decimals and every order is checked against
        # this count: quantize UP, never down, so a computed 23.80 cannot become
        # a venue-rejected 23.80 or a 0.1-rounded 23.8.
        new_size = math.ceil(requested * 100.0 - 1e-9) / 100.0
        if new_size + 1e-9 < floor:
            if requested + 0.01 + 1e-9 >= floor:
                # The floor is within one 0.01-share step: this is the
                # quantizer, not a resize past the caller's cap.
                new_size = math.ceil(floor * 100.0 - 1e-9) / 100.0
            else:
                logger.warning(
                    f"Quote size update refused: {requested:.2f} shares cannot "
                    f"fund the venue lot {floor:.2f} shares for "
                    f"{self.condition_id}; keeping the current size."
                )
                return False
        size_diff = abs(new_size - self.quote_size)
        old_size = self.quote_size
        self.quote_size = new_size

        if size_diff >= 1.0 - 1e-6:
            ts = timestamp or time.time()
            logger.info(
                f"Quote size rebalanced: {old_size:.2f} -> {new_size:.2f} shares "
                f"(diff={size_diff:.2f}). Re-evaluating active two-sided quotes."
            )
            self.evaluate_quotes(timestamp=ts)
            return True

        return False

    def _record_deskew_event(self, decision: DeSkewDecision, ts: float) -> None:
        """Persist dynamic de-skew decision to SQLite."""
        with self._write_transaction() as cur:
            cur.execute(
                """
                INSERT INTO deskew_events (
                    timestamp, condition_id, pathway, urgency, target_token,
                    action_side, price, size, savings_cents, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    self.condition_id,
                    decision.pathway.value,
                    decision.urgency_level,
                    decision.target_token,
                    decision.action_side,
                    decision.target_price,
                    decision.target_size,
                    decision.synthetic_savings_cents,
                    decision.reason,
                ),
            )
