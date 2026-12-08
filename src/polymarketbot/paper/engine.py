"""The paper engine: one clock, one decision loop, one ledger.

This module is the coordinator: it owns the tick order, the shared state and
the accounting, and it delegates. The landing of venue actions
(``paper.actions``) and the reward runner (``paper.pillars.reward_runner``) are
free functions over this engine, reached through the one-line delegates at the
bottom of the class, which keep every original bound-method name available on
the instance.

Cash and inventory move only through an ``ActionBook`` that charges the
measured venue round trip, and taker actions re-price against the book that
exists when they land, never against the snapshot that triggered them.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import polymarketbot.strategy.venue.reads as venue
from polymarketbot.logs import get_logger
from polymarketbot.paper import actions as venue_actions
from polymarketbot.paper import deskew as paper_deskew
from polymarketbot.paper import lifecycle as paper_lifecycle
from polymarketbot.paper import micro as paper_micro
from polymarketbot.paper import risk as paper_risk
from polymarketbot.paper.actions import Resting
from polymarketbot.paper.pillars import reward_runner
from polymarketbot.risk.manager import RiskManager
from polymarketbot.risk.queue_position import QueuePositionTracker
from polymarketbot.strategy.books import mid
from polymarketbot.strategy.latency import ActionBook, RttProbe
from polymarketbot.strategy.ledger import Ledger

log = get_logger(__name__)

STRATEGIES = ("RewardHarvester",)


def _unique_prints(prints: list[venue.Print]) -> list[venue.Print]:
    """One row per venue trade, from the union of both tape reads.

    ``paper.engine`` builds its tick's tape from the global ``/v2/trades`` walk
    *and* the per-condition ``?condition=`` read. Those are two views of the
    same venue tape, so a quoted market's newest trades arrive twice. The fill
    rule books cumulative printed size at the quote's price against the FIFO
    position in front of it, and the microstructure gate counts the same rows
    as flow, so a duplicated row is not a duplicate to ignore: it clears a
    venue minimum with half the real flow and books a fill that never traded
    (measured 2026-11-13: one 10-share SELL print delivered by both reads
    turned a carried sub-lot into a 20-share fill).

    Identity is the venue trade's own fields - token, timestamp, price, size,
    taker side. Two genuinely separate fills that agree on all five are
    indistinguishable in the payload, and treating them as one undercounts by
    at most one row; replaying a row is the larger error.
    """
    seen: set[tuple[str, float, float, float, str]] = set()
    unique: list[venue.Print] = []
    for printed in prints:
        key = (
            printed.token_id,
            float(printed.ts),
            float(printed.price),
            float(printed.size),
            str(printed.side),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(printed)
    return unique


class PaperEngine:
    def __init__(
        self,
        capital: dict[str, float],
        *,
        http: Any,
        gamma: Any,
        feed: venue.BookFeed,
        rtt: RttProbe,
        db_path: str,
        interval: float = 10.0,
        duration: float | None = None,
        resume: bool = False,
        rtt_refresh_s: float = 60.0,
        book_max_age_s: float | None = None,
        deskew: paper_deskew.DeskewState | None = None,
        risk_manager: RiskManager | None = None,
        max_budget: float | None = None,
        budget_pct: float | None = None,
        start_catalyst_researcher: bool = False,
        start_bonsai_server: bool = False,
        catalyst_bridge: Any | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.interval = max(1.0, float(interval))
        self.max_budget = max_budget
        self.budget_pct = budget_pct
        #: A book older than three decision cycles cannot price a decision that
        #: re-solves every cycle. The fetch window refreshes held/resting and
        #: rewarded tokens first, so this bound does not starve the tradable
        #: universe; it only refuses to price a cached mark from minutes ago.
        self._book_max_age_s = (
            max(1.0, float(book_max_age_s))
            if book_max_age_s is not None
            else max(3.0, 3.0 * self.interval)
        )
        self.duration = duration
        self.http = http
        self.gamma = gamma
        self.feed = feed
        self.rtt = rtt
        #: Seed capital per strategy. The risk layer is built from its total;
        #: the ledger's marked equity is the day's opening equity from then on.
        self.capital = {name: float(value) for name, value in capital.items()}
        # The landing model pays whatever p50 the probe currently holds, so a
        # probe sampled once at startup prices every action for the whole run.
        # Measured drift between windows is 1.7x (344 ms at 04:14, 570 ms at
        # 10:10), so the estimate must follow the path: one probe per
        # `rtt_refresh_s` costs 1 sample per 6 ticks at the 10 s interval,
        # about 1.9 % of a 570 ms-tick budget.
        self._rtt_refresh_s = max(1.0, float(rtt_refresh_s))
        self.ledger = Ledger(capital, db_path, resume=resume)
        self.actions = ActionBook(self.rtt.p50)
        self.markets: list[venue.Market] = []
        self.by_condition: dict[str, venue.Market] = {}
        self._stage_seconds: dict[str, list[float]] = {}
        self._stage_log_ts = 0.0
        self._last_tick_dt = 0.0
        self._reward_accrual_ts = time.time()
        self._reward_log_ts = 0.0
        #: The open accrual window: the credited sum, the time-integrated
        #: notional and the equity it started from. The implied rate and the
        #: equity delta are both derived from this one window so they cannot
        #: describe different intervals.
        self._reward_window: dict[str, float] | None = None
        #: KKT price of capital from the last reward allocation, USD/USD/day.
        #: None until solved; the CTF gate refuses rather than assumes 0.
        self._shadow_yield: float | None = None
        self.reward_quotes: dict[str, Resting] = {}
        #: Complete-set merge and de-skew state, built once from the measured
        #: artifacts (calibration, gas, remaining-life reference). A refusal is
        #: carried as a reason on the state: quoting continues, the merge and
        #: the cross do not run.
        self.deskew = deskew if deskew is not None else paper_deskew.build_state()
        #: FIFO position of every resting reward quote, reconstructed from the
        #: L2 book and the public prints (``risk/queue_position.py``). Fills are
        #: booked from this position, not from a pro-rata share of the level.
        self.queues = QueuePositionTracker()
        self.walker = venue.UniverseWalker(gamma, pages_per_tick=20)
        self._universe_log_ts = 0.0
        self._book_cursor = 0
        self._priority_book_cursor = 0
        self._stop = threading.Event()
        self._fills = {name: 0 for name in STRATEGIES}
        #: The shared live risk authority, configured from the ledger's capital
        #: and fed measured paper state every tick (``paper.risk``). It is not
        #: optional: a paper run without hard breakers would not be a model of
        #: the live engine. A caller may inject one (tests, operator override).
        self.risk_manager = paper_risk.attach(self, risk_manager)
        #: The measured microstructure gate. It cannot build until the universe
        #: walker publishes a market tick, so `feed` builds/attaches it on the
        #: first tick that has both books and measured tick sizes.
        self.paper_micro = paper_micro.attach(self)
        self.catalyst_bridge: Any | None = catalyst_bridge
        if (
            self.catalyst_bridge is None
            and start_catalyst_researcher
            and self.db_path
            and self.db_path != ":memory:"
        ):
            from polymarketbot.strategy.reward.catalyst_researcher import (
                CatalystResearchThreadBridge,
            )

            self.catalyst_bridge = CatalystResearchThreadBridge(
                db_path=self.db_path,
                start_server=bool(start_bonsai_server),
            )

    # -- lifecycle -------------------------------------------------------
    def stop(self) -> None:
        self._stop.set()

    def reward_budget_usd(self, free_cash: float) -> float:
        """Return deployable reward capital respecting the configured sizing cap."""
        cash = max(0.0, float(free_cash))
        if self.max_budget is None and self.budget_pct is None:
            return cash
        from polymarketbot.strategy.sizing import resolve_sizing_cap

        equity = max(cash, float(self.ledger.equity().get("RewardHarvester", cash)))
        cap = resolve_sizing_cap(
            equity,
            max_budget=self.max_budget,
            budget_pct=self.budget_pct,
        )
        return min(cash, cap.trading_bankroll)

    def run(self) -> None:
        started = time.time()
        last_snapshot = 0.0
        walker_thread = threading.Thread(
            target=self.walker.run_forever, args=(self._stop,),
            name="universe-walk", daemon=True,
        )
        walker_thread.start()
        # The first sample lands in main(); this thread follows the path from
        # there, so the landing model never pays a stale round trip.
        probe_thread = threading.Thread(
            target=self._probe_loop, name="venue-probes", daemon=True,
        )
        probe_thread.start()
        if self.catalyst_bridge is not None:
            self.catalyst_bridge.start()
        log.info(
            f"Paper engine start: capital={self.ledger.equity()} "
            f"interval={self.interval}s duration={self.duration} "
            f"rtt_refresh={self._rtt_refresh_s:.0f}s"
        )
        try:
            while not self._stop.is_set():
                if self.duration is not None and time.time() - started >= self.duration:
                    break
                tick_started = time.monotonic()
                try:
                    self._tick()
                except Exception:
                    log.exception("paper tick failed")
                if time.time() - last_snapshot >= self.interval:
                    last_snapshot = time.time()
                    self._snapshot()
                time.sleep(max(0.2, self.interval - (time.monotonic() - tick_started)))
        finally:
            self._stop.set()
            if self.catalyst_bridge is not None:
                self.catalyst_bridge.stop()
            walker_thread.join(timeout=5.0)
            probe_thread.join(timeout=5.0)
            self._snapshot()
            log.info(f"Paper engine stopped: equity={self.ledger.equity()}")

    # -- one tick --------------------------------------------------------
    def _tick(self) -> None:
        now = time.time()
        tick_started = time.monotonic()
        self.markets = self.walker.snapshot()
        complete = self.walker.complete
        self.by_condition = {m.condition_id: m for m in self.markets}
        if now - self._universe_log_ts >= 60.0:
            self._universe_log_ts = now
            log.info(f"universe: {len(self.markets)} known active markets "
                     f"({sum(1 for m in self.markets if m.daily_reward > 0)} rewarded, "
                     f"pass_complete={complete})")
        # Resolution before anything trades: a closed market's quotes are
        # cancelled and it is removed from the tradable views, and a final
        # verdict moves its lots to par / redeem / write-off before the marks
        # and the risk layer read equity.
        stage0 = time.monotonic()
        self._lifecycle(now)
        self._stage("lifecycle", stage0)
        tick_start0 = time.monotonic()
        tokens = [token for m in self.markets for token in m.token_ids]
        if tokens:
            self.feed.books(self._book_window(tokens))
        books = self.feed.snapshot(max_age=self._book_max_age_s)
        self._stage("books", tick_start0)
        stage0 = time.monotonic()
        prints = venue.tape(self.http, window_s=max(120.0, 4 * self.interval))
        notional: dict[str, float] = {}
        for quote in list(self.reward_quotes.values()):
            if quote.cancel_at is None:
                notional[quote.condition_id] = notional.get(quote.condition_id, 0.0) + (
                    quote.shares * quote.price
                )
        # Held inventory needs its tape too: the de-skew optimizer sizes its
        # holding horizon from this condition's measured print rate, and a
        # one-legged position whose other quote is gone would otherwise be
        # unmeasured and silently un-deskewed.
        for strategy in STRATEGIES:
            for lot in self.ledger.positions(strategy):
                notional[lot.condition_id] = notional.get(lot.condition_id, 0.0) + (
                    lot.shares * lot.mark()
                )
        if notional:
            # Spend the bounded tape budget on the conditions holding the most
            # capital first; a $0.30 long-shot leg does not outrank a $400 bid.
            ordered = sorted(notional, key=notional.get, reverse=True)
            prints += venue.condition_tape(
                self.http, ordered, window_s=max(120.0, 4 * self.interval)
            )
        # Both reads page the venue's own trade tape, so the newest print of a
        # quoted market arrives on both. Collapse to one row per trade before
        # the fill rule, the de-skew flow measurement and the microstructure
        # gate each consume the same list; otherwise one print books twice.
        prints = _unique_prints(prints)
        # Feed the shared microstructure gate the same two-sided books and the
        # full print set (global plus held-condition tape), before any quote is
        # validated this tick.
        paper_micro.feed(self, books, prints, now)
        self._stage("tape", stage0)
        stage0 = time.monotonic()
        # Marks and equity come before risk: the daily-loss and drawdown
        # breakers must evaluate this tick's measurements, not last tick's.
        self._mark(books)
        self._stage("mark", stage0)
        stage0 = time.monotonic()
        # The shared risk layer observes every measured mid (heartbeat and
        # per-asset price-jump cooldown) and this tick's marked equity, and
        # cancels quotes through its callback before anything may rest one.
        # It runs before the planner so a tripped breaker cannot be followed
        # by a new quote in the same tick.
        self._risk(books, now)
        self._stage("risk", stage0)
        stage0 = time.monotonic()
        self._land(books, prints)
        self._stage("land", stage0)
        stage0 = time.monotonic()
        # The deskew decision is made on settled inventory, before the planner
        # re-solves, so a passive fade is what this tick's plan rests.
        self._deskew(books, prints)
        self._stage("deskew", stage0)
        stage0 = time.monotonic()
        self._reward(books, prints)
        self._stage("reward", stage0)
        stage0 = time.monotonic()
        # Merge after the fill pass: a pair completed this tick is merged on the
        # same tick, at the measured gas price.
        self._merge(books)
        self._stage("merge", stage0)
        stage0 = time.monotonic()
        # Mark again after landing, the fill pass and the merge: lots created
        # by this tick are valued at the book they landed against, so the
        # snapshot never lags a fill by a whole interval.
        self._mark(books)
        self._stage("mark", stage0)
        self._last_tick_dt = time.monotonic() - tick_started
        self._stage("tick", tick_started)

    def _book_window(self, tokens: list[str], size: int = 12_000) -> list[str]:
        """Choose this tick's ``/books`` window.

        The old cursor rotated over every token in universe order, so a market
        with a resting quote or a reward campaign could wait many rotations
        while 12k non-rewarded tokens were refreshed. This window keeps the
        tokens that can actually trade fresh first:

        * every token with a resting quote (its fill/mark depends on it),
        * every held token,
        * the rewarded markets' tokens, rotated across ticks,
        * then the remaining universe, rotated as before.

        The caller's snapshot is age-bound separately, so a stale cache entry
        cannot be priced just because it is present.
        """
        token_set = set(tokens)
        chosen: list[str] = []
        seen: set[str] = set()

        def take_first(candidates: list[str]) -> None:
            for token in candidates:
                if token in token_set and token not in seen:
                    chosen.append(token)
                    seen.add(token)

        take_first(list(self.reward_quotes))
        for strategy in STRATEGIES:
            take_first([lot.token_id for lot in self.ledger.positions(strategy)])

        # Rewarded markets are the only tradable universe for this pillar. A
        # separate cursor rotates them so no campaign is starved by the fixed
        # 12k budget; held/resting tokens above remain unconditional.
        rewarded: list[str] = []
        for market in self.markets:
            if market.daily_reward <= 0.0:
                continue
            for token in market.token_ids:
                if token in token_set and token not in seen:
                    rewarded.append(token)
                    seen.add(token)
        budget = max(0, size - len(chosen))
        if rewarded and budget:
            start = self._priority_book_cursor % len(rewarded)
            window = rewarded[start:start + budget]
            if len(window) < budget:
                window += rewarded[: budget - len(window)]
            chosen.extend(window)
            self._priority_book_cursor = (start + len(window)) % len(rewarded)

        remaining = size - len(chosen)
        if remaining > 0:
            general = [token for token in tokens if token not in seen]
            if general:
                start = self._book_cursor % len(general)
                window = general[start:start + remaining]
                if len(window) < remaining:
                    window += general[: remaining - len(window)]
                chosen.extend(window)
                self._book_cursor = (start + len(window)) % len(general)

        return chosen

    def _stage(self, name: str, started: float) -> None:
        """Accumulate per-stage tick cost and log the profile once a minute.

        The paper trader must hold its interval; a stage that silently grows with the
        universe is the difference between 180 snapshots and 71.
        """
        elapsed = time.monotonic() - started
        totals = self._stage_seconds.setdefault(name, [0.0, 0])
        totals[0] += elapsed
        totals[1] += 1
        now = time.monotonic()
        if now - self._stage_log_ts < 60.0:
            return
        self._stage_log_ts = now
        prof = " ".join(
            f"{key}={value[0] / value[1]:.2f}s" for key, value in sorted(self._stage_seconds.items())
        )
        log.info(f"tick profile: {prof}")
        self._stage_seconds = {}

    @staticmethod
    def _reserved(quotes: dict[str, Resting]) -> float:
        """Cash the resting bids would need if every one filled."""
        return sum(
            quote.shares * quote.price
            for quote in quotes.values()
            if quote.cancel_at is None and quote.shares > 0.0
        )

    # -- accounting ------------------------------------------------------
    def _mark(self, books: dict[str, dict]) -> None:
        for strategy in STRATEGIES:
            for lot in self.ledger.positions(strategy):
                # A lot the journal prices at par needs no book: the stored
                # value is the mark.
                if lot.par_value is not None:
                    continue
                # Live marks inventory at the fresh mid, not the bid, and
                # cross-infers the missing leg from the binary complement
                # (``live/engine/accounting.py::_mark_prices``). Paper must use
                # the same convention or its equity and risk breakers read a
                # different account than the live engine's.
                price, source = self._mark_price(books, lot.token_id)
                if price is None:
                    # Neither this token nor its binary complement has a book.
                    # Live carries that position at its average cost
                    # (``live/engine/accounting.py::_mark_prices``), never at a
                    # frozen last mid the venue no longer quotes; paper does the
                    # same and clears `mark_live`, saying so once per transition.
                    if self.ledger.mark_at_cost(lot.token_id, strategy):
                        log.warning(
                            f"mark unmeasured: {strategy} {lot.token_id[:10]} "
                            f"{lot.shares:.2f} shares carried at average cost "
                            f"${lot.mark():.4f}; no two-sided book and no "
                            "complementary mid this tick"
                        )
                elif self.ledger.mark(lot.token_id, price, strategy):
                    log.info(
                        f"mark live: {strategy} {lot.token_id[:10]} "
                        f"{lot.shares:.2f} shares at {source} ${price:.4f}"
                    )

    def _mark_price(
        self, books: dict[str, dict], token_id: str
    ) -> tuple[float | None, str]:
        """The token's mark and its source, with live's complementary rules.

        A binary condition's two books are one price: if both mids exist and
        their sum is more than two cents from par, live normalises the NO leg
        to ``1 - YES`` so an inconsistent snapshot cannot inflate equity. A
        missing leg is inferred from its complement. A neg-risk or multi-leg
        market has no binary complement and is never priced from a sibling.
        """
        for market in self.by_condition.values():
            ids = tuple(market.token_ids)
            if len(ids) != 2 or token_id not in ids:
                continue
            yes_id, no_id = ids
            yes_mid = mid(books.get(yes_id) or {})
            no_mid = mid(books.get(no_id) or {})
            if (
                yes_mid is not None
                and no_mid is not None
                and abs(yes_mid + no_mid - 1.0) > 0.02
            ):
                no_mid = 1.0 - yes_mid
            if token_id == no_id:
                if no_mid is not None and 0.0 < no_mid < 1.0:
                    return no_mid, "mid"
                if yes_mid is not None:
                    price = 1.0 - yes_mid
                    if 0.0 < price < 1.0:
                        return price, "complement mid"
            else:
                if yes_mid is not None and 0.0 < yes_mid < 1.0:
                    return yes_mid, "mid"
                if no_mid is not None:
                    price = 1.0 - no_mid
                    if 0.0 < price < 1.0:
                        return price, "complement mid"
            return None, "unmeasured"
        price = mid(books.get(token_id) or {})
        return (price, "mid") if price is not None else (None, "unmeasured")

    def _rtt(self) -> float:
        """Measured CLOB round trip, or refuse to schedule at zero latency.

        ``paper.main`` refuses to start without a measurement, but a probe can
        degrade mid-run. Falling back to ``0.0`` here would make the same
        engine that refuses an unmeasured action schedule its next cancel for
        "now", so the transition is a hard stop instead.
        """
        measured = self.rtt.p50()
        if measured is None or float(measured) <= 0.0:
            raise RuntimeError(
                "measured CLOB RTT is unavailable; refusing to schedule a venue "
                "action at zero latency (paper) - stop and re-measure"
            )
        return float(measured)

    def _snapshot(self) -> None:
        equity = self.ledger.snapshot()
        rtt = self.rtt.p50()
        parts = []
        for name in STRATEGIES:
            positions = self.ledger.positions(name)
            value = sum(lot.shares * lot.mark() for lot in positions)
            unmarked = self.ledger.unmarked(name)
            unmarked_value = sum(lot.shares * lot.mark() for lot in unmarked)
            parts.append(
                f"{name}: cash=${self.ledger.cash(name):,.2f} "
                f"pos=${value:,.2f} eq=${equity[name]:,.2f} "
                f"lots={len(positions)} fills={self._fills[name]} "
                # Inventory the equity number contains without a live book behind
                # it: a counter, so `pos=$...` is never mistaken for a measurement.
                f"unmarked={len(unmarked)}/${unmarked_value:,.2f}"
            )
        log.info(" | ".join(parts) +
                 f" | rtt={f'{rtt*1000:.0f}ms' if rtt else 'unmeasured'} "
                 f"resting={len(self.reward_quotes)}"
                 # The pillar owns its own cash, so the reserve is shown against
                 # the balance it is actually drawn on.
                 f" reserved=reward {self._reserved(self.reward_quotes):.2f}"
                 f"/{self.ledger.cash('RewardHarvester'):.2f})"
                 f" | de-skew merges={self.deskew.merges} "
                 f"takers={self.deskew.takers}"
                 f"{' refused: ' + self.deskew.merge_refusal if self.deskew.merge_refusal else ''}")

    # -- delegates: the moved implementations, original names ------------
    def _refresh_venue_state(self) -> None: return venue_actions.refresh_venue_state(self)
    def _probe_loop(self) -> None: return venue_actions.probe_loop(self)
    def _lifecycle(self, now) -> None: return paper_lifecycle.refresh(self, now)
    def _risk(self, books, now) -> None: return paper_risk.tick(self, books, now)
    def _land(self, books, prints) -> None: return venue_actions.land(self, books, prints)
    def _deskew(self, books, prints) -> None:
        return paper_deskew.run_deskew(self, books, prints, STRATEGIES)
    def _merge(self, books) -> None:
        return paper_deskew.run_merges(self, books, STRATEGIES)
    def _reward(self, books, prints) -> None: return reward_runner.run_reward(self, books, prints)
    def _apply_resting_fills(self, resting, strategy, books, prints, now) -> None:
        return reward_runner.apply_resting_fills(
            self, resting, strategy, books, prints, now
        )
