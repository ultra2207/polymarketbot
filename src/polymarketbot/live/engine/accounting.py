"""Cash, collateral, inventory and equity accounting hooks."""

from __future__ import annotations

import time
from typing import Any

from polymarketbot.live.base import PositionView
from polymarketbot.logs import get_logger

logger = get_logger("real_money_engine")

#: Par value one binary outcome share redeems for at resolution. A YES/NO
#: token's price is the probability of paying it, so every usable mark lies in
#: ``[0, BINARY_PAR_PRICE]``; anything outside that range is not a price.
BINARY_PAR_PRICE = 1.0


class AccountingMixin:
    """Cash, inventory and equity hooks."""

    def _compute_locked_cash(self) -> float:
        """Sum remaining notional of resting BUY orders from local order state."""
        locked = 0.0
        for qdata in self.active_quotes.values():
            if str(qdata.get("side", "BUY")).upper() != "BUY":
                continue
            size = float(qdata.get("size", 0.0) or 0.0)
            matched = float(qdata.get("size_matched", 0.0) or 0.0)
            price = float(qdata.get("price", 0.0) or 0.0)
            remaining = max(0.0, size - matched)
            if remaining > 0.0 and 0.0 < price < 1.0:
                locked += remaining * price
        return locked

    def _reserve_cash_for_buy(self, size: float, price: float) -> None:
        """Reserve collateral for a resting maker BUY when the endpoint reports free cash."""
        notional = float(size) * float(price)
        coord = getattr(self, "_portfolio_coordinator", None)
        if coord is not None:
            coord.on_buy_reserved(self, notional)
        if self.dry_run or self._locked_already_in_balance is True:
            return
        self.cash -= notional

    def _release_reserved_cash(self, qdata: dict[str, Any]) -> None:
        """Return reserved collateral for a resting maker BUY that is confirmed cancelled."""
        if str(qdata.get("side", "")).upper() != "BUY":
            return
        size = float(qdata.get("size", 0.0) or 0.0)
        matched = float(qdata.get("size_matched", 0.0) or 0.0)
        price = float(qdata.get("price", 0.0) or 0.0)
        remaining = max(0.0, size - matched)
        if remaining > 0.0 and 0.0 < price < 1.0:
            notional = remaining * price
            coord = getattr(self, "_portfolio_coordinator", None)
            if coord is not None:
                coord.on_buy_released(self, notional)
            if self.dry_run or self._locked_already_in_balance is True:
                return
            self.cash += notional

    def get_cash(self) -> float:
        """Free collateral: reserved BUY notional removed when the endpoint includes it."""
        self.locked_cash = self._compute_locked_cash()
        coord = getattr(self, "_portfolio_coordinator", None)
        if coord is not None:
            return coord.available_cash_for_engine(self)
        if self._locked_already_in_balance:
            return max(0.0, self.cash - self.locked_cash)
        return self.cash

    def get_locked_cash(self) -> float:
        """Collateral committed to resting BUY orders (recomputed from local state)."""
        self.locked_cash = self._compute_locked_cash()
        return self.locked_cash

    def get_position(self, condition_id: str | None = None) -> PositionView:
        cid = condition_id or self.condition_id
        return PositionView(
            condition_id=cid,
            shares_yes=self.shares_yes,
            shares_no=self.shares_no,
            avg_cost_yes=self.avg_cost_yes,
            avg_cost_no=self.avg_cost_no,
            realized_pnl=self.realized_pnl,
        )

    def book_max_age_s(self) -> float:
        """Oldest book age a decision may price.

        Explicit ``book_stale_seconds`` wins; otherwise the engine's own reprice
        cadence is the bound, because a decision taken at that cadence cannot
        price a book older than it. A fabricated 30 s used to be the default.
        """
        explicit = getattr(self, "book_stale_seconds", None)
        if explicit is not None:
            return float(explicit)
        return float(getattr(self, "min_reprice_interval_s", 0.0) or 0.0)

    def has_fresh_book(self, token_side: str, max_age: float | None = None) -> bool:
        """True when the engine has a recent L2 snapshot for this outcome token."""
        tok = str(token_side).upper()
        ts = float(self._book_ts.get(tok, 0.0) or 0.0)
        if ts <= 0.0:
            return False
        age = self.book_max_age_s() if max_age is None else float(max_age)
        return (time.time() - ts) <= age

    def _inventory_impact_per_share(self, token_side: str) -> float:
        """Measured price impact of one share of inventory, from the live depth.

        ``1 / size resting at the touch`` on the side we would have to trade to
        flatten. ``0.0`` when that depth is unknown: an unmeasured impact is no
        skew, never an invented coefficient.
        """
        tok = str(token_side).upper()
        bids, asks = self._book_depth.get(tok, ([], []))
        side_depth = bids if (self.shares_yes - self.shares_no) > 0.0 else asks
        if not side_depth:
            return 0.0
        try:
            touch_size = float(side_depth[0][1] if isinstance(side_depth[0], tuple) else side_depth[0].size)
        except (AttributeError, IndexError, TypeError, ValueError):
            return 0.0
        if touch_size <= 0.0:
            return 0.0
        return 1.0 / touch_size

    def _fresh_mid(self, token_side: str) -> float | None:
        """Fresh book mid, or None when the book is missing/stale/invalid."""
        tok = str(token_side).upper()
        if not self.has_fresh_book(tok):
            return None
        if tok not in self._best_bids or tok not in self._best_asks:
            return None
        bid, ask = self.get_best_bid_ask(tok)
        if bid is None or ask is None or not (0.0 < bid < 1.0 and 0.0 < ask < 1.0):
            return None
        mid = (bid + ask) / 2.0
        return mid if 0.0 < mid < 1.0 else None

    def _mark_prices(self) -> tuple[float, float]:
        """Mark YES/NO for equity, as probabilities in [0, 1].

        A fresh own-book mid wins; a missing side is the complement of the
        other. Otherwise the token is carried at its own average cost — never a
        fabricated 0.50, and never a frozen mid the venue stopped quoting.

        Every mark is a *binary price*: a value outside ``[0, 1]`` is rejected
        at this source instead of being published. A crossed or complementary
        book (|mark_yes + mark_no - 1| > 0.02) is normalised so equity cannot
        be inflated by quoting both sides of an inconsistent snapshot, and a
        cost basis that is not a probability (a per-cent basis, a corrupted
        reconciliation row) can no longer value 94 NO shares at $624.68 on a
        $39.48 basis: it is carried at par, the highest value a binary share
        can ever be worth.
        """
        mark_yes = self._book_mark("YES")
        mark_no = self._book_mark("NO")
        if mark_yes is not None and mark_no is not None:
            if abs(mark_yes + mark_no - BINARY_PAR_PRICE) > 0.02:
                mark_no = BINARY_PAR_PRICE - mark_yes
        elif mark_yes is not None:
            mark_no = BINARY_PAR_PRICE - mark_yes
        elif mark_no is not None:
            mark_yes = BINARY_PAR_PRICE - mark_no
        if mark_yes is None:
            mark_yes = self._basis_mark("YES", self.avg_cost_yes)
        if mark_no is None:
            mark_no = self._basis_mark("NO", self.avg_cost_no)
        return mark_yes, mark_no

    @staticmethod
    def _binary_price(value: Any) -> float | None:
        """``value`` as a binary token price, or ``None`` when it is not one.

        A YES/NO share is a claim on par, so its price is a probability. NaN and
        an out-of-range number (``42.0`` cents, a negative quote, an infinity)
        are not prices and must never become a mark.
        """
        try:
            price = float(value)
        except (TypeError, ValueError):
            return None
        if 0.0 <= price <= BINARY_PAR_PRICE:
            return price
        return None

    def _book_mark(self, token_side: str) -> float | None:
        """Last own-book mid for a token as a binary price, or ``None``.

        Same book as :meth:`_fresh_mid` but with *inclusive* bounds: a resolved
        outcome token quotes 1.00 (par) or 0.00, and those are the correct
        resolution marks even though they cannot be quoted inside the spread.
        A closed market's book is final, so its last price stays the mark when
        ``market_closed`` is set and no further update will ever arrive.
        """
        tok = str(token_side).upper()
        closed = bool(getattr(self, "market_closed", False))
        if not closed and not self.has_fresh_book(tok):
            return None
        bid = self._binary_price(self._best_bids.get(tok))
        ask = self._binary_price(self._best_asks.get(tok))
        if bid is None or ask is None or bid > ask:
            return None
        return (bid + ask) / 2.0

    def _basis_mark(self, token_side: str, avg_cost: Any) -> float:
        """Mark carried at cost when no book prices the token, bounded by par.

        A valid average cost is the measured acquisition price and the only
        honest mark without a book. A cost that is *not* a binary price is a
        booking error, not a measurement: it is replaced by par (the ceiling a
        binary share can be worth, e.g. after resolution) and logged once per
        side so the corrupt basis is visible instead of silently inflating the
        position's value.
        """
        price = self._binary_price(avg_cost)
        if price is not None:
            return price
        tok = str(token_side).upper()
        warned = getattr(self, "_invalid_basis_mark_sides", None)
        if warned is None:
            warned = set()
            self._invalid_basis_mark_sides = warned
        if tok not in warned:
            warned.add(tok)
            logger.warning(  # noqa: PLE1205 - loguru str.format
                "{} cost basis {!r} is not a binary price in [0, {}]; marking "
                "at par ${:.2f}/share instead of publishing an impossible mark",
                tok, avg_cost, BINARY_PAR_PRICE, BINARY_PAR_PRICE,
            )
        return BINARY_PAR_PRICE

    def _inventory_value(self) -> float:
        """Market value of the inventory at binary marks.

        ``_mark_prices`` returns probabilities, so each share contributes at
        most par: a 94-share NO position can never claim more than $94.
        """
        mark_yes, mark_no = self._mark_prices()
        return self.shares_yes * mark_yes + self.shares_no * mark_no

    def _wallet_inventory_peers(self) -> list[Any]:
        """Every engine whose inventory is collateralised by this engine's wallet.

        With a ``PortfolioCoordinator`` the wallet is shared across slots, so
        correlated outcomes in one event are spread over several engines and a
        per-engine inventory number understates the real exposure. Standalone
        engines are their own wallet and answer with themselves.
        """
        coordinator = getattr(self, "_portfolio_coordinator", None)
        if coordinator is None:
            return [self]
        peers: list[Any] = []
        for slot in getattr(coordinator, "slots", ()) or ():
            engine = getattr(slot, "engine", None)
            if engine is not None and all(engine is not p for p in peers):
                peers.append(engine)
        if all(self is not p for p in peers):
            peers.append(self)
        return peers

    @staticmethod
    def _peer_inventory_value(engine: Any) -> float:
        """Inventory value of one peer engine at its own binary marks."""
        fn = getattr(engine, "_inventory_value", None)
        if not callable(fn):
            raise TypeError(
                f"inventory peer {type(engine).__name__} has no _inventory_value(); "
                "cannot aggregate exposure"
            )
        return float(fn())

    @staticmethod
    def _peer_position_cost(engine: Any) -> float:
        """Cost basis of one peer engine's inventory (shares x average cost)."""
        return (
            max(0.0, float(getattr(engine, "shares_yes", 0.0) or 0.0))
            * float(getattr(engine, "avg_cost_yes", 0.0) or 0.0)
            + max(0.0, float(getattr(engine, "shares_no", 0.0) or 0.0))
            * float(getattr(engine, "avg_cost_no", 0.0) or 0.0)
        )

    def portfolio_inventory_value(self) -> float:
        """Market value of every slot's inventory on this wallet.

        The risk gate's portfolio cap is a wallet-level limit. Summing the
        slots is the only honest exposure number: each slot's own
        ``_inventory_value()`` is a slice of it.
        """
        return sum(
            self._peer_inventory_value(engine)
            for engine in self._wallet_inventory_peers()
        )

    def portfolio_inventory_cap_usd(self) -> float | None:
        """Wallet-level portfolio inventory ceiling: the account policy.

        Caps are ceilings, not additive: the coordinator seeds every slot's
        ``RiskConfig.max_portfolio_inventory_usd`` from the same account
        policy, so the account ceiling is the maximum across the slots, never
        their sum (which would grant N wallets' worth of inventory).
        ``None`` when no peer publishes a cap (the caller then keeps its own).
        """
        caps: list[float] = []
        for engine in self._wallet_inventory_peers():
            risk_manager = getattr(engine, "risk_manager", None)
            config = getattr(risk_manager, "config", None)
            cap = getattr(config, "max_portfolio_inventory_usd", None)
            if cap is not None:
                caps.append(float(cap))
        return max(caps) if caps else None

    def event_inventory_value(self, event_id: str | None = None) -> float:
        """Market value of every slot quoting the same Gamma ``event_id``.

        Correlated outcomes (all legs of a neg-risk event) share one economic
        exposure. A per-engine number lets each outcome spend the event cap on
        its own, so the event gate must read this sum.
        """
        if not event_id:
            return self._inventory_value()
        target = str(event_id)
        return sum(
            self._peer_inventory_value(engine)
            for engine in self._wallet_inventory_peers()
            if str(getattr(engine, "event_id", None) or "") == target
        )

    def event_position_cost(self, event_id: str | None = None) -> float:
        """Cost basis of every slot quoting the same Gamma ``event_id``."""
        if not event_id:
            return self._peer_position_cost(self)
        target = str(event_id)
        return sum(
            self._peer_position_cost(engine)
            for engine in self._wallet_inventory_peers()
            if str(getattr(engine, "event_id", None) or "") == target
        )

    def _unrealized_pnl(self) -> float:
        """Inventory marked at the live mid, minus what it cost.

        ``_inventory_value`` is a *market value*, not a profit: reporting it as
        ``unrealized_pnl`` booked 100 % of every position as gain. A position
        whose cost basis was never observed has no measurable PnL, so it reports
        ``0.0`` instead of the whole notional.
        """
        if getattr(self, "_cost_basis_unknown", False):
            return 0.0
        basis = self.shares_yes * self.avg_cost_yes + self.shares_no * self.avg_cost_no
        return self._inventory_value() - basis

    def _ledger_cash(self) -> float:
        """Position-ledger cash: anchor + realized − inventory basis.

        ``realized_pnl`` is already net of fees, so this is what the
        collateral balance must be if every fill was booked and no capital
        entered or left the account.
        """
        anchor = float(getattr(self, "initial_equity", 0.0) or 0.0)
        basis = float(self.shares_yes) * float(self.avg_cost_yes) + float(
            self.shares_no
        ) * float(self.avg_cost_no)
        return (
            anchor
            + float(getattr(self, "realized_pnl", 0.0) or 0.0)
            - basis
        )

    def _external_capital_flow(self) -> float:
        """Capital that entered or left the venue without a fill.

        A deposit, withdrawal or reward payout moves the collateral without
        touching ``realized_pnl`` or the cost basis; it is capital, not PnL, and
        enters equity through this term. It is booked only by
        :meth:`settle_venue_balance`, from an authoritative settled wallet
        balance. On-demand free/locked reads are reservation state and churn with
        every quote reserve/release, so they never move this term.

        With a coordinator attached the wallet is shared and the engine's anchor
        is its slice, so wallet-sized moves belong to the portfolio ledger.
        """
        if getattr(self, "_portfolio_coordinator", None) is not None:
            return 0.0
        return float(getattr(self, "external_flows_usd", 0.0) or 0.0)

    def settle_venue_balance(
        self, available: float | None = None, locked: float | None = None
    ) -> float:
        """Book external capital from an authoritative settled wallet balance.

        ``available`` is the venue's free collateral (and ``locked`` its reported
        reserve, for a venue that publishes one). When omitted, the balance is
        read once from the client. Returns the flow booked.

        A simulated venue never deposits or withdraws, so nothing is booked for
        it. With a coordinator attached the wallet is shared and the portfolio
        books flows instead.
        """
        if getattr(self, "_portfolio_coordinator", None) is not None:
            return 0.0
        if getattr(self.clob_client, "is_simulated", False):
            return 0.0
        if available is None:
            try:
                balance = self.clob_client.get_balance()
                available = float(balance["available"])
                locked = balance.get("locked")
            except Exception as exc:  # noqa: BLE001 - telemetry must not break trading
                logger.warning(
                    f"Settled balance read failed; external flows unchanged: {exc}"
                )
                return 0.0
        collateral = float(available)
        if getattr(self, "_locked_already_in_balance", None) is True:
            # The reported balance already includes the reserve.
            pass
        elif locked is not None:
            collateral += float(locked)
        else:
            collateral += float(self.get_locked_cash())
        booked = float(getattr(self, "external_flows_usd", 0.0) or 0.0)
        flow = collateral - self._ledger_cash() - booked
        if abs(flow) > 1e-9:
            self.external_flows_usd = booked + flow
            logger.info(  # noqa: PLE1205 - loguru str.format
                "RealMoneyTradingEngine booked ${:+.4f} external capital "
                "(settled collateral ${:.2f}); equity moves, trading PnL does not",
                flow, collateral,
            )
        return flow

    def _ledger_equity(self) -> float:
        """Equity from the position ledger, never from the reservation ledger.

        ``equity = capital_baseline + external_flows + realized + unrealized``.

        ``realized_pnl`` is net of taker fees (fees are costs of
        the trades whose gains it already books), so equity − capital equals
        ``realized_pnl + unrealized_pnl`` exactly. Summing
        ``get_cash() + get_locked_cash()`` instead mixed the venue's
        free-collateral reservation state into equity: a resting BUY moving
        between those two fields moved equity by its notional, which showed up
        as tens of dollars of phantom PnL per snapshot.

        ``initial_equity`` is the wallet anchor. The supervisor re-bases it on
        attach/resize to the slot's allocated capital, so the anchor always
        matches the capital this engine is allowed to risk.
        """
        anchor = float(getattr(self, "initial_equity", 0.0) or 0.0)
        return (
            anchor
            + self._external_capital_flow()
            + float(getattr(self, "realized_pnl", 0.0) or 0.0)
            + self._unrealized_pnl()
        )

    def get_equity(self, prices: dict[str, tuple[float, float]] | None = None) -> float:
        """Ledger equity: anchor + realized (net of fees) + inventory marked to the mid.

        ``prices`` is accepted for interface compatibility; the marks come from
        this engine's own fresh-book state.
        """
        return self._ledger_equity()

    def loan_capital(self, amount: float) -> bool:
        """Loan unencumbered capital to Domain 2 via InterDomainLiquidityRouter."""
        amt = float(amount)
        if amt <= 0.0 or amt > self.cash:
            return False
        self.cash -= amt
        if hasattr(self, "risk_manager") and hasattr(self.risk_manager, "portfolio_state"):
            self.risk_manager.portfolio_state.current_cash_usd = self.cash
        logger.info(  # noqa: PLE1205 - loguru str.format
            "RealMoneyTradingEngine loaned ${:.2f} to Domain 2; cash remaining: ${:.2f}",
            amt, self.cash,
        )
        return True

    def repatriate_capital(self, returned_usd: float, profit_usd: float) -> None:
        """Receive repatriated principal and profit from Domain 2 settlement."""
        ret = float(returned_usd)
        prof = float(profit_usd)
        total = ret + prof
        self.cash += total
        self.realized_pnl += prof
        if hasattr(self, "risk_manager") and hasattr(self.risk_manager, "portfolio_state"):
            self.risk_manager.portfolio_state.current_cash_usd = self.cash
        logger.info(  # noqa: PLE1205 - loguru str.format
            "RealMoneyTradingEngine repatriated ${:.2f} (${:.2f} principal + ${:.2f} profit); cash now: ${:.2f}",
            total, ret, prof, self.cash,
        )

    def get_unencumbered_cash(self, min_reserve_pct: float = 0.20) -> float:
        """Get unencumbered cash available for inter-domain lending above reserve buffer."""
        free_cash = self.get_cash()
        total_eq = self.get_equity()
        reserve_buffer = total_eq * float(min_reserve_pct)
        return max(0.0, free_cash - reserve_buffer)

    def get_best_bid_ask(
        self, token_side: str
    ) -> tuple[float | None, float | None]:
        tok = token_side.upper()
        if tok in self._best_bids and tok in self._best_asks:
            return self._best_bids[tok], self._best_asks[tok]
        # Cross-infer from complementary token if available
        comp = "NO" if tok == "YES" else "YES"
        if comp in self._best_bids and comp in self._best_asks:
            b_comp = self._best_bids[comp]
            a_comp = self._best_asks[comp]
            if 0.0 < b_comp < 1.0 and 0.0 < a_comp < 1.0:
                return round(1.0 - a_comp, 4), round(1.0 - b_comp, 4)
        # No fabricated price: quote callers must skip when either side is missing.
        return self._best_bids.get(tok), self._best_asks.get(tok)

    def _accounting_snapshot(self) -> tuple[float, float, float]:
        """Free cash, locked collateral and inventory value from one locked pass.

        ``get_cash()`` already recomputes locked collateral, so reading equity
        through it as well would sum the same resting BUY notional a second
        time. Callers that need all three take them here instead. All three are
        display fields; equity is ``_ledger_equity()`` and never a sum of them.
        """
        cash_val = self.get_cash()
        locked_val = self.locked_cash
        return cash_val, locked_val, self._inventory_value()
