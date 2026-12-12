"""Startup reconciliation and initial equity baseline."""

from __future__ import annotations

import time
from typing import Any

from polymarketbot.dataapi import DataAPIClient
from polymarketbot.logs import get_logger
from polymarketbot.strategy.onchain.settlement import SettlementRoute

logger = get_logger("real_money_engine")


class ReconcileMixin:
    """Venue/chain reconciliation at startup."""

    def reconcile_startup(self) -> dict[str, Any]:
        """Reconcile orders, inventory and cash with the venue/chain at startup.

        Cancels every order the venue still lists for this market and proves the
        cancellation, reads the real CTF balances (a failure aborts: inventing
        zero inventory would let the engine sell or merge tokens it does not
        own), then sets cash from the CLOB collateral and the true equity
        baseline. Safe to call again after construction.
        """
        with self._lock:
            if self.dry_run:
                self.locked_cash = 0.0
                self.initial_equity = float(self.cash)
                self.external_flows_usd = 0.0
                return {
                    "mode": "DRY_RUN",
                    "cash": self.cash,
                    "locked_cash": 0.0,
                    "shares_yes": self.shares_yes,
                    "shares_no": self.shares_no,
                    "initial_equity": self.initial_equity,
                    "canceled_orders": 0,
                }

            # A settlement that timed out locally may still have been mined.
            # Resolve it by hash before trusting balances, so the inventory read
            # below sees the post-merge chain state.
            try:
                self.reconcile_pending_settlements()
            except Exception as exc:  # noqa: BLE001 - replay must not block startup
                logger.warning(f"Pending settlement replay failed: {exc}")

            open_orders = self.clob_client.get_open_orders(market=self.condition_id)
            canceled = 0
            for ord_info in open_orders:
                order_id = self._order_id_of(ord_info)
                if not order_id:
                    continue
                if not self._order_matches_market(ord_info):
                    continue
                if self.clob_client.cancel_order(order_id):
                    canceled += 1
                else:
                    logger.warning(
                        f"Startup cancel of order {order_id} was not acknowledged; verifying venue state"
                    )
            self.active_quotes.clear()
            pending_orders = getattr(self, "pending_orders", None)
            if pending_orders:
                logger.warning(
                    f"Startup reconciliation: dropping {len(pending_orders)} locally "
                    "tracked order(s) whose placement outcome was never confirmed; "
                    "the venue no longer lists any order for this market"
                )
                pending_orders.clear()

            still_open = [
                oid
                for oid in (
                    self._order_id_of(o)
                    for o in self.clob_client.get_open_orders(market=self.condition_id)
                )
                if oid
            ]
            if still_open:
                raise RuntimeError(
                    f"Startup reconciliation failed: {len(still_open)} order(s) still open after cancel: "
                    f"{still_open}"
                )

            addr = str(getattr(self.clob_client, "maker_address", "") or "")
            route, _meta = self._resolve_settlement_route()
            if route is SettlementRoute.UNSUPPORTED:
                # No route means the on-chain inventory cannot be read. Keeping
                # the persisted balances would let a fresh database believe it
                # is flat while tokens exist on chain, so startup fails closed.
                raise RuntimeError(
                    "Startup reconciliation refused: the settlement route for "
                    f"{self.condition_id[:14]} is unsupported, so the on-chain "
                    f"position cannot be verified (persisted local inventory: "
                    f"YES {self.shares_yes:.4f}, NO {self.shares_no:.4f})"
                )
            if route is SettlementRoute.CTF_MERGE:
                self.shares_yes = float(
                    self.ctf_client.get_position_balance(self.asset_id_yes, addr)
                )
                self.shares_no = float(
                    self.ctf_client.get_position_balance(self.asset_id_no, addr)
                )
            elif route is SettlementRoute.NEGRISK_MERGE:
                # A neg-risk position is an ordinary CTF ERC-1155 balance: the
                # NegRiskAdapter is approved to pull it, it does not hold it.
                # Read the CLOB token ids directly; the adapter's question id
                # differs from the condition id, so nothing is derived from it.
                try:
                    self.shares_yes = float(
                        self.ctf_client.get_position_balance(self.asset_id_yes, addr)
                    )
                    self.shares_no = float(
                        self.ctf_client.get_position_balance(self.asset_id_no, addr)
                    )
                except (RuntimeError, ValueError, KeyError, TypeError, OSError) as exc:
                    logger.warning(
                        "Startup reconciliation: neg-risk CTF balance read failed "
                        f"({exc}); keeping the persisted local balances "
                        f"(YES {self.shares_yes:.4f}, NO {self.shares_no:.4f})"
                    )
            elif route is SettlementRoute.ROUTER_MERGE:
                if getattr(self.ctf_client, "is_simulated", False):
                    self.shares_yes = float(
                        self.ctf_client.get_position_balance(self.asset_id_yes, addr)
                    )
                    self.shares_no = float(
                        self.ctf_client.get_position_balance(self.asset_id_no, addr)
                    )
                else:
                    self._reconcile_dataapi_positions(addr)
            else:
                # Remaining routes (NEGRISK_CONVERT) do not describe a position
                # ledger this client can read; keep the persisted local
                # inventory and say so instead of inventing zero.
                logger.warning(
                    "Startup reconciliation: no on-chain inventory reader for "
                    f"route {route.value}; keeping the persisted local balances "
                    f"(YES {self.shares_yes:.4f}, NO {self.shares_no:.4f})"
                )

            # Seed cost basis only from a trusted fact. The Data API position
            # endpoint is not available in this client, so a fresh mid is the
            # only admissible source; otherwise the basis is explicitly unknown.
            if self.shares_yes > 0.0 and self.avg_cost_yes <= 0.0:
                mid_yes = self._fresh_mid("YES")
                if mid_yes is not None:
                    self.avg_cost_yes = mid_yes
            if self.shares_no > 0.0 and self.avg_cost_no <= 0.0:
                mid_no = self._fresh_mid("NO")
                if mid_no is not None:
                    self.avg_cost_no = mid_no
            self._cost_basis_unknown = (
                (self.shares_yes > 0.0 and self.avg_cost_yes <= 0.0)
                or (self.shares_no > 0.0 and self.avg_cost_no <= 0.0)
            )
            if self._cost_basis_unknown:
                logger.critical(
                    "Pre-existing inventory has an unknown cost basis "
                    f"(YES {self.shares_yes:.4f}, NO {self.shares_no:.4f}). "
                    "Realized PnL is suppressed for it until finalize_initial_baseline() "
                    "establishes a basis from fresh books."
                )

            balance = self.clob_client.get_balance()
            self.cash = float(balance["available"])
            self.locked_cash = 0.0
            # The anchor is the settled wallet value at this instant, so any
            # flow booked before it (e.g. the construction-time balance sync) is
            # part of the anchor, not a separate capital event.
            self.external_flows_usd = 0.0
            self.initial_equity = float(
                self.get_cash() + self.get_locked_cash() + self._inventory_value()
            )
            self.total_wallet_balance = self.initial_equity

            state = self.risk_manager.portfolio_state
            state.current_cash_usd = float(self.get_cash())
            state.current_equity_usd = self.initial_equity
            state.day_start_equity_usd = self.initial_equity
            state.peak_equity_usd = max(state.peak_equity_usd, self.initial_equity)

            logger.info(
                f"Startup reconciliation: canceled {canceled} stale order(s) | "
                f"free cash ${self.cash:.2f} | YES {self.shares_yes:.4f} | NO {self.shares_no:.4f} | "
                f"initial equity ${self.initial_equity:.2f}"
            )
            return {
                "mode": "LIVE",
                "cash": self.cash,
                "locked_cash": 0.0,
                "shares_yes": self.shares_yes,
                "shares_no": self.shares_no,
                "initial_equity": self.initial_equity,
                "canceled_orders": canceled,
            }

    def _reconcile_dataapi_positions(self, addr: str) -> None:
        """Set inventory and cost basis from the Data API position ledger.

        This is the v2 PositionManager read: ``CTF.balanceOf`` does not exist on
        that ledger. A failed call raises, because silently zeroing a funded
        position is worse than refusing to start.
        """
        if not addr:
            raise RuntimeError("Data API reconciliation needs a maker address")
        rows = DataAPIClient().positions(addr, max_pages=5)
        condition = self.condition_id.lower()
        shares_yes = shares_no = 0.0
        cost_yes = cost_no = 0.0
        for row in rows:
            condition_id = str(
                row.get("conditionId") or row.get("condition_id") or ""
            ).lower()
            if condition_id != condition:
                continue
            try:
                # v2 rows are snake_case (current_size/avg_price/outcome_index/
                # token_id); camelCase reads returned None and silently zeroed
                # every funded position at startup (measured 2026-12-13).
                size = float(row.get("current_size") or row.get("size") or 0.0)
                avg_price = float(row.get("avg_price") or row.get("avgPrice") or 0.0)
            except (TypeError, ValueError):
                continue
            if size <= 0.0:
                continue
            outcome = row.get("outcome_index")
            if outcome is None:
                outcome = row.get("outcomeIndex")
            asset = str(row.get("token_id") or row.get("asset") or row.get("tokenId") or "")
            if outcome is not None:
                is_yes = int(outcome) == 0
            else:
                is_yes = asset.lower() == str(self.asset_id_yes).lower()
            if is_yes:
                shares_yes += size
                cost_yes += size * avg_price
            else:
                shares_no += size
                cost_no += size * avg_price

        self.shares_yes = shares_yes
        self.shares_no = shares_no
        # Per-share rotation clock: acquisition times are unknown for
        # reconciled inventory, so seed each leg as one lot stamped now
        # (youngest assumption — the full maturity wait applies).
        _now = time.time()
        self._fill_lots = {
            "YES": [[_now, shares_yes]] if shares_yes > 1e-12 else [],
            "NO": [[_now, shares_no]] if shares_no > 1e-12 else [],
        }
        if shares_yes > 0.0 and cost_yes > 0.0:
            self.avg_cost_yes = cost_yes / shares_yes
        if shares_no > 0.0 and cost_no > 0.0:
            self.avg_cost_no = cost_no / shares_no
        logger.info(
            f"Data API reconciliation: YES={shares_yes:.4f} NO={shares_no:.4f} "
            f"(avg cost {self.avg_cost_yes:.4f}/{self.avg_cost_no:.4f})"
        )

    def finalize_initial_baseline(self) -> bool:
        """Re-baseline initial equity once both books are fresh.

        Pre-existing inventory with an unknown basis is marked at the fresh mid
        and adopted as its cost basis; initial equity becomes
        ``free cash + effective locked + inventory at fresh mid``. Returns False
        (and logs critical) when inventory is held but a fresh book is missing,
        because inventing a basis would fabricate both equity and realized PnL.
        """
        with self._lock:
            mid_yes = self._fresh_mid("YES")
            mid_no = self._fresh_mid("NO")
            held = self.shares_yes > 1e-12 or self.shares_no > 1e-12
            if not self.dry_run and held and (mid_yes is None or mid_no is None):
                logger.critical(
                    "Cannot finalize the initial equity baseline: inventory is held but "
                    "both books are not fresh; an operator must reconcile the cost basis"
                )
                return False

            if held:
                if (
                    self.shares_yes > 1e-12
                    and mid_yes is not None
                    and self._cost_basis_unknown
                    and self.avg_cost_yes <= 0.0
                ):
                    self.avg_cost_yes = float(mid_yes)
                if (
                    self.shares_no > 1e-12
                    and mid_no is not None
                    and self._cost_basis_unknown
                    and self.avg_cost_no <= 0.0
                ):
                    self.avg_cost_no = float(mid_no)
                if (
                    (self.shares_yes <= 0.0 or self.avg_cost_yes > 0.0)
                    and (self.shares_no <= 0.0 or self.avg_cost_no > 0.0)
                ):
                    self._cost_basis_unknown = False

            self.external_flows_usd = 0.0
            self.initial_equity = float(
                self.get_cash() + self.get_locked_cash() + self._inventory_value()
            )
            self.total_wallet_balance = self.initial_equity
            state = self.risk_manager.portfolio_state
            state.current_cash_usd = float(self.get_cash())
            state.current_equity_usd = self.initial_equity
            state.day_start_equity_usd = self.initial_equity
            state.peak_equity_usd = max(state.peak_equity_usd, self.initial_equity)
            logger.info(
                f"Initial equity baseline finalized: ${self.initial_equity:.2f} "
                f"(cash ${self.cash:.2f}, locked ${self.locked_cash:.2f}, "
                f"YES {self.shares_yes:.4f} @ {self.avg_cost_yes:.4f}, "
                f"NO {self.shares_no:.4f} @ {self.avg_cost_no:.4f})"
            )
            return True
