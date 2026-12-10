"""SQLite/JSON ledger flushes and dashboard telemetry."""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger

logger = get_logger("real_money_engine")


class LedgerMixin:
    """Ledger persistence and telemetry."""

    def _order_version_safe(self) -> int:
        """Cached CLOB order version without forcing a network call in dry-run."""
        raw = getattr(self.clob_client, "_order_version", None)
        if raw is None:
            if self.dry_run:
                return 2
            raw = getattr(self.clob_client, "order_version", 0)
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 0

    def mark_quote_row(self, quote_id: str, status: str) -> None:
        """Close the persisted quote row for ``quote_id``.

        ``active_quotes`` rows are inserted ``LIVE`` at placement; without this
        the table asserts that every order ever placed is still resting. The
        newest row for the quote id is the one this placement/close belongs to.
        """
        if self._conn is None or not quote_id:
            return
        try:
            with self._write_transaction() as cur:
                cur.execute(
                    """
                    UPDATE active_quotes SET status = ?
                    WHERE rowid = (
                        SELECT rowid FROM active_quotes
                        WHERE quote_id = ? ORDER BY rowid DESC LIMIT 1
                    )
                    """,
                    (str(status), str(quote_id)),
                )
        except Exception as exc:  # noqa: BLE001 - telemetry must never block an order
            logger.warning(f"Could not mark quote row {quote_id} as {status}: {exc}")

    def flush_ledger(self, *, write_snapshot: bool = True) -> None:
        """Write atomic state snapshot to SQLite and JSON ledger.

        ``cash``/``locked_cash``/``market_value`` are display fields; equity and
        PnL come from the position ledger so a reservation moving between free
        and locked collateral cannot show up as trading PnL.
        """
        if getattr(self, "_conn", None) is None:
            # A slot closed during the run (rotation/drain) has already
            # checkpointed and released its store; the final shutdown loop may
            # still list it.  There is nothing to write to a closed connection.
            logger.debug("Ledger flush skipped: persistence already closed")
            return
        cash_val, locked_val, inventory_val = self._accounting_snapshot()
        equity_val = self._ledger_equity()
        pos = self.get_position(self.condition_id)
        # External capital is not PnL: a settled deposit raises equity but not
        # the trading result. With a coordinator the portfolio owns the anchor.
        total_pnl_val = equity_val - self.initial_equity - self._external_capital_flow()

        coord = getattr(self, "_portfolio_coordinator", None)
        should_write_portfolio = write_snapshot and coord is None
        with self._write_transaction() as cur:
            if should_write_portfolio:
                cur.execute(
                    """
                    INSERT INTO portfolio_snapshots (
                        timestamp, cash, market_value, equity, unrealized_pnl, realized_pnl,
                        total_pnl, total_rewards, fees_paid, external_flows_usd,
                        total_merges, total_splits, total_volume
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        time.time(),
                        cash_val,
                        inventory_val,
                        equity_val,
                        self._unrealized_pnl(),
                        pos.realized_pnl,
                        total_pnl_val,
                        # Reward income actually received: modelled payouts the
                        # simulated wallet was credited with (live mode credits
                        # none), plus the maker rebates booked into realized.
                        # Modelled telemetry is never cash, so a live run
                        # reports the venue's settled counter instead.
                        (
                            self.total_rewards_credited
                            if self.dry_run
                            else float(getattr(self, "actual_rewards_usd", 0.0) or 0.0)
                        )
                        + float(getattr(self, "rebates_credited_usd", 0.0)),
                        # Total paid: taker fees only.
                        self.fees_paid_usd,
                        # Capital that arrived without a fill: equity carries it,
                        # PnL does not.
                        self._external_capital_flow(),
                        self.total_merges,
                        self.total_splits,
                        self.total_volume_traded_usd,
                    ),
                )

            cur.execute(
                """
                INSERT INTO positions (
                    timestamp, condition_id, shares_yes, shares_no, avg_cost_yes,
                    avg_cost_no, net_exposure, complete_sets, realized_pnl
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    self.condition_id,
                    pos.shares_yes,
                    pos.shares_no,
                    pos.avg_cost_yes,
                    pos.avg_cost_no,
                    pos.net_exposure,
                    pos.complete_sets,
                    pos.realized_pnl,
                ),
            )
        if not should_write_portfolio:
            if coord is not None and write_snapshot:
                coord.flush_portfolio_ledger()
            return

        ledger_data = {
            "updated_at": time.time(),
            "condition_id": self.condition_id,
            "mode": "DRY_RUN" if self.dry_run else "REAL_MONEY",
            "portfolio": {
                "cash": cash_val,
                "free_cash": cash_val,
                "locked_cash": locked_val,
                "initial_equity": self.initial_equity,
                "total_wallet_balance": getattr(self, "total_wallet_balance", cash_val),
                "budget_pct": getattr(self, "budget_pct", 1.0),
                "trading_bankroll": getattr(self, "trading_bankroll", self.initial_cash),
                "pol_balance": self.pol_balance,
                "equity": equity_val,
                "unrealized_pnl": self._unrealized_pnl(),
                "realized_pnl": pos.realized_pnl,
                "total_pnl": total_pnl_val,
                "total_rewards_credited": self.total_rewards_credited,
                "modelled_rewards": self.total_rewards_credited,
                "actual_rewards": self.actual_rewards_usd,
                "actual_rewards_usd": self.actual_rewards_usd,
                "actual_rebates_usd": self.actual_rebates_usd,
                "actual_daily_rewards_usd": self.actual_daily_rewards_usd,
                "reward_source": self.reward_source,
                "fees_paid": self.fees_paid_usd,
                "order_version": self._order_version_safe(),
                "tick_size": self.tick_size,
                "total_merges": self.total_merges,
                "total_splits": self.total_splits,
            },
            "position": asdict(pos),
            "active_quotes": list(self.active_quotes.values()),
            "last_deskew": asdict(self.latest_deskew_decision) if self.latest_deskew_decision else None,
            "epoch_index": self.epoch_index,
            "recent_fills": [f.to_dict() for f in self.fills_history[-10:]],
            "recent_merges": [asdict(m) for m in self.merges_history[-10:]],
        }

        tmp_path = Path(f"{self.ledger_path}.tmp")
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(ledger_data, f, indent=2)
            os.replace(tmp_path, self.ledger_path)
        except (OSError, TypeError, ValueError) as e:
            logger.warning(f"Failed to write JSON ledger atomically: {e}")
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def get_telemetry(self) -> dict[str, Any]:
        """Comprehensive telemetry dictionary for terminal dashboard rendering."""
        cash_val = self.get_cash()
        equity_val = self.get_equity()
        pos = self.get_position(self.condition_id)
        locked_val = self.get_locked_cash()
        inventory_val = self._inventory_value()

        v_queue_total = self.compute_resting_queue_value()
        reserve_ratio_pct = (cash_val / max(1e-4, equity_val)) * 100.0
        daily_yield = self.get_current_daily_yield()
        init_cash = max(1.0, self.initial_cash)
        nominal_apr = (daily_yield / init_cash) * 365.25 * 100.0
        r_daily = max(0.0, daily_yield / init_cash)
        try:
            compounding_apr = (
                (math.pow(1.0 + r_daily, 365.25) - 1.0) * 100.0
                if (0.0 < r_daily <= 5.0)
                else (99999.9 if r_daily > 5.0 else 0.0)
            )
        except (OverflowError, ValueError):
            compounding_apr = 99999.9
        total_wb = equity_val
        b_pct = getattr(self, "budget_pct", 1.0) * 100.0
        t_bankroll = getattr(self, "trading_bankroll", self.initial_cash)
        book_stale = not (self.has_fresh_book("YES") and self.has_fresh_book("NO"))

        return {
            "timestamp": time.time(),
            "condition_id": self.condition_id,
            "mode": "DRY_RUN" if self.dry_run else "REAL_MONEY",
            "equity": round(equity_val, 2),
            "cash": round(cash_val, 2),
            "free_cash": round(cash_val, 2),
            "locked_cash": round(locked_val, 2),
            "initial_equity": round(self.initial_equity, 2),
            "total_wallet_balance": round(total_wb, 2),
            "budget_pct": round(b_pct, 1),
            "trading_bankroll": round(t_bankroll, 2),
            "pol_balance": None if self.pol_balance is None else round(self.pol_balance, 4),
            "market_value": round(inventory_val, 2),
            "realized_pnl": round(pos.realized_pnl, 4),
            "unrealized_pnl": round(self._unrealized_pnl(), 4),
            "external_flows_usd": round(self._external_capital_flow(), 4),
            "total_pnl": round(
                equity_val - self.initial_equity - self._external_capital_flow(), 4
            ),
            "shares_yes": round(pos.shares_yes, 2),
            "shares_no": round(pos.shares_no, 2),
            "net_exposure": round(pos.net_exposure, 2),
            "complete_sets": round(pos.complete_sets, 2),
            "avg_cost_yes": round(pos.avg_cost_yes, 4),
            "avg_cost_no": round(pos.avg_cost_no, 4),
            "active_quotes": list(self.active_quotes.values()),
            "fills_count": len(self.fills_history),
            "recent_fills": [f.to_dict() for f in self.fills_history[-5:]],
            "total_merges": self.total_merges,
            "total_splits": self.total_splits,
            "total_rewards": round(
                (
                    self.total_rewards_credited
                    if self.dry_run
                    else float(getattr(self, "actual_rewards_usd", 0.0) or 0.0)
                )
                + float(getattr(self, "rebates_credited_usd", 0.0)),
                4,
            ),
            "theoretical_rewards_usd": round(self.total_rewards_credited, 4),
            "modelled_rewards": round(self.total_rewards_credited, 4),
            "actual_rewards": round(self.actual_rewards_usd, 4),
            "actual_rewards_usd": round(self.actual_rewards_usd, 4),
            "actual_rebates_usd": round(self.actual_rebates_usd, 4),
            # This session's own rebate credits (already inside realized PnL).
            "rebates_credited_usd": round(
                float(getattr(self, "rebates_credited_usd", 0.0)), 4
            ),
            "actual_daily_rewards_usd": round(self.actual_daily_rewards_usd, 4),
            "actual_market_reward_usd": round(float(getattr(self, "actual_market_reward_usd", 0.0)), 4),
            "actual_market_rewards_by_condition": dict(getattr(self, "actual_market_rewards_by_condition", {})),
            "actual_total_payout_usd": round(self.actual_rewards_usd + self.actual_rebates_usd, 4),
            "reward_source": self.reward_source,
            "verified_scoring_orders": dict(self.verified_scoring_orders),
            "total_volume_usd": round(self.total_volume_traded_usd, 2),
            "fees_paid": round(self.fees_paid_usd, 6),
            "epoch_index": self.epoch_index,
            "projected_daily_usd": float(
                self._last_reward_epoch.get("projected_daily_usd", 0.0) or 0.0
            ),
            "accrued_daily_usd": float(
                self._last_reward_epoch.get("accrued_daily_usd", 0.0) or 0.0
            ),
            # Accrued-since-reset scaled to a day over the measured window; the
            # instantaneous epoch sample above is 0.0 whenever this epoch's
            # resting size happened to be below the reward minimum.
            "accrued_pace_usd": float(
                self._last_reward_epoch.get("accrued_pace_usd", 0.0) or 0.0
            ),
            "latest_deskew": asdict(self.latest_deskew_decision) if self.latest_deskew_decision else None,
            "reserve_cash_usd": round(cash_val, 2),
            "reserve_ratio_pct": round(reserve_ratio_pct, 1),
            "resting_queue_value_usd": round(v_queue_total, 4),
            "daily_yield_usd": round(daily_yield, 2),
            "nominal_apr_pct": round(nominal_apr, 1),
            "compounding_apr_pct": round(compounding_apr, 1),
            "migration_count": len(self.migration_history),
            "trading_enabled": self.trading_enabled,
            "market_closed": self.market_closed,
            "halt_reason": self.halt_reason,
            "book_stale": book_stale,
            "order_version": self._order_version_safe(),
            "tick_size": self.tick_size,
        }
