"""Ground-truth reward synchronization and modelled reward handling."""

from __future__ import annotations

import sqlite3
import time
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.venue.clob import ClobAPIError

logger = get_logger("real_money_engine")
REWARD_SYNC_INTERVAL_S = 60.0


class RewardMixin:
    """Venue reward telemetry and modelled reward credit."""

    def sync_rewards(
        self,
        force: bool = False,
        *,
        total_data: dict[str, Any] | None = None,
        daily_data: dict[str, Any] | None = None,
    ) -> None:
        """Synchronize ground-truth reward telemetry (throttled to once per 60 s)."""
        now = time.time()
        if not force and (now - self._last_reward_sync) < REWARD_SYNC_INTERVAL_S:
            return
        self._last_reward_sync = now
        try:
            rew_data = (
                total_data
                if total_data is not None
                else self.clob_client.get_total_rewards()
            )
            if rew_data:
                self.actual_rewards_usd = float(rew_data.get("reward_income_usd", 0.0) or 0.0)
                venue_rebates = float(rew_data.get("maker_rebates_usd", 0.0) or 0.0)
                modelled_rebates = float(self.actual_rebates_usd)
                if abs(venue_rebates - modelled_rebates) > 1e-9:
                    # Cash already carries the per-fill modelled credits. This
                    # line is the evidence needed to calibrate that model
                    # against the venue's own total; it must not silently
                    # overwrite the two figures as if they were the same.
                    logger.info(
                        f"Rebate reconciliation: venue ${venue_rebates:.4f} vs "
                        f"modelled ${modelled_rebates:.4f} "
                        f"(delta ${venue_rebates - modelled_rebates:+.4f}); "
                        "cash carries the modelled credit"
                    )
                self.actual_rebates_usd = venue_rebates
                self.reward_source = str(rew_data.get("source", self.reward_source))

            daily_data = (
                daily_data
                if daily_data is not None
                else self.clob_client.get_daily_rewards()
            )
            if daily_data:
                source = str(daily_data.get("source", "") or "")
                if source and source != "unavailable":
                    self.reward_source = source
                self.actual_daily_rewards_usd = float(
                    daily_data.get("daily_combined_usd", 0.0) or 0.0
                )
                breakdown_map: dict[str, float] = {}
                for row in daily_data.get("market_breakdown") or []:
                    if not isinstance(row, dict):
                        continue
                    cid = row.get("condition_id") or row.get("asset_address")
                    usd = row.get("earned_usd")
                    if usd is None:
                        usd = row.get("earnings_usd")
                    if cid and usd is not None:
                        try:
                            breakdown_map[str(cid)] = breakdown_map.get(str(cid), 0.0) + float(usd)
                        except (TypeError, ValueError):
                            pass
                if breakdown_map:
                    self.actual_market_rewards_by_condition = breakdown_map
                    self.actual_market_reward_usd = float(
                        breakdown_map.get(self.condition_id, 0.0)
                    )
                # A settled payout is money received whether the venue is real
                # or simulated, so both persist it; a real venue reports the
                # day's distribution as ``market_breakdown`` and a simulated one
                # as ``settled_breakdown`` (today's accrual there is unpaid).
                if source not in ("", "unavailable"):
                    self._record_reward_payouts(daily_data, source)
                if source not in ("", "unavailable", "simulated"):
                    sess_id = getattr(self, "_active_reward_session_id", None)
                    if sess_id is not None and hasattr(self, "update_reward_market_session_accrued"):
                        self.update_reward_market_session_accrued(
                            sess_id,
                            accrued_reward_usd=self.actual_market_reward_usd,
                        )
                    prev = getattr(self, "_last_logged_daily_rewards_usd", None)
                    if self.actual_daily_rewards_usd > 0.0 and (
                        prev is None or abs(self.actual_daily_rewards_usd - prev) >= 0.0001
                    ):
                        self._last_logged_daily_rewards_usd = self.actual_daily_rewards_usd
                        logger.info(
                            f"Accrued rewards: market=${self.actual_market_reward_usd:.4f} | "
                            f"today=${self.actual_daily_rewards_usd:.4f} "
                            f"({len(breakdown_map)} market(s))"
                        )

            # Check scoring status for resting quotes
            for qid, qdata in list(self.active_quotes.items()):
                order_id = qdata.get("order_id")
                if order_id:
                    score_res = self.clob_client.get_order_scoring(order_id)
                    is_scoring = bool(score_res.get("scoring", False))
                    qdata["scoring"] = is_scoring
                    self.verified_scoring_orders[order_id] = is_scoring
        except (ClobAPIError, sqlite3.Error, KeyError, TypeError, ValueError, OSError) as e:
            logger.debug(f"Failed to sync ground-truth rewards: {e}")

    def _record_reward_payouts(self, daily_data: dict[str, Any], source: str) -> None:
        """Persist the per-market reward payouts the venue actually paid.

        Two venue shapes carry the same money:

        - ``settled_breakdown``: ``[{date, condition_id, earned_usd}]`` for days
          already paid (the simulated venue). A day's pending accrual is not
          money and never appears here.
        - ``market_breakdown`` plus ``date``: one day's per-market distribution
          as the real CLOB reports it. The simulated venue's
          ``market_breakdown`` is *today's unpaid accrual*, so it is recorded
          only for a real source.

        Rows are idempotent on ``(date, condition_id, source)`` and a zero or
        unparsable row writes nothing.
        """
        observed_ts = time.time()
        settled = daily_data.get("settled_breakdown")
        if isinstance(settled, list):
            for row in settled:
                if not isinstance(row, dict):
                    continue
                self._insert_reward_payout_row(
                    date=str(row.get("date") or ""),
                    condition_id=row.get("condition_id"),
                    usd=row.get("earned_usd", row.get("usd")),
                    source=source,
                    observed_ts=observed_ts,
                )
            return
        if source == "simulated":
            return
        breakdown = daily_data.get("market_breakdown")
        if not isinstance(breakdown, list):
            return
        date = str(daily_data.get("date") or time.strftime("%Y-%m-%d", time.gmtime()))
        for row in breakdown:
            if not isinstance(row, dict):
                continue
            self._insert_reward_payout_row(
                date=date,
                condition_id=row.get("condition_id") or row.get("asset_address"),
                usd=(
                    row.get("earned_usd")
                    if row.get("earned_usd") is not None
                    else row.get("earnings_usd")
                ),
                source=source,
                observed_ts=observed_ts,
            )

    def _insert_reward_payout_row(
        self,
        *,
        date: str,
        condition_id: Any,
        usd: Any,
        source: str,
        observed_ts: float,
    ) -> None:
        """Write one payout row when the venue supplied a real (non-zero) one."""
        if not date or not condition_id or usd is None:
            return
        try:
            usd_value = float(usd)
        except (TypeError, ValueError):
            return
        if usd_value <= 0.0:
            return
        self._insert_reward_payout(
            date=date,
            condition_id=str(condition_id),
            usd=usd_value,
            source=source,
            observed_ts=observed_ts,
        )

    def credit_reward(self, amount: float, condition_id: str, note: str = "") -> None:
        """Credit modelled rewards to simulated cash only.

        In live mode the modelled epoch payout is telemetry: crediting it would
        mask trading losses in the daily-loss and drawdown breakers.

        A reward payout is capital, not trading PnL, so the simulated credit is
        also booked as an external flow: equity is
        ``anchor + external flows + realized + unrealized``, and leaving the
        credit out of it published an equity short by every reward dollar the
        cash balance already held.
        """
        amt = float(amount)
        simulated = bool(getattr(getattr(self, "clob_client", None), "is_simulated", False))
        if self.dry_run or simulated:
            self.cash += amt
            self.external_flows_usd += amt
            # Paper is the only mode where this process is the source of the
            # reward number: persist the row so the ledger carries the day.
            self._insert_reward_payout_row(
                date=time.strftime("%Y-%m-%d", time.gmtime()),
                condition_id=condition_id,
                usd=amt,
                source="simulated",
                observed_ts=time.time(),
            )
            return
        logger.info(
            f"[REWARD TELEMETRY] Modelled reward ${amt:.6f} for {condition_id[:12]} "
            f"recorded only, not credited to live cash ({note})"
        )
