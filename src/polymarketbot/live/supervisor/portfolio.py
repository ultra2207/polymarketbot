"""Multi-market portfolio coordination, shared collateral accounting and KKT planning."""

from __future__ import annotations

import inspect
import json
import math
import os
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import requests

from polymarketbot.fees import FeeScheduleUnreadable, schedule_for_market
from polymarketbot.gamma import GammaClient
from polymarketbot.live.runner_market import (
    _coerce_float,
    resolve_candidate_market_details,
)
from polymarketbot.live.store import get_cached_catalyst_analyses_bulk
from polymarketbot.live.supervisor import sizing as _sizing_mod
from polymarketbot.live.supervisor.helpers import _close_engine_quietly
from polymarketbot.live.supervisor.kkt_cache import create_pooled_http_session
from polymarketbot.live.supervisor.sizing import (
    SMALL_OVERAGE_TOLERANCE_USD,
    fit_pair_to_budget,
    matched_pair_quote_size,
)
from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.accrual import REWARD_ELIGIBILITY_SECONDS
from polymarketbot.strategy.reward.allocator import LiquidityRewardsAllocator
from polymarketbot.strategy.reward.catalyst_researcher import evaluate_pre_event_exit
from polymarketbot import profiling as _profiling
from polymarketbot.strategy.reward.scanner import find_optimal_lp_markets
from polymarketbot.strategy.reward.switching import (
    calculate_switching_cost,
    evaluate_switching_hurdle,
    solve_switching_hurdle_inputs,
)
from polymarketbot.strategy.sizing import resolve_min_k_ticks

if TYPE_CHECKING:
    from polymarketbot.live.supervisor.context import RunContext

log = get_logger("real_money_trader")


@dataclass
class MarketSlot:
    """One active market inside the multi-market live portfolio."""

    market: dict[str, Any]
    engine: Any
    allocated_capital_usd: float
    quote_sz: float
    spread_off: float
    spread_policy: dict[str, Any] | None = None
    comp_score: float | None = None
    market_session_id: int | None = None
    market_halt_done: bool = False
    quotes_cancelled: bool = False
    redeem_done: bool = False
    redeem_skip_warned: bool = False
    draining: bool = False
    drain_reason: str = ""
    pnl_baseline: float = 0.0
    last_market_check: float = 0.0
    last_redeem_attempt: float = 0.0

    @property
    def condition_id(self) -> str:
        return str(self.market.get("condition_id", "") or "")


@dataclass
class PortfolioCoordinator:
    """Shared CLOB wallet, budget ceiling and telemetry coordinator across slots."""

    budget_cap_usd: float
    total_wallet_usd: float
    venue_free_cash: float
    dry_run: bool = False
    effective_portfolio_cap: float = 0.0
    locked_already_in_balance: bool | None = None
    initial_equity_usd: float | None = None
    slots: list[MarketSlot] = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.effective_portfolio_cap <= 0.0:
            self.effective_portfolio_cap = float(self.budget_cap_usd)

    def update_budget_ceiling(
        self, *, total_wallet_usd: float, budget_cap_usd: float
    ) -> None:
        """Update portfolio wallet, deployable budget ceiling, and PnL baselines."""
        with self._lock:
            self.total_wallet_usd = float(total_wallet_usd)
            self.budget_cap_usd = float(budget_cap_usd)
            self.effective_portfolio_cap = float(budget_cap_usd)
            for s in self.slots:
                eng = s.engine
                pnl_now = float(getattr(eng, "realized_pnl", 0.0) or 0.0) - float(
                    getattr(eng, "fees_paid_usd", 0.0) or 0.0
                )
                s.pnl_baseline = pnl_now
                eng._dynamic_budget_cap = float(s.allocated_capital_usd)
                eng._dynamic_pnl_baseline = pnl_now

    def attach_slot(self, slot: MarketSlot) -> None:
        """Register ``slot`` and bind its engine to shared wallet accounting."""
        with self._lock:
            existing = next(
                (s for s in self.slots if s.condition_id == slot.condition_id),
                None,
            )
            if existing is None:
                self.slots.append(slot)
            engine = slot.engine
            engine._portfolio_coordinator = self
            if self.locked_already_in_balance is not None:
                engine._locked_already_in_balance = self.locked_already_in_balance
            total_slot_caps = sum(float(s.allocated_capital_usd) for s in self.slots)
            self.effective_portfolio_cap = max(
                float(self.budget_cap_usd),
                min(float(self.total_wallet_usd), round(total_slot_caps, 2)),
            )
            # RealMoneyTradingEngine.__init__ runs reconcile_startup() before the
            # slot is attached here, so its RiskManager transiently inherited the
            # whole CLOB wallet balance (e.g. $3000) as peak_equity_usd while
            # coordinator accounting caps the slot at its KKT slice ($272).
            # Re-anchor the slot's equity/peak baseline now that partitioned
            # accounting is active so the first quote tick never fires a false
            # 90% MAX_DRAWDOWN_LIMIT circuit breaker.
            slot_cash = (
                float(engine.get_cash())
                if callable(getattr(engine, "get_cash", None))
                else float(slot.allocated_capital_usd)
            )
            slot_equity = (
                float(engine.get_equity())
                if callable(getattr(engine, "get_equity", None))
                else float(slot.allocated_capital_usd)
            )
            engine.initial_equity = slot_equity
            rm = getattr(engine, "risk_manager", None)
            rm_state = getattr(rm, "portfolio_state", None) if rm is not None else None
            if rm_state is not None:
                rm_state.bankroll_usd = float(slot.allocated_capital_usd)
                rm_state.day_start_equity_usd = slot_equity
                rm_state.peak_equity_usd = slot_equity
                rm_state.current_equity_usd = slot_equity
                rm_state.current_cash_usd = slot_cash
                rm_state.cumulative_drawdown_usd = 0.0
                rm_state.cumulative_drawdown_pct = 0.0

    def detach_slot(self, condition_id: str) -> MarketSlot | None:
        """Remove ``condition_id`` from active slots and return it."""
        with self._lock:
            for idx, slot in enumerate(self.slots):
                if slot.condition_id == condition_id:
                    removed = self.slots.pop(idx)
                    removed.engine._portfolio_coordinator = None
                    return removed
        return None

    def slot_for_condition(self, condition_id: str) -> MarketSlot | None:
        with self._lock:
            for slot in self.slots:
                if slot.condition_id == condition_id:
                    return slot
        return None

    @staticmethod
    def _inventory_cost(engine: Any) -> float:
        shares_y = max(0.0, float(getattr(engine, "shares_yes", 0.0) or 0.0))
        shares_n = max(0.0, float(getattr(engine, "shares_no", 0.0) or 0.0))
        cost_y = float(getattr(engine, "avg_cost_yes", 0.0) or 0.0)
        cost_n = float(getattr(engine, "avg_cost_no", 0.0) or 0.0)
        return shares_y * cost_y + shares_n * cost_n

    def _current_venue_free_locked(self) -> float:
        if self.dry_run or self.locked_already_in_balance is True:
            total_locked = sum(
                float(s.engine._compute_locked_cash()) for s in self.slots
            )
            return max(0.0, float(self.venue_free_cash) - total_locked)
        return max(0.0, float(self.venue_free_cash))

    def available_cash_for_engine(self, engine: Any) -> float:
        """Return spendable cash for ``engine`` within its slice, cap and wallet."""
        with self._lock:
            slot = next((s for s in self.slots if s.engine is engine), None)
            if slot is None:
                return max(0.0, float(getattr(engine, "cash", 0.0) or 0.0))
            slot_locked = float(engine._compute_locked_cash())
            slot_inv_cost = self._inventory_cost(engine)
            net_pnl_since_base = (
                float(getattr(engine, "realized_pnl", 0.0) or 0.0)
                - float(getattr(engine, "fees_paid_usd", 0.0) or 0.0)
                - float(getattr(slot, "pnl_baseline", 0.0) or 0.0)
            )
            slot_remaining = max(
                0.0,
                float(slot.allocated_capital_usd)
                + net_pnl_since_base
                - slot_inv_cost
                - slot_locked,
            )
            total_committed = sum(
                float(s.engine._compute_locked_cash()) + self._inventory_cost(s.engine)
                for s in self.slots
            )
            portfolio_remaining = max(
                0.0, float(self.effective_portfolio_cap) - total_committed
            )
            venue_free = self._current_venue_free_locked()
            return max(0.0, min(slot_remaining, portfolio_remaining, venue_free))

    def on_buy_reserved(self, engine: Any, notional: float) -> None:
        if notional <= 0.0:
            return
        with self._lock:
            if self.dry_run or self.locked_already_in_balance is True:
                return
            self.venue_free_cash = max(0.0, float(self.venue_free_cash) - float(notional))

    def on_buy_released(self, engine: Any, notional: float) -> None:
        if notional <= 0.0:
            return
        with self._lock:
            if self.dry_run or self.locked_already_in_balance is True:
                return
            self.venue_free_cash = float(self.venue_free_cash) + float(notional)

    def on_locked_mode_calibrated(
        self, locked_in_balance: bool | None, expected_reserve: float
    ) -> None:
        with self._lock:
            if locked_in_balance is None:
                return
            self.locked_already_in_balance = bool(locked_in_balance)
            if locked_in_balance and expected_reserve > 0.0:
                self.venue_free_cash = float(self.venue_free_cash) + float(expected_reserve)
            for s in self.slots:
                s.engine._locked_already_in_balance = bool(locked_in_balance)

    def on_fill(
        self,
        engine: Any,
        side: str,
        size: float,
        price: float,
        fee: float,
        rebate: float,
    ) -> None:
        with self._lock:
            side_up = str(side).upper()
            notional = float(size) * float(price)
            delta = float(rebate) - float(fee)
            if side_up == "BUY":
                if self.dry_run or self.locked_already_in_balance is True:
                    delta -= notional
            elif side_up == "SELL":
                delta += notional
            self.venue_free_cash = max(0.0, float(self.venue_free_cash) + delta)

    def sync_venue_balance(self, clob_client: Any) -> float | None:
        """Read CLOB free collateral once and distribute across all slots."""
        if not self.dry_run:
            try:
                bal = clob_client.get_balance()
                avail = float(bal["available"])
            except Exception as exc:  # noqa: BLE001
                log.error(f"[PORTFOLIO] Failed to read CLOB balance ({exc}); keeping cached free cash.")
                avail = None
            if avail is not None:
                with self._lock:
                    self.venue_free_cash = avail
                    for s in self.slots:
                        s.engine.cash = avail
                return avail
        return self.venue_free_cash

    def sync_venue_rewards(self, clob_client: Any) -> None:
        """Read account-wide CLOB rewards once and fan out per-condition metrics."""
        if not self.slots:
            return
        try:
            total_data = clob_client.get_total_rewards()
        except Exception as exc:  # noqa: BLE001
            log.debug(f"[PORTFOLIO] Failed to read total rewards: {exc}")
            total_data = None
        try:
            daily_data = clob_client.get_daily_rewards()
        except Exception as exc:  # noqa: BLE001
            log.debug(f"[PORTFOLIO] Failed to read daily rewards: {exc}")
            daily_data = None
        for s in list(self.slots):
            try:
                s.engine.sync_rewards(
                    force=True,
                    total_data=total_data,
                    daily_data=daily_data,
                )
            except Exception as exc:  # noqa: BLE001
                log.debug(f"[PORTFOLIO] Reward sync failed for {s.condition_id[:12]}: {exc}")

    def get_portfolio_telemetry(self) -> dict[str, Any]:
        """Aggregate cash, locked notional, inventory, quotes, PnL and LR across slots."""
        with self._lock:
            slots = list(self.slots)
            if not slots:
                return {}
            free_cash = self._current_venue_free_locked()
            total_locked = 0.0
            total_inventory_val = 0.0
            total_realized = 0.0
            total_unrealized = 0.0
            total_shares_y = 0.0
            total_shares_n = 0.0
            total_fees = 0.0
            total_gas = 0.0
            total_merges = 0
            total_splits = 0
            total_volume = 0.0
            total_modelled_rewards = 0.0
            total_rew_mkt = 0.0
            total_daily_yield = 0.0
            total_expected_payout = 0.0
            all_quotes: list[dict[str, Any]] = []
            slot_rows: list[dict[str, Any]] = []
            actual_day_rew = 0.0
            actual_total_rew = 0.0
            actual_rebates = 0.0

            for s in slots:
                eng = s.engine
                t = eng.get_telemetry()
                locked_s = float(t.get("locked_cash") or 0.0)
                inv_s = float(t.get("market_value") or 0.0)
                total_locked += locked_s
                total_inventory_val += inv_s
                total_realized += float(t.get("realized_pnl") or 0.0)
                total_unrealized += float(t.get("unrealized_pnl") or 0.0)
                total_shares_y += float(t.get("shares_yes") or 0.0)
                total_shares_n += float(t.get("shares_no") or 0.0)
                total_fees += float(t.get("fees_paid") or 0.0)
                total_gas += float(t.get("total_gas_fees") or 0.0)
                total_merges += int(t.get("total_merges") or 0)
                total_splits += int(t.get("total_splits") or 0)
                total_volume += float(t.get("total_volume_usd") or 0.0)
                total_modelled_rewards += float(t.get("modelled_rewards") or 0.0)
                rew_s = float(t.get("actual_market_reward_usd") or 0.0)
                total_rew_mkt += rew_s
                total_daily_yield += float(t.get("daily_yield_usd") or 0.0)
                total_expected_payout += float(s.market.get("expected_payout_usd") or 0.0)
                actual_day_rew = max(actual_day_rew, float(t.get("actual_daily_rewards_usd") or 0.0))
                actual_total_rew = max(actual_total_rew, float(t.get("actual_rewards_usd") or 0.0))
                actual_rebates = max(actual_rebates, float(t.get("actual_rebates_usd") or 0.0))
                for q in t.get("active_quotes") or []:
                    if isinstance(q, dict):
                        all_quotes.append({**q, "condition_id": s.condition_id})
                slot_rows.append(
                    {
                        "condition_id": s.condition_id,
                        "question": s.market.get("question", s.condition_id),
                        "allocated_capital_usd": round(s.allocated_capital_usd, 2),
                        "quote_size": round(s.quote_sz, 1),
                        "spread_offset_cents": round(s.spread_off, 2),
                        "locked_cash": round(locked_s, 2),
                        "shares_yes": round(float(t.get("shares_yes") or 0.0), 2),
                        "shares_no": round(float(t.get("shares_no") or 0.0), 2),
                        "open_orders": len(t.get("active_quotes") or []),
                        "actual_market_reward_usd": round(rew_s, 4),
                        "daily_yield_usd": round(float(t.get("daily_yield_usd") or 0.0), 2),
                        "expected_payout_usd": s.market.get("expected_payout_usd"),
                        "pathway": ((t.get("latest_deskew") or {}).get("pathway") or "HOLD_STABLE"),
                        "draining": s.draining,
                    }
                )

            equity = free_cash + total_locked + total_inventory_val
            if self.initial_equity_usd is None:
                self.initial_equity_usd = equity
            primary_t = slots[0].engine.get_telemetry()
            return {
                **primary_t,
                "equity": round(equity, 2),
                "cash": round(free_cash, 2),
                "free_cash": round(free_cash, 2),
                "locked_cash": round(total_locked, 2),
                "initial_equity": round(self.initial_equity_usd, 2),
                "total_wallet_balance": round(equity, 2),
                "trading_bankroll": round(self.effective_portfolio_cap, 2),
                "market_value": round(total_inventory_val, 2),
                "realized_pnl": round(total_realized, 4),
                "unrealized_pnl": round(total_unrealized, 4),
                "total_pnl": round(equity - self.initial_equity_usd, 4),
                "shares_yes": round(total_shares_y, 2),
                "shares_no": round(total_shares_n, 2),
                "active_quotes": all_quotes,
                "total_merges": total_merges,
                "total_splits": total_splits,
                "total_gas_fees": round(total_gas, 4),
                "total_rewards": round(total_modelled_rewards, 4),
                "modelled_rewards": round(total_modelled_rewards, 4),
                "actual_rewards": round(actual_total_rew, 4),
                "actual_rewards_usd": round(actual_total_rew, 4),
                "actual_rebates_usd": round(actual_rebates, 4),
                "actual_daily_rewards_usd": round(actual_day_rew, 4),
                "actual_market_reward_usd": round(total_rew_mkt, 4),
                "fees_paid": round(total_fees, 6),
                "total_volume_usd": round(total_volume, 2),
                "daily_yield_usd": round(total_daily_yield, 2),
                "expected_payout_usd": round(total_expected_payout, 4),
                "markets": slot_rows,
                "active_markets_count": len(slots),
            }

    def flush_portfolio_ledger(self) -> None:
        """Write one unified portfolio snapshot row and JSON ledger across slots."""
        with self._lock:
            slots = list(self.slots)
            if not slots:
                return
            primary = slots[0].engine
            conn = getattr(primary, "_conn", None)
            t = self.get_portfolio_telemetry()
            if conn is not None:
                try:
                    conn.execute(
                        """
                        INSERT INTO portfolio_snapshots (
                            timestamp, cash, market_value, equity, unrealized_pnl, realized_pnl,
                            total_pnl, total_rewards, total_gas_fees, total_merges, total_splits, total_volume
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            time.time(),
                            float(t.get("cash") or 0.0),
                            float(t.get("market_value") or 0.0),
                            float(t.get("equity") or 0.0),
                            float(t.get("unrealized_pnl") or 0.0),
                            float(t.get("realized_pnl") or 0.0),
                            float(t.get("total_pnl") or 0.0),
                            float(t.get("modelled_rewards") or 0.0),
                            float(t.get("total_gas_fees") or 0.0),
                            int(t.get("total_merges") or 0),
                            int(t.get("total_splits") or 0),
                            float(t.get("total_volume_usd") or 0.0),
                        ),
                    )
                    conn.commit()
                except Exception as exc:  # noqa: BLE001
                    log.debug(f"[PORTFOLIO] Snapshot insert skipped: {exc}")
            ledger_path = getattr(primary, "ledger_path", None)
            if ledger_path is not None:
                payload = {
                    "updated_at": time.time(),
                    "mode": t.get("mode"),
                    "active_markets_count": len(slots),
                    "portfolio": t,
                    "markets": t.get("markets") or [],
                    "active_quotes": t.get("active_quotes") or [],
                }
                tmp_path = Path(f"{ledger_path}.tmp")
                try:
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        json.dump(payload, f, indent=2)
                    os.replace(tmp_path, ledger_path)
                except (OSError, TypeError, ValueError) as exc:
                    log.debug(f"[PORTFOLIO] JSON ledger write failed: {exc}")
                    if tmp_path.exists():
                        try:
                            tmp_path.unlink()
                        except OSError:
                            pass


def live_lp_scan_kwargs(
    bankroll_usd: float,
    *,
    limit_output: int | None = None,
) -> dict[str, Any]:
    """Canonical rewards-universe scan parameters without deterministic catalyst filters."""
    return {
        "bankroll_usd": float(bankroll_usd),
        "max_candidates": 3000,
        "limit_output": limit_output,
        "min_days_to_expiry": 0.0,
        "exclude_catalysts": False,
        "max_touch_spread_ratio": 2.0,
        "max_range_1h_cents": None,
        "max_dust_mid_shift_ratio": 1.0,
        "use_live_microstructure": True,
        "require_positive_net": True,
    }


def apply_candidate_metadata_to_market(
    market: dict[str, Any],
    cand: Mapping[str, Any] | None,
    *,
    expected_net_daily: float | None = None,
) -> None:
    """Copy scanner microstructure, fill-side EV, and explicit-event metadata onto ``market``."""
    if not cand:
        if expected_net_daily is not None:
            market["expected_payout_usd"] = float(expected_net_daily)
        return
    market.setdefault(
        "competing_score_override",
        cand.get("conservative_competing_score") or cand.get("competing_score"),
    )
    for key in (
        "range_1h_cents",
        "range_24h_cents",
        "native_daily_rate",
        "sponsored_daily_rate",
        "sponsored_share",
        "sponsors_count",
        "p_fill",
        "stay_fraction",
        "fill_yield_usd_per_usd_per_day",
        "fill_horizon_s",
        "fill_risk_daily",
        "fees_daily",
        "explicit_event_ts",
        "explicit_event_utc",
        "explicit_event_source",
    ):
        if cand.get(key) is not None or key in (
            "range_1h_cents",
            "range_24h_cents",
            "native_daily_rate",
            "sponsored_daily_rate",
            "sponsored_share",
            "sponsors_count",
        ):
            market[key] = cand.get(key)
    if expected_net_daily is not None:
        market["expected_payout_usd"] = float(expected_net_daily)
    market["auto_selected"] = True


def active_cooldown_cids(ctx: Any, now: float | None = None) -> set[str]:
    """Return active timed cooldown condition IDs and purge expired entries."""
    cooldowns = getattr(ctx, "condition_cooldowns", None)
    if not isinstance(cooldowns, dict) or not cooldowns:
        return set()
    ts = time.time() if now is None else float(now)
    expired = [cid for cid, entry in cooldowns.items() if ts >= float(entry.get("until_ts") or 0.0)]
    for cid in expired:
        entry = cooldowns.pop(cid)
        started = float(entry.get("started_ts") or 0.0)
        elapsed = max(0.0, ts - started) if started > 0.0 else 0.0
        log.info(
            f"[PORTFOLIO COOLDOWN] Expired for {cid[:12]} after {elapsed:.0f}s "
            f"(reason={entry.get('reason')}); re-eligible for KKT."
        )
    return set(cooldowns.keys())


def record_condition_cooldown(
    ctx: Any,
    *,
    condition_id: str,
    started_ts: float,
    until_ts: float,
    reason: str = "volatility_cooldown",
) -> None:
    """Record a timed cooldown window so KKT rotates capital away until ``until_ts``."""
    cid = str(condition_id or "")
    if not cid or until_ts <= started_ts:
        return
    cooldowns = getattr(ctx, "condition_cooldowns", None)
    if not isinstance(cooldowns, dict):
        cooldowns = {}
        try:
            ctx.condition_cooldowns = cooldowns
        except AttributeError:
            return
    cooldowns[cid] = {
        "started_ts": float(started_ts),
        "until_ts": float(until_ts),
        "reason": str(reason),
    }
    log.info(
        f"[PORTFOLIO COOLDOWN] {cid[:12]} cooldown started={started_ts:.0f} "
        f"until={until_ts:.0f} ({max(0.0, until_ts - started_ts):.0f}s) | reason={reason}"
    )


def extract_engine_cooldown_window(
    engine: Any, market: Mapping[str, Any] | None, now: float
) -> tuple[float, float]:
    """Read ``(started_ts, until_ts)`` for a slot engine's active volatility cooldown."""
    until_ts = float(getattr(engine, "_volatility_cooldown_until", 0.0) or 0.0)
    started_ts = float(getattr(engine, "_volatility_cooldown_started_ts", 0.0) or 0.0)
    rm = getattr(engine, "risk_manager", None)
    vm = getattr(rm, "volatility_monitor", None) if rm is not None else None
    if vm is not None and isinstance(market, Mapping):
        for tok in (market.get("token_yes", ""), market.get("token_no", "")):
            t_until = float(getattr(vm, "cooldowns", {}).get(tok, 0.0) or 0.0)
            if t_until > until_ts:
                until_ts = t_until
                started_ts = float(getattr(vm, "cooldown_started", {}).get(tok, started_ts) or started_ts)
    if until_ts <= now:
        default_dur = float(
            getattr(getattr(rm, "config", None), "cooldown_duration_seconds", 300.0) or 300.0
        )
        until_ts = now + default_dur
    if started_ts <= 0.0 or started_ts > now:
        started_ts = now
    return started_ts, until_ts


def _enrich_candidate_for_kkt(cand: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a scanner candidate into exact matched-pair KKT allocator inputs."""
    raw = cand.get("raw_market") or {}
    mid = _coerce_float(cand.get("real_mid", cand.get("mid_yes")))
    tick = _coerce_float(cand.get("tick_size"))
    max_spr = _coerce_float(cand.get("max_spread"))
    min_sz = _coerce_float(cand.get("min_size"))
    if (
        mid is None
        or not 0.0 < mid < 1.0
        or tick is None
        or tick <= 0.0
        or max_spr is None
        or max_spr <= 0.0
        or min_sz is None
        or min_sz <= 0.0
    ):
        return None
    k_ticks = cand.get("opt_k_ticks")
    if k_ticks is not None and int(k_ticks) >= 1:
        spread_offset_c = int(k_ticks) * tick * 100.0
    else:
        spread_offset_c = _coerce_float(cand.get("spread_offset_cents")) or (tick * 100.0)
    offset_dollars = spread_offset_c / 100.0
    yes_bid = round(max(tick, math.floor((mid - offset_dollars) / tick + 1e-9) * tick), 6)
    no_bid = round(max(tick, math.floor(((1.0 - mid) - offset_dollars) / tick + 1e-9) * tick), 6)
    pair_cost = min(1.0, max(tick * 2.0, yes_bid + no_bid))
    order_min = _coerce_float(cand.get("order_min_usd"))
    if order_min is None and isinstance(raw, dict):
        order_min = (
            GammaClient.min_order_size(raw)
            or _coerce_float(raw.get("minimum_order_size"))
            or _coerce_float(raw.get("order_min_size"))
        )
    enriched = dict(cand)
    cons_comp = _coerce_float(cand.get("conservative_competing_score") or cand.get("competing_score"))
    if cons_comp is not None:
        enriched["competing_score"] = cons_comp
    enriched["real_mid"] = mid
    enriched["spread_offset_cents"] = spread_offset_c
    enriched["capital_per_share"] = pair_cost
    enriched["score_per_usd"] = 1.0 / pair_cost
    if order_min is not None and order_min > 0.0:
        enriched["order_min_usd"] = order_min
    return enriched


def solve_portfolio_kkt(
    *,
    candidates: list[dict[str, Any]],
    budget_usd: float,
    skip_neg_risk: bool,
    excluded_conditions: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Run KKT water-filling across calm candidates and return funded plans."""
    excluded = excluded_conditions or set()
    enriched: list[dict[str, Any]] = []
    for c in candidates:
        cid = str(c.get("condition_id") or "")
        if not cid or cid in excluded:
            continue
        raw = c.get("raw_market") or {}
        if skip_neg_risk and bool(raw.get("neg_risk") if isinstance(raw, dict) else False):
            continue
        item = _enrich_candidate_for_kkt(c)
        if item is not None:
            enriched.append(item)
    if not enriched or budget_usd <= 0.0:
        return []
    allocator = LiquidityRewardsAllocator(reserve_pct=0.0)
    result = allocator.optimize_allocation_milp(
        enriched,
        bankroll_usd=float(budget_usd),
        floor_target=0.0,
        use_endogenous_reserve=False,
        enforce_aggregate_floor=False,
    )
    by_cid = {str(item.get("condition_id") or ""): item for item in enriched}
    plans: list[dict[str, Any]] = []
    for alloc in result.allocations:
        if alloc.allocated_capital <= 0.0:
            continue
        cand = by_cid.get(alloc.condition_id) or {}
        plans.append(
            {
                "condition_id": alloc.condition_id,
                "allocation": alloc,
                "candidate": cand,
                "allocated_capital_usd": float(alloc.allocated_capital),
                "expected_net_daily": float(alloc.expected_total_yield_usd_per_day),
            }
        )
    return plans


def build_engine_for_market(
    ctx: RunContext,
    *,
    market: dict[str, Any],
    allocated_capital_usd: float,
    quote_sz: float,
    spread_off: float,
    comp_score: float | None,
) -> Any:
    """Construct one market's engine seeded with its KKT-allocated capital cap."""
    payload = market.get("raw_market") or market
    try:
        fee_schedule = schedule_for_market(payload)
    except FeeScheduleUnreadable as exc:
        raise SystemExit(f"Refusing to trade {market.get('condition_id')}: {exc}") from exc
    engine_kwargs: dict[str, Any] = {
        "condition_id": market["condition_id"],
        "asset_id_yes": market["token_yes"],
        "asset_id_no": market["token_no"],
        "clob_client": ctx.clob_client,
        "ctf_client": ctx.ctf_client,
        "initial_cash": float(allocated_capital_usd),
        "total_wallet_balance": float(ctx.total_wallet),
        "budget_pct": float(ctx.budget_pct),
        "max_budget": ctx.max_budget,
        "quote_size": float(quote_sz),
        "spread_offset_cents": float(spread_off),
        "daily_reward_rate": float(market["daily_reward"]),
        "rewards_max_spread_cents": float(market["max_spread"]),
        "rewards_min_size": float(market["min_size"]),
        "auto_merge_threshold": ctx.args.auto_merge_threshold,
        "db_path": ctx.args.db_path,
        "ledger_path": ctx.args.ledger_path,
        "institutional_mode": not ctx.args.legacy_mode,
        "competing_score_override": comp_score,
        "tick_size": float(market["tick_size"]),
        "neg_risk": bool(market["neg_risk"]),
        "event_id": market.get("event_id"),
        "fee_rate_bps": int(market["fee_rate_bps"]),
        "min_order_usd": float(market["order_min_usd"]),
        "fee_schedule": fee_schedule,
        "days_to_resolution": float(market["days_to_resolution"]),
        "book_stale_seconds": ctx.args.max_feed_staleness,
        "dry_run": ctx.dry_run,
    }
    settlement_meta = market.get("settlement_meta")
    if settlement_meta is not None:
        try:
            sig = inspect.signature(ctx.deps.engine_cls)
            if "settlement_meta" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                engine_kwargs["settlement_meta"] = settlement_meta
        except (TypeError, ValueError):
            pass
    return ctx.deps.engine_cls(**engine_kwargs)


def size_market_for_allocation(
    ctx: RunContext,
    *,
    market: dict[str, Any],
    allocation_usd: float,
    remaining_wallet_slack_usd: float,
    http_session: requests.Session | None = None,
) -> tuple[float, float, float, dict[str, Any] | None, float | None] | None:
    """Measure spread offset and matched-pair size inside ``allocation_usd``.

    Returns ``(quote_sz, spread_off, effective_cap, spread_policy, comp_score)`` or ``None``.
    """
    mid = float(market["mid_price"])
    tick_usd = float(market["tick_size"])
    tick_c = float(market["tick_size_cents"])
    order_min = float(market.get("order_min_usd") or 0.0)
    min_sz = float(market["min_size"])
    comp_score = market.get("competing_score_override")
    spread_policy = market.get("live_spread_policy")
    measured_inputs: dict[str, float] | None = None

    if ctx.args.spread_offset is not None:
        spread_off = float(ctx.args.spread_offset)
    else:
        measured_inputs = _sizing_mod.measure_spread_inputs(
            condition_id=market["condition_id"],
            token_yes=market["token_yes"],
            token_no=market.get("token_no"),
            mid_price=mid,
            max_spread_cents=float(market["max_spread"]),
            tick_size_cents=tick_c,
            competing_score=comp_score,
            capital_usd=float(allocation_usd),
            http_session=http_session,
        )
        if measured_inputs is None:
            return None
        comp_score = float(measured_inputs["competing_score"])

    raw_size = ctx.deps.derive_quote_size(
        initial_cash=float(allocation_usd),
        mid_price=mid,
        min_size=min_sz,
        order_min_usd=order_min,
    )
    if raw_size <= 0.0:
        # ``derive_quote_size`` checks order_min_usd against $1.00 mid sum whereas
        # KKT activation lots and matched-pair quotes rest on two-sided bids
        # (yes_bid + no_bid < $1.00). Fall back to ``min_sz`` and let
        # ``matched_pair_quote_size`` + ``fit_pair_to_budget`` be authoritative.
        if min_sz > 0.0 and float(allocation_usd) + max(0.0, float(remaining_wallet_slack_usd)) > 0.0:
            raw_size = float(min_sz)
        else:
            return None

    if ctx.args.spread_offset is None:
        assert measured_inputs is not None
        spread_off, spread_policy = ctx.deps.optimize_spread_offset(
            max_spread_cents=float(market["max_spread"]),
            tick_size_cents=tick_c,
            daily_reward_pool=float(market["daily_reward"]),
            quote_size=raw_size,
            min_k_ticks=resolve_min_k_ticks(
                max_spread_cents=float(market["max_spread"]),
                tick_size_cents=tick_c,
                range_1h_cents=market.get("range_1h_cents"),
                range_24h_cents=market.get("range_24h_cents"),
            ),
            **measured_inputs,
        )

    pair_size, pair_cost = matched_pair_quote_size(
        configured_size=raw_size,
        mid_price=mid,
        spread_offset_cents=spread_off,
        tick_size=tick_usd,
        min_order_usd=order_min,
    )
    min_floor_size, _ = matched_pair_quote_size(
        configured_size=max(1.0, min_sz),
        mid_price=mid,
        spread_offset_cents=spread_off,
        tick_size=tick_usd,
        min_order_usd=order_min,
    )
    max_wallet_for_slot = float(allocation_usd) + max(0.0, float(remaining_wallet_slack_usd))
    pair_size, pair_cost, effective_cap = fit_pair_to_budget(
        pair_size=pair_size,
        pair_cost=pair_cost,
        budget_usd=float(allocation_usd),
        total_wallet_usd=max_wallet_for_slot,
        min_floor_size=min_floor_size,
        allow_resize=True,
    )
    if pair_cost > effective_cap + 1e-9:
        return None
    # Guard minimum-size slices against 1-2 tick spread tightening (e.g. $0.97 -> $0.99 pair)
    # when remaining wallet slack can fund the non-crossing pair headroom.
    if min_sz > 0.0 and abs(pair_size - min_floor_size) <= 1e-6:
        headroom_cap = round(min_floor_size * max(pair_cost / max(pair_size, 1e-9), 1.0 - max(tick_usd, 0.01)), 2)
        if headroom_cap > effective_cap and max_wallet_for_slot + 1e-9 >= headroom_cap:
            effective_cap = headroom_cap
    return pair_size, spread_off, effective_cap, spread_policy, (
        None if comp_score is None else float(comp_score)
    )


def plan_live_portfolio(
    ctx: RunContext,
    *,
    find_markets: Any = None,
) -> list[dict[str, Any]]:
    """Discover candidates, solve global KKT water-filling and size viable slots.

    Evaluates the full screened EV-positive universe (no candidate truncation,
    no deterministic catalyst pre-filter) while honoring AI-verified pre-event
    exit windows and active timed cooldowns, and iteratively re-solves KKT when
    slices are rejected so capital is deployed optimally on tick 0.
    """
    scanner = find_markets or find_optimal_lp_markets
    creds = getattr(ctx.clob_client, "credentials", None)
    relayer_ok = bool(
        getattr(creds, "signature_type", 0) != 0 and getattr(creds, "relayer_api_key", "")
    )
    skip_neg_risk = (not ctx.dry_run) and (not relayer_ok)
    now = time.time()

    scan_kwargs = live_lp_scan_kwargs(ctx.trading_bankroll, limit_output=None)
    try:
        sig = inspect.signature(scanner)
        if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            scan_kwargs = {k: v for k, v in scan_kwargs.items() if k in sig.parameters}
    except (TypeError, ValueError):
        pass
    candidates = _profiling.timed("plan_portfolio/scan", lambda: scanner(**scan_kwargs) or [])
    ctx._prefetched_scan_candidates = list(candidates)

    cat_db = (
        getattr(ctx, "catalyst_db_path", None)
        or getattr(getattr(ctx, "args", None), "db_path", None)
    )
    all_cids = [str(c.get("condition_id") or "") for c in candidates if c.get("condition_id")]
    cat_map = (
        _profiling.timed(
            "plan_portfolio/catalyst_cache",
            lambda: get_cached_catalyst_analyses_bulk(str(cat_db), all_cids, now=now),
        )
        if (cat_db and all_cids)
        else {}
    )
    startup_pool: list[dict[str, Any]] = []
    for c in candidates:
        cid = str(c.get("condition_id") or "")
        if cid and evaluate_pre_event_exit(cat_map.get(cid), now_ts=now) is not None:
            continue
        startup_pool.append(c)

    cooldown_cids = active_cooldown_cids(ctx, now)
    base_excluded = set(getattr(ctx, "switch_excluded_conditions", set())) | cooldown_cids
    unviable_cids: set[str] = set()
    accepted_by_cid: dict[str, dict[str, Any]] = {}
    cand_by_cid = {
        str(c.get("condition_id") or ""): c
        for c in startup_pool
        if c.get("condition_id")
    }
    # Portfolio-wide `< $0.50` slack budget above ctx.trading_bankroll, never per market.
    wallet_headroom = max(0.0, float(ctx.total_wallet) - float(ctx.trading_bankroll))
    slack_remaining = min(wallet_headroom, SMALL_OVERAGE_TOLERANCE_USD - 0.01)
    min_step = max(1.0, float(_sizing_mod._smallest_pair_unit_cost(ctx) or 1.0))

    session = create_pooled_http_session(64)
    shared_gamma = GammaClient()
    try:
        for _pass in range(6):
            committed = sum(float(s["allocated_capital_usd"]) for s in accepted_by_cid.values())
            remaining_budget = round(max(0.0, float(ctx.trading_bankroll) - committed), 2)
            if remaining_budget + 1e-6 < min_step and accepted_by_cid:
                break

            solve_pool: list[dict[str, Any]] = []
            for cid, slot_info in accepted_by_cid.items():
                orig_cand = dict(cand_by_cid.get(cid) or {})
                orig_cand["already_active"] = True
                orig_cand["existing_capital_usd"] = float(slot_info["allocated_capital_usd"])
                if slot_info.get("comp_score") is not None:
                    orig_cand["competing_score"] = float(slot_info["comp_score"])
                    orig_cand["conservative_competing_score"] = float(slot_info["comp_score"])
                solve_pool.append(orig_cand)
            for c in startup_pool:
                cid = str(c.get("condition_id") or "")
                if not cid or cid in accepted_by_cid or cid in unviable_cids:
                    continue
                solve_pool.append(c)

            plans = _profiling.timed(
                f"plan_portfolio/kkt_solve_pass{_pass}",
                lambda: solve_portfolio_kkt(
                    candidates=solve_pool,
                    budget_usd=remaining_budget,
                    skip_neg_risk=skip_neg_risk,
                    excluded_conditions=base_excluded | unviable_cids,
                ),
            )
            if not plans:
                break
            if not accepted_by_cid and len(plans) <= 1:
                return []

            progressed = False
            new_plans: list[dict[str, Any]] = []
            for plan in plans:
                cid = plan["condition_id"]
                existing = accepted_by_cid.get(cid)
                if existing is not None:
                    old_cap = float(existing["allocated_capital_usd"])
                    target_cap = round(old_cap + float(plan["allocated_capital_usd"]), 2)
                    sized = size_market_for_allocation(
                        ctx,
                        market=existing["market"],
                        allocation_usd=target_cap,
                        remaining_wallet_slack_usd=slack_remaining,
                        http_session=session,
                    )
                    if sized is None:
                        continue
                    quote_sz, spread_off, effective_cap, spread_policy, comp_score = sized
                    if effective_cap > old_cap + 1e-6:
                        slack_remaining = max(0.0, slack_remaining - max(0.0, effective_cap - target_cap))
                        existing["allocated_capital_usd"] = float(effective_cap)
                        existing["quote_sz"] = float(quote_sz)
                        existing["spread_off"] = float(spread_off)
                        existing["spread_policy"] = spread_policy
                        existing["comp_score"] = comp_score
                        existing["market"]["expected_payout_usd"] = float(
                            existing["market"].get("expected_payout_usd") or 0.0
                        ) + float(plan["expected_net_daily"])
                        progressed = True
                else:
                    new_plans.append(plan)

            def _resolve_and_size_new(plan_item: dict[str, Any]) -> tuple[str, str, Any]:
                cid_i = plan_item["condition_id"]
                cand_i = plan_item["candidate"]
                try:
                    market_i = resolve_candidate_market_details(
                        ctx.deps.resolve_market_details,
                        ctx.feed,
                        ctx.clob_client,
                        cid_i,
                        float(plan_item["allocated_capital_usd"]),
                        cand_i,
                        gamma=shared_gamma,
                    )
                except (SystemExit, ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                    return cid_i, "exclude_error", exc
                if (
                    market_i["neg_risk"]
                    and not ctx.dry_run
                    and not bool(getattr(ctx.ctf_client, "uses_relayer", False))
                ):
                    return cid_i, "exclude_neg_risk", None
                apply_candidate_metadata_to_market(
                    market_i,
                    cand_i,
                    expected_net_daily=float(plan_item["expected_net_daily"]),
                )
                sized_i = size_market_for_allocation(
                    ctx,
                    market=market_i,
                    allocation_usd=float(plan_item["allocated_capital_usd"]),
                    remaining_wallet_slack_usd=0.0,
                    http_session=session,
                )
                return cid_i, "ok" if sized_i is not None else "drop_size", (
                    market_i,
                    sized_i,
                    plan_item,
                )

            if new_plans:
                if not ctx.dry_run and len(new_plans) > 1:
                    try:
                        _profiling.timed(
                            f"plan_portfolio/gamma_prefetch_pass{_pass}",
                            lambda: shared_gamma.prefetch_markets(
                                [p["condition_id"] for p in new_plans]
                            ),
                        )
                    except Exception as exc:  # noqa: BLE001 - worker resolution falls back per-market
                        log.debug(f"[PORTFOLIO KKT] Batch Gamma prefetch skipped: {exc}")
                if len(new_plans) == 1:
                    batch_results = [_resolve_and_size_new(new_plans[0])]
                else:
                    with _profiling.phase(
                        f"plan_portfolio/resolve_and_size_pass{_pass}_n{len(new_plans)}"
                    ), ThreadPoolExecutor(
                        max_workers=min(12, len(new_plans)),
                        thread_name_prefix="kkt-resolve",
                    ) as pool:
                        batch_results = list(pool.map(_resolve_and_size_new, new_plans))

                for cid, status, payload in batch_results:
                    if status == "exclude_error":
                        log.warning(f"[PORTFOLIO KKT] Skipping {cid[:12]}: {payload}")
                        ctx.switch_excluded_conditions.add(cid)
                        unviable_cids.add(cid)
                        progressed = True
                        continue
                    if status == "exclude_neg_risk":
                        ctx.switch_excluded_conditions.add(cid)
                        unviable_cids.add(cid)
                        progressed = True
                        continue
                    market, sized, plan = payload
                    if sized is None and slack_remaining > 0.0:
                        sized = size_market_for_allocation(
                            ctx,
                            market=market,
                            allocation_usd=float(plan["allocated_capital_usd"]),
                            remaining_wallet_slack_usd=slack_remaining,
                            http_session=session,
                        )
                    if sized is None:
                        log.warning(
                            f"[PORTFOLIO KKT] {cid[:12]} cannot fit matched pair inside "
                            f"${plan['allocated_capital_usd']:.2f} allocation; dropping slice."
                        )
                        unviable_cids.add(cid)
                        progressed = True
                        continue
                    quote_sz, spread_off, effective_cap, spread_policy, comp_score = sized
                    slack_used = max(0.0, effective_cap - float(plan["allocated_capital_usd"]))
                    slack_remaining = max(0.0, slack_remaining - slack_used)
                    market["expected_payout_usd"] = plan["expected_net_daily"]
                    accepted_by_cid[cid] = {
                        "market": market,
                        "allocated_capital_usd": float(effective_cap),
                        "quote_sz": float(quote_sz),
                        "spread_off": float(spread_off),
                        "spread_policy": spread_policy,
                        "comp_score": comp_score,
                    }
                    progressed = True
            if not progressed:
                break
    finally:
        session.close()

    resolved_slots = list(accepted_by_cid.values())
    if len(resolved_slots) <= 1:
        return []

    from polymarketbot.live.supervisor.kkt_cache import ContinuousKktCache

    cache = getattr(ctx, "kkt_cache", None)
    if cache is None:
        cache = ContinuousKktCache()
        ctx.kkt_cache = cache
    enriched_pool: list[dict[str, Any]] = []
    for c in startup_pool:
        cid_c = str(c.get("condition_id") or "")
        if not cid_c or cid_c in (base_excluded | unviable_cids):
            continue
        item = _enrich_candidate_for_kkt(c)
        if item is not None:
            enriched_pool.append(item)
    seed_plans = [
        {
            "condition_id": str(s["market"]["condition_id"]),
            "allocated_capital_usd": float(s["allocated_capital_usd"]),
            "expected_net_daily": float(s["market"].get("expected_payout_usd") or 0.0),
            "candidate": cand_by_cid.get(str(s["market"]["condition_id"])) or {},
            "allocation": None,
        }
        for s in resolved_slots
    ]
    cache.update_from_solve(
        budget_usd=float(ctx.trading_bankroll),
        plans=seed_plans,
        enriched_candidates=enriched_pool,
        active_cids={p["condition_id"] for p in seed_plans},
        now=now,
    )

    log.info(
        f"[PORTFOLIO KKT] Allocating ${sum(s['allocated_capital_usd'] for s in resolved_slots):.2f} "
        f"across {len(resolved_slots)} markets (cap ${ctx.trading_bankroll:.2f}): "
        + ", ".join(
            f"{str(s['market'].get('question', ''))[:24]} (${s['allocated_capital_usd']:.2f}, "
            f"{s['quote_sz']:.0f}sh @ {s['spread_off']:.2f}c)"
            for s in resolved_slots
        )
    )
    return resolved_slots


async def close_extra_engines(ctx: RunContext) -> None:
    """Close secondary slot engines safely on abort."""
    for slot in getattr(ctx, "slots", [])[1:]:
        await _close_engine_quietly(slot.engine)


def _active_slot_candidate(
    slot: MarketSlot,
    *,
    as_incremental: bool = False,
    as_drawdown: bool = False,
) -> dict[str, Any] | None:
    """Build KKT allocator inputs from a live active ``MarketSlot``."""
    mkt = slot.market
    cid = slot.condition_id
    mid = _coerce_float(mkt.get("mid_price"))
    tick = _coerce_float(mkt.get("tick_size"))
    max_spr = _coerce_float(mkt.get("max_spread"))
    min_sz = _coerce_float(mkt.get("min_size"))
    daily_pool = _coerce_float(mkt.get("daily_reward"))
    comp = _coerce_float(
        slot.comp_score
        if slot.comp_score is not None
        else mkt.get("competing_score_override")
    )
    if (
        not cid
        or mid is None
        or not 0.0 < mid < 1.0
        or tick is None
        or tick <= 0.0
        or max_spr is None
        or max_spr <= 0.0
        or min_sz is None
        or min_sz <= 0.0
        or daily_pool is None
        or daily_pool <= 0.0
        or comp is None
        or comp <= 0.0
    ):
        return None
    cand: dict[str, Any] = {
        "condition_id": cid,
        "question": str(mkt.get("question") or cid),
        "daily_pool": float(daily_pool),
        "competing_score": float(comp),
        "real_mid": float(mid),
        "tick_size": float(tick),
        "max_spread": float(max_spr),
        "min_size": float(min_sz),
        "spread_offset_cents": float(slot.spread_off),
        "order_min_usd": _coerce_float(mkt.get("order_min_usd")) or 0.0,
        "raw_market": mkt.get("raw_market") or mkt,
    }
    for key in ("p_fill", "stay_fraction", "fill_yield_usd_per_usd_per_day"):
        if mkt.get(key) is not None:
            cand[key] = mkt[key]
    if as_incremental:
        cand["already_active"] = True
        cand["existing_capital_usd"] = float(slot.allocated_capital_usd)
    if as_drawdown:
        cand["max_capital_usd"] = float(slot.allocated_capital_usd)
    return cand


def sync_engine_capital_limits(
    eng: Any,
    *,
    allocated_cap_usd: float,
    total_wallet_usd: float,
    quote_size: float,
    spread_offset_cents: float | None = None,
    now: float | None = None,
) -> None:
    """Propagate updated dynamic budget & symmetric pair size into ``eng`` and risk limits."""
    ts = now if now is not None else time.time()
    pnl_now = float(getattr(eng, "realized_pnl", 0.0) or 0.0) - float(
        getattr(eng, "fees_paid_usd", 0.0) or 0.0
    )
    eng.total_wallet_balance = float(total_wallet_usd)
    eng._dynamic_budget_cap = float(allocated_cap_usd)
    eng._dynamic_pnl_baseline = pnl_now
    if spread_offset_cents is not None:
        eng.spread_offset_cents = float(spread_offset_cents)
    rm = getattr(eng, "risk_manager", None)
    cfg = getattr(rm, "config", None) if rm is not None else None
    if cfg is not None:
        cap = max(0.0, float(allocated_cap_usd))
        tick = max(0.01, float(getattr(eng, "tick_size", 0.01) or 0.01))
        cfg.total_bankroll_usd = cap
        cfg.max_quote_size_shares = max(float(quote_size), float(getattr(cfg, "max_quote_size_shares", 0.0) or 0.0))
        cfg.max_position_cost_per_market = cap
        cfg.max_portfolio_inventory_usd = cap
        cfg.max_event_inventory_usd = cap
        cfg.max_event_position_cost_usd = cap
        cfg.max_position_shares_per_token = max(float(quote_size), round(cap / tick, 1))
        if getattr(eng, "_portfolio_coordinator", None) is not None:
            dd_pct = float(getattr(cfg, "max_drawdown_pct", 0.10) or 0.10)
            dl_pct = float(getattr(cfg, "daily_loss_limit_pct", 0.05) or 0.05)
            if cap > 0.0:
                cfg.max_drawdown_usd = round(cap * dd_pct, 2)
                cfg.daily_loss_limit_usd = round(cap * dl_pct, 2)
    if hasattr(eng, "update_quote_size"):
        try:
            eng.update_quote_size(quote_size, timestamp=ts, force=True)
        except TypeError:
            eng.update_quote_size(quote_size, timestamp=ts)
    else:
        eng.quote_size = float(quote_size)


def apply_slot_capital_allocation(
    ctx: RunContext,
    slot: MarketSlot,
    target_cap_usd: float,
    *,
    remaining_wallet_slack_usd: float = 0.0,
    now: float | None = None,
) -> bool:
    """Resize ``slot`` cleanly (two-sided YES+NO shares) to fit ``target_cap_usd``."""
    ts = now if now is not None else time.time()
    sized = size_market_for_allocation(
        ctx,
        market=slot.market,
        allocation_usd=float(target_cap_usd),
        remaining_wallet_slack_usd=remaining_wallet_slack_usd,
        http_session=getattr(ctx, "l2_session", None),
    )
    if sized is None:
        slot.draining = True
        slot.drain_reason = "budget_drawdown"
        if hasattr(slot.engine, "halt_trading"):
            slot.engine.halt_trading("budget drawdown", cancel=False)
        log.info(
            f"[PORTFOLIO BUDGET] {slot.condition_id[:12]} below min pair size at "
            f"${target_cap_usd:.2f}; draining two-sidedly."
        )
        return False

    quote_sz, spread_off, effective_cap, spread_policy, comp_score = sized
    old_cap = float(slot.allocated_capital_usd)
    old_sz = float(slot.quote_sz)
    slot.allocated_capital_usd = float(effective_cap)
    slot.quote_sz = float(quote_sz)
    slot.spread_off = float(spread_off)
    slot.spread_policy = spread_policy
    slot.comp_score = comp_score
    slot.market["quote_size"] = float(quote_sz)
    slot.market["spread_offset_cents"] = float(spread_off)

    eng = slot.engine
    slot.pnl_baseline = float(getattr(eng, "realized_pnl", 0.0) or 0.0) - float(
        getattr(eng, "fees_paid_usd", 0.0) or 0.0
    )
    rm = getattr(eng, "risk_manager", None)
    rm_state = getattr(rm, "portfolio_state", None) if rm is not None else None
    if rm_state is not None:
        # Capital reallocation changes slot budget headroom, not trading PnL.
        # Update _dynamic_budget_cap before re-reading equity so an upsize
        # cannot open an artificial gap against day_start_equity_usd.
        prior_daily_pnl = float(rm_state.current_equity_usd) - float(rm_state.day_start_equity_usd)
        prior_dd = max(0.0, float(rm_state.peak_equity_usd) - float(rm_state.current_equity_usd))
        eng._dynamic_budget_cap = float(effective_cap)
        eng_eq = (
            float(eng.get_equity())
            if callable(getattr(eng, "get_equity", None))
            else float(effective_cap)
        )
        rm_state.bankroll_usd = float(effective_cap)
        rm_state.peak_equity_usd = max(eng_eq, eng_eq + prior_dd)
        rm_state.day_start_equity_usd = max(0.0, eng_eq - prior_daily_pnl)
        rm_state.current_equity_usd = eng_eq
    sync_engine_capital_limits(
        eng,
        allocated_cap_usd=float(effective_cap),
        total_wallet_usd=float(ctx.total_wallet),
        quote_size=float(quote_sz),
        spread_offset_cents=float(spread_off),
        now=ts,
    )
    log.info(
        f"[PORTFOLIO BUDGET] Resized {slot.condition_id[:12]} "
        f"${old_cap:.2f} -> ${effective_cap:.2f} ({old_sz:.0f} -> {quote_sz:.0f}sh two-sided)."
    )
    return True


def rebalance_active_portfolio(
    ctx: RunContext,
    *,
    new_candidates: list[dict[str, Any]],
    skip_neg_risk: bool,
    now: float,
) -> list[dict[str, Any]]:
    """Re-optimize active slots + new candidates under ``ctx.trading_bankroll``.

    Handles both directions of dynamic percentage budgeting:
    - **Drawdown** (committed > target): solves KKT/MILP over active slots under
      ``budget_usd=target_budget`` bounded by ``old_cap``, cutting two-sidedly
      where expected profit falls the least (or draining unviable weak slots).
    - **Growth** (committed < target): solves incremental additions on active
      slots (zero new fixed activation lot) jointly against new candidates
      (subject to their full ``activation_lot_capital``), returning any new
      market plans that still win capital.
    """
    active_slots = [
        s
        for s in (getattr(ctx, "slots", None) or [])
        if not s.draining and not s.market_halt_done
    ]
    target_budget = float(ctx.trading_bankroll)
    if target_budget <= 0.0:
        return []
    committed_cap = sum(float(s.allocated_capital_usd) for s in active_slots)
    active_by_cid = {s.condition_id: s for s in active_slots}
    excluded = set(getattr(ctx, "switch_excluded_conditions", set())) | active_cooldown_cids(
        ctx, now
    )

    if committed_cap > target_budget + 1e-6 and active_slots:
        active_cands = [
            cand
            for s in active_slots
            if (cand := _active_slot_candidate(s, as_drawdown=True)) is not None
        ]
        if not active_cands:
            return []
        plans = solve_portfolio_kkt(
            candidates=active_cands,
            budget_usd=target_budget,
            skip_neg_risk=False,
        )
        plan_by_cid = {p["condition_id"]: p for p in plans}
        for slot in active_slots:
            plan = plan_by_cid.get(slot.condition_id)
            if plan is None:
                slot.draining = True
                slot.drain_reason = "budget_drawdown"
                if hasattr(slot.engine, "halt_trading"):
                    slot.engine.halt_trading("budget drawdown", cancel=False)
                log.info(
                    f"[PORTFOLIO BUDGET] Dropping lowest-yield slot {slot.condition_id[:12]} "
                    f"under ${target_budget:.2f} budget cap."
                )
            elif plan["allocated_capital_usd"] + 1e-6 < float(slot.allocated_capital_usd):
                apply_slot_capital_allocation(
                    ctx,
                    slot,
                    float(plan["allocated_capital_usd"]),
                    now=now,
                )
        return []

    free_cap = round(max(0.0, target_budget - committed_cap), 2)
    min_pair_step = _sizing_mod._smallest_pair_unit_cost(ctx)
    if free_cap + 1e-9 < min_pair_step:
        return []

    joint_cands: list[dict[str, Any]] = [
        cand
        for s in active_slots
        if (cand := _active_slot_candidate(s, as_incremental=True)) is not None
    ]
    for cand in new_candidates or []:
        cid = str(cand.get("condition_id") or "")
        if not cid or cid in excluded or cid in active_by_cid:
            continue
        joint_cands.append(cand)
    if not joint_cands:
        return []

    plans = solve_portfolio_kkt(
        candidates=joint_cands,
        budget_usd=free_cap,
        skip_neg_risk=skip_neg_risk,
    )
    new_slot_plans: list[dict[str, Any]] = []
    for plan in plans:
        cid = plan["condition_id"]
        slot = active_by_cid.get(cid)
        if slot is not None:
            new_cap = float(slot.allocated_capital_usd) + float(plan["allocated_capital_usd"])
            apply_slot_capital_allocation(ctx, slot, new_cap, now=now)
        else:
            new_slot_plans.append(plan)
    return new_slot_plans


def _slot_live_daily_yield(
    slot: MarketSlot,
    scan_by_cid: dict[str, dict[str, Any]],
) -> float | None:
    """Measure live expected daily yield (USD/day) on ``slot`` using refreshed D."""
    cap = float(slot.allocated_capital_usd)
    if cap <= 0.0:
        return 0.0
    cand = _active_slot_candidate(slot)
    if cand is not None:
        fresh = scan_by_cid.get(slot.condition_id)
        if fresh is not None:
            for k in ("p_fill", "stay_fraction", "fill_yield_usd_per_usd_per_day"):
                if fresh.get(k) is not None:
                    cand[k] = fresh[k]
                    if isinstance(slot.market, dict):
                        slot.market[k] = fresh[k]
        plans = solve_portfolio_kkt(candidates=[cand], budget_usd=cap, skip_neg_risk=False)
        if plans:
            return float(plans[0]["expected_net_daily"])
    eng = getattr(slot, "engine", None)
    if eng is not None and callable(getattr(eng, "get_current_daily_yield", None)):
        try:
            val = _coerce_float(eng.get_current_daily_yield())
            if val is not None:
                return val
        except Exception:  # noqa: BLE001
            pass
    return None


def _measured_unquoted_seconds(slot: MarketSlot) -> float | None:
    """Measured round-trip cancel/replace downtime + venue 3.5s eligibility reset."""
    eng = getattr(slot, "engine", None)
    clob = getattr(eng, "clob_client", None) if eng is not None else None
    rtt_ms = _coerce_float(getattr(clob, "last_clob_rtt_ms", None))
    if rtt_ms is None or rtt_ms <= 0.0:
        return None
    return 2.0 * (rtt_ms / 1000.0) + float(REWARD_ELIGIBILITY_SECONDS)


def rotate_crowded_slots(
    ctx: RunContext,
    *,
    candidates: list[dict[str, Any]],
    skip_neg_risk: bool,
    now: float,
    friction_fn: Any = None,
) -> MarketSlot | None:
    """Drain the weakest crowded active slot when an uncrowded candidate clears switching cost.

    Compares each active non-draining slot's live refreshed expected daily yield
    (under current ``slot.comp_score``) against the highest-yielding non-active
    candidate funded at the same capital slice. Enforces exact measured crossing
    friction + CTF merge gas + unquoted interval hurdle via ``switching.py``;
    drains at most one slot per scan so capital transitions safely once flat.
    """
    active_slots = [
        s
        for s in (getattr(ctx, "slots", None) or [])
        if not s.draining and not s.market_halt_done and float(s.allocated_capital_usd) > 0.0
    ]
    if not active_slots or not candidates:
        return None

    active_cids = {s.condition_id for s in ctx.slots}
    excluded = set(getattr(ctx, "switch_excluded_conditions", set())) | active_cooldown_cids(
        ctx, now
    )
    scan_by_cid = {str(c.get("condition_id") or ""): c for c in candidates if c.get("condition_id")}
    pool_new = [
        c
        for c in candidates
        if str(c.get("condition_id") or "") not in (active_cids | excluded)
    ]
    if not pool_new:
        return None

    slot_yields: list[tuple[float, MarketSlot]] = []
    for slot in active_slots:
        y_slot = _slot_live_daily_yield(slot, scan_by_cid)
        if y_slot is not None:
            slot_yields.append((y_slot / max(float(slot.allocated_capital_usd), 1e-6), slot))
    if not slot_yields:
        return None
    slot_yields.sort(key=lambda item: item[0])

    measure_friction = friction_fn or _sizing_mod.measure_crossing_friction_pct
    for _roi, slot in slot_yields:
        cap = float(slot.allocated_capital_usd)
        y_now = _slot_live_daily_yield(slot, scan_by_cid)
        if y_now is None:
            continue
        best_plans = solve_portfolio_kkt(
            candidates=pool_new,
            budget_usd=cap,
            skip_neg_risk=skip_neg_risk,
        )
        if not best_plans:
            continue
        top = best_plans[0]
        top_cand = top["candidate"]
        top_cid = str(top["condition_id"])
        y_cand = float(top["expected_net_daily"])
        if y_cand <= y_now:
            continue

        eng = slot.engine
        pos = eng.get_position(slot.condition_id) if hasattr(eng, "get_position") else None
        is_flat = bool(pos is None or (abs(pos.shares_yes) <= 1e-6 and abs(pos.shares_no) <= 1e-6))
        merge_gas = 0.0 if is_flat else _coerce_float(getattr(eng, "gas_fee_merge", None))
        crossing_pct = measure_friction(
            condition_id=top_cid,
            token_yes=str(top_cand.get("yes_token") or ""),
            http_session=getattr(ctx, "l2_session", None),
        )
        switching_cost = calculate_switching_cost(
            unquote_gas_usd=0.0,
            merge_gas_usd=merge_gas,
            crossing_spread_friction_pct=crossing_pct,
            allocated_capital=cap,
        )
        if not math.isfinite(switching_cost):
            continue
        unquoted_s = _measured_unquoted_seconds(slot)
        cand_days = _coerce_float(top_cand.get("days_left") or top_cand.get("days_to_resolution"))
        slot_days = _coerce_float(slot.market.get("days_to_resolution") or slot.market.get("days_left"))
        horizon_days = (
            min(cand_days, slot_days)
            if (cand_days is not None and cand_days > 0.0 and slot_days is not None and slot_days > 0.0)
            else (cand_days if (cand_days is not None and cand_days > 0.0) else slot_days)
        )
        measured_horizon_h = (float(horizon_days) * 24.0) if (horizon_days is not None and horizon_days > 0.0) else None
        hurdle_pct, horizon_h, _rt = solve_switching_hurdle_inputs(
            switching_cost=switching_cost,
            capital_moved=cap,
            yield_now_daily=y_now,
            yield_candidate_daily=y_cand,
            holding_horizon_hours=measured_horizon_h,
            unquoted_seconds=unquoted_s,
        )
        if not math.isfinite(hurdle_pct) or not math.isfinite(horizon_h):
            continue
        should_rotate, hurdle_thr, reason = evaluate_switching_hurdle(
            y_net_current=y_now,
            y_net_candidate=y_cand,
            switching_cost=switching_cost,
            switch_hurdle_pct=hurdle_pct,
            horizon_hours=horizon_h,
            amortize_costs=True,
        )
        if should_rotate:
            slot.draining = True
            slot.drain_reason = "crowding_rotation"
            if hasattr(eng, "halt_trading"):
                eng.halt_trading("crowding rotation", cancel=False)
            ctx.budget_rebalance_needed = True
            log.info(
                f"[PORTFOLIO ROTATE] Crowding rotation: draining {slot.condition_id[:12]} "
                f"(${y_now:.2f}/d, D={float(slot.comp_score or 0.0):.1f}) -> candidate {top_cid[:12]} "
                f"(${y_cand:.2f}/d, hurdle=${hurdle_thr:.2f}/d): {reason}"
            )
            return slot
    return None
