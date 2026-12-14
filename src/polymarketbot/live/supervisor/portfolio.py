"""Multi-market portfolio coordination, shared collateral accounting and MILP planning."""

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

from polymarketbot import profiling as _profiling
from polymarketbot.fees import FeeScheduleUnreadable, schedule_for_market
from polymarketbot.fill_model import queue_fill_multiplier
from polymarketbot.gamma import GammaClient
from polymarketbot.live.runner_market import (
    MARKET_STATUS_INTERVAL,
    _coerce_float,
    neg_risk_settlement_available,
    resolve_candidate_market_details,
)
from polymarketbot.live.store import database_write_lock, write_transaction
from polymarketbot.live.supervisor import sizing as _sizing_mod
from polymarketbot.live.supervisor.exit_gate import exit_reason as gate_exit_reason
from polymarketbot.live.supervisor.helpers import _close_engine_quietly
from polymarketbot.live.supervisor.milp_cache import create_pooled_http_session
from polymarketbot.live.supervisor.sizing import (
    SMALL_OVERAGE_TOLERANCE_USD,
    fit_pair_to_budget,
    matched_pair_quote_size,
)
from polymarketbot.logs import get_logger
from polymarketbot.risk.manager import RiskManager
from polymarketbot.risk.models import RiskConfig, RiskStatus
from polymarketbot.strategy.reward.accrual import REWARD_ELIGIBILITY_SECONDS
from polymarketbot.strategy.reward.allocator import LiquidityRewardsAllocator
from polymarketbot.strategy.reward.allocator_candidates import parse_candidates
from polymarketbot.strategy.reward.capital_curve import (
    CURVE_OUT,
    dynamic_near_set,
    dynamic_scan_interval,
)
from polymarketbot.strategy.reward.fill_measurement import (
    markout_tail_cents,
    markout_worst_case_cents,
)
from polymarketbot.strategy.reward.marginal import (
    calculate_alpha,
    evaluate_market_payout,
    marginal_total_yield,
)
from polymarketbot.strategy.reward.scanner import find_optimal_lp_markets
from polymarketbot.strategy.sizing import SizingInputsUnmeasured, resolve_min_k_ticks

if TYPE_CHECKING:
    from polymarketbot.live.supervisor.context import RunContext

log = get_logger("real_money_trader")


def _engine_pnl_split(engine: Any) -> tuple[float, float]:
    """The slot's own ledger PnL as ``(realized, unrealized)``.

    ``realized_pnl`` is net of taker fees (see ``_apply_fill``),
    so no separate fee subtraction belongs here. Read from the engine's
    *position* ledger only: the coordinator's shared free cash and locked
    collateral are reservation state, so they must never define PnL or a risk
    baseline.
    """
    realized = float(getattr(engine, "realized_pnl", 0.0) or 0.0)
    unrealized = 0.0
    unrealized_fn = getattr(engine, "_unrealized_pnl", None)
    if callable(unrealized_fn):
        try:
            unrealized = float(unrealized_fn() or 0.0)
        except (TypeError, ValueError):
            unrealized = 0.0
    return realized, unrealized


def _engine_carried_pnl(engine: Any) -> float:
    """The slot's own ledger PnL: ``realized + unrealized``."""
    realized, unrealized = _engine_pnl_split(engine)
    return realized + unrealized


def _slot_inventory_cost(slot: Any) -> float:
    """Book cost of the inventory the slot already holds, in USD.

    A reward-bound shrink is a limit on *new* risk, never a reason to mark
    existing inventory unfunded: the 2026-12-10 01:54:56 resize cut the slice
    to $492.94 while 1220 NO cost $695.40, so the quote path read cash $0,
    latched unfunded, and the one-sided sleeve was held to the shutdown.
    """
    engine = getattr(slot, "engine", None)
    if engine is None or not hasattr(engine, "get_position"):
        return 0.0
    try:
        pos = engine.get_position(getattr(slot, "condition_id", None))
    except (TypeError, ValueError):
        return 0.0
    if pos is None:
        return 0.0
    shares_yes = abs(float(getattr(pos, "shares_yes", 0.0) or 0.0))
    shares_no = abs(float(getattr(pos, "shares_no", 0.0) or 0.0))
    cost_yes = max(0.0, float(getattr(pos, "avg_cost_yes", 0.0) or 0.0))
    cost_no = max(0.0, float(getattr(pos, "avg_cost_no", 0.0) or 0.0))
    return shares_yes * cost_yes + shares_no * cost_no


#: Largest residual a settled cash reconciliation can carry between two venue
#: reads without being a booking error: the venue rounds collateral to 1e-6 and
#: a share tick is a cent, so five cents is rounding, not drift.
_CASH_RECONCILIATION_TOLERANCE_USD = 0.05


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
    last_flip_check_ts: float = 0.0
    #: Epoch this slot was deployed/attached. Crowding rotations honor a
    #: strict minimum hold from here (MIN_DEPLOY_HOLD_S, operator rule
    #: 2026-12-12); volatility holds and risk-forced exits bypass it.
    deployed_at: float = field(default_factory=time.time)
    #: One-shot loop flag: the immediate drain-finalize rescan for this
    #: drain episode has been launched (anti-spin; see loop.py gate).
    drain_finalize_kicked: bool = False
    #: Next 5-minute flip epoch (``deployed_at + k*MIN_DEPLOY_HOLD_S``) at
    #: which a crowding flip check may run; 0 = first epoch (deployed+300).
    #: Advanced only when a non-volatility flip check actually prices.
    next_flip_at: float = 0.0
    precompute_kicked_epoch: int = 0
    maturity_kicked_epoch: int = 0
    precomputed_for_epoch: int = 0
    #: Precomputed (T-40s) planned redeploy target, carried through the
    #: drain to the deploy pass (re-priced/sized again at landing).
    planned_incoming_cid: str = ""
    last_market_check: float = 0.0
    last_redeem_attempt: float = 0.0
    # Selection-time measured daily payout from the MILP candidate. It is the
    # number that funded this slot, so it keeps the exit gate from evicting a
    # slot as "missing yield" before the first live epoch accrual window exists.
    expected_daily_usd: float = 0.0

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
    #: Ledger PnL already banked by slots that have since detached (market
    #: switch, shutdown). Without it a closed slot's fills would vanish from the
    #: portfolio's PnL and equity would step by its realized amount.
    carried_pnl_usd: float = 0.0
    #: The same banked PnL, split so the published ``realized_pnl`` /
    #: ``unrealized_pnl`` still sum to it. Equity is built from
    #: ``carried_pnl_usd``; the audit's identity (and the snapshot columns) are
    #: built from the published split, so banking only the total left the two
    #: disagreeing by exactly the detached slot's result — the $1.3738 breach of
    #: 2026-12-09 10:52 (0x010147a0's pair-completion cross).
    carried_realized_usd: float = 0.0
    carried_unrealized_usd: float = 0.0
    #: Cumulative counters of detached slots. A linked engine keeps filling and
    #: cancelling after it leaves ``slots``; without banking its totals the
    #: aggregate published ``fees_paid`` / volume / rebates for the run
    #: short by everything that slot ever did (run 2026-12-09 11:16: snapshot
    #: fees_paid $4.9555 vs $6.7872 paid by the fills).
    carried_fees_paid_usd: float = 0.0
    carried_merges: int = 0
    carried_splits: int = 0
    carried_volume_usd: float = 0.0
    carried_rebates_credited_usd: float = 0.0
    carried_rewards_credited_usd: float = 0.0
    carried_actual_rewards_usd: float = 0.0
    carried_actual_daily_rewards_usd: float = 0.0
    carried_actual_rebates_usd: float = 0.0
    #: Capital that arrived at or left the venue without a fill (deposit,
    #: withdrawal, reward payout). It raises equity but is never trading PnL.
    external_flows_usd: float = 0.0
    #: Account-level breaker owner. The daily-loss limit protects the wallet,
    #: so only this manager evaluates it; slot managers keep drawdown and the
    #: per-market cost caps.
    risk_manager: Any | None = field(default=None, init=False, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    #: ``(ledger_pnl − baseline_pnl)`` captured with ``initial_equity_usd`` so
    #: equity is continuous through the baseline reset in ``finalize_equity_baseline``.
    _baseline_pnl_usd: float = field(default=0.0, init=False, repr=False)
    #: Every venue action whose cash leg can land between two balance reads:
    #: fills and BUY reservation placements/releases (cancel, amend, landing).
    _venue_actions: int = field(default=0, init=False, repr=False)
    #: Venue collateral and cumulative trading cash at the last reconciliation, so
    #: a capital flow is a change in the wallet the ledger cannot explain.
    _last_venue_collateral: float | None = field(default=None, init=False, repr=False)
    _last_trading_cash: float | None = field(default=None, init=False, repr=False)
    #: Events already reconciled at that read, so a residual can be classified as
    #: settlement timing / reward income instead of an unexplained cash move.
    _last_reconciled_venue_actions: int = field(default=0, init=False, repr=False)
    _last_reconciled_rewards_usd: float | None = field(default=None, init=False, repr=False)
    #: Rebate components of ``_last_reconciled_rewards_usd`` and the simulated
    #: venue's own cumulative rebate counter, so a maker rebate the venue credits
    #: one poll before the engine books the fill is still classified as reward
    #: income (run 2026-12-09 17:48: the $1.0694 rebate hit the paper venue's
    #: cash before the final-order-state poll booked the 1711-share fill).
    _last_reconciled_rebates_usd: float | None = field(default=None, init=False, repr=False)
    _last_reconciled_venue_rebates_usd: float | None = field(default=None, init=False, repr=False)
    #: Venue-settled reward payouts already booked as external capital. A
    #: liquidity-reward payout credits the wallet and is never written to the
    #: position ledger, so equity must follow it here or every snapshot reads
    #: equity short by exactly the reward cash (run 2026-12-10 04:29-05:33:
    #: cash $100,043.14, ``reward_payouts`` empty, equity $100,000.00).
    _last_reconciled_settled_rewards_usd: float | None = field(
        default=None, init=False, repr=False
    )
    #: Columns of the last published ``portfolio_snapshots`` row, so a reader of
    #: an unchanged ledger does not re-publish it (see
    #: :meth:`_publish_ledger_snapshot`).
    _last_published_columns: tuple[float, ...] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.effective_portfolio_cap <= 0.0:
            self.effective_portfolio_cap = float(self.budget_cap_usd)
        wallet = float(self.total_wallet_usd or self.budget_cap_usd or 0.0)
        if wallet > 0.0:
            # The only manager whose daily-loss bankroll is the account wallet.
            self.risk_manager = RiskManager(RiskConfig(total_bankroll_usd=wallet))

    def update_budget_ceiling(
        self, *, total_wallet_usd: float, budget_cap_usd: float
    ) -> None:
        """Update portfolio wallet, deployable budget ceiling, and PnL baselines."""
        with self._lock:
            self.total_wallet_usd = float(total_wallet_usd)
            self.budget_cap_usd = float(budget_cap_usd)
            self.effective_portfolio_cap = float(budget_cap_usd)
            self._sync_account_risk_bankroll()
            for s in self.slots:
                eng = s.engine
                pnl_now = float(getattr(eng, "realized_pnl", 0.0) or 0.0)
                s.pnl_baseline = pnl_now
                eng._dynamic_budget_cap = float(s.allocated_capital_usd)
                eng._dynamic_pnl_baseline = pnl_now

    def _sync_account_risk_bankroll(self) -> None:
        """Keep the account breaker's bankroll and limits on the wallet."""
        rm = self.risk_manager
        if rm is None:
            return
        wallet = float(self.total_wallet_usd or 0.0)
        if wallet <= 0.0:
            return
        cfg = rm.config
        cfg.total_bankroll_usd = wallet
        cfg.daily_loss_limit_usd = round(wallet * float(cfg.daily_loss_limit_pct), 2)
        cfg.max_drawdown_usd = round(wallet * float(cfg.max_drawdown_pct), 2)
        st = rm.portfolio_state
        previous = float(st.bankroll_usd or 0.0)
        if previous > 0.0 and abs(wallet - previous) > 1e-9:
            # A deposit/withdrawal is capital, not PnL: shift the day and peak
            # baselines with the wallet so the account breakers stay neutral.
            delta = wallet - previous
            st.day_start_equity_usd += delta
            st.peak_equity_usd += delta
            st.current_equity_usd += delta
        st.bankroll_usd = wallet

    def evaluate_account_risk(
        self,
        current_equity: float,
        realized_pnl: float,
        unrealized_pnl: float,
        timestamp: float | None = None,
    ) -> Any | None:
        """Evaluate the account-level breakers on wallet-sized equity.

        This is the only manager that can trip ``DAILY_LOSS_LIMIT``: slot
        managers have the breaker disabled and keep drawdown plus the
        per-market cost caps. On a halt every slot's risk state is marked so
        that engine stops quoting its market; the account keeps its inventory.
        """
        rm = self.risk_manager
        if rm is None or not self.slots:
            return None
        status = rm.update_portfolio_pnl(
            current_equity=float(current_equity),
            realized_pnl=float(realized_pnl),
            unrealized_pnl=float(unrealized_pnl),
            timestamp=timestamp,
        )
        if rm.portfolio_state.is_halted:
            self._propagate_account_halt()
        return status

    def _propagate_account_halt(self) -> None:
        """Stop every slot's quoting because the account breaker halted."""
        for s in self.slots:
            rm = getattr(s.engine, "risk_manager", None)
            st = getattr(rm, "portfolio_state", None)
            if st is None or st.is_halted:
                continue
            st.is_halted = True
            st.status = RiskStatus.HALTED
            log.critical(
                "[PORTFOLIO BREAKER] Account-level risk halt applied to "
                f"{s.condition_id[:12]}: this market stops quoting (drawdown and "
                "per-market caps still guard its inventory)."
            )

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
            # Wallet-level inventories are summed across slots, so the gate's
            # ceilings must be the account policy, not the seeded slice. The
            # engine was constructed with its slice as the account balance;
            # re-point the aggregate caps here before it can quote.
            cfg = getattr(getattr(engine, "risk_manager", None), "config", None)
            if cfg is not None:
                account_policy = RiskConfig(
                    total_bankroll_usd=max(
                        0.0, float(self.total_wallet_usd or self.budget_cap_usd)
                    )
                )
                # The account book is the coordinator's deployable budget; the
                # event ceilings are the wallet policy the aggregator evaluates.
                cfg.max_portfolio_inventory_usd = max(
                    0.0,
                    float(self.budget_cap_usd or self.total_wallet_usd),
                )
                cfg.max_event_inventory_usd = account_policy.max_event_inventory_usd
                cfg.max_event_position_cost_usd = account_policy.max_event_position_cost_usd
            if self.locked_already_in_balance is not None:
                engine._locked_already_in_balance = self.locked_already_in_balance
            # Anchor the quote-sizing cap at attach, not only after the first
            # rebalance: the quoting layer and the placement check must price
            # the pair against the same slice from the first tick, or the
            # second leg is silently shrunk below the venue lot.
            if getattr(engine, "_dynamic_budget_cap", None) is None:
                engine._dynamic_budget_cap = float(slot.allocated_capital_usd)
                engine._dynamic_pnl_baseline = float(
                    getattr(engine, "realized_pnl", 0.0) or 0.0
                )
            total_slot_caps = sum(float(s.allocated_capital_usd) for s in self.slots)
            self.effective_portfolio_cap = max(
                float(self.budget_cap_usd),
                min(float(self.total_wallet_usd), round(total_slot_caps, 2)),
            )
            # RealMoneyTradingEngine.__init__ runs reconcile_startup() before the
            # slot is attached here, so its RiskManager transiently inherited the
            # whole CLOB wallet balance (e.g. $3000) as peak_equity_usd while
            # coordinator accounting caps the slot at its MILP slice ($272).
            # Re-anchor onto the slot's own ledger now: the anchor is the slice,
            # and the risk baseline is ``slice + carried_pnl`` (realized − fees +
            # mark), never a transient read of the shared wallet's cash.
            carried_pnl = _engine_carried_pnl(engine)
            slot_equity = float(slot.allocated_capital_usd) + carried_pnl
            slot_cash = (
                float(engine.get_cash())
                if callable(getattr(engine, "get_cash", None))
                else float(slot.allocated_capital_usd)
            )
            engine.initial_equity = float(slot.allocated_capital_usd)
            rm = getattr(engine, "risk_manager", None)
            rm_state = getattr(rm, "portfolio_state", None) if rm is not None else None
            if rm_state is not None:
                cfg = getattr(rm, "config", None)
                if cfg is not None:
                    # Daily loss and drawdown are account-wide breakers. A
                    # slot's slice-sized mark must not halt its market; the kill
                    # switch, price-jump cooldown and per-market cost caps remain
                    # the slot guards, and the account manager evaluates both on
                    # the wallet in ``evaluate_account_risk``.
                    cfg.daily_loss_breaker_enabled = False
                    cfg.max_drawdown_breaker_enabled = False
                rm_state.bankroll_usd = float(slot.allocated_capital_usd)
                rm_state.day_start_equity_usd = slot_equity
                rm_state.peak_equity_usd = slot_equity
                rm_state.current_equity_usd = slot_equity
                rm_state.current_cash_usd = slot_cash
                rm_state.cumulative_drawdown_usd = 0.0
                rm_state.cumulative_drawdown_pct = 0.0

    def detach_slot(self, condition_id: str) -> MarketSlot | None:
        """Remove ``condition_id`` from active slots, banking what it did here.

        The engine keeps its own ledger after detaching, and the aggregate
        telemetry is built from ``slots`` alone — so everything cumulative it
        ever booked (its PnL split, fees, volume, merges, rebates) has to
        move into the carried totals here. Banking only the combined PnL left
        the published ``realized_pnl`` short by the slot's result (equity
        follows ``carried_pnl_usd``; the identity assert reads the split) and
        ``fees_paid`` short by its fees (run 2026-12-09 11:16: $4.9555 reported
        against $6.7872 actually paid).
        """
        with self._lock:
            for idx, slot in enumerate(self.slots):
                if slot.condition_id == condition_id:
                    removed = self.slots.pop(idx)
                    engine = removed.engine
                    realized, unrealized = _engine_pnl_split(engine)
                    self.carried_pnl_usd += realized + unrealized
                    self.carried_realized_usd += realized
                    self.carried_unrealized_usd += unrealized
                    self.carried_fees_paid_usd += float(
                        getattr(engine, "fees_paid_usd", 0.0) or 0.0
                    )
                    self.carried_merges += int(getattr(engine, "total_merges", 0) or 0)
                    self.carried_splits += int(getattr(engine, "total_splits", 0) or 0)
                    self.carried_volume_usd += float(
                        getattr(engine, "total_volume_traded_usd", 0.0) or 0.0
                    )
                    self.carried_rebates_credited_usd += float(
                        getattr(engine, "rebates_credited_usd", 0.0) or 0.0
                    )
                    self.carried_rewards_credited_usd += float(
                        getattr(engine, "total_rewards_credited", 0.0) or 0.0
                    )
                    self.carried_actual_rewards_usd = max(
                        self.carried_actual_rewards_usd,
                        float(getattr(engine, "actual_rewards_usd", 0.0) or 0.0),
                    )
                    self.carried_actual_daily_rewards_usd = max(
                        self.carried_actual_daily_rewards_usd,
                        float(getattr(engine, "actual_daily_rewards_usd", 0.0) or 0.0),
                    )
                    self.carried_actual_rebates_usd = max(
                        self.carried_actual_rebates_usd,
                        float(getattr(engine, "actual_rebates_usd", 0.0) or 0.0),
                    )
                    engine._portfolio_coordinator = None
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

    def pair_completion_headroom(
        self, engine: Any, target_token: str, size: float, price: float
    ) -> float:
        """Spendable notional for a taker BUY that completes a one-sided position.

        ``available_cash_for_engine`` charges the slice for every inventory
        share at cost *and* for the whole new leg. A cross that buys the missing
        outcome of a position the engine already holds is risk-reducing instead:
        the shares it pairs stop being unhedged inventory, and only the part
        left unhedged consumes slice cash. The whole notional still has to be
        paid, so the venue's free collateral and the portfolio inventory cap
        bound it too.

        Resting same-market quotes are not recycled here; the deskew caller
        cancels them first (``_cancel_replaced_tier2_quotes``), which returns
        their collateral to the venue free balance this reads.
        """
        parts = self.pair_completion_headroom_parts(engine, target_token, size, price)
        if parts is None:
            # Not one of this portfolio's slots: the engine's own cash is the
            # only bound, exactly as before the breakdown existed.
            return max(0.0, float(getattr(engine, "cash", 0.0) or 0.0))
        return float(parts["headroom"])

    def pair_completion_headroom_parts(
        self, engine: Any, target_token: str, size: float, price: float
    ) -> dict[str, float] | None:
        """Each bound :meth:`pair_completion_headroom` takes the minimum of.

        A refusal has to name the bound that actually bound it. Run evidence
        (2026-12-09 04:40-04:53, $3k): ``taker BUY $5.4000 exceeds free cash
        $0.0000`` was logged while the wallet held ~$500 of free collateral —
        the number was an exhausted *slice*, reported as if it were the venue
        balance. ``None`` means the engine holds no slot here (its own cash is
        then the only bound).
        """
        with self._lock:
            slot = next((s for s in self.slots if s.engine is engine), None)
            if slot is None:
                return None
            size = max(0.0, float(size))
            price = max(0.0, min(1.0, float(price)))
            target = str(target_token).upper()
            opposite = "NO" if target == "YES" else "YES"
            owned_opposite = max(
                0.0, float(getattr(engine, f"shares_{opposite.lower()}", 0.0) or 0.0)
            )
            avg_opposite = max(
                0.0, float(getattr(engine, f"avg_cost_{opposite.lower()}", 0.0) or 0.0)
            )
            paired = min(size, owned_opposite)
            slot_locked = float(engine._compute_locked_cash())
            net_pnl_since_base = (
                float(getattr(engine, "realized_pnl", 0.0) or 0.0)
                - float(getattr(slot, "pnl_baseline", 0.0) or 0.0)
            )
            # Paired shares are now a complete set, not unhedged inventory.
            inventory_after = max(
                0.0, self._inventory_cost(engine) - paired * avg_opposite
            )
            slot_remaining = max(
                0.0,
                float(slot.allocated_capital_usd)
                + net_pnl_since_base
                - slot_locked
                - inventory_after,
            )
            # Headroom as allowable notional: the paired leg is funded by the
            # set it completes, the unhedged part by the slice above.
            slice_allowed = slot_remaining + paired * price
            total_committed = sum(
                float(s.engine._compute_locked_cash()) + self._inventory_cost(s.engine)
                for s in self.slots
            )
            portfolio_remaining = max(
                0.0,
                float(self.effective_portfolio_cap)
                - total_committed
                + paired * avg_opposite,
            )
            venue_free = self._current_venue_free_locked()
            return {
                "headroom": max(
                    0.0, min(slice_allowed, portfolio_remaining, venue_free)
                ),
                "slice": slice_allowed,
                "portfolio": portfolio_remaining,
                "venue_free": venue_free,
            }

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
            # A venue action landed: the free/locked split can settle one read
            # later, so the cash reconciliation must not read this as a leak.
            self._venue_actions += 1
            if self.dry_run or self.locked_already_in_balance is True:
                return
            self.venue_free_cash = max(0.0, float(self.venue_free_cash) - float(notional))

    def on_buy_released(self, engine: Any, notional: float) -> None:
        if notional <= 0.0:
            return
        with self._lock:
            self._venue_actions += 1
            if self.dry_run or self.locked_already_in_balance is True:
                return
            self.venue_free_cash = float(self.venue_free_cash) + float(notional)

    def on_locked_mode_calibrated(
        self, locked_in_balance: bool | None, expected_reserve: float
    ) -> None:
        with self._lock:
            if locked_in_balance is None:
                return
            self._venue_actions += 1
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
            self._venue_actions += 1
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
                    venue_state = getattr(clob_client, "state", None)
                    raw_rebates = getattr(venue_state, "total_rebates_usd", None)
                    try:
                        venue_rebates_total = (
                            None if raw_rebates is None else float(raw_rebates)
                        )
                    except (TypeError, ValueError):
                        venue_rebates_total = None
                    # A simulated venue publishes its cumulative settled reward
                    # payouts in the same balanced read as the collateral, so a
                    # payout and the cash it paid can never be seen in two
                    # different reads (one would look like an unexplained gain).
                    raw_settled = (
                        bal.get("settled_rewards_usd")
                        if isinstance(bal, dict)
                        else None
                    )
                    try:
                        venue_settled_rewards_total = (
                            None if raw_settled is None else float(raw_settled)
                        )
                    except (TypeError, ValueError):
                        venue_settled_rewards_total = None
                    self._book_venue_capital_flow(
                        simulated=bool(getattr(clob_client, "is_simulated", False)),
                        venue_rebates_total=venue_rebates_total,
                        venue_settled_rewards_total=venue_settled_rewards_total,
                    )
                return avail
        return self.venue_free_cash

    def _portfolio_trading_cash(self) -> float:
        """Cumulative cash the position ledger has consumed: realized − inventory basis.

        ``realized_pnl`` is net of fees, so there is no separate fee term.

        Anchors are deliberately excluded. A slot resize or a market rotation
        re-bases a slice (``initial_equity``) without moving a dollar at the
        venue, so including anchors made every rotation look like a capital
        flow. ``carried_pnl_usd`` covers slots already detached; they are flat
        when detached, so their carried mark is realized cash.
        """
        total = float(self.carried_pnl_usd)
        for s in self.slots:
            eng = s.engine
            basis = float(getattr(eng, "shares_yes", 0.0) or 0.0) * float(
                getattr(eng, "avg_cost_yes", 0.0) or 0.0
            ) + float(getattr(eng, "shares_no", 0.0) or 0.0) * float(
                getattr(eng, "avg_cost_no", 0.0) or 0.0
            )
            total += (
                float(getattr(eng, "realized_pnl", 0.0) or 0.0) - basis
            )
        return total

    def _rebates_credited_total(self) -> float:
        """Maker rebates the ledger has credited to cash, live slots + carried."""
        return self.carried_rebates_credited_usd + sum(
            float(getattr(s.engine, "rebates_credited_usd", 0.0) or 0.0)
            for s in self.slots
        )

    def _rewards_credited_total(self) -> float:
        """Reward income the ledger has credited to cash, live slots + carried.

        A maker rebate is venue-paid reward income: ``_apply_fill`` adds it to
        cash and realized, so the collateral reconciliation has to recognize it
        as such or books a correctly credited rebate as an unexplained move.
        """
        return (
            self.carried_rewards_credited_usd
            + self.carried_rebates_credited_usd
            + sum(
                float(getattr(s.engine, "total_rewards_credited", 0.0) or 0.0)
                + float(getattr(s.engine, "rebates_credited_usd", 0.0) or 0.0)
                for s in self.slots
            )
        )

    def _settled_rewards_total(self) -> float:
        """Reward income the venue has actually paid into the wallet.

        ``actual_rewards_usd`` is the venue's own payout counter, so it is
        account-wide (not per slot): the largest live reading wins, and a
        detached slot's last reading is carried. Modelled epoch accruals are
        *not* included — they are telemetry and never credited to cash.
        """
        live = max(
            (
                float(getattr(s.engine, "actual_rewards_usd", 0.0) or 0.0)
                for s in self.slots
            ),
            default=0.0,
        )
        return max(live, float(self.carried_actual_rewards_usd))

    def _book_venue_capital_flow(
        self,
        *,
        simulated: bool,
        venue_rebates_total: float | None = None,
        venue_settled_rewards_total: float | None = None,
    ) -> None:
        """Reconcile a venue collateral read against the position ledger.

        Both sides of this comparison are deltas between two *venue reads*, so
        they describe the same interval and the same books. The venue's
        collateral is its free cash plus the reserve our resting BUYs hold; the
        ledger's trading cash is ``Σ(realized − inventory basis)``. A fill, a
        merge and a reservation all move both by the same amount, so a residual
        is never a mark difference — it is capital or a booking error.

        - A settled reward payout is capital, and it is booked as such before any
          residual is classified: the position ledger never writes a liquidity
          reward, so the venue's own cumulative payout counter is the only
          record that the wallet grew. Booking it here is what makes
          ``equity == cash + market value`` hold: run 2026-12-10 04:29-05:33
          settled $43.14 into a simulated wallet and every snapshot still read
          equity $100,000.00 against cash $100,043.14. A payout can land one
          balance read before or after its counter, so the counter is read
          inside the same balanced read (``get_balance`` returns it) and the
          booked amount is removed from the residual it explains.
        - A maker rebate is reward income too, but it *is* booked by the ledger
          (``_apply_fill`` adds it to cash and realized), so it must never be
          booked here as capital: that would count it twice. The simulated
          exchange credits it to the venue's cash when it matches the trade,
          while the engine books the fill on a later order-state poll, so
          ``venue_rebates_total`` (the venue's own cumulative rebate counter)
          covers that venue-first window. The same rebate is counted once: the
          larger of the ledger and venue rebate deltas, since both describe the
          same fills.
        - A residual in a window that also had a venue action (a fill, a BUY
          reservation placement, a cancel/amend/release or a landing) is
          settlement timing: informational, and it is *not* booked as capital.
          The free/locked split can settle one read later than the trade, so
          only an action-free interval can be judged.
        - A residual with no venue action, merge or reward to explain it is a
          genuine divergence. On the simulated venue (paper) there are no
          deposits or withdrawals, so it is logged CRITICAL; on a real venue the
          wallet can genuinely receive a transfer, so it is booked as capital
          and logged.
        """
        if self._last_venue_collateral is None or self._last_trading_cash is None:
            return
        locked = sum(float(s.engine._compute_locked_cash()) for s in self.slots)
        # ``_current_venue_free_locked`` is the calibrated free cash: in mode B
        # the reported balance already includes the reserve, so adding the
        # reserve again would overcount the collateral.
        collateral = self._current_venue_free_locked() + locked
        trading_cash = self._portfolio_trading_cash()
        # A settled reward payout is capital the position ledger never books:
        # the wallet grew and ``realized_pnl`` did not. Book exactly the
        # counter's increase, from the same read as the collateral, so the
        # amount is measured once and can never drift with a residual. The
        # simulated venue's counter is cumulative settled cash; a real venue's
        # ``actual_rewards_usd`` is today's accrual, so this term is only used
        # for the simulated wallet — a real payout lands in the unexplained
        # residual below and is booked there, where the wallet is the truth.
        settled_delta = 0.0
        if simulated:
            settled_now = (
                float(venue_settled_rewards_total)
                if venue_settled_rewards_total is not None
                else self._settled_rewards_total()
            )
            previous_settled = self._last_reconciled_settled_rewards_usd
            if previous_settled is not None:
                settled_delta = max(0.0, settled_now - previous_settled)
            self._last_reconciled_settled_rewards_usd = max(
                settled_now, float(previous_settled or 0.0)
            )
            if settled_delta > _CASH_RECONCILIATION_TOLERANCE_USD:
                self.external_flows_usd += settled_delta
                log.info(
                    f"[CASH RECONCILIATION] ${settled_delta:+.4f} of settled reward "
                    "income paid into the wallet; booked as external capital "
                    "(equity follows, PnL does not)."
                )
        residual = (collateral - self._last_venue_collateral) - (
            trading_cash - self._last_trading_cash
        ) - settled_delta
        rewards_now = self._rewards_credited_total()
        rewards_delta = (
            0.0
            if self._last_reconciled_rewards_usd is None
            else rewards_now - self._last_reconciled_rewards_usd
        )
        rebates_now = self._rebates_credited_total()
        rebates_delta = (
            0.0
            if self._last_reconciled_rebates_usd is None
            else rebates_now - self._last_reconciled_rebates_usd
        )
        venue_rebates_delta = (
            0.0
            if venue_rebates_total is None
            else venue_rebates_total
            - float(self._last_reconciled_venue_rebates_usd or 0.0)
        )
        # ``rewards_delta`` already carries the ledger's rebates. Add only the
        # rebates the venue has credited but the ledger has not booked yet, so
        # one maker rebate is never counted twice.
        income_delta = rewards_delta + max(0.0, venue_rebates_delta - rebates_delta)
        acted = self._venue_actions > self._last_reconciled_venue_actions

        if abs(residual) > _CASH_RECONCILIATION_TOLERANCE_USD:
            reward_income = (
                abs(residual - income_delta) <= _CASH_RECONCILIATION_TOLERANCE_USD
            )
            rewards_moved = abs(rewards_delta) > _CASH_RECONCILIATION_TOLERANCE_USD
            if reward_income:
                if simulated:
                    log.info(
                        f"[CASH RECONCILIATION] ${residual:+.4f} of reward income "
                        "credited to the simulated venue: a maker rebate the "
                        "ledger books on its own fill (settled payouts are "
                        "already booked), so no external flow here."
                    )
                else:
                    self.external_flows_usd += residual
                    log.info(
                        f"[CASH RECONCILIATION] ${residual:+.4f} of reward income "
                        "booked as external capital (equity follows, PnL does not)."
                    )
            elif acted:
                # The two reads bracket a venue action; its cash leg can land in
                # the next read. Not a leak and not capital.
                log.info(
                    f"[CASH RECONCILIATION] ${residual:+.4f} residual spans "
                    f"{self._venue_actions - self._last_reconciled_venue_actions} "
                    "venue action(s) (fills/reservations/cancels): settlement "
                    "timing, ledger unchanged."
                )
            elif simulated and rewards_moved and residual > 0.0:
                # The venue credits a day's reward at the UTC rollover; the
                # engine's credit can land in the adjacent sync window.
                log.warning(
                    f"[CASH RECONCILIATION] ${residual:+.4f} residual next to "
                    f"${rewards_delta:+.4f} of reward credit: reward timing, "
                    "ledger unchanged."
                )
            elif simulated:
                log.critical(
                    "[CASH RECONCILIATION] Simulated venue collateral moved "
                    f"${residual:+.4f} with no venue action, merge or reward: "
                    f"ledger cash ${trading_cash:.4f} vs venue ${collateral:.4f}. "
                    "The ledger remains the published equity."
                )
            else:
                # A real account can receive a transfer between reads; the wallet
                # is the truth for cash, the ledger for PnL.
                self.external_flows_usd += residual
                log.warning(
                    f"[CASH RECONCILIATION] ${residual:+.4f} unexplained by fills, "
                    "merges or rewards was booked as external capital (equity "
                    "follows, PnL does not)."
                )

        self._last_venue_collateral = collateral
        self._last_trading_cash = trading_cash
        self._last_reconciled_venue_actions = self._venue_actions
        self._last_reconciled_rewards_usd = rewards_now
        self._last_reconciled_rebates_usd = rebates_now
        if venue_rebates_total is not None:
            self._last_reconciled_venue_rebates_usd = venue_rebates_total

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

    def get_portfolio_telemetry(self, *, persist: bool = True) -> dict[str, Any]:
        """Aggregate cash, locked notional, inventory, quotes, PnL and LR across slots.

        ``persist=False`` skips the opportunistic snapshot read here so a caller
        that publishes the exact telemetry it built (``flush_portfolio_ledger``)
        writes one row, not two.
        """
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
            rebates_credited = 0.0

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
                rebates_credited += float(t.get("rebates_credited_usd") or 0.0)
                for q in t.get("active_quotes") or []:
                    if isinstance(q, dict):
                        all_quotes.append({**q, "condition_id": s.condition_id})
                # Why this slot currently rests nothing, in one tag: the
                # dashboard otherwise reads Alloc>0 / Lock 0 / Ord 0 as a
                # contradiction (measured live 2026-12-12 17:36: a breaker
                # cooldown cancelling quotes looked like free capital).
                _now_ts = time.time()
                _cd_left = float(getattr(eng, "_volatility_cooldown_until", 0.0) or 0.0) - _now_ts
                if _cd_left > 0.0:
                    slot_state = f"CD {_cd_left:.0f}s"
                elif bool(getattr(eng, "_no_quotable_legs", False)):
                    slot_state = "NO-LEG"
                elif bool(getattr(eng, "_min_size_rotation_pending", False)):
                    slot_state = "ROT-PEND"
                elif not bool(getattr(eng, "trading_enabled", True)):
                    slot_state = "HALTED"
                else:
                    slot_state = ""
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
                        "state": slot_state,
                    }
                )

            # Equity is an identity on the position ledger, never on reservation
            # state:
            #   equity = initial_wallet + external_flows + Σ(realized + unrealized)
            # ``realized_pnl`` is net of taker fees, so
            # ``equity − initial_wallet == Σ(realized + unrealized)`` exactly —
            # the identity ``portfolio_snapshots`` and the run audit assert.
            # ``free_cash``/``locked_cash``/``market_value`` below are display
            # fields only: they are a second, independently marked valuation
            # (per-slot books at different timestamps plus a venue cash figure
            # refreshed every few seconds), so they are not compared with equity
            # and never published as one.
            ledger_pnl = self.carried_pnl_usd + (total_realized + total_unrealized)
            if self.initial_equity_usd is None:
                # One-time anchor: the wallet's value when the run starts, taken
                # from the venue-backed view once (not compared again). After
                # this line equity moves only by ledger PnL and booked capital
                # flows, so later reservation drift cannot touch it.
                wallet_view = free_cash + total_locked + total_inventory_val
                # Unattached held complete sets (no slot engine this run,
                # e.g. startup merge skipped/refused) are in the startup
                # sizing basis (total_wallet_usd = venue cash + sets at par)
                # but in no attached slot's inventory. Including them here
                # keeps the anchor on the same basis: without it the anchor
                # understates equity by their par value and the account
                # breaker reads the gap as a phantom daily loss (measured
                # 2026-12-13: $21.44 sets -> $21.44 phantom loss, breaker
                # tripped at startup, slot halted, allocator on $10.33).
                wallet_view = max(
                    wallet_view, float(self.total_wallet_usd or 0.0)
                )
                wallet = float(self.total_wallet_usd or 0.0)
                self.initial_equity_usd = (
                    wallet_view if wallet_view > 0.0 else wallet
                )
                self._baseline_pnl_usd = ledger_pnl
                # The wallet view already contains every earlier flow, so the
                # accumulator restarts with the baseline to avoid counting them
                # twice.
                self.external_flows_usd = 0.0
                self._last_venue_collateral = free_cash + total_locked
                self._last_trading_cash = self._portfolio_trading_cash()
                self._last_reconciled_venue_actions = self._venue_actions
                self._last_reconciled_rewards_usd = self._rewards_credited_total()
                self._last_reconciled_rebates_usd = self._rebates_credited_total()
                self._last_reconciled_settled_rewards_usd = self._settled_rewards_total()
                # Align the account breaker's baselines with the anchored
                # equity series: the anchor may already capitalize an inflow
                # (e.g. startup orphan-flatten proceeds) that a later wallet
                # sync would shift into peak_equity a second time,
                # manufacturing a permanent phantom drawdown (measured
                # 2026-12-13: peak $60.39 vs equity $40.52; breaker halted
                # every slot and re-tripped CRITICAL every tick). Raising
                # peak/day-start/bankroll to the anchor makes the next
                # _sync_account_risk_bankroll delta zero for that inflow.
                _acct_rm = self.risk_manager
                if _acct_rm is not None:
                    _acct_st = _acct_rm.portfolio_state
                    _acct_st.peak_equity_usd = max(
                        float(_acct_st.peak_equity_usd or 0.0),
                        float(self.initial_equity_usd or 0.0),
                    )
                    _acct_st.day_start_equity_usd = max(
                        float(_acct_st.day_start_equity_usd or 0.0),
                        float(self.initial_equity_usd or 0.0),
                    )
                    _acct_st.bankroll_usd = max(
                        float(_acct_st.bankroll_usd or 0.0),
                        float(self.initial_equity_usd or 0.0),
                    )
            equity = (
                self.initial_equity_usd
                + self.external_flows_usd
                + (ledger_pnl - self._baseline_pnl_usd)
            )
            # Daily loss is measured against the account wallet and only here,
            # on the whole account's realized/unrealized (attached + carried).
            realized_total = total_realized + self.carried_realized_usd
            unrealized_total = total_unrealized + self.carried_unrealized_usd
            self.evaluate_account_risk(
                equity,
                realized_total,
                unrealized_total,
                timestamp=time.time(),
            )
            primary_t = slots[0].engine.get_telemetry()
            # Net exposure and complete sets are properties of the *portfolio*
            # inventory, so they are recomputed from the aggregate below. The
            # primary slot's own market position cannot describe them: the run
            # of 2026-12-09 09:58 printed "YES 93.00 / NO 0.00 | net exposure
            # +73.00" because +73 was slots[0]'s single-market net while 93 was
            # the aggregate (73 + 20 shares held in two different markets).
            #
            # Every cumulative total below is attached slots + carried totals,
            # so a market that detaches mid-run (switch, completed pair, drain)
            # keeps contributing what it actually did. Publishing attached-only
            # counters is what made the 2026-12-09 11:16 snapshot read
            # fees_paid $4.9555 against $6.7872 paid, and realized_pnl 7.7368
            # against an equity that also carried the detached slot's -1.3738.
            # Reward income the account actually received. The venue's settled
            # payout counter is account-wide, and a maker rebate is added only
            # as the ledger's own credit so one rebate is never counted twice.
            settled_rew = max(actual_total_rew, self.carried_actual_rewards_usd)
            rebates_total = rebates_credited + self.carried_rebates_credited_usd
            telemetry = {
                **primary_t,
                "equity": round(equity, 2),
                "cash": round(free_cash, 2),
                "free_cash": round(free_cash, 2),
                "locked_cash": round(total_locked, 2),
                "initial_equity": round(self.initial_equity_usd, 2),
                "total_wallet_balance": round(equity, 2),
                "trading_bankroll": round(self.effective_portfolio_cap, 2),
                "market_value": round(total_inventory_val, 2),
                "realized_pnl": round(realized_total, 4),
                "unrealized_pnl": round(unrealized_total, 4),
                "external_flows_usd": round(self.external_flows_usd, 4),
                # Trading PnL only: a deposit raises equity but is not a gain.
                "total_pnl": round(ledger_pnl - self._baseline_pnl_usd, 4),
                "shares_yes": round(total_shares_y, 2),
                "shares_no": round(total_shares_n, 2),
                "net_exposure": round(total_shares_y - total_shares_n, 2),
                "complete_sets": round(min(total_shares_y, total_shares_n), 2),
                "active_quotes": all_quotes,
                "total_merges": total_merges + self.carried_merges,
                "total_splits": total_splits + self.carried_splits,
                # Reward income actually received: venue-settled payouts plus
                # the maker rebates the ledger credited. Modelled epoch accruals
                # are a projection, never cash, so they are published under
                # ``modelled_rewards`` only — reporting them here made the run
                # of 2026-12-10 04:29-05:33 read total_rewards $35.4779 against
                # $43.14 settled into the wallet with ``reward_payouts`` empty.
                "total_rewards": round(settled_rew + rebates_total, 4),
                "modelled_rewards": round(
                    total_modelled_rewards + self.carried_rewards_credited_usd, 4
                ),
                "actual_rewards": round(settled_rew, 4),
                "actual_rewards_usd": round(settled_rew, 4),
                "actual_rebates_usd": round(
                    max(actual_rebates, self.carried_actual_rebates_usd), 4
                ),
                "rebates_credited_usd": round(rebates_total, 4),
                "actual_daily_rewards_usd": round(
                    max(actual_day_rew, self.carried_actual_daily_rewards_usd), 4
                ),
                "actual_market_reward_usd": round(total_rew_mkt, 4),
                "fees_paid": round(total_fees + self.carried_fees_paid_usd, 6),
                "total_volume_usd": round(total_volume + self.carried_volume_usd, 2),
                "daily_yield_usd": round(total_daily_yield, 2),
                "expected_payout_usd": round(total_expected_payout, 4),
                "markets": slot_rows,
                "active_markets_count": len(slots),
            }
            # The row this reader sees is the row the ledger publishes. The
            # shutdown summary reads this method *after* the last periodic
            # flush, so leaving the persistence to ``flush_portfolio_ledger``
            # alone let the summary publish an equity (50022.66) one mark newer
            # than the last snapshot (49996.06) for the same run: the 1330 YES
            # mark moved from its book mid to its cost basis when the book went
            # stale between the two reads. Publishing here keeps the snapshot
            # and the shutdown summary one ledger.
            if persist:
                self._publish_ledger_snapshot(telemetry)
            return telemetry

    def _publish_ledger_snapshot(
        self, telemetry: Mapping[str, Any], *, force: bool = False
    ) -> None:
        """Persist one ``portfolio_snapshots`` row for exactly ``telemetry``.

        Caller holds ``self._lock``. A *read* of an unchanged ledger does not
        re-publish: the dashboard, the balance sync and the feed health probe
        all read the same method, and writing on every read would multiply rows
        without adding information. The periodic flush passes ``force=True``
        because the row count is the run's durable progress signal: on
        2026-12-10 03:14-04:18 IST an idle ledger (0 fills, equity flat at
        $100,000.00 for 55 minutes) published 6 rows in 60 minutes against the
        ~360 the interval implies, so a run with no events left no heartbeat
        behind. A failed insert is informational — a snapshot must never break
        trading or the shutdown summary — but it is no longer silent.
        """
        slots = list(self.slots)
        if not slots:
            return
        engine = slots[0].engine
        conn = getattr(engine, "_conn", None)
        if conn is None:
            return
        columns = (
            float(telemetry.get("cash") or 0.0),
            float(telemetry.get("market_value") or 0.0),
            float(telemetry.get("equity") or 0.0),
            float(telemetry.get("unrealized_pnl") or 0.0),
            float(telemetry.get("realized_pnl") or 0.0),
            float(telemetry.get("total_pnl") or 0.0),
            # Reward income actually received this run: venue-settled payouts
            # plus the maker rebates the ledger booked. Rebates are already
            # inside realized_pnl, so this column reports income and never feeds
            # total_pnl; leaving them out made every snapshot read
            # total_rewards=0.0 while $0.3656 of rebates had been credited
            # (run 2026-12-09 09:44-09:58). Modelled epoch accruals are not
            # cash and are published as ``modelled_rewards`` only.
            float(telemetry.get("total_rewards") or 0.0),
            # Total paid: taker fees only.
            float(telemetry.get("fees_paid") or 0.0),
            # Capital that arrived without a fill (a deposit, or a settled
            # reward payout). It raises equity and is never PnL, so a snapshot
            # without it reads as trading gain it never earned.
            float(telemetry.get("external_flows_usd") or 0.0),
            float(int(telemetry.get("total_merges") or 0)),
            float(int(telemetry.get("total_splits") or 0)),
            float(telemetry.get("total_volume_usd") or 0.0),
        )
        if not force and self._last_published_columns == columns:
            return
        # The shared engine connection is written by the fill, reward-epoch and
        # snapshot paths from different threads (and, once A9 moves the flush
        # off the event loop, different pools). Serialise on the same
        # process-wide per-database writer lock they use: an unlocked
        # execute/commit here is the "SQL statements in progress" half of the
        # 2026-12-09 13:46:55 failure.
        lock_reader = getattr(engine, "_db_write_lock", None)
        writer_lock = (
            lock_reader()
            if callable(lock_reader)
            else database_write_lock(getattr(engine, "db_path", "default"))
        )
        try:
            with write_transaction(conn, writer_lock) as cur:
                cur.execute(
                    """
                    INSERT INTO portfolio_snapshots (
                        timestamp, cash, market_value, equity, unrealized_pnl, realized_pnl,
                        total_pnl, total_rewards, fees_paid, external_flows_usd,
                        total_merges, total_splits, total_volume
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (time.time(), *columns),
                )
        except Exception as exc:  # noqa: BLE001
            log.warning(f"[PORTFOLIO] Snapshot insert skipped: {exc}")
            return
        self._last_published_columns = columns

    def flush_portfolio_ledger(self, *, force: bool = False) -> None:
        """Write one unified portfolio snapshot row and JSON ledger across slots.

        ``force=True`` is the periodic supervisor flush: it always publishes,
        so an idle ledger still leaves one row per interval behind. Slot-level
        flushes (fills, cancels, merges) leave ``force`` alone and publish only
        the states the last read has not already written.
        """
        with self._lock:
            slots = list(self.slots)
            if not slots:
                return
            primary = slots[0].engine
            t = self.get_portfolio_telemetry(persist=False)
            self._publish_ledger_snapshot(t, force=force)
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
    """Canonical rewards-universe scan parameters without deterministic catalyst filters.

    The universe is paginated to exhaustion and no economic filter runs outside
    the solver: ``max_candidates``, ``max_touch_spread_ratio``,
    ``require_positive_net`` and the mid band are deprecated/advisory in the
    scanner, so passing them would only re-impose a hand gate the optimizer is
    supposed to price. ``min_days_to_expiry`` is left out because the scanner
    floors expiry at the measured fill horizon. ``max_dust_mid_shift_ratio`` is
    the documented ghost-book policy (ratio 1.0).
    """
    near = dynamic_near_set(float(bankroll_usd))
    if near is None:
        log.warning(
            f"[SCAN POLICY] bankroll ${float(bankroll_usd):,.2f} -> no usable "
            f"capital curve at {CURVE_OUT}; the scan live-measures the full "
            "universe with no near-set limit. The capital-curve sweep is "
            "retired; restore the artifact to reinstate the measured near set"
        )
        scan_size = None
        water = None
    else:
        scan_size = int(near["size"])
        water = near["water_usd_per_usd_per_day"]
        log.info(
            f"[SCAN POLICY] bankroll ${float(bankroll_usd):,.2f} -> near set "
            f"{scan_size} markets (funded {near['funded']}x1.1+100 floor vs "
            f"curve near {near['near']} at ${near['checkpoint_capital']:,.0f} "
            f"checkpoint), water level {water} - markets outside the set "
            "whose cold yield reaches the water level are promoted live"
        )
    return {
        "bankroll_usd": float(bankroll_usd),
        "limit_output": limit_output,
        "exclude_catalysts": False,
        "max_dust_mid_shift_ratio": 1.0,
        "use_live_microstructure": True,
        # Measured near set from the capital curve: at this bankroll only this
        # many markets (ranked by cold-priced marginal yield inside the
        # scanner) can reach the water level, so only they - plus promotions
        # whose cold yield reaches ``flow_water_level`` - need the per-market
        # trades measurement. ``None`` (no usable curve) leaves the scanner's
        # live set unbounded rather than reading a guessed zero.
        "flow_candidate_limit": scan_size,
        "flow_water_level": water,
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
        "trades_unmeasured",
        "fill_unmeasured",
        "fill_basis",
        "intensity_lambda_day",
        "level_size_shares",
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
    if cand.get("tightness_k_ticks") is not None:
        market["tightness_k_ticks"] = cand.get("tightness_k_ticks")
        _tier_s = cand.get("tightness_spread_offset_cents") or cand.get("spread_offset_cents")
        if _tier_s is not None:
            market["tightness_spread_offset_cents"] = _tier_s
            market["spread_offset_cents"] = _tier_s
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
            f"(reason={entry.get('reason')}); re-eligible for MILP."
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
    """Record a timed cooldown window so MILP rotates capital away until ``until_ts``."""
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
        # No resting cooldown: use the monitor's measured/nominal default, never
        # a hardcoded duration.
        if vm is not None:
            default_dur = float(vm.default_cooldown_seconds())
        else:
            default_dur = float(
                getattr(getattr(rm, "config", None), "price_jump_window_seconds", 60.0)
                or 60.0
            )
        until_ts = now + default_dur
    if started_ts <= 0.0 or started_ts > now:
        started_ts = now
    return started_ts, until_ts


#: Seconds in the venue's reward day; the fill tables are quoted per this day.
_SECONDS_PER_DAY = 86_400.0


def _measured_queue_ratio(cand: Mapping[str, Any]) -> tuple[float, float, float] | None:
    """``(queue_ratio, level_shares, quote_shares)`` already measured for ``cand``.

    The cap path records the triple together, because ``queue_fill_multiplier``
    is only meaningful at the size the ladder was read for. A ratio recorded
    without its size is not reused.
    """
    ratio = _coerce_float(cand.get("measured_queue_ratio"))
    quote_size = _coerce_float(cand.get("measured_queue_quote_size_shares"))
    if ratio is None or quote_size is None or quote_size <= 0.0:
        return None
    level = _coerce_float(cand.get("measured_queue_level_shares")) or 0.0
    return ratio, level, quote_size


def _measure_candidate_queue(cand: dict[str, Any]) -> None:
    """Attach the cached-ladder queue ratio when the caller holds none.

    Reads the scanner's L2 ladder cache (no HTTP) at the candidate's own scan
    quote size so the solve prices the queue shield the cap would price. A
    missing ladder leaves the depth-table fill side unchanged and the
    multiplier at 1.0; it never fabricates a ratio.
    """
    if _measured_queue_ratio(cand) is not None:
        return
    quote_size = _coerce_float(cand.get("quote_size"))
    mid = _coerce_float(cand.get("real_mid", cand.get("mid_yes")))
    tick = _coerce_float(cand.get("tick_size"))
    spread_c = _coerce_float(cand.get("spread_offset_cents"))
    if (
        quote_size is None
        or quote_size <= 0.0
        or mid is None
        or tick is None
        or tick <= 0.0
        or spread_c is None
    ):
        return
    try:
        from polymarketbot.strategy.reward.scanner.venue import (
            estimate_pair_bid_queue_exposure,
        )
    except Exception:  # noqa: BLE001 - an unavailable ladder is missing data
        return
    ratio, level = estimate_pair_bid_queue_exposure(
        yes_token=cand.get("yes_token") or cand.get("token_yes"),
        no_token=cand.get("no_token") or cand.get("token_no"),
        mid_yes=float(mid),
        spread_cents=float(spread_c),
        quote_size=float(quote_size),
        tick_size=float(tick),
    )
    if ratio is None:
        return
    cand["measured_queue_ratio"] = float(ratio)
    cand["measured_queue_level_shares"] = float(level or 0.0)
    cand["measured_queue_quote_size_shares"] = float(quote_size)


def _measured_mean_markout_cents(tick: float, horizon_s: float | None) -> float | None:
    """Measured mean adverse markout at ``(tick, horizon)``, or ``None``."""
    if horizon_s is None or horizon_s <= 0.0:
        return None
    try:
        from polymarketbot.strategy.reward.fill_measurement import _markout_table

        table = _markout_table()
        if table is None:
            return None
        value = table.markout(float(horizon_s), float(tick))
    except Exception:  # noqa: BLE001 - a missing artifact is missing data
        return None
    return None if value is None else float(value) * 100.0


def _apply_measured_fill_side(cand: dict[str, Any]) -> dict[str, Any]:
    """Price the measured queue shield and tail into the marginal fill side.

    The MILP marginal is ``dR/dc * stay + fill_yield``. The measured L3 queue
    multiplier scales fills/day, and fills are what convert an accruing bid
    into inventory: both ``p_fill`` and the fill yield scale by it, keeping
    ``stay = 1 - p_fill`` consistent. The measured tail markout raises the
    per-fill adverse cost from the mean to the worst measured drift, exactly
    as the cap prices ``max(markout_ucb, tail)``. Without this the allocator
    prices a deep-queue market as if it were front-of-queue and then the cap
    silently shrinks the slice.
    """
    p_raw = _coerce_float(cand.get("p_fill"))
    stay_raw = _coerce_float(cand.get("stay_fraction"))
    fill_raw = _coerce_float(cand.get("fill_yield_usd_per_usd_per_day"))
    if p_raw is None or stay_raw is None or fill_raw is None or p_raw <= 0.0:
        return cand
    measured = _measured_queue_ratio(cand)
    multiplier = 1.0
    if measured is not None:
        try:
            multiplier = max(
                0.0,
                float(queue_fill_multiplier(measured[0], measured[1], measured[2])),
            )
        except Exception as exc:  # noqa: BLE001 - an unavailable model is missing data
            log.debug(f"[PORTFOLIO KKT] Queue multiplier unmeasured: {exc}")
            multiplier = 1.0
    p_eff = min(1.0, max(0.0, p_raw * multiplier))
    if abs(p_eff - p_raw) > 1e-12:
        cand["p_fill"] = p_eff
        cand["stay_fraction"] = max(0.0, 1.0 - p_eff)
        cand["fill_yield_usd_per_usd_per_day"] = fill_raw * (p_eff / p_raw)
    fill_eff = float(cand["fill_yield_usd_per_usd_per_day"])
    tail_c = _coerce_float(cand.get("measured_tail_markout_cents"))
    horizon = _coerce_float(cand.get("fill_horizon_s"))
    mid = _coerce_float(cand.get("real_mid"))
    tick = _coerce_float(cand.get("tick_size"))
    spread_c = _coerce_float(cand.get("spread_offset_cents")) or 0.0
    if (
        tail_c is not None
        and tail_c > 0.0
        and horizon is not None
        and horizon > 0.0
        and mid is not None
        and 0.0 < mid < 1.0
        and tick is not None
        and tick > 0.0
    ):
        quote_price = mid - spread_c / 100.0
        adverse_c = _measured_mean_markout_cents(tick, horizon)
        extra_c = max(0.0, tail_c - max(0.0, adverse_c or 0.0))
        if extra_c > 0.0 and quote_price > 0.0:
            fills_per_day = p_eff * (_SECONDS_PER_DAY / horizon)
            cand["fill_yield_usd_per_usd_per_day"] = fill_eff - (
                fills_per_day * (extra_c / 100.0) / quote_price
            )
    return cand


# ---------------------------------------------------------------------------
# Venue-epoch pricing inputs: markets with live epoch history are priced
# from what the venue itself measured — implied pool (projected / share)
# and competing score, median over recent epochs — instead of one scanner
# book snapshot (whose competing swung 2.3x between venue epochs on
# 2026-12-13). The epoch table is rebuilt in a single pass whenever the
# DB file changes (mtime key, like the calibration loader), so enrich
# pays at most one scan between epoch writes. The runner binds the run
# DB path once at startup; paper and live each price from their own DB.
_RUN_DB_PATH: Path | None = None
_EPOCH_INPUTS_CACHE: dict[str, Any] = {"mtime": None, "path": None, "by_cid": {}}
_EPOCH_MIN_SAMPLES = 3
_SCAN_D_HISTORY: dict[str, list[float]] = {}
_SCAN_D_MEDIAN_N = 5
_LIVE_POOL_CACHE: dict[str, Any] = {"ts": 0.0, "rates": None, "cutoff": 0.0}
_LIVE_POOL_TTL_S = 60.0
_POOL_DEAD_LOGGED: set[str] = set()
# Deploy-time re-measured competing scores {condition_id: (D, epoch_ts)}.
# The plan loop drops a slot whose deploy D spikes past the solved D, but
# the next cycle's scanner snapshot re-funds it at the same stale D —
# measured 2026-12-13: solved D=32.17 vs deploy D=2062.58 for the same cid
# across consecutive cycles. Enrichment takes the max of scanner and this
# recent deploy measurement so the optimizer stops re-funding fantasy D.
_DEPLOY_D_MEASURED: dict[str, tuple[float, float]] = {}
_DEPLOY_D_TTL_S = 3600.0
_DEPLOY_D_CACHE_PATH = (
    Path(__file__).resolve().parents[4] / "data" / "derived" / "deploy_d_cache.json"
)
_DEPLOY_D_LOADED = False


def _load_deploy_d_cache() -> None:
    """Load persisted deploy-D measurements once (survives restarts)."""
    global _DEPLOY_D_LOADED
    if _DEPLOY_D_LOADED:
        return
    _DEPLOY_D_LOADED = True
    try:
        raw = json.loads(_DEPLOY_D_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - no cache yet / unreadable: start empty
        return
    now = time.time()
    if isinstance(raw, dict):
        for cid, val in raw.items():
            try:
                d_val, ts_val = float(val[0]), float(val[1])
            except Exception:  # noqa: BLE001 - skip malformed entries
                continue
            if d_val > 0.0 and now - ts_val < _DEPLOY_D_TTL_S:
                _DEPLOY_D_MEASURED[str(cid)] = (d_val, ts_val)


def _save_deploy_d_cache() -> None:
    """Persist deploy-D measurements (best-effort, atomic replace)."""
    try:
        now = time.time()
        for cid in [
            c for c, (_d, ts) in _DEPLOY_D_MEASURED.items() if now - ts >= _DEPLOY_D_TTL_S
        ]:
            del _DEPLOY_D_MEASURED[cid]
        _DEPLOY_D_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = _DEPLOY_D_CACHE_PATH.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps({k: list(v) for k, v in _DEPLOY_D_MEASURED.items()}),
            encoding="utf-8",
        )
        tmp_path.replace(_DEPLOY_D_CACHE_PATH)
    except Exception as exc:  # noqa: BLE001 - persistence must never break sizing
        log.debug(f"[PORTFOLIO KKT] deploy-D cache save failed: {exc}")
_EPOCH_BRANCH_MISS_LOGGED: set[str] = set()
_COMP_STAMP_LOGGED: set[str] = set()
_D_GROWTH_LOGGED: set[str] = set()


def _live_pool_rates(ctx: RunContext) -> tuple[dict[str, float] | None, float]:
    """Live venue reward pools ``{condition_id: $/day}`` and the list cutoff.

    One bulk ``GET /rewards/markets/multi`` (top 500 by rate) per TTL
    window. The disk universe the scanner prices from is refreshed by the
    census daemon; when that daemon is down the pools rot (measured
    2026-12-13: Emir still funded at a stale $43/day while the venue
    payload showed ``rewards.rates=None`` and the market was absent from
    the live list). Returns ``(None, 0.0)`` when the live list cannot be
    fetched: callers keep scan pools rather than treating unreadable as
    zero.
    """
    now = time.monotonic()
    cached = _LIVE_POOL_CACHE.get("rates")
    if cached is not None and now - float(_LIVE_POOL_CACHE.get("ts") or 0.0) < _LIVE_POOL_TTL_S:
        return cached, float(_LIVE_POOL_CACHE.get("cutoff") or 0.0)
    if now - float(_LIVE_POOL_CACHE.get("fail_ts") or 0.0) < _LIVE_POOL_TTL_S:
        # Negative cache: a flapping resolver must not turn every enrich
        # candidate into a fresh 500-row fetch attempt (retries included).
        return None, 0.0
    feed = getattr(ctx, "feed", None)
    fetch = getattr(feed, "get_rewards_markets_sync", None) if feed is not None else None
    if not callable(fetch):
        return None, 0.0
    try:
        rows = fetch(500) or []
    except Exception as exc:  # noqa: BLE001 - scan pools stand when unreadable
        _LIVE_POOL_CACHE["fail_ts"] = now
        if now - float(_LIVE_POOL_CACHE.get("fail_warn_ts") or 0.0) >= 600.0:
            _LIVE_POOL_CACHE["fail_warn_ts"] = now
            log.warning(
                f"[PORTFOLIO KKT] live pool list fetch failed, keeping scan pools "
                f"(pools/competitiveness stamp unverified this pass): {exc}"
            )
        return None, 0.0
    rates: dict[str, float] = {}
    comp_map: dict[str, float] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        cid = str(row.get("condition_id") or "")
        if not cid:
            continue
        total = 0.0
        for camp in row.get("rewards_config") or []:
            if isinstance(camp, dict) and camp.get("rate_per_day") is not None:
                try:
                    total += float(camp["rate_per_day"])
                except (TypeError, ValueError):
                    continue
        if total > 0.0:
            rates[cid] = total
        _comp_raw = row.get("market_competitiveness")
        if _comp_raw is not None:
            try:
                comp_map[cid] = float(_comp_raw)
            except (TypeError, ValueError):
                continue
    if not rates:
        _LIVE_POOL_CACHE["fail_ts"] = now
        if now - float(_LIVE_POOL_CACHE.get("fail_warn_ts") or 0.0) >= 600.0:
            _LIVE_POOL_CACHE["fail_warn_ts"] = now
            log.warning("[PORTFOLIO KKT] live pool list empty, keeping scan pools")
        return None, 0.0
    cutoff = min(rates.values())
    _LIVE_POOL_CACHE.update(ts=now, rates=rates, cutoff=cutoff, comp=comp_map)
    return rates, cutoff


def _live_competitiveness(ctx: RunContext | None) -> dict[str, float] | None:
    """Venue-published per-market competitiveness from the bulk rewards list.

    Shares the 60s bulk cache with ``_live_pool_rates``. ``None`` when the
    list is unreadable (callers keep scanner D; missing is not zero).
    """
    if ctx is None:
        return None
    cached = _LIVE_POOL_CACHE.get("rates")
    now = time.monotonic()
    if cached is None or now - float(_LIVE_POOL_CACHE.get("ts") or 0.0) >= _LIVE_POOL_TTL_S:
        _live_pool_rates(ctx)
    comp = _LIVE_POOL_CACHE.get("comp")
    return comp if isinstance(comp, dict) and comp else None


def _venue_pool_rate_for(ctx: RunContext, cid: str) -> float | None:
    """Definitive live pool $/day for one market (GET /markets rewards.rates).

    ``0.0`` when the venue publishes no rates (pool dead), ``None`` when
    unreadable. Cached per condition on the bulk-list TTL.
    """
    cache = _LIVE_POOL_CACHE.setdefault("per_cid", {})
    now = time.monotonic()
    hit = cache.get(cid)
    if hit is not None and now - float(hit[0]) < _LIVE_POOL_TTL_S:
        return float(hit[1])
    clob = getattr(ctx, "clob_client", None)
    get_market = getattr(clob, "get_market", None)
    if not callable(get_market):
        return None
    try:
        detail = get_market(cid) or {}
    except Exception as exc:  # noqa: BLE001 - unreadable is not zero
        log.debug(f"[PORTFOLIO KKT] live pool rate fetch failed for {cid[:12]}: {exc}")
        return None
    raw = detail.get("raw") if isinstance(detail.get("raw"), dict) else detail
    rewards = raw.get("rewards") if isinstance(raw, dict) else None
    rates = rewards.get("rates") if isinstance(rewards, dict) else None
    if not rates:
        cache[cid] = (now, 0.0)
        return 0.0
    total = 0.0
    for r in rates:
        if isinstance(r, dict):
            for k in ("rewards_daily_rate", "rate_per_day"):
                if r.get(k) is not None:
                    try:
                        total += float(r[k])
                    except (TypeError, ValueError):
                        pass
                    break
    cache[cid] = (now, total)
    return total


def set_run_db_path(path: str | Path | None) -> None:
    """Bind the epoch-pricing DB path for this process (runner startup)."""
    global _RUN_DB_PATH
    _RUN_DB_PATH = Path(str(path)) if path else None
    _EPOCH_INPUTS_CACHE["mtime"] = None
    log.info(f"[PORTFOLIO KKT] venue-epoch pricing DB: {_RUN_DB_PATH}")


def _venue_epoch_inputs_by_cid(
    ctx: RunContext | None = None,
) -> dict[str, tuple[float, float, float, float | None, float | None]]:
    """cid -> (implied pool USD/day, competing, venue share %, session offset c, session shares).

    The session offset/share are the deployed tier/size the epoch samples
    were measured at — the anchor a share-implied denominator needs. The
    share is the venue's realized share (settled/max-accrual payouts over
    live pool x held time), NOT the engine's modelled epoch share:
    deriving D from the modelled share is circular (measured 2026-12-13:
    Emir modelled 89% share at D~1 vs venue-realised ~26%). Falls back to
    the modelled median share only when no payout rows exist.
    """
    db_path = _RUN_DB_PATH
    if db_path is None:
        return {}
    try:
        mtime = db_path.stat().st_mtime
    except OSError:
        return {}
    if _EPOCH_INPUTS_CACHE["mtime"] == mtime and _EPOCH_INPUTS_CACHE["path"] == db_path:
        return _EPOCH_INPUTS_CACHE["by_cid"]
    by_cid: dict[str, tuple[float, float, float, float | None, float | None]] = {}
    try:
        import sqlite3

        rows_by_cid: dict[str, list[tuple[float, float, float, float]]] = {}
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10) as con:
            # Current epoch-day window only: reward pools change over time
            # (Bank of Russia's list rate fell $119 -> $6/day; all-history
            # medians priced the stale pool for days). 86400 s = one epoch day.
            _max_ts_row = con.execute(
                "SELECT MAX(timestamp) FROM reward_epochs"
            ).fetchone()
            _max_ts = float(_max_ts_row[0] or 0.0)
            _window_start = _max_ts - 86400.0
            # Latest reward day (05:30 IST reset): payout accrual and held
            # time integrate over the same market day, else a two-day payout
            # sum over one day's held time derives share >= 1 silently.
            _day_start = ((_max_ts - 19800.0) // 86400.0) * 86400.0 + 19800.0
            for cid, comp, share, proj, user, ts in con.execute(
                "SELECT condition_id, competing_score, pool_share_pct, projected_daily_usd, user_score, timestamp "
                "FROM reward_epochs "
                "WHERE competing_score > 0 AND pool_share_pct > 0 AND projected_daily_usd > 0 "
                "AND timestamp >= (SELECT MAX(timestamp) FROM reward_epochs) - 86400.0"
            ):
                rows_by_cid.setdefault(str(cid), []).append(
                    (
                        float(comp),
                        float(proj) / (float(share) / 100.0),
                        float(share),
                        float(ts),
                        float(user or 0.0),
                    )
                )
            payouts_by_cid: dict[str, float] = {}
            try:
                for cid_p, usd_p in con.execute(
                    "SELECT condition_id, COALESCE(SUM(usd), 0.0) "
                    "FROM reward_payouts WHERE observed_ts >= ? GROUP BY condition_id",
                    (_day_start,),
                ):
                    payouts_by_cid[str(cid_p)] = float(usd_p or 0.0)
            except Exception:  # noqa: BLE001 - modelled share stands without payouts
                payouts_by_cid = {}
            sessions: dict[str, tuple[float | None, float | None]] = {}
            try:
                for cid_s, off, qsz in con.execute(
                    "SELECT condition_id, spread_offset_cents, quote_size "
                    "FROM reward_market_sessions ORDER BY started_ts DESC"
                ):
                    key = str(cid_s)
                    if key not in sessions:
                        sessions[key] = (
                            float(off) if off is not None else None,
                            float(qsz) if qsz is not None else None,
                        )
            except Exception:  # noqa: BLE001 - anchor is best-effort; cand offset stands
                sessions = {}
            # Fresh-phase D dynamics: consecutive-epoch pairs among each
            # cid's first epochs (rn 2..7, 30-120s apart) over the window.
            # Pre-deploy scanner snapshots stale-low by 5-10x within a
            # minute on fresh markets (measured 2026-12-13: D=4.42 at
            # solve -> 24.4 first epoch -> 44.3 second). The p90 growth
            # here is what enrich applies to fresh snapshots; None when
            # unmeasured (snapshot stands, logged).
            _d_ratio60: float | None = None
            _d_delta60: float | None = None
            try:
                _pairs = con.execute(
                    "WITH ranked AS ("
                    "SELECT condition_id, competing_score, timestamp, "
                    "ROW_NUMBER() OVER (PARTITION BY condition_id ORDER BY timestamp) AS rn, "
                    "LAG(competing_score) OVER w AS prev_d, "
                    "LAG(timestamp) OVER w AS prev_ts "
                    "FROM reward_epochs WHERE timestamp >= ? AND competing_score >= 0"
                    " WINDOW w AS (PARTITION BY condition_id ORDER BY timestamp)"
                    ") SELECT prev_d, competing_score, rn FROM ranked "
                    "WHERE prev_d IS NOT NULL AND rn BETWEEN 2 AND 7 "
                    "AND timestamp - prev_ts BETWEEN 30 AND 120",
                    (_window_start,),
                ).fetchall()
                # p90 of the early tiny-D cohort, not the median: the
                # optimizer selects the stalest tiny snapshots (winner's
                # curse), and early growth is heavy-tailed (measured
                # 2026-12-13: rn2-3 prev<10 pairs ratio p50=1.10 p90=4.90,
                # delta p50=+0.35 p90=+8.08; the $91/day cert cid jumped
                # 4.42 -> 24.4 by its first epoch, ~= p90). Median pricing
                # (ratio 1.005) left certs at $99/day fantasy.
                _cohort = [
                    (float(p), float(c)) for p, c, rn in _pairs if rn <= 3 and p < 10.0
                ]
                _src = (
                    _cohort
                    if len(_cohort) >= 10
                    else [(float(p), float(c)) for p, c, _rn in _pairs]
                )
                _ratios = sorted(c / p for p, c in _src if p > 0.0 and c > 0.0)
                _deltas = sorted(c - p for p, c in _src)
                if _ratios:
                    _d_ratio60 = _ratios[
                        min(len(_ratios) - 1, int(0.90 * len(_ratios)))
                    ]
                if _deltas:
                    _d_delta60 = _deltas[
                        min(len(_deltas) - 1, int(0.90 * len(_deltas)))
                    ]
            except Exception:  # noqa: BLE001 - dynamics best-effort
                _d_ratio60 = None
                _d_delta60 = None
        _live_rates_map, _pool_cutoff = (
            _live_pool_rates(ctx) if ctx is not None else (None, 0.0)
        )
        _venue_ratios: list[float] = []
        _sat_shares: list[float] = []
        _all_gaps = sorted(
            int(s[k][3] - s[k - 1][3])
            for s in rows_by_cid.values()
            for k in range(1, len(s))
            if 0 < s[k][3] - s[k - 1][3] <= 1800
        )
        _mid_gap = len(_all_gaps) // 2
        _median_gap_s = (
            (
                float(_all_gaps[_mid_gap])
                if len(_all_gaps) % 2
                else 0.5 * (_all_gaps[_mid_gap - 1] + _all_gaps[_mid_gap])
            )
            if _all_gaps
            else 60.0
        )
        for cid, samples in rows_by_cid.items():
            if len(samples) < _EPOCH_MIN_SAMPLES:
                continue
            comps = sorted(s[0] for s in samples)
            pools = sorted(s[1] for s in samples)
            shares = sorted(s[2] for s in samples)
            mid = len(samples) // 2
            share_med = shares[mid]
            _venue_usd = payouts_by_cid.get(cid)
            _ts_list = sorted(s[3] for s in samples if s[3] >= _day_start)
            # Held time = sum of capped gaps between consecutive
            # positive-share epochs (the old code added the first gap a
            # second time and fell back to all samples / 300s, overstating
            # held ~2x for sparse cids; measured 2026-12-13: 1034s vs
            # 355s for a 1-positive-epoch cid). Single positive epoch:
            # pooled median epoch gap, measured above. DB-only: computed
            # unconditionally (must not depend on ctx — the first builder
            # call may carry ctx=None and would cache an empty cohort).
            _held_s = 0.0
            for _i in range(1, len(_ts_list)):
                _held_s += min(max(_ts_list[_i] - _ts_list[_i - 1], 0.0), 1800.0)
            if len(_ts_list) < 2:
                _held_s = _median_gap_s
            if _venue_usd is not None:
                # Venue-implied D vs epoch D for this cid, on the
                # epoch-implied pool the recorder modelled under (the
                # live-pool share below mixes today's pool change into
                # the statistic). Measured range 2026-12-13: 0.12x-12.67x
                # across held cids; the tail is what the optimizer selects.
                _users_r = sorted(s[4] for s in samples if s[4] > 0.0)
                _s_r = (
                    _venue_usd / (pools[mid] * _held_s / 86400.0)
                    if pools[mid] > 0.0 and _held_s > 0.0
                    else 0.0
                )
                if (
                    _users_r
                    and comps[mid] > 0.0
                    and len(samples) >= 2
                    and 0.0 < _s_r < 1.0
                ):
                    _um_r = _users_r[len(_users_r) // 2]
                    _venue_ratios.append(
                        (_um_r * (1.0 - _s_r) / _s_r) / comps[mid]
                    )
            if _venue_usd is not None and ctx is not None:
                _live_pool = (_live_rates_map or {}).get(cid)
                if _live_pool is None:
                    _live_pool = _venue_pool_rate_for(ctx, cid) or 0.0
                if not _live_pool:
                    # Live pool unreadable this rebuild: epoch-implied pool
                    # (proj/share median) still lets the payout share derive
                    # instead of falling back to the modelled ~100% share.
                    _live_pool = pools[mid]
                if _live_pool and _live_pool > 0.0 and _held_s > 0.0:
                    _s_venue = _venue_usd / (_live_pool * _held_s / 86400.0)
                    if 0.0 < _s_venue < 1.0:
                        share_med = _s_venue * 100.0
                    else:
                        # Aggregated below, one summary per rebuild. The old
                        # per-cid INFO line (once per cid per process) re-spammed
                        # hundreds of lines on every supervisor restart, and a
                        # share outside (0,1) is a unit mismatch in the inputs,
                        # not a per-market event worth its own line.
                        _sat_shares.append(_s_venue)
            off_c, q_sess = sessions.get(cid, (None, None))
            by_cid[cid] = (pools[mid], comps[mid], share_med, off_c, q_sess)
    except Exception as exc:  # noqa: BLE001 - pricing inputs must never fail enrich
        # Negative-cache on this mtime: retry when the DB changes, and say
        # so once per rebuild attempt (visible in files, not swallowed).
        _EPOCH_INPUTS_CACHE.update(
            mtime=mtime, path=db_path, by_cid={}, d_ratio60=None, d_delta60=None,
            d_venue_ratio90=None,
        )
        log.info(f"[PORTFOLIO KKT] venue-epoch inputs unavailable ({db_path}): {exc}")
        return {}
    _venue_ratios.sort()
    if _sat_shares:
        _sat_shares.sort()
        log.info(
            f"[PORTFOLIO KKT] payout share outside (0,1) for {len(_sat_shares)} cid(s) "
            f"(share min/med/max {_sat_shares[0]:.3f}/"
            f"{_sat_shares[len(_sat_shares) // 2]:.3f}/{_sat_shares[-1]:.3f}); "
            "modelled share stands"
        )
    log.info(
        f"[PORTFOLIO KKT] epoch builder: venue-ratio cohort n={len(_venue_ratios)} "
        f"d_ratio60={_d_ratio60} d_delta60={_d_delta60}"
    )
    _venue_ratio90 = (
        _venue_ratios[min(len(_venue_ratios) - 1, int(0.90 * len(_venue_ratios)))]
        if len(_venue_ratios) >= 5
        else None
    )
    _EPOCH_INPUTS_CACHE.update(
        mtime=mtime, path=db_path, by_cid=by_cid,
        d_ratio60=_d_ratio60, d_delta60=_d_delta60,
        d_venue_ratio90=_venue_ratio90,
    )
    return by_cid


def _epoch_d_dynamics(ctx: RunContext | None) -> tuple[float, float]:
    """(ratio60, delta60) fresh-market D growth measured from reward_epochs.

    p90 of the early (rn<=3) tiny-D (prev<10) cohort when measured, else
    p90 of all fresh-phase pairs. ``(1.0, 0.0)`` when unmeasured: the
    snapshot stands unadjusted. Never invented.
    """
    _venue_epoch_inputs_by_cid(ctx)
    _r = _EPOCH_INPUTS_CACHE.get("d_ratio60")
    _d = _EPOCH_INPUTS_CACHE.get("d_delta60")
    return (
        float(_r) if _r is not None else 1.0,
        float(_d) if _d is not None else 0.0,
    )


def _epoch_venue_ratio90(ctx: RunContext | None) -> float | None:
    """p90 of venue-implied D / epoch D across held cids (builder-measured).

    ``None`` when fewer than 5 cids measured: no correction applied.
    """
    _venue_epoch_inputs_by_cid(ctx)
    _v = _EPOCH_INPUTS_CACHE.get("d_venue_ratio90")
    return float(_v) if _v is not None else None


def _enrich_candidate_for_milp(
    cand: dict[str, Any], ctx: RunContext | None = None
) -> dict[str, Any] | None:
    """Convert a scanner candidate into exact matched-pair MILP allocator inputs."""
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
        # Scanner competing is a single-instant book snapshot: Kai's read
        # 79.9 -> 99.9 -> 2.6 across consecutive solves (2026-12-13), and
        # the 2.6 priced an ~88% pool share. Median over the last scans of
        # this market (measured values only) steadies the snapshot.
        _hist = _SCAN_D_HISTORY.setdefault(str(cand.get("condition_id") or ""), [])
        _hist.append(float(cons_comp))
        del _hist[:-_SCAN_D_MEDIAN_N]
        if len(_hist) >= 2:
            _sorted = sorted(_hist)
            _mid = len(_sorted) // 2
            _med = (
                _sorted[_mid]
                if len(_sorted) % 2
                else 0.5 * (_sorted[_mid - 1] + _sorted[_mid])
            )
            enriched["competing_score"] = _med
            enriched["conservative_competing_score"] = _med
    # Venue-epoch pricing: with live epoch history, the venue's own measured
    # pool and competing score replace the single scanner snapshot.
    _ep = _venue_epoch_inputs_by_cid(ctx).get(str(cand.get("condition_id") or ""))
    if _ep is not None:
        enriched["daily_pool"] = _ep[0]
        # Share-implied denominator: model shares measured 74-88% where the
        # venue epoch measured 15-35% (score-scale gap). Stamp the D that
        # makes the model share at the DEPLOYED tier/size (latest session
        # offset + quote size — the anchor the epoch samples were measured
        # at) equal the venue's measured share:
        # alpha_anchor*q_anchor/(D + alpha_anchor*q_anchor) = s_venue.
        # Anchoring at the scanner candidate's offset instead mis-scales D
        # by the alpha ratio (15x observed 2026-12-13).
        _s_v = _ep[2] / 100.0
        _anchor_off = _ep[3] if _ep[3] is not None else float(spread_offset_c)
        _alpha_anchor = calculate_alpha(float(max_spr), float(_anchor_off)) if max_spr else 0.0
        if _alpha_anchor <= 0.0 and max_spr:
            # Session anchor sat at the band edge (alpha=0 under our curve
            # yet the venue still paid): anchor at the candidate's current
            # tier offset instead of abandoning the share-implied D to the
            # scanner snapshot (measured 2026-12-13: Dejan sibling kept
            # D=8.16 -> 60% modelled share vs ~0.4% venue-realised).
            _alpha_anchor = calculate_alpha(float(max_spr), float(spread_offset_c))
        _q_anchor = float(_ep[4]) if _ep[4] else (float(min_sz) if min_sz else 0.0)
        if 0.0 < _s_v < 1.0 and _alpha_anchor > 0.0 and _q_anchor > 0.0:
            enriched["competing_score"] = _alpha_anchor * _q_anchor * (1.0 - _s_v) / _s_v
            enriched["conservative_competing_score"] = enriched["competing_score"]
            enriched["_venue_epoch_priced"] = True
        elif str(cand.get("condition_id") or "") not in _EPOCH_BRANCH_MISS_LOGGED:
            _EPOCH_BRANCH_MISS_LOGGED.add(str(cand.get("condition_id") or ""))
            log.info(
                f"[PORTFOLIO KKT] {str(cand.get('condition_id') or '')[:12]} venue-share "
                f"branch not taken (s={_s_v:.5f} alpha_anchor={_alpha_anchor:.4f} "
                f"q_anchor={_q_anchor:.2f} ep_share%={_ep[2]:.3f}); keeping scanner D"
            )
        # else: keep the scanner-D competing stamped above. Falling back to
        # the epoch competing median priced D~0 for print-less markets
        # (measured 2026-12-13: Dejan sibling D=0.0000 -> 100% share assumed
        # -> $41.76/day fantasy on a $19.80 slice).
    enriched["real_mid"] = mid
    enriched["spread_offset_cents"] = spread_offset_c
    enriched["capital_per_share"] = pair_cost
    enriched["tick_size"] = float(tick)
    enriched["score_per_usd"] = 1.0 / pair_cost
    if order_min is not None and order_min > 0.0:
        enriched["order_min_usd"] = order_min
    # The measured queue shield and tail are priced from the cap's own measured
    # triple (recorded on the market at the size actually quoted) and from the
    # active slot's measurement below. A scan-time artifact derivation is not
    # used here: the cap is the only stage that measured this market's ladder
    # and horizon, and inventing the terms at scan size priced a different
    # market than the sizer does.
    _live_rates, _pool_cutoff = _live_pool_rates(ctx)
    if _live_rates is not None:
        _cid_e = str(cand.get("condition_id") or "")
        if _cid_e in _live_rates:
            enriched["daily_pool"] = _live_rates[_cid_e]
        else:
            _claimed = _coerce_float(
                enriched.get(
                    "daily_pool", cand.get("daily_pool", cand.get("daily_reward"))
                )
            )
            if _claimed is not None and _pool_cutoff > 0.0 and _claimed >= _pool_cutoff:
                # Absent from the top-500 live list while claiming at least
                # the cutoff rate: either the campaign died/rotated, or it
                # is live below the cutoff. One definitive per-cid read
                # decides (measured 2026-12-13: Emir claimed $43/d, venue
                # rates=None; a $1/d live pool would rank the same way).
                _precise = _venue_pool_rate_for(ctx, _cid_e)
                if _precise is not None and _precise <= 0.0:
                    if _cid_e not in _POOL_DEAD_LOGGED:
                        _POOL_DEAD_LOGGED.add(_cid_e)
                        # INFO: a definitive per-cid read excluded one
                        # candidate; exclusion is routine universe hygiene,
                        # recorded once per cid in the file log.
                        log.info(
                            f"[PORTFOLIO KKT] {_cid_e[:12]} claimed pool ${_claimed:.2f}/d "
                            f"but venue rates are empty (absent from live list, cutoff "
                            f"${_pool_cutoff:.2f}/d): pool dead; excluding candidate"
                        )
                    return None
                if _precise is not None:
                    enriched["daily_pool"] = _precise
                # _precise None (unreadable): claimed pool stands
    if not enriched.get("_venue_epoch_priced"):
        # Fresh market (no payout-derived D): the scanner snapshot is a
        # pre-deploy reading that fresh-market D outgrows within a minute
        # (measured 2026-12-13: snapshot D=4.42 at solve -> 24.4 by the
        # first epoch -> 44.3 by the second; priced share 78% vs 8%
        # realised). Adjust by the D dynamics measured from this DB's
        # fresh-phase epoch pairs: D_adj = max(D, D*ratio60, D+delta60).
        # With epoch history, the post-deploy epoch-D median (already
        # grown) replaces the snapshot outright. The venue
        # competitiveness aggregate then stamps only if higher still
        # (score-units regime >=20, so a ratio-shaped value never stamps).
        _cid_f = str(cand.get("condition_id") or "")
        _cur_d = _coerce_float(enriched.get("competing_score")) or 0.0
        _ep_med_d = float(_ep[1]) if _ep is not None and _ep[1] else 0.0
        _vr90 = _epoch_venue_ratio90(ctx)
        if _ep_med_d > 0.0:
            _adj_d = max(_cur_d, _ep_med_d)
            _dyn_txt = f"epoch-D median={_ep_med_d:.2f}"
            if _vr90 is not None:
                _adj_d = max(_adj_d, _ep_med_d * _vr90)
                _dyn_txt += f" x venue-ratio90 {_vr90:.2f}"
        elif _cur_d < 10.0:
            # Cohort-scoped: the p90 dynamics were measured on prev<10
            # snapshots; mature books (D>=10) grow ~1.0x (measured p50
            # 1.019) and must not be multiplied by the tiny-D tail factor.
            _ratio60, _delta60 = _epoch_d_dynamics(ctx)
            _adj_d = max(_cur_d, _cur_d * _ratio60, _cur_d + _delta60)
            _dyn_txt = f"snapshot x{_ratio60:.3f} / +{_delta60:.2f} (fresh-phase measured)"
            if _vr90 is not None:
                _adj_d = max(_adj_d, _cur_d * _vr90)
                _dyn_txt += f" x venue-ratio90 {_vr90:.2f}"
        else:
            _adj_d = _cur_d
            _dyn_txt = "mature snapshot unadjusted"
            if _vr90 is not None:
                _adj_d = max(_adj_d, _cur_d * _vr90)
                _dyn_txt = f"mature snapshot x venue-ratio90 {_vr90:.2f}"
        if _adj_d > _cur_d:
            enriched["competing_score"] = _adj_d
            enriched["conservative_competing_score"] = _adj_d
            if _cid_f not in _D_GROWTH_LOGGED:
                _D_GROWTH_LOGGED.add(_cid_f)
                log.debug(
                    f"[PORTFOLIO KKT] {_cid_f[:12]} fresh-D adjustment: "
                    f"D {_cur_d:.2f} -> {_adj_d:.2f} ({_dyn_txt})"
                )
        _comp_map = _live_competitiveness(ctx)
        _comp_val = (_comp_map or {}).get(_cid_f)
        _cur_d = _coerce_float(enriched.get("competing_score")) or 0.0
        if _comp_val is not None and _comp_val >= 20.0 and _comp_val > _cur_d:
            enriched["competing_score"] = _comp_val
            enriched["conservative_competing_score"] = _comp_val
            _cid_s = str(cand.get("condition_id") or "")
            if _cid_s not in _COMP_STAMP_LOGGED:
                _COMP_STAMP_LOGGED.add(_cid_s)
                log.debug(
                    f"[PORTFOLIO KKT] {_cid_s[:12]} competitiveness stamp: "
                    f"D {_cur_d:.2f} -> {_comp_val:.2f} (venue aggregate)"
                )
        elif _comp_val is not None:
            log.debug(
                f"[PORTFOLIO KKT] {str(cand.get('condition_id') or '')[:12]} "
                f"competitiveness not stamped: venue={_comp_val:.2f} scanner_D={_cur_d:.2f}"
            )
    _load_deploy_d_cache()
    _cached_d = _DEPLOY_D_MEASURED.get(str(cand.get("condition_id") or ""))
    if _cached_d is not None and time.time() - _cached_d[1] < _DEPLOY_D_TTL_S:
        _cur_cached = _coerce_float(enriched.get("competing_score")) or 0.0
        if _cached_d[0] > _cur_cached:
            enriched["competing_score"] = _cached_d[0]
            enriched["conservative_competing_score"] = _cached_d[0]
    return _apply_measured_fill_side(enriched)


def _gate_at_allocation(
    cand: Mapping[str, Any], allocation_usd: float, now: float
) -> str | None:
    """The exit gate's verdict on ``cand`` at the slice it would actually rest.

    The gate prices the flatten and adverse loss against the capital that is
    at risk. A candidate that passes at its scanner's provisional lot can still
    fail once the MILP funds it at a multiple of that lot, which is exactly the
    divergence that let the first solve open markets the switch then drained.
    Pricing the resting slice at ``capital / pair_cost`` shares reproduces the
    live slot's own quote sizing.
    """
    allocation = float(allocation_usd)
    if not math.isfinite(allocation) or allocation <= 0.0:
        return "non_positive_allocation"
    view = dict(cand)
    pair_cost = _coerce_float(cand.get("capital_per_share")) or 1.0
    existing = _coerce_float(cand.get("existing_capital_usd")) or 0.0
    resting = allocation + max(0.0, existing) if cand.get("already_active") else allocation
    if pair_cost > 0.0:
        view["quote_size"] = resting / pair_cost
    view["allocated_capital_usd"] = resting
    return gate_exit_reason(view, now)


def _gate_market_at_size(
    market: Mapping[str, Any],
    allocation_usd: float,
    quote_size: float,
    now: float,
    *,
    candidate: Mapping[str, Any] | None = None,
) -> str | None:
    """The gate on a resolved market at the exact sizing the cap produced.

    The resolved market carries the venue's book and lot; the scan candidate
    carries the measured yield and explicit event that the gate also needs.
    Neither alone is the whole picture, so the candidate is the base and the
    resolved market overrides every field it actually measured.
    """
    view: dict[str, Any] = dict(candidate) if candidate else {}
    view.update(market)
    view["allocated_capital_usd"] = float(allocation_usd)
    view["quote_size"] = float(quote_size)
    return gate_exit_reason(view, now)


def _net_basis_at_lot(market: dict[str, Any]) -> tuple[float, float, float, float, float]:
    """``(capital, reward, fill, net, marginal)`` USD/day for one parsed market."""
    capital = float(market.get("c_min") or 0.0)
    side = market.get("fill_side")
    stay, fill = (float(side[0]), float(side[1])) if side else (1.0, 0.0)
    payout = evaluate_market_payout(
        capital,
        market["P"],
        market["D"],
        market["alpha"],
        reward_floor_capital=capital,
    ) or 0.0
    reward = float(payout) * stay
    fill_usd = fill * capital
    if capital > 0.0:
        marginal = marginal_total_yield(
            capital, market["P"], market["D"], market["alpha"], stay, fill
        )
    else:
        marginal = market["P"] * market["alpha"] * stay / market["D"] + fill
    return capital, reward, fill_usd, reward + fill_usd, marginal


def _log_gate_and_idle(
    *,
    total_candidates: int,
    valid: list[dict[str, Any]],
    rejected: Mapping[str, str],
    plans: list[dict[str, Any]],
    result: Any,
    budget_usd: float,
) -> None:
    """State the gate's valid set once per solve, and any net-max idle cash."""
    reasons: dict[str, list[str]] = {}
    for cid, reason in rejected.items():
        reasons.setdefault(reason, []).append(cid)
    if reasons:
        detail = "; ".join(
            f"{reason}={len(cids)}[{','.join(c[:12] for c in cids[:5])}"
            f"{',...' if len(cids) > 5 else ''}]"
            for reason, cids in sorted(reasons.items())
        )
    else:
        detail = "none"
    allocated = sum(float(p.get("allocated_capital_usd") or 0.0) for p in plans)
    idle = max(0.0, float(budget_usd) - allocated)
    log.info(
        f"[PORTFOLIO KKT] Exit gate: valid={len(valid)}/{total_candidates} "
        f"candidates, excluded={len(rejected)} ({detail}); "
        f"funded={len(plans)}, allocated=${allocated:.2f}, idle=${idle:.2f}."
    )

    lam = getattr(result, "shadow_yield_floor_usd_per_usd_per_day", None)
    if idle <= 1e-9 or (lam is not None and float(lam) > 0.0):
        return
    funded_cids = {str(p.get("condition_id") or "") for p in plans}
    unfunded = [
        item
        for item in valid
        if str(item.get("condition_id") or "") not in funded_cids
    ]
    parsed: list[dict[str, Any]] = []
    try:
        parsed, _unmeasured = parse_candidates(
            unfunded, float(budget_usd), log_summary=False
        )
    except Exception as exc:  # noqa: BLE001 - observability must never fail a solve
        log.debug(f"[PORTFOLIO KKT] Net-max basis unavailable: {exc}")
    best = None
    if parsed:
        best = max(parsed, key=lambda m: _net_basis_at_lot(m)[4])
    last = min(plans, key=lambda p: float(p.get("expected_net_daily") or 0.0), default=None)
    if last is not None:
        alloc = last.get("allocation")
        cand = last.get("candidate") or {}
        stay = _coerce_float(cand.get("stay_fraction"))
        last_basis = (
            f"last funded {str(last.get('condition_id') or '')[:12]} "
            f"reward=${float(getattr(alloc, 'daily_reward_payout', 0.0) or 0.0):.4f}/day "
            f"stay={stay if stay is not None else float('nan'):.4f} "
            f"fill-risk=${float(getattr(alloc, 'expected_fill_yield_usd_per_day', 0.0) or 0.0):.4f}/day "
            f"net=${float(last.get('expected_net_daily') or 0.0):.4f}/day"
        )
    else:
        last_basis = "last funded none"
    if best is not None:
        cap, reward, fill_usd, net, marginal = _net_basis_at_lot(best)
        side = best.get("fill_side")
        stay = float(side[0]) if side else 1.0
        best_basis = (
            f"best unfunded {str(best['cand'].get('condition_id') or '')[:12]} at lot "
            f"${cap:.2f}: reward=${reward:.4f}/day stay={stay:.4f} "
            f"fill-risk=${fill_usd:.4f}/day net=${net:.4f}/day "
            f"marginal=${marginal:.4f}/$ /day"
        )
    else:
        best_basis = "best unfunded none (no gate-valid fundable lot)"
    water_text = (
        f"${float(lam):.6f}/$ /day"
        if lam is not None
        else "n/a (nothing funded, no water level)"
    )
    log.info(
        f"[PORTFOLIO KKT] Net-max stopped with ${idle:.2f} idle "
        f"(marginal water level {water_text}): "
        f"{last_basis}; {best_basis}."
    )


def solve_portfolio_milp(
    *,
    candidates: list[dict[str, Any]],
    budget_usd: float,
    skip_neg_risk: bool,
    excluded_conditions: set[str] | None = None,
    now: float | None = None,
    water_out: list[float] | None = None,
    ctx: RunContext | None = None,
) -> list[dict[str, Any]]:
    """Run the joint MILP across calm candidates and return funded plans.

    The candidate set is the *exit-gate valid* set, not the raw scan: every
    candidate is priced at its scanner lot first, then every funded slice is
    re-priced at the capital the MILP actually assigns to it. A slice the gate
    rejects at its assignment is removed and the same marginal solve is run on
    the remaining budget, so the capital it would have locked is redeployed to
    the next-best valid market instead of being stranded. The loop ends when
    no funded slice fails the gate; the gate's valid-set size and every
    exclusion reason are stated once per solve.
    """
    solve_now = time.time() if now is None else float(now)
    excluded = excluded_conditions or set()
    base: list[dict[str, Any]] = []
    rejected: dict[str, str] = {}
    for c in candidates:
        cid = str(c.get("condition_id") or "")
        if not cid or cid in excluded:
            continue
        raw = c.get("raw_market") or {}
        if skip_neg_risk and bool(raw.get("neg_risk") if isinstance(raw, dict) else False):
            continue
        item = _enrich_candidate_for_milp(c, ctx)
        if item is None:
            continue
        reason = gate_exit_reason(item, solve_now)
        if reason is not None:
            rejected[cid] = reason
            continue
        base.append(item)
    total_candidates = len(base) + len(rejected)
    if not base or budget_usd <= 0.0:
        _log_gate_and_idle(
            total_candidates=total_candidates,
            valid=base,
            rejected=rejected,
            plans=[],
            result=None,
            budget_usd=float(budget_usd),
        )
        return []

    allocator = LiquidityRewardsAllocator(reserve_pct=0.0)
    active = list(base)
    _interval_s = dynamic_scan_interval(float(budget_usd))
    # A solve that cannot prove itself inside 30s on the shrunk model
    # (segment-variable budget + never-feasible prune in milp.py) is not
    # given minutes: the 120-240s floors measured 2026-12-13 let one
    # allocation pass burn most of a scan interval and then re-solve in a
    # loop after every sizing refusal. 15s floor, 30s ceiling, interval
    # share only inside that band.
    _milp_time_limit_ms = (
        30_000
        if not math.isfinite(_interval_s)
        else max(15_000, min(30_000, int(_interval_s * 1000 * 0.8)))
    )
    result = None
    plans: list[dict[str, Any]] = []
    while active:
        result = allocator.optimize_allocation_milp(
            active,
            bankroll_usd=float(budget_usd),
            use_endogenous_reserve=False,
            time_limit_ms=_milp_time_limit_ms,
        )
        by_cid = {str(item.get("condition_id") or ""): item for item in active}
        plans = []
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
        if not plans:
            break
        failed = False
        for plan in plans:
            cid = str(plan.get("condition_id") or "")
            reason = _gate_at_allocation(
                plan["candidate"], float(plan["allocated_capital_usd"]), solve_now
            )
            if reason is not None:
                rejected[cid] = reason
                failed = True
        if not failed:
            break
        active = [item for item in active if str(item.get("condition_id") or "") not in rejected]
        if not active:
            # Every funded slice failed the gate at the capital the solve
            # assigned; there is no valid market left to redeploy into.
            result = None
            plans = []

    _log_gate_and_idle(
        total_candidates=total_candidates,
        valid=active,
        rejected=rejected,
        plans=plans,
        result=result,
        budget_usd=float(budget_usd),
    )
    if water_out is not None:
        water_out.append(
            float(result.shadow_yield_floor_usd_per_usd_per_day)
            if result is not None
            and result.shadow_yield_floor_usd_per_usd_per_day is not None
            else float("nan")
        )
    return plans


_GAMMA_URL_CLIENT: Any = None
_MARKET_URL_CACHE: dict[str, str] = {}
_MARKET_URL_ENABLED: bool = True


def set_market_url_enabled(enabled: bool) -> None:
    """Toggle Polymarket URL printing (``--no-market-url``; default on)."""
    global _MARKET_URL_ENABLED
    _MARKET_URL_ENABLED = bool(enabled)


def market_url(market: Mapping[str, Any]) -> str:
    """Polymarket event URL for a deployed market, best effort.

    Event slug wins (canonical route); falls back to the market slug,
    then one Gamma lookup by condition id. Empty when no slug is
    measured anywhere — callers print the URL only when non-empty
    rather than fabricating one. Cached per condition id.
    """
    if not _MARKET_URL_ENABLED:
        return ""
    cid = str(market.get("condition_id") or "")
    if cid and cid in _MARKET_URL_CACHE:
        return _MARKET_URL_CACHE[cid]
    slug = ""
    raw = market.get("raw_market") if isinstance(market.get("raw_market"), dict) else {}
    for src in (market, raw):
        events = src.get("events") if isinstance(src, dict) else None
        if isinstance(events, list) and events and isinstance(events[0], dict) and events[0].get("slug"):
            slug = str(events[0]["slug"])
            break
    if not slug and isinstance(raw, dict) and raw.get("slug"):
        slug = str(raw["slug"])
    if not slug and market.get("slug"):
        slug = str(market["slug"])
    if not slug and cid:
        try:
            global _GAMMA_URL_CLIENT
            if _GAMMA_URL_CLIENT is None:
                from polymarketbot.gamma import GammaClient

                _GAMMA_URL_CLIENT = GammaClient()
            row = _GAMMA_URL_CLIENT.market(cid)
            if row:
                evs = row.get("events") or []
                if evs and isinstance(evs[0], dict) and evs[0].get("slug"):
                    slug = str(evs[0]["slug"])
                elif row.get("slug"):
                    slug = str(row["slug"])
        except Exception:  # noqa: BLE001 - URL is operator convenience, never fatal
            slug = ""
    url = f"https://polymarket.com/event/{slug}" if slug else ""
    if cid:
        _MARKET_URL_CACHE[cid] = url
    return url


_FILL_RISK_WARNED_CIDS: set[str] = set()


def warn_if_fill_risk_unmeasured(market: Mapping[str, Any]) -> None:
    """Warn once per market deployed on assumed-zero fill risk.

    A market with no measured fills (cold-tier/static-table pricing or
    no fill side at all) enters the solve with fill risk priced at
    zero. That assumption must be loud at deployment: the real fill
    risk is unknown, not zero.
    """
    if market.get("fill_basis") == "per_market_intensity":
        # Fill risk priced from this market's own posterior history,
        # not the cohort table: measured on a per-market basis.
        return
    unmeasured = bool(
        market.get("fill_unmeasured") or market.get("trades_unmeasured")
    )
    if not unmeasured and market.get("p_fill") is None and market.get("stay_fraction") is None:
        unmeasured = True
    if not unmeasured:
        return
    cid = str(market.get("condition_id") or "")
    key = cid or str(market.get("question") or "")
    if key in _FILL_RISK_WARNED_CIDS:
        return
    _FILL_RISK_WARNED_CIDS.add(key)
    # WARNING, not CRITICAL: deployment on the cohort fallback is the
    # designed path (the static table prices cold-tier markets); abort
    # severity for a proceed-anyway decision just trains the operator to
    # ignore CRITICAL. Loud once per cid per process is the signal.
    log.warning(
        f"[FILL RISK] {str(market.get('question') or '')[:48]!r} "
        f"({cid[:12]}) deployed on COHORT fill-table fallback: no "
        "per-market fill measurement exists for this market (absent "
        "from the intensity artifact or insufficient data); assumed "
        "fill risk is UNKNOWN"
    )


def build_engine_for_market(
    ctx: RunContext,
    *,
    market: dict[str, Any],
    allocated_capital_usd: float,
    quote_sz: float,
    spread_off: float,
    comp_score: float | None,
) -> Any:
    """Construct one market's engine seeded with its MILP-allocated capital cap."""
    warn_if_fill_risk_unmeasured(market)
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
        "market_question": market.get("question") or payload.get("question"),
        "market_category": market.get("category") or payload.get("category"),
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


def _scanner_spread_fallback(market: dict[str, Any]) -> float | None:
    """Scanner-measured spread offset for a market, validated in-band.

    Mirrors the single-market switch fallback: the live-tape spread
    optimizer refuses every candidate without measured fills (dormant
    markets), while the scanner already priced that candidate from the
    static fill table. Only ever the measured scanner offset (published
    offset first, opt-k ticks second), never a guessed default.
    """
    raw = market.get("spread_offset_cents")
    if raw is None and market.get("opt_k_ticks") is not None and market.get("tick_size"):
        raw = float(market["opt_k_ticks"]) * float(market["tick_size"]) * 100.0
    try:
        off = float(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None
    if off is None or not (0.0 < off):
        return None
    max_spr = float(market.get("max_spread") or 0.0)
    return off if max_spr > 0.0 and off <= max_spr else None


def size_market_for_allocation(
    ctx: RunContext,
    *,
    market: dict[str, Any],
    allocation_usd: float,
    remaining_wallet_slack_usd: float,
    http_session: requests.Session | None = None,
    competing_score_override: float | None = None,
) -> tuple[float, float, float, dict[str, Any] | None, float | None] | None:
    """Measure spread offset and matched-pair size inside ``allocation_usd``.

    ``allocation_usd`` is a spending ceiling, not the size authority: the pair
    is first bounded by the measured reward/queue break-even
    (:func:`sizing.reward_bounded_pair_size`) so a small daily pool cannot fund
    a slice-sized resting fill, then fitted inside the allocation.

    ``competing_score_override`` is the freshest measured score the caller
    holds (``MarketSlot.comp_score``, refreshed from the venue epoch every
    reward interval). It wins over the copy cached on ``market`` so a resize
    prices the same score the venue last reported.

    Returns ``(quote_sz, spread_off, effective_cap, spread_policy, comp_score)`` or ``None``.
    """
    mid = float(market["mid_price"])
    # Refresh the mid from the live book before any lot math: the scan mid
    # can be a stale near-even default for thin candidates (measured
    # 2026-12-13: scan mid funded a 20sh lot whose live cheap leg at 3.2c
    # needs 31.25sh for the $1 notional floor, halting the slot unquoted
    # while the allocator kept re-funding it at the stale mid). The engine
    # enforces floors at quote prices on the live book, so the lot must be
    # priced there too. Cached WS book first; new candidates are not
    # subscribed yet, so fall back to one REST book read.
    _feed = getattr(ctx, "feed", None)
    _touch_bids: list[float] = []
    if _feed is not None:
        _live_mid: float | None = None
        try:
            _cached_book = getattr(_feed, "cached_book", None)
            for _tok_key in ("token_yes", "token_no"):
                _tok = str(market.get(_tok_key) or "")
                if not _tok:
                    continue
                _tok_book = _cached_book(_tok) if callable(_cached_book) else None
                _bids: list[float] = []
                _asks: list[float] = []
                if _tok_book is not None and _tok_book.bids and _tok_book.asks:
                    _bids = [float(p) for p in _tok_book.bids]
                    _asks = [float(p) for p in _tok_book.asks]
                else:
                    _snap = _feed.get_book_sync(_tok, max_retries=1)
                    if _snap is not None and _snap.bids and _snap.asks:
                        _bids = [float(lvl.price) for lvl in _snap.bids]
                        _asks = [float(lvl.price) for lvl in _snap.asks]
                if _bids:
                    _touch_bids.append(max(_bids))
                if _tok_key == "token_yes" and _bids and _asks:
                    _live_mid = (max(_bids) + min(_asks)) / 2.0
        except Exception as exc:  # noqa: BLE001 - scan mid remains the basis
            log.debug(f"[PORTFOLIO KKT] live mid refresh failed, keeping scan mid: {exc}")
            _live_mid = None
            _touch_bids = []
        if _live_mid is not None and 0.0 < _live_mid < 1.0:
            if abs(_live_mid - mid) > float(market.get("tick_size") or 0.0):
                log.info(
                    f"[PORTFOLIO KKT] {str(market.get('condition_id') or '')[:12]} "
                    f"mid refreshed {mid:.4f} -> {_live_mid:.4f} from live book "
                    "(scan mid stale)"
                )
            mid = _live_mid
            market["mid_price"] = _live_mid
    # Definitive pool truth at sizing time (funded candidates only, one CLOB
    # read): campaigns rotate/end between scans and the disk universe alone
    # funded Emir at $43/day while venue rewards.rates was None (measured
    # 2026-12-13: modelled $38/day at 89% share vs $0.0001 settled).
    _pool_detail: dict[str, Any] | None = None
    try:
        _pool_detail = ctx.clob_client.get_market(str(market.get("condition_id") or ""))
    except Exception as exc:  # noqa: BLE001 - scan pool stands when unreadable
        log.debug(f"[PORTFOLIO KKT] live pool check failed, keeping scan pool: {exc}")
    if _pool_detail:
        _raw_pool = (
            _pool_detail.get("raw")
            if isinstance(_pool_detail.get("raw"), dict)
            else _pool_detail
        )
        _rewards = _raw_pool.get("rewards") if isinstance(_raw_pool, dict) else None
        _rates = _rewards.get("rates") if isinstance(_rewards, dict) else None
        if not _rates:
            log.warning(
                f"[PORTFOLIO KKT] {str(market.get('condition_id') or '')[:12]} venue "
                "rewards.rates is None/empty (pool dead); refusing slice"
            )
            return None
        _live_pool = 0.0
        for _r in _rates:
            if isinstance(_r, dict):
                for _k in ("rewards_daily_rate", "rate_per_day"):
                    if _r.get(_k) is not None:
                        try:
                            _live_pool += float(_r[_k])
                        except (TypeError, ValueError):
                            pass
                        break
        if _live_pool > 0.0:
            market["daily_reward"] = _live_pool
    tick_usd = float(market["tick_size"])
    tick_c = float(market["tick_size_cents"])
    order_min = float(market.get("order_min_usd") or 0.0)
    min_sz = float(market["min_size"])
    comp_score = (
        float(competing_score_override)
        if competing_score_override is not None
        else market.get("competing_score_override")
    )
    spread_policy = market.get("live_spread_policy")
    measured_inputs: dict[str, float] | None = None
    _fallback_spread: float | None = None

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
            category=market.get("category"),
            fee_rate_bps=market.get("fee_rate_bps"),
        )
        if measured_inputs is None:
            # No live tape to measure spread inputs from (dormant
            # market): rest at the scanner-measured offset this
            # candidate was priced at. The fill side still carries its
            # measured basis (per-market posterior or cohort table,
            # warned at deployment when cohort).
            _fallback_spread = _scanner_spread_fallback(market)
            if _fallback_spread is None:
                return None
            spread_off = _fallback_spread
            spread_policy = None
            log.info(
                f"[PORTFOLIO KKT] {str(market.get('condition_id') or '')[:12]} "
                f"spread from scanner fallback {spread_off:.2f}c "
                "(no live tape for spread inputs)"
            )
        else:
            comp_score = float(measured_inputs["competing_score"])

    raw_size = ctx.deps.derive_quote_size(
        initial_cash=float(allocation_usd),
        mid_price=mid,
        min_size=min_sz,
        order_min_usd=order_min,
    )
    if raw_size <= 0.0:
        # ``derive_quote_size`` checks order_min_usd against $1.00 mid sum whereas
        # MILP activation lots and matched-pair quotes rest on two-sided bids
        # (yes_bid + no_bid < $1.00). Fall back to ``min_sz`` and let
        # ``matched_pair_quote_size`` + ``fit_pair_to_budget`` be authoritative.
        if min_sz > 0.0 and float(allocation_usd) + max(0.0, float(remaining_wallet_slack_usd)) > 0.0:
            raw_size = float(min_sz)
        else:
            log.warning(
                f"[PORTFOLIO KKT] {str(market.get('condition_id') or '')[:12]} "
                "raw pair size unmeasurable inside its slice; refusing to size"
            )
            return None

    _tier_off = market.get("tightness_spread_offset_cents")
    if (
        ctx.args.spread_offset is None
        and _fallback_spread is None
        and _tier_off is not None
        and _coerce_float(_tier_off) is not None
        and float(_tier_off) > 0.0
    ):
        # The MILP collapse already chose this distance jointly with the
        # allocation; resting a different one re-creates the priced-vs-
        # rested mismatch (the operator flag above still wins).
        spread_off = float(_tier_off)
        spread_policy = {"tightness_k_ticks": market.get("tightness_k_ticks")}
        log.debug(
            f"[PORTFOLIO KKT] {str(market.get('condition_id') or '')[:12]} "
            f"spread from tightness tier {spread_off:.2f}c "
            f"(k={market.get('tightness_k_ticks')}, joint optimum)"
        )
    elif ctx.args.spread_offset is None and _fallback_spread is None:
        assert measured_inputs is not None
        try:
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
        except SizingInputsUnmeasured:
            # Dormant candidate: no live fills history to optimize on.
            # Rest at the scanner-measured offset it was priced at
            # (validated in-band), exactly as the switch path does.
            fallback_off = _scanner_spread_fallback(market)
            if fallback_off is None:
                raise
            spread_off, spread_policy = fallback_off, None
            log.debug(
                f"[PORTFOLIO KKT] {str(market.get('condition_id') or '')[:12]} "
                f"spread from scanner fallback {spread_off:.2f}c "
                "(live tape unmeasured)"
            )

    # The MILP slice is a spending ceiling, not an economic reason to rest it.
    # Bound the pair by the measured reward/queue break-even: a small pool
    # against a large competing score cannot pay for the fills a slice-sized
    # pair attracts, however much capital the allocator granted it.
    cid_short = str(market.get("condition_id") or "")[:12]
    reward_cap: float | None = None
    quote_capped = False
    if (
        measured_inputs is not None
        and measured_inputs.get("fill_rows") is not None
        and "trades_per_min" in measured_inputs
    ):
        from polymarketbot.strategy.reward.scanner.venue import (
            estimate_pair_bid_queue_exposure,
        )

        q_ratio, q_level = estimate_pair_bid_queue_exposure(
            yes_token=market.get("token_yes"),
            no_token=market.get("token_no"),
            mid_yes=mid,
            spread_cents=float(spread_off),
            quote_size=float(raw_size),
            tick_size=float(tick_c) / 100.0,
        )
        if q_ratio is None:
            log.warning(
                f"[PORTFOLIO KKT] {cid_short} queue shield unmeasured "
                "(no cached L2 ladder); sizing on the depth table alone."
            )
        else:
            log.info(
                f"[PORTFOLIO KKT] {cid_short} queue shield ratio "
                f"{q_ratio:.3g} at level {float(q_level or 0.0):.0f}sh "
                f"for {float(raw_size):.0f}sh."
            )
        tail_cents = markout_tail_cents(
            float(tick_c) / 100.0, float(measured_inputs["fill_rows"].horizon_s)
        )
        # A quote in front of the touch (``queue_ratio == 0``: nothing resting
        # ahead of it) is filled by the first seller print, so its loss bound is
        # the measured high quantile, not CVaR95. The 2026-12-10 run priced such
        # a quote at CVaR95 2.53c and crossed out at 10.5c. When the tape
        # carries no worst-case cell the slice is priced on CVaR95 only after
        # the placement layer has backed the quote to the touch; log which.
        if q_ratio is not None and float(q_ratio) <= 1e-12:
            worst_cents = markout_worst_case_cents(
                float(tick_c) / 100.0,
                float(measured_inputs["fill_rows"].horizon_s),
            )
            if worst_cents is not None and worst_cents > float(tail_cents or 0.0):
                log.info(
                    f"[PORTFOLIO KKT] {cid_short} front-of-queue: tail "
                    f"{float(tail_cents or 0.0):.2f}c -> measured worst-case "
                    f"{worst_cents:.2f}c (tick={float(tick_c) / 100.0:g}, "
                    f"horizon={float(measured_inputs['fill_rows'].horizon_s):g}s)."
                )
                tail_cents = worst_cents
            elif worst_cents is None:
                log.warning(
                    f"[PORTFOLIO KKT] {cid_short} front-of-queue with no measured "
                    "high-quantile tail (p99/max); the placement layer will join "
                    "the touch instead of resting at queue_ahead == 0."
                )
        tail_cents = max(
            tail_cents or 0.0, float(market.get("range_1h_cents") or 0.0)
        ) or None
        # Publish what this cap actually priced so the next solve (same pass)
        # charges the same queue shield and tail to the same market, instead of
        # re-deriving the allocation from the scan snapshot.
        if q_ratio is not None and float(raw_size) > 0.0:
            market["measured_queue_ratio"] = float(q_ratio)
            market["measured_queue_level_shares"] = float(q_level or 0.0)
            market["measured_queue_quote_size_shares"] = float(raw_size)
        if tail_cents is not None:
            market["measured_tail_markout_cents"] = float(tail_cents)
        maker_fee = measured_inputs.get("maker_fee_usd_per_share")
        if maker_fee is None:
            log.warning(
                f"[PORTFOLIO KKT] {cid_short} measured fill side carries no maker fee; "
                "refusing the slice rather than pricing its fills at zero."
            )
            return None
        maker_fee_usd_per_share = float(maker_fee)
        reward_cap, cap_reason = _sizing_mod.reward_bounded_pair_size(
            mid_price=mid,
            max_spread_cents=float(market["max_spread"]),
            spread_offset_cents=float(spread_off),
            tick_size_cents=tick_c,
            daily_reward_pool=float(market["daily_reward"]),
            competing_score=float(measured_inputs["competing_score"]),
            maker_fee_usd_per_share=float(maker_fee_usd_per_share),
            trades_per_min=float(measured_inputs["trades_per_min"]),
            fill_rows=measured_inputs["fill_rows"],
            min_floor_size=min_sz,
            queue_ratio=q_ratio,
            queue_level_size_shares=q_level,
            quote_size_shares=float(raw_size),
            tail_markout_cents=tail_cents,
            condition_id=str(market["condition_id"]),
            category=market.get("category"),
            fee_rate_bps=market.get("fee_rate_bps"),
        )
        if reward_cap <= 0.0:
            log.warning(
                f"[PORTFOLIO KKT] {cid_short} has no reward-funded pair size: {cap_reason}; "
                "dropping the slice instead of resting fill risk for unpaid reward."
            )
            return None
        if reward_cap + 1e-9 < raw_size:
            log.info(
                f"[PORTFOLIO KKT] {cid_short} allocation ceiling {raw_size:.0f} -> "
                f"{reward_cap:.0f} reward-funded shares (allocation "
                f"${float(allocation_usd):.2f} is only the ceiling): {cap_reason}."
            )
            raw_size = float(reward_cap)
            quote_capped = True

    pair_size, pair_cost = matched_pair_quote_size(
        configured_size=raw_size,
        mid_price=mid,
        spread_offset_cents=spread_off,
        tick_size=tick_usd,
        min_order_usd=order_min,
    )
    if quote_capped and reward_cap is not None and pair_size > reward_cap + 1e-9:
        log.warning(
            f"[PORTFOLIO KKT] {cid_short}: the venue's {pair_size:.0f}-share lot/minimum "
            f"exceeds the reward/queue break-even {reward_cap:.0f} shares; dropping the "
            "slice rather than quoting at a measured loss."
        )
        return None
    min_floor_size, _ = matched_pair_quote_size(
        configured_size=max(1.0, min_sz),
        mid_price=mid,
        spread_offset_cents=spread_off,
        tick_size=tick_usd,
        min_order_usd=order_min,
    )
    pair_budget = float(allocation_usd)
    if quote_capped and pair_size > 0.0:
        pair_budget = min(pair_budget, pair_size * (pair_cost / pair_size))
    max_wallet_for_slot = float(allocation_usd) + max(0.0, float(remaining_wallet_slack_usd))
    pair_size, pair_cost, effective_cap = fit_pair_to_budget(
        pair_size=pair_size,
        pair_cost=pair_cost,
        budget_usd=pair_budget,
        total_wallet_usd=max_wallet_for_slot,
        min_floor_size=min_floor_size,
        allow_resize=True,
    )
    if pair_size <= 0.0:
        # ``fit_pair_to_budget`` reports 0 when even the venue's integer lot
        # cannot be funded inside this slice plus its slack. No quote emitted
        # from this slot could clear the floor, so the caller must drop or
        # drain it instead of quoting a sub-lot size.
        log.warning(
            f"[PORTFOLIO KKT] {cid_short} venue lot unfundable inside slice "
            f"${float(allocation_usd):.2f} (+slack ${max(0.0, float(remaining_wallet_slack_usd)):.2f}); refusing to size"
        )
        return None
    if pair_cost > effective_cap + 1e-9:
        log.warning(
            f"[PORTFOLIO KKT] {cid_short} pair cost ${pair_cost:.2f} exceeds "
            f"effective cap ${effective_cap:.2f}; refusing to size"
        )
        return None
    if _touch_bids:
        # The engine rests at the touch (queue-aware pricing walks to the
        # touch/back-of-queue), not at the modelled mid-offset bid the lot
        # above was priced on. On wide thin books those differ by multiples:
        # measured 2026-12-13 twice (actual best bids 0.3c/1c against
        # modelled ~5c bids) the fitted pair was sub-floor at the touch and
        # the slot sat unquoted while the allocator kept re-funding it.
        # Price the floor at the actual touch bids (one tick under for
        # post-only landing) and refuse the slice when even the fitted
        # count cannot clear it.
        _touch_floor = _sizing_mod.minimum_pair_shares(
            rewards_min_size=min_sz,
            min_order_usd=order_min,
            leg_prices=[max(tick_usd, b - tick_usd) for b in _touch_bids],
        )
        if _touch_floor > pair_size + 1e-9:
            log.warning(
                f"[PORTFOLIO KKT] {cid_short} live touch lot {_touch_floor:.2f}sh "
                f"(touch bids {_touch_bids}) exceeds fitted {pair_size:.2f}sh; "
                "refusing the slice instead of resting a sub-floor pair the "
                "engine must halt unquoted"
            )
            return None
    # Deploy-time D re-measure: the scan snapshot is 60-180s old by sizing
    # time and fresh-market D outgrows it within a minute (measured
    # 2026-12-13: snapshot 4.42 -> epoch 24.4/44.3). Re-score both books
    # now; the refreshed dedup score feeds later passes via comp_score.
    try:
        from polymarketbot.strategy.reward.scanner.venue import (
            compute_pair_competing_bounds,
            get_real_l2_score,
        )

        _max_spr_s = _coerce_float(market.get("max_spread")) or 0.0
        _tok_y = str(market.get("token_yes") or "")
        _tok_n = str(market.get("token_no") or "")
        if http_session is not None and _tok_y and _max_spr_s > 0.0:
            _sy, _qy, _my = get_real_l2_score(http_session, _tok_y, _max_spr_s)
            _sn, _qn = None, None
            if _tok_n:
                _sn, _qn, _mn = get_real_l2_score(http_session, _tok_n, _max_spr_s)
            if _sy is not None and (_tok_n == "" or _sn is not None):
                _eff, _dedup, _qual = compute_pair_competing_bounds(
                    yes_token=_tok_y,
                    no_token=_tok_n or None,
                    score_yes=float(_sy),
                    qual_yes=float(_qy or 0.0),
                    score_no=float(_sn) if _sn is not None else None,
                    qual_no=float(_qn) if _qn is not None else None,
                    mid_yes=_my,
                )
                if _dedup > 0.0 and (comp_score is None or abs(_dedup - comp_score) > 1e-9):
                    log.debug(
                        f"[PORTFOLIO KKT] {cid_short} deploy-time D re-measure: "
                        f"{comp_score if comp_score is not None else 0.0:.2f} -> {_dedup:.2f}"
                    )
                    comp_score = float(_dedup)
                    _full_cid_d = str(market.get("condition_id") or "")
                    if _full_cid_d:
                        _DEPLOY_D_MEASURED[_full_cid_d] = (float(_dedup), time.time())
                        _save_deploy_d_cache()
    except Exception as exc:  # noqa: BLE001 - keep scan score on failure
        log.debug(f"[PORTFOLIO KKT] {cid_short} deploy-time D re-measure skipped: {exc}")
    return pair_size, spread_off, effective_cap, spread_policy, (
        None if comp_score is None else float(comp_score)
    )


def plan_live_portfolio(
    ctx: RunContext,
    *,
    find_markets: Any = None,
) -> list[dict[str, Any]]:
    """Discover candidates, solve the global joint MILP and size viable slots.

    Evaluates the full screened EV-positive universe (no candidate truncation,
    no deterministic catalyst pre-filter) while honoring AI-verified pre-event
    exit windows and active timed cooldowns, and iteratively re-solves MILP when
    slices are rejected so capital is deployed optimally on tick 0.
    """
    scanner = find_markets or find_optimal_lp_markets
    # The CTF client is the authority on settlement paths: a direct EOA merges
    # through the adapter, so it must not be filtered like a keyless wallet.
    skip_neg_risk = (not ctx.dry_run) and not neg_risk_settlement_available(
        ctx.clob_client, getattr(ctx, "ctf_client", None)
    )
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

    startup_pool: list[dict[str, Any]] = []
    for c in candidates:
        cid = str(c.get("condition_id") or "")
        if cid and gate_exit_reason(c, now) is not None:
            continue
        startup_pool.append(c)

    cooldown_cids = active_cooldown_cids(ctx, now)
    base_excluded = set(getattr(ctx, "switch_excluded_conditions", set())) | cooldown_cids
    unviable_cids: set[str] = set()
    pass_refusals: dict[str, str] = {}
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
                for key in (
                    "fill_horizon_s",
                    "measured_queue_ratio",
                    "measured_queue_level_shares",
                    "measured_queue_quote_size_shares",
                    "measured_tail_markout_cents",
                ):
                    value = slot_info["market"].get(key)
                    if value is not None:
                        orig_cand[key] = value
                solve_pool.append(orig_cand)
            for c in startup_pool:
                cid = str(c.get("condition_id") or "")
                if not cid or cid in accepted_by_cid or cid in unviable_cids:
                    continue
                solve_pool.append(c)

            plans = _profiling.timed(
                f"plan_portfolio/milp_solve_pass{_pass}",
                lambda: solve_portfolio_milp(
                    candidates=solve_pool,
                    budget_usd=remaining_budget,
                    skip_neg_risk=skip_neg_risk,
                    excluded_conditions=base_excluded | unviable_cids,
                    now=now,
                    ctx=ctx,
                ),
            )
            if not plans:
                if accepted_by_cid:
                    prior_usd = sum(
                        float(s["allocated_capital_usd"]) for s in accepted_by_cid.values()
                    )
                    top_reasons = "; ".join(
                        f"{cid[:12]}: {reason}"
                        for cid, reason in list(pass_refusals.items())[:3]
                    ) or "none recorded this cycle (see preceding MILP gate line)"
                    log.error(
                        f"[PORTFOLIO PASS] pass {_pass} funded 0 while "
                        f"{len(accepted_by_cid)} markets already funded "
                        f"(${prior_usd:.2f}); retaining the prior funded allocation, "
                        f"never replacing it with $0. Top refusals: {top_reasons}"
                    )
                break
            # A single-plan solve is a legitimate MILP outcome (one market
            # takes the whole budget at a small bankroll); the optimizer
            # decides the slot count, so no hand guard discards it into
            # the single-market auto-select fallback.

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
                        # The slot's refreshed score, not the scan snapshot the
                        # market copy still carries.
                        competing_score_override=existing.get("comp_score"),
                    )
                    if sized is None:
                        continue
                    quote_sz, spread_off, effective_cap, spread_policy, comp_score = sized
                    gate_reason = _gate_market_at_size(
                        existing["market"],
                        effective_cap,
                        quote_sz,
                        now,
                        candidate=cand_by_cid.get(cid) or plan.get("candidate"),
                    )
                    if gate_reason is not None:
                        log.debug(
                            f"[PORTFOLIO KKT] Exit gate drops {cid[:12]} at "
                            f"${effective_cap:.2f}/{quote_sz:.0f}sh: {gate_reason}; "
                            "freeing its slice to the next valid market."
                        )
                        accepted_by_cid.pop(cid, None)
                        unviable_cids.add(cid)
                        pass_refusals[cid] = f"exit gate at size: {gate_reason}"
                        progressed = True
                        continue
                    # Refresh the stored expected payout on every re-solve: it
                    # is a per-day rate for the current slice, not an increment.
                    # (Was += inside the resize branch only: repeated scans
                    # inflated it without bound — dashboard pace inherited the
                    # sum — and non-resizing re-solves never refreshed it.)
                    existing["market"]["expected_payout_usd"] = float(
                        plan["expected_net_daily"]
                    )
                    if effective_cap > old_cap + 1e-6:
                        slack_remaining = max(0.0, slack_remaining - max(0.0, effective_cap - target_cap))
                        existing["allocated_capital_usd"] = float(effective_cap)
                        existing["quote_sz"] = float(quote_sz)
                        existing["spread_off"] = float(spread_off)
                        existing["spread_policy"] = spread_policy
                        existing["comp_score"] = comp_score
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
                        ctf_client=getattr(ctx, "ctf_client", None),
                    )
                except (SystemExit, ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                    return cid_i, "exclude_error", exc
                if market_i["neg_risk"] and not ctx.dry_run and not neg_risk_settlement_available(
                    ctx.clob_client, getattr(ctx, "ctf_client", None)
                ):
                    return cid_i, "exclude_neg_risk", None
                apply_candidate_metadata_to_market(
                    market_i,
                    cand_i,
                    expected_net_daily=float(plan_item["expected_net_daily"]),
                )
                for _spread_key in ("spread_offset_cents", "opt_k_ticks"):
                    if market_i.get(_spread_key) is None and cand_i.get(_spread_key) is not None:
                        market_i[_spread_key] = cand_i[_spread_key]
                try:
                    sized_i = size_market_for_allocation(
                        ctx,
                        market=market_i,
                        allocation_usd=float(plan_item["allocated_capital_usd"]),
                        remaining_wallet_slack_usd=0.0,
                        http_session=session,
                        # The solved candidate's measured score (micro-validated
                        # for waitlist entries), never the older market copy.
                        competing_score_override=_coerce_float(
                            (cand_i or {}).get("competing_score")
                        ),
                    )
                except SizingInputsUnmeasured as exc:
                    # One market's missing measurement must not abort the portfolio:
                    # refuse that market for this cycle and fund the priceable set.
                    return cid_i, "exclude_unmeasured", exc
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
                        thread_name_prefix="milp-resolve",
                    ) as pool:
                        batch_results = list(pool.map(_resolve_and_size_new, new_plans))

                for cid, status, payload in batch_results:
                    if status == "exclude_error":
                        log.warning(f"[PORTFOLIO KKT] Skipping {cid[:12]}: {payload}")
                        ctx.switch_excluded_conditions.add(cid)
                        unviable_cids.add(cid)
                        pass_refusals[cid] = f"resolve/size error: {payload}"
                        progressed = True
                        continue
                    if status == "exclude_unmeasured":
                        log.warning(
                            f"[PORTFOLIO KKT] Skipping {cid[:12]}: unmeasured input: {payload}"
                        )
                        unviable_cids.add(cid)
                        pass_refusals[cid] = f"unmeasured input: {payload}"
                        progressed = True
                        continue
                    if status == "exclude_neg_risk":
                        ctx.switch_excluded_conditions.add(cid)
                        unviable_cids.add(cid)
                        pass_refusals[cid] = "neg-risk settlement unavailable"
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
                            competing_score_override=_coerce_float(
                                (plan.get("candidate") or {}).get("competing_score")
                            ),
                        )
                    if sized is None:
                        log.warning(
                            f"[PORTFOLIO KKT] {cid[:12]} cannot fit matched pair inside "
                            f"${plan['allocated_capital_usd']:.2f} allocation; dropping slice."
                        )
                        unviable_cids.add(cid)
                        pass_refusals[cid] = "cannot fit matched pair inside allocation"
                        progressed = True
                        continue
                    quote_sz, spread_off, effective_cap, spread_policy, comp_score = sized
                    _vr90 = _epoch_venue_ratio90(ctx)
                    _d_solve = _coerce_float(
                        (plan.get("candidate") or {}).get("competing_score")
                    )
                    if (
                        _vr90 is not None
                        and comp_score is not None
                        and _d_solve is not None
                        and _d_solve > 0.0
                        and float(comp_score) > _d_solve * _vr90
                    ):
                        log.warning(
                            f"[PORTFOLIO KKT] {cid[:12]} deploy-time D "
                            f"{float(comp_score):.2f} exceeds solved D "
                            f"{_d_solve:.2f} x venue-ratio90 {_vr90:.2f}; "
                            "dropping slot this cycle (stale-D prediction unreliable)."
                        )
                        unviable_cids.add(cid)
                        pass_refusals[cid] = "deploy-time D spike beyond venue-ratio90"
                        progressed = True
                        continue
                    gate_reason = _gate_market_at_size(
                        market,
                        effective_cap,
                        quote_sz,
                        now,
                        candidate=plan.get("candidate"),
                    )
                    if gate_reason is not None:
                        log.debug(
                            f"[PORTFOLIO KKT] Exit gate drops {cid[:12]} at "
                            f"${effective_cap:.2f}/{quote_sz:.0f}sh: {gate_reason}; "
                            "freeing its slice to the next valid market."
                        )
                        unviable_cids.add(cid)
                        pass_refusals[cid] = f"exit gate at size: {gate_reason}"
                        progressed = True
                        continue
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
    if not resolved_slots:
        return []

    from polymarketbot.live.supervisor.milp_cache import ContinuousMilpCache

    cache = getattr(ctx, "milp_cache", None)
    if cache is None:
        cache = ContinuousMilpCache()
        ctx.milp_cache = cache
    enriched_pool: list[dict[str, Any]] = []
    for c in startup_pool:
        cid_c = str(c.get("condition_id") or "")
        if not cid_c or cid_c in (base_excluded | unviable_cids):
            continue
        item = _enrich_candidate_for_milp(c, ctx)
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

    log.log("NOTIFY", 
        f"[PORTFOLIO KKT] Allocating ${sum(s['allocated_capital_usd'] for s in resolved_slots):.2f} "
        f"across {len(resolved_slots)} markets (cap ${ctx.trading_bankroll:.2f}): "
        + ", ".join(
            f"{str(s['market'].get('question', ''))[:24]} (${s['allocated_capital_usd']:.2f}, "
            f"{s['quote_sz']:.0f}sh @ {s['spread_off']:.2f}c) {market_url(s['market'])}"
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
    """Build MILP allocator inputs from a live active ``MarketSlot``."""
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
        "yes_token": mkt.get("token_yes"),
        "no_token": mkt.get("token_no"),
        "quote_size": _coerce_float(mkt.get("quote_size")),
    }
    for key in (
        "p_fill",
        "stay_fraction",
        "fill_yield_usd_per_usd_per_day",
        "fill_horizon_s",
        # Gate inputs the slot market carries: without them the re-solve would
        # drop an already-open market as unpriceable instead of judging it.
        "explicit_event_ts",
        "explicit_event_utc",
        "explicit_event_source",
        "daily_reward_payout",
        "net_yield_per_dollar",
        "conservative_net_daily",
        "net_expected_yield",
        # The cap path's own fresh ladder + tail measurement for this slot, so
        # every re-solve prices exactly the market the sizer will price.
        "measured_queue_ratio",
        "measured_queue_level_shares",
        "measured_queue_quote_size_shares",
        "measured_tail_markout_cents",
    ):
        if mkt.get(key) is not None:
            cand[key] = mkt[key]
    if as_incremental:
        cand["already_active"] = True
        cand["existing_capital_usd"] = float(slot.allocated_capital_usd)
    if as_drawdown:
        cand["max_capital_usd"] = float(slot.allocated_capital_usd)
    _measure_candidate_queue(cand)
    return _apply_measured_fill_side(cand)


def plan_capital_under_caps(
    *,
    solve: Any,
    candidates: list[dict[str, Any]],
    budget_usd: float,
    size: Any,
    min_step_usd: float,
) -> tuple[list[tuple[dict[str, Any], float]], list[str]]:
    """Solve, apply each plan's measured cap, and re-solve the capital a cap frees.

    ``solve(candidates, budget)`` returns ranked plans; ``size(plan)`` returns
    the dollars the caller can actually deploy (``None``/``0`` when the
    measured cap refuses the slice). A refused plan's capital is returned to
    the same solve and the next-best candidate is funded immediately, so a cap
    rejection never idles capital for a whole 60 s cycle. A candidate is tried
    once per call, so each pass retires at least one candidate and the loop
    terminates on the budget, the candidate set or "nothing progressed".
    """
    remaining = max(0.0, float(budget_usd))
    tried: set[str] = set()
    rejected: set[str] = set()
    accepted: list[tuple[dict[str, Any], float]] = []
    best_allocation_usd = 0.0
    while remaining + 1e-9 >= float(min_step_usd):
        pool = [
            c
            for c in candidates
            if str(c.get("condition_id") or "") not in tried
        ]
        if not pool:
            break
        plans = solve(pool, remaining) or []
        accepted_before = len(accepted)
        progressed = False
        for plan in plans:
            cid = str(plan.get("condition_id") or "")
            if not cid or cid in tried:
                continue
            tried.add(cid)
            progressed = True
            cap = size(plan)
            if cap is None or float(cap) <= 0.0:
                rejected.add(cid)
                continue
            cap = float(cap)
            accepted.append((plan, cap))
            remaining = max(0.0, remaining - cap)
        if len(accepted) == accepted_before and accepted:
            prior_usd = sum(float(cap) for _plan, cap in accepted)
            top_refused = ", ".join(sorted(rejected)[:3]) or "none"
            log.error(
                "[PORTFOLIO PASS] re-solve funded 0 new markets after "
                f"{len(accepted)} already funded (${prior_usd:.2f}); retaining the "
                f"prior funded allocation, never replacing it with $0. "
                f"Top refusal cids (size refused): {top_refused}"
            )
            break
        best_allocation_usd = max(
            best_allocation_usd, sum(float(cap) for _plan, cap in accepted)
        )
        if not progressed:
            break
    return accepted, sorted(rejected)


def sync_engine_capital_limits(
    eng: Any,
    *,
    allocated_cap_usd: float,
    total_wallet_usd: float,
    quote_size: float,
    spread_offset_cents: float | None = None,
    now: float | None = None,
    account_portfolio_cap_usd: float | None = None,
) -> None:
    """Propagate updated dynamic budget & symmetric pair size into ``eng`` and risk limits.

    ``account_portfolio_cap_usd`` is the account's deployable budget; the risk
    gate sums portfolio inventory across every slot on the wallet, so the
    ceiling must be the account book, not this slot's slice.
    """
    ts = now if now is not None else time.time()
    # realized_pnl is already net of fees.
    pnl_now = float(getattr(eng, "realized_pnl", 0.0) or 0.0)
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
        # Portfolio/event inventory is summed across every slot on the wallet
        # (live/engine/accounting.py), so its ceiling is the account policy,
        # never this slot's slice: a per-slot ``cap`` made an event's shared
        # ceiling one slice's worth of capital.
        account_policy = RiskConfig(
            total_bankroll_usd=max(0.0, float(total_wallet_usd))
        )
        cfg.max_portfolio_inventory_usd = max(
            cap,
            float(
                account_portfolio_cap_usd
                if account_portfolio_cap_usd is not None
                else cap
            ),
        )
        cfg.max_event_inventory_usd = account_policy.max_event_inventory_usd
        cfg.max_event_position_cost_usd = account_policy.max_event_position_cost_usd
        cfg.max_position_shares_per_token = max(float(quote_size), round(cap / tick, 1))
        if getattr(eng, "_portfolio_coordinator", None) is not None:
            dd_pct = float(getattr(cfg, "max_drawdown_pct", 0.10) or 0.10)
            dl_pct = float(getattr(cfg, "daily_loss_limit_pct", 0.05) or 0.05)
            if cap > 0.0:
                cfg.max_drawdown_usd = round(cap * dd_pct, 2)
                cfg.daily_loss_limit_usd = round(cap * dl_pct, 2)
    if rm is not None:
        # The breaker's percentage is measured against the capital it protects:
        # this slot's slice here, the whole bankroll on a standalone runner.
        st = getattr(rm, "portfolio_state", None)
        if st is not None:
            st.bankroll_usd = max(0.0, float(allocated_cap_usd))
        # A matched pair is two orders (YES + NO) and each must clear the
        # venue's per-order USDC minimum, so no viable pair can be smaller than
        # 2 x that minimum. A daily-loss floor below it would halt a slot on a
        # mark swing smaller than one order it is required to place.
        min_order_usd = float(getattr(eng, "min_order_usd", 0.0) or 0.0)
        rm.daily_loss_floor_usd = 2.0 * min_order_usd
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
        competing_score_override=getattr(slot, "comp_score", None),
    )
    held_cost = _slot_inventory_cost(slot)
    if sized is None:
        slot.draining = True
        slot.drain_reason = "budget_drawdown"
        slot.drain_finalize_kicked = False
        if held_cost > 0.0:
            # Keep enough budget for the inventory already on the book so the
            # de-skew path can still price and flatten it; the reward bound is
            # a limit on new risk, not a way to strand an existing position.
            funded_cap = max(float(target_cap_usd), held_cost)
            slot.allocated_capital_usd = funded_cap
            eng = slot.engine
            rm = getattr(eng, "risk_manager", None)
            rm_state = getattr(rm, "portfolio_state", None) if rm is not None else None
            if rm_state is not None:
                eng._dynamic_budget_cap = funded_cap
                carried_pnl = _engine_carried_pnl(eng)
                slot_equity = funded_cap + carried_pnl
                eng.initial_equity = funded_cap
                rm_state.bankroll_usd = funded_cap
                rm_state.day_start_equity_usd = slot_equity
                rm_state.current_equity_usd = slot_equity
            sync_engine_capital_limits(
                eng,
                allocated_cap_usd=funded_cap,
                total_wallet_usd=float(ctx.total_wallet),
                quote_size=float(slot.quote_sz),
                spread_offset_cents=float(slot.spread_off),
                now=ts,
                account_portfolio_cap_usd=_coerce_float(
                    getattr(ctx, "trading_bankroll", None)
                ),
            )
            log.info(
                f"[PORTFOLIO BUDGET] {slot.condition_id[:12]} reward bound cannot fund "
                f"a new pair at ${target_cap_usd:.2f}, but ${held_cost:.2f} of inventory "
                f"is held; keeping the slice funded at ${funded_cap:.2f} for de-skew."
            )
        if hasattr(slot.engine, "halt_trading"):
            slot.engine.halt_trading("budget drawdown", cancel=False)
        log.info(
            f"[PORTFOLIO BUDGET] {slot.condition_id[:12]} below min pair size at "
            f"${target_cap_usd:.2f}; draining two-sidedly."
        )
        return False

    quote_sz, spread_off, effective_cap, spread_policy, comp_score = sized
    if held_cost > effective_cap:
        log.info(
            f"[PORTFOLIO BUDGET] {slot.condition_id[:12]} reward bound ${effective_cap:.2f} "
            f"is below the ${held_cost:.2f} inventory already held; keeping the slice at "
            "the held cost so the one-sided sleeve stays funded for de-skew."
        )
        effective_cap = held_cost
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
    slot.pnl_baseline = float(getattr(eng, "realized_pnl", 0.0) or 0.0)
    rm = getattr(eng, "risk_manager", None)
    rm_state = getattr(rm, "portfolio_state", None) if rm is not None else None
    if rm_state is not None:
        # Capital reallocation changes the slot budget, not its trading PnL.
        # The anchor becomes the new slice; the risk baseline is the slice plus
        # the PnL the slot carries in (realized + mark, fees already netted),
        # never a transient equity read, so a resize cannot restart the
        # daily-loss window at a number the shared cash happened to show.
        prior_dd = max(0.0, float(rm_state.peak_equity_usd) - float(rm_state.current_equity_usd))
        eng._dynamic_budget_cap = float(effective_cap)
        carried_pnl = _engine_carried_pnl(eng)
        slot_equity = float(effective_cap) + carried_pnl
        eng.initial_equity = float(effective_cap)
        rm_state.bankroll_usd = float(effective_cap)
        rm_state.peak_equity_usd = slot_equity + prior_dd
        rm_state.day_start_equity_usd = slot_equity
        rm_state.current_equity_usd = slot_equity
    sync_engine_capital_limits(
        eng,
        allocated_cap_usd=float(effective_cap),
        total_wallet_usd=float(ctx.total_wallet),
        quote_size=float(quote_sz),
        spread_offset_cents=float(spread_off),
        now=ts,
        account_portfolio_cap_usd=_coerce_float(
            getattr(ctx, "trading_bankroll", None)
        ),
    )
    log.info(
        f"[PORTFOLIO BUDGET] Resized {slot.condition_id[:12]} "
        f"${old_cap:.2f} -> ${effective_cap:.2f} ({old_sz:.0f} -> {quote_sz:.0f}sh two-sided)."
    )
    # A successful resize proves the slot funds its venue lot again.
    # The insufficient-lot-cash halt is sticky (``trading_enabled=False``
    # until ``resume_trading``), and no other path cleared it: live
    # 2026-12-13 00:15 left the slot allocated $41.96 with $42.31 free
    # yet HALTED with 0 orders and user_score 0 epochs until restart.
    if (
        not getattr(eng, "trading_enabled", True)
        and str(getattr(eng, "halt_reason", "") or "") == "insufficient lot cash"
        and not slot.draining
        and not slot.market_halt_done
        and callable(getattr(eng, "resume_trading", None))
    ):
        if eng.resume_trading():
            log.log("NOTIFY", 
                f"[PORTFOLIO] {slot.condition_id[:12]} lot funded again at "
                f"${effective_cap:.2f}; insufficient-lot-cash halt cleared, "
                "quoting resumes."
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
    - **Drawdown** (committed > target): solves MILP/MILP over active slots under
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
    # Capital is only free once the slot is closed, not when it starts
    # draining: a draining slot's quotes still lock collateral while it
    # unwinds. Counting committed capital from active slots alone let the
    # growth branch allocate the same dollars twice, and the portfolio's
    # locked cash then exceeded the sizing cap (gate #14: 87.02% vs 85%).
    committed_total = sum(
        float(s.allocated_capital_usd)
        for s in (getattr(ctx, "slots", None) or [])
        if not s.market_halt_done
    )
    active_by_cid = {s.condition_id: s for s in active_slots}
    excluded = set(getattr(ctx, "switch_excluded_conditions", set())) | active_cooldown_cids(
        ctx, now
    )

    # Operator tolerance: up to $0.50 either way around the cap is
    # treated as on-target (allocations are cent/lot-rounded; a few
    # cents of excess must not enter the drawdown branch at startup).
    if committed_cap > target_budget + 0.50 and active_slots:
        active_cands = [
            cand
            for s in active_slots
            if (cand := _active_slot_candidate(s, as_drawdown=True)) is not None
        ]
        if not active_cands:
            return []
        plans = solve_portfolio_milp(
            candidates=active_cands,
            budget_usd=target_budget,
            skip_neg_risk=False,
            now=now,
        )
        plan_by_cid = {p["condition_id"]: p for p in plans}
        if not plans and active_slots:
            # Once per distinct stuck book, not every pass: re-entering
            # this branch each scan while the solve retains the book is
            # the retained state, not a new failure (2026-12-13 00:14:
            # identical ERROR every ~13s while slots sat halted).
            _zero_sig = (
                round(float(target_budget), 2),
                round(float(committed_cap), 2),
                tuple(sorted(s.condition_id for s in active_slots)),
            )
            if getattr(ctx, "_drawdown_zero_sig", None) == _zero_sig:
                log.debug(
                    "[PORTFOLIO PASS] drawdown re-solve still funds 0 for the "
                    "retained book; suppressing repeat ERROR."
                )
            else:
                ctx._drawdown_zero_sig = _zero_sig  # type: ignore[attr-defined]
                log.error(
                    "[PORTFOLIO PASS] drawdown re-solve funded 0 while "
                    f"{len(active_slots)} slots funded (${committed_cap:.2f} committed); "
                    "retaining the prior funded book, never draining it to $0 on a "
                    "zero-fund re-solve (see preceding MILP gate line for refusals)"
                )
            return []
        ctx._drawdown_zero_sig = None  # type: ignore[attr-defined]
        for slot in active_slots:
            plan = plan_by_cid.get(slot.condition_id)
            if plan is None:
                slot.draining = True
                slot.drain_reason = "budget_drawdown"
                slot.drain_finalize_kicked = False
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

    free_cap = round(max(0.0, target_budget - committed_total), 2)
    min_pair_step = _sizing_mod._smallest_pair_unit_cost(ctx)
    # Operator tolerance: under-deploy by up to $0.50 is on-target.
    if free_cap <= 0.50 or free_cap + 1e-9 < min_pair_step:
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

    def _solve_growth(pool: list[dict[str, Any]], budget: float) -> list[dict[str, Any]]:
        return solve_portfolio_milp(
            candidates=pool,
            budget_usd=float(budget),
            skip_neg_risk=skip_neg_risk,
            now=now,
            ctx=ctx,
        )

    def _apply_growth(plan: dict[str, Any]) -> float | None:
        cid = str(plan.get("condition_id") or "")
        slot = active_by_cid.get(cid)
        if slot is None:
            # A new slot's measured cap is enforced when it is sized at deploy;
            # the planned slice is the solver's ranked ask.
            return float(plan["allocated_capital_usd"])
        before = float(slot.allocated_capital_usd)
        target = before + float(plan["allocated_capital_usd"])
        if not apply_slot_capital_allocation(ctx, slot, target, now=now):
            # The cap refused a new pair for this slice (only held inventory
            # remains funded): its capital is free for the next candidate.
            return None
        return max(0.0, float(slot.allocated_capital_usd) - before)

    accepted, _rejected = plan_capital_under_caps(
        solve=_solve_growth,
        candidates=joint_cands,
        budget_usd=free_cap,
        size=_apply_growth,
        min_step_usd=float(min_pair_step),
    )
    return [plan for plan, _cap in accepted if str(plan.get("condition_id") or "") not in active_by_cid]


def _slot_live_daily_yield(
    slot: MarketSlot,
    scan_by_cid: dict[str, dict[str, Any]],
    *,
    now: float | None = None,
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
        # The scan's raw fill side must still carry the measured queue/tail the
        # cap prices, or the rotation comparison prices a different market than
        # the one being resized.
        _apply_measured_fill_side(cand)
        plans = solve_portfolio_milp(
            candidates=[cand],
            budget_usd=cap,
            skip_neg_risk=False,
            now=now,
        )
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


def _rotation_budget_seconds(active_slots: list[MarketSlot]) -> float | None:
    """Measured wall-clock a multi-slot rotation battery may spend.

    Draining more than one slot per scan is only safe while the extra solves
    fit inside the window in which the venue already treats a rotated slot's
    pair as unquoted: the measured cancel/replace round trip plus the venue's
    eligibility reset. ``None`` means no round trip has been measured, and the
    caller then rotates a single slot rather than assume one is free.
    """
    windows = [
        window
        for slot in active_slots
        if (window := _measured_unquoted_seconds(slot)) is not None
    ]
    return max(windows) if windows else None


#: Seconds before the daily reward epoch reset (00:00 UTC) inside which a
#: crowded slot is kept for accrual crystallization instead of rotated.
#: Operator-stated 2026-12-12: "unless literally a few minutes away from
#: reset, switch right away if crowded out or exiting for any reason."
EPOCH_RESET_GUARD_S = 300.0

#: Strict minimum hold after deployment before a crowding rotation may
#: drain the slot (operator rule 2026-12-12) — the same 300s quantum as
#: the per-lot maturity clock (engine/fills.py) and the single-market
#: switch floor (switch.py ``SWITCH_MIN_INTERVAL_S``). Applies to flat
#: slots too (they previously flip-checked immediately and churned
#: minute to minute); volatility holds bypass it in ``_slot_flip_gate``
#: and risk-forced exits never reach the flip gate at all.
MIN_DEPLOY_HOLD_S = 300.0

#: How long before an epoch mark the planned rotation is precomputed
#: (operator architecture 2026-12-12: calculate at ~4:20 so the target
#: is known and execution at 5:00 sharp is cancel + replace only).
PRECOMPUTE_LEAD_S = 40.0


def _flip_epoch_index(deployed_s: float, epoch_ts: float) -> int:
    if deployed_s <= 0.0:
        return 0
    return int(round((epoch_ts - deployed_s) / MIN_DEPLOY_HOLD_S))


def _next_flip_epoch_ts(slot: MarketSlot) -> float:
    dep = float(getattr(slot, "deployed_at", 0.0) or 0.0)
    if dep <= 0.0:
        return 0.0
    nxt = float(getattr(slot, "next_flip_at", 0.0) or 0.0)
    return nxt if nxt > dep else dep + MIN_DEPLOY_HOLD_S


def _advance_flip_epoch(slot: MarketSlot, now: float) -> None:
    """Consume the current epoch: next check at the following 5-min mark."""
    dep = float(getattr(slot, "deployed_at", 0.0) or 0.0)
    if dep <= 0.0:
        return
    k = int((float(now) - dep) // MIN_DEPLOY_HOLD_S) + 1
    slot.next_flip_at = dep + k * MIN_DEPLOY_HOLD_S


def _seconds_to_epoch_reset(now: float) -> float:
    """Seconds until the next 00:00 UTC reward epoch reset (daily protocol)."""
    return 86400.0 - (float(now) % 86400.0)


def _slot_flip_gate(slot: MarketSlot, now: float) -> tuple[bool, float]:
    """Whether a flip check may run for ``slot`` now, and cooldown remaining.

    Operator cadence (2026-12-12, strict epoch form): flip decisions run
    ONLY at 5-minute position epochs (``deployed_at + k*MIN_DEPLOY_HOLD_S``)
    — the epoch mark triggers the redeployment decision. At T-40s
    (``PRECOMPUTE_LEAD_S``) the slot is pre-priced and its planned target
    stored (``_maybe_precompute_flip``) so epoch execution is sharp.
    Within an epoch a filled slot additionally needs a tranche that
    matured since the last check (per-share clock). The ONLY bypass is a
    forced eviction: an active volatility hold checks instantly
    (event-driven). Risk-forced drains never reach this gate.
    Returns ``(eligible, cooldown_remaining_s)``.
    """
    eng = slot.engine
    hold_s = max(
        0.0, float(getattr(eng, "_volatility_cooldown_until", 0.0) or 0.0) - float(now)
    )
    if hold_s > 0.0:
        return True, hold_s
    deployed_s = float(getattr(slot, "deployed_at", 0.0) or 0.0)
    if deployed_s > 0.0 and float(now) < _next_flip_epoch_ts(slot):
        return False, 0.0
    shares = abs(float(getattr(eng, "shares_yes", 0.0) or 0.0)) + abs(
        float(getattr(eng, "shares_no", 0.0) or 0.0)
    )
    if shares <= 1e-9:
        return True, 0.0
    # Edge trigger: eligible only when a tranche crossed maturity since
    # the last flip check (not merely because old shares exist), so check
    # frequency tracks fill events instead of the 60s scan cadence.
    edge_fn = getattr(eng, "_lot_matured_since", None)
    if callable(edge_fn):
        last = float(getattr(slot, "last_flip_check_ts", 0.0) or 0.0)
        return bool(edge_fn("YES", last, now) or edge_fn("NO", last, now)), 0.0
    mature_fn = getattr(eng, "_mature_lot_qty", None)
    if not callable(mature_fn):
        return True, 0.0
    mature = float(mature_fn("YES", now)) + float(mature_fn("NO", now))
    return mature > 1e-9, 0.0


def _maybe_precompute_flip(
    slot: MarketSlot,
    now: float,
    *,
    pool_new: list[dict[str, Any]],
    book: Any,
    scan_by_cid: dict[str, Any],
) -> None:
    """Price a slot in the T-40s window before its flip epoch (no stamp).

    Stores the planned redeploy target on the slot when the cached water
    already beats the slot's live yield, so the epoch pass executes
    cancel + replace against a known target instead of discovering it.
    The epoch pass still confirms with exact pricing before draining;
    precompute never marks a drain by itself. Consumed once per epoch.
    """
    dep = float(getattr(slot, "deployed_at", 0.0) or 0.0)
    if dep <= 0.0:
        return
    nxt = _next_flip_epoch_ts(slot)
    if not (0.0 < nxt - float(now) <= PRECOMPUTE_LEAD_S):
        return
    k = _flip_epoch_index(dep, nxt)
    if int(getattr(slot, "precomputed_for_epoch", 0) or 0) >= k:
        return
    slot.precomputed_for_epoch = k
    y_now = _cached_flat_yield(slot, book, now)
    if y_now is None:
        y_now = _slot_live_daily_yield(slot, scan_by_cid, now=now)
    if y_now is None:
        return
    lam = (
        _coerce_float(getattr(book, "shadow_lambda", None))
        if book is not None
        else None
    )
    cap = float(slot.allocated_capital_usd)
    if lam is None or not math.isfinite(lam) or lam * cap <= float(y_now):
        return
    incoming = ""
    for cand in pool_new or []:
        cid = str(cand.get("condition_id") or "")
        if cid and cid != slot.condition_id:
            incoming = cid
            break
    slot.planned_incoming_cid = incoming
    log.debug(
        f"[ROTATE PRECOMPUTE] {slot.condition_id[:12]} epoch {k} "
        f"water ${lam * cap:.2f}/d beats live ${float(y_now):.2f}/d; "
        f"planned -> {incoming[:12] or 'solver-pick'}"
    )


def _slot_horizon_s(slot: MarketSlot) -> float:
    """Remaining horizon the stay-vs-switch calculation prices over."""
    days = _coerce_float(slot.market.get("days_to_resolution") or slot.market.get("days_left"))
    if days is not None and days > 0.0:
        return float(days) * 86400.0
    return 86400.0


def _slot_is_flat(slot: MarketSlot) -> bool:
    eng = getattr(slot, "engine", None)
    if eng is None:
        return False
    yes = _coerce_float(getattr(eng, "shares_yes", None))
    no = _coerce_float(getattr(eng, "shares_no", None))
    return yes is not None and no is not None and abs(yes) <= 1e-9 and abs(no) <= 1e-9


def _cached_flat_yield(slot: MarketSlot, book: Any, now: float) -> float | None:
    """Live yield (USD/day) for a FLAT slot from the cached MILP book, O(1).

    The background cache solve (<= one scan interval old) already parsed
    and priced this candidate; its allocation entry carries the parsed
    curve params (``yield_params``). Re-pricing the same concave curve at
    the slot's current cap is arithmetic, not a solve — the formula is
    exactly :func:`allocation_for_capital`'s expected-total-yield
    (payout x stay + bounded fill flow), so the number matches what a
    single-candidate solve would report for the same inputs. Returns
    ``None`` (caller falls back to the solve) when the slot is not flat,
    the book is missing/stale, or this cid was not priced in the cache.
    """
    if book is None or not _slot_is_flat(slot):
        return None
    age_s = float(now) - float(getattr(book, "solved_ts", 0.0) or 0.0)
    if not (0.0 <= age_s <= MARKET_STATUS_INTERVAL):
        return None
    allocs = getattr(book, "allocations_by_cid", None)
    if not isinstance(allocs, dict):
        return None
    entry = allocs.get(slot.condition_id) or {}
    params = entry.get("yield_params") if isinstance(entry, dict) else None
    if not isinstance(params, dict):
        return None
    cap = float(slot.allocated_capital_usd)
    if cap <= 0.0:
        return 0.0
    payout = evaluate_market_payout(
        cap,
        _coerce_float(params.get("P")),
        _coerce_float(params.get("D")),
        _coerce_float(params.get("alpha")) or 0.0,
        reward_floor_capital=float(params.get("c_reward") or 0.0),
    )
    if payout is None:
        return None
    alpha = float(params.get("alpha") or 0.0)
    denom = float(params.get("D") or 0.0) + alpha * cap
    fill_usd = (
        float(params.get("fill_flow") or 0.0) * alpha * cap / denom if denom > 0.0 else 0.0
    )
    return float(payout) * float(params.get("stay") or 0.0) + fill_usd


def rotate_crowded_slots(
    ctx: RunContext,
    *,
    candidates: list[dict[str, Any]],
    skip_neg_risk: bool,
    now: float,
    friction_fn: Any = None,
) -> MarketSlot | None:
    """Flip-check slots at their decision cadence (operator rule 2026-12-12).

    The 60s scan is a background data refresh (async rescan task + MILP
    cache supervisor), never a flip-decision cadence for the whole book:
    a slot is checked when its oldest fill tranche matures (per-share
    5-minute clock; exits themselves stay capped at mature lots in
    Tier-2 sizing), when flat after the strict minimum deploy hold, or
    instantly on a volatility
    hold. The check prices on the latest cached data (<60s old).

    Decisions: crowded out (water x cap > live yield) rotates right away
    — no switching-cost hurdle — except inside ``EPOCH_RESET_GUARD_S`` of
    the daily reset. On a volatility hold the stay-vs-switch calculation
    decides: staying earns the live yield only after the hold ends,
    switching earns the water yield from now, over the slot horizon.
    Risk-forced exits (hostile/exit-gate/floor drains elsewhere) rotate
    unconditionally and never reach this yield comparison.

    Every slot cleared in the same pass drains while the measured
    cancel/replace window still covers the extra solves. Returns the
    first slot drained (``None`` when none clears).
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

    _cache_pre = getattr(ctx, "milp_cache", None)
    _book_pre = _cache_pre.snapshot() if _cache_pre is not None else None
    slot_yields: list[tuple[float, float, MarketSlot, bool]] = []
    n_cached_flat = 0
    for slot in active_slots:
        # Per-share maturity gate: a slot whose fills are all younger than
        # the 5-minute rotation clock is not flip-checked this scan (its
        # check runs when a tranche matures, on data <60s old). Flat slots
        # check once the strict minimum deploy hold expires;
        # volatility-held slots check immediately.
        eligible, _hold_s = _slot_flip_gate(slot, now)
        if not eligible:
            if _hold_s <= 0.0:
                _maybe_precompute_flip(
                    slot,
                    now,
                    pool_new=pool_new,
                    book=_book_pre,
                    scan_by_cid=scan_by_cid,
                )
            continue
        slot.last_flip_check_ts = float(now)
        # Flat slots re-measure every scan by design (nothing to mature),
        # so price them from the cached book's parsed curve in O(1)
        # instead of a single-candidate solve each. The cached number is
        # a screen measurement only: a flat slot that actually screens in
        # for rotation is re-priced by the exact solve in the drain loop
        # below before any drain is marked.
        y_slot = _cached_flat_yield(slot, _book_pre, now)
        from_cache = y_slot is not None
        if from_cache:
            n_cached_flat += 1
        else:
            y_slot = _slot_live_daily_yield(slot, scan_by_cid, now=now)
        if y_slot is not None:
            if _hold_s <= 0.0:
                _advance_flip_epoch(slot, now)
            slot_yields.append(
                (
                    y_slot / max(float(slot.allocated_capital_usd), 1e-6),
                    float(y_slot),
                    slot,
                    from_cache,
                )
            )
    if not slot_yields:
        return None
    slot_yields.sort(key=lambda item: item[0])

    # Screen-then-confirm: the background MILP cache already solved the
    # full book within the last scan interval and publishes its exact
    # shadow price (water level). If that water cannot beat ANY eligible
    # slot's live yield, the combined solve below cannot rotate anyone
    # either, so skip it this pass. Any screened-in slot (or any
    # volatility-held slot, whose stay-vs-switch calc prices exactly)
    # still gets the full combined solve with incumbent-shifted curves.
    # Missing/stale cache falls through to the solve unchanged. The
    # screen can only delay a crowding rotation to the next cache
    # refresh (~60s) when the two solves' water levels disagree; it
    # never rotates or retains by itself.
    _cache = getattr(ctx, "milp_cache", None)
    _book = _cache.snapshot() if _cache is not None else None
    if _book is not None:
        _lam = _coerce_float(getattr(_book, "shadow_lambda", None))
        _age_s = float(now) - float(getattr(_book, "solved_ts", 0.0) or 0.0)
        if (
            _lam is not None
            and math.isfinite(_lam)
            and _lam > 0.0
            and 0.0 <= _age_s <= MARKET_STATUS_INTERVAL
        ):
            def _screens_beaten(_item: tuple[float, float, MarketSlot, bool]) -> bool:
                _r, _y_now, _s, _fc = _item
                _e, _hold = _slot_flip_gate(_s, now)
                if _hold > 0.0:
                    return True
                return _lam * float(_s.allocated_capital_usd) > _y_now  # type: ignore[operator]

            if not any(_screens_beaten(it) for it in slot_yields):
                # DEBUG only (operator rule 2026-12-12): a check that decides
                # to do nothing is not a console event. The rotate line at
                # INFO is reserved for an actual drain.
                log.debug(
                    f"[ROTATE PLANNED] Cached water ${_lam:.2f}/USD/day x cap beats "
                    f"none of {len(slot_yields)} eligible slot(s) (cache age "
                    f"{_age_s:.0f}s, {n_cached_flat} flat priced from cache); "
                    "combined solve skipped this pass."
                )
                return None

    # One portfolio-wide solve over the active slots at their current capital
    # plus every new candidate. Its shadow yield is the marginal yield a freed
    # dollar would earn, so a slot is drained only when redeploying its capital
    # at that marginal beats its current yield plus the switching hurdle.
    # Draining N slots into one candidate no longer credits the same
    # first-slice yield N times: the concave reward sets the water level once,
    # and every additional dollar lands at that lower marginal.
    combined: list[dict[str, Any]] = []
    for slot in active_slots:
        base_cand = (
            scan_by_cid.get(slot.condition_id)
            or _active_slot_candidate(slot)
            or slot.market
        )
        cand = dict(base_cand)
        cand["condition_id"] = slot.condition_id
        cand["already_active"] = True
        cand["existing_capital_usd"] = float(slot.allocated_capital_usd)
        combined.append(cand)
    combined.extend(pool_new)
    total_capital = max(
        sum(float(s.allocated_capital_usd) for s in active_slots),
        float(getattr(ctx, "trading_bankroll", 0.0) or 0.0),
    )
    water: list[float] = []
    plans = solve_portfolio_milp(
        candidates=combined,
        budget_usd=total_capital,
        skip_neg_risk=skip_neg_risk,
        now=now,
        water_out=water,
    )
    if not plans or not water or not math.isfinite(water[0]) or water[0] <= 0.0:
        return None
    water_yield = float(water[0])  # USD per USD per day at the margin

    budget_s = _rotation_budget_seconds(active_slots)
    started = time.monotonic()
    first_drained: MarketSlot | None = None
    for _roi, y_now, slot, _from_cache in slot_yields:
        if first_drained is not None:
            if budget_s is None:
                # No measured round trip: one rotation is the only safe count.
                break
            if time.monotonic() - started >= budget_s:
                log.log("NOTIFY", 
                    f"[ROTATE PLANNED] Rotation compute budget {budget_s:.2f}s "
                    "(measured cancel/replace window) exhausted; remaining crowded "
                    "slots wait for the next scan."
                )
                break
        cap = float(slot.allocated_capital_usd)
        # y_now is the same-pass measurement from the eligibility loop
        # above (same scan snapshot, same `now`); re-solving it per slot
        # here only re-priced the identical number.
        # The freed capital lands at the margin, so it earns the water level,
        # not the top candidate's first-slice yield.
        y_cand = water_yield * cap
        _eligible, hold_s = _slot_flip_gate(slot, now)
        if hold_s > 0.0:
            # Volatility hold (event-driven, checked instantly — never
            # waits out the 5-minute share timer): staying earns the live
            # yield only after the hold ends; switching earns the water
            # yield from now. Rotate iff switching beats staying over the
            # slot horizon; otherwise stay and requote when the hold ends.
            horizon_s = _slot_horizon_s(slot)
            if y_cand * horizon_s <= y_now * max(0.0, horizon_s - hold_s):
                continue
        elif y_cand <= y_now:
            continue

        if _from_cache:
            # Cached-curve estimate screens rotation IN; the drain itself
            # is decided only on the exact solve number (scan overlay,
            # exit gate at allocation). Re-price once, here, and re-run
            # the same beat check — a veto costs one solve, never a drain.
            y_exact = _slot_live_daily_yield(slot, scan_by_cid, now=now)
            if y_exact is not None:
                if hold_s > 0.0:
                    horizon_s = _slot_horizon_s(slot)
                    if y_cand * horizon_s <= y_exact * max(0.0, horizon_s - hold_s):
                        continue
                elif y_cand <= y_exact:
                    continue
                y_now = float(y_exact)

        eng = slot.engine
        reset_s = _seconds_to_epoch_reset(now)
        if reset_s <= EPOCH_RESET_GUARD_S:
            continue
        # Crowded out and reset is not imminent: switch right away, no
        # switching-cost hurdle (operator rule 2026-12-12). The freed
        # capital lands at the water level, already shown > live yield.
        should_rotate = True
        hurdle_thr = 0.0
        reason = (
            f"crowded out: water ${y_cand:.2f}/d beats live ${y_now:.2f}/d "
            f"at margin; epoch reset in {reset_s / 60.0:.0f}min, switching now"
        )
        if should_rotate:
            slot.draining = True
            slot.drain_reason = "crowding_rotation"
            slot.drain_finalize_kicked = False
            if hasattr(eng, "halt_trading"):
                # Flat slot: cancel now (one measured RTT inside halt) so
                # the immediate finalize pass only confirms venue-empty.
                # Filled slot: cancel=False keeps the graceful drain whose
                # inventory exit stays reachable (engine/lifecycle.py).
                eng.halt_trading(
                    "crowding rotation", cancel=not _slot_is_flat(slot)
                )
            # Per-share rotation clock: exits are capped at mature lots
            # (>=300s per fill tranche) in Tier-2 sizing (deskew.py).
            eng._rotation_pending = True
            ctx.budget_rebalance_needed = True
            _out_q = str(slot.market.get("question") or slot.condition_id[:12])[:40]
            _in_q = ""
            _in_cid = ""
            _pre_cid = str(getattr(slot, "planned_incoming_cid", "") or "")
            _plan_iter = (
                sorted(
                    plans,
                    key=lambda p: 0
                    if str(p.get("condition_id") or "") == _pre_cid
                    else 1,
                )
                if _pre_cid
                else plans
            )
            for _plan in _plan_iter:
                _pcid = str(_plan.get("condition_id") or "")
                if _pcid and _pcid not in active_cids:
                    _in_cid = _pcid
                    _in_q = str((_plan.get("candidate") or {}).get("question") or "")[:40]
                    break
            if _in_cid:
                slot.planned_incoming_cid = _in_cid
            log.log("NOTIFY", 
                f"[ROTATE PLANNED] '{_out_q}'"
                + (f" -> '{_in_q}'" if _in_q else "")
                + f" ${y_now:.2f}/d -> water ${water_yield * cap:.2f}/d "
                f"(reset {reset_s / 60.0:.0f}min"
                + (f", cd{hold_s:.0f}s" if hold_s > 0.0 else "")
                + ")"
            )
            if first_drained is None:
                first_drained = slot
    return first_drained
