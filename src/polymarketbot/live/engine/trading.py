"""Composition root of the production real-money trading engine."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from polymarketbot.execution import SelfTradeGuard
from polymarketbot.fees import FeeSchedule
from polymarketbot.live.base import BaseMarketMakingEngine
from polymarketbot.live.engine.accounting import AccountingMixin
from polymarketbot.live.engine.deskew import DeskewMixin
from polymarketbot.live.engine.feed import FeedMixin
from polymarketbot.live.engine.fills import FillMixin
from polymarketbot.live.engine.ledger import LedgerMixin
from polymarketbot.live.engine.lifecycle import LifecycleMixin
from polymarketbot.live.engine.markout import MarkoutTracker, RealMoneyFillRecord
from polymarketbot.live.engine.merge import MergeMixin
from polymarketbot.live.engine.onchain import OnchainMixin
from polymarketbot.live.engine.orders import OrderSyncMixin
from polymarketbot.live.engine.preflight import PreflightMixin
from polymarketbot.live.engine.quotes import QuoteMixin
from polymarketbot.live.engine.reconcile import ReconcileMixin
from polymarketbot.live.engine.rewards import RewardMixin
from polymarketbot.logs import get_logger
from polymarketbot.risk.manager import RiskManager
from polymarketbot.risk.models import RiskConfig
from polymarketbot.strategy.onchain.ctf import MergeExecutionResult, PolygonCtfClient
from polymarketbot.strategy.onchain.pending import PendingSettlementStore
from polymarketbot.strategy.onchain.settlement import SettlementRoute, classify_merge_route
from polymarketbot.strategy.reward.allocator import ContinuousOptimizationGovernor
from polymarketbot.strategy.reward.deskew import DynamicDeSkewOptimizer
from polymarketbot.strategy.reward.queue import CapitalMigrationEngine
from polymarketbot.strategy.venue.clob import LiveClobClient

logger = get_logger("real_money_engine")


class RealMoneyTradingEngine(
    PreflightMixin,
    ReconcileMixin,
    AccountingMixin,
    QuoteMixin,
    LifecycleMixin,
    FeedMixin,
    FillMixin,
    OrderSyncMixin,
    DeskewMixin,
    MergeMixin,
    OnchainMixin,
    LedgerMixin,
    RewardMixin,
    BaseMarketMakingEngine,
):
    """Production Real-Money Trading Engine for Polymarket CLOB."""

    def __init__(
        self,
        condition_id: str,
        asset_id_yes: str = "TOKEN_YES",
        asset_id_no: str = "TOKEN_NO",
        clob_client: LiveClobClient | None = None,
        ctf_client: PolygonCtfClient | None = None,
        initial_cash: float = 100.0,
        quote_size: float | None = None,
        spread_offset_cents: float | None = None,
        daily_reward_rate: float | None = None,
        rewards_max_spread_cents: float | None = None,
        rewards_min_size: float | None = None,
        auto_merge_threshold: float | None = None,
        institutional_mode: bool = True,
        gamma: float | None = None,
        competing_score_override: float | None = None,
        db_path: str | Path = "data/real_money_trading.db",
        ledger_path: str | Path = "data/real_money_trading_ledger.json",
        deskew_optimizer: DynamicDeSkewOptimizer | None = None,
        migration_engine: CapitalMigrationEngine | None = None,
        governor: ContinuousOptimizationGovernor | None = None,
        risk_manager: RiskManager | None = None,
        dry_run: bool = False,
        total_wallet_balance: float | None = None,
        budget_pct: float = 1.0,
        max_budget: float | None = None,
        tick_size: float = 0.01,
        neg_risk: bool = False,
        fee_rate_bps: int = 0,
        min_order_usd: float | None = None,
        maker_rebate_share_pct: float | None = None,
        days_to_resolution: float = 7.0,
        book_stale_seconds: float | None = None,
        merge_cooldown_seconds: float = 60.0,
        event_id: str | None = None,
        router: Any | None = None,
        settlement_meta: dict[str, Any] | None = None,
        market_question: str | None = None,
        market_category: str | None = None,
        *,
        fee_schedule: FeeSchedule,
    ) -> None:
        init_cash = float(initial_cash)
        self.tick_size: float = float(tick_size) if float(tick_size) > 0.0 else 0.01
        self.neg_risk: bool = bool(neg_risk)
        self.event_id: str | None = event_id
        # ``fee_rate_bps`` is the order payload's venue field; the *fee model*
        # is ``fee_schedule``. The rebate share is the schedule's own
        # ``rebate_rate`` unless a caller passes a measured override.
        self.fee_rate_bps: int = int(fee_rate_bps)
        # The market's published ``orderMinSize`` (USDC notional). ``None``
        # keeps the pre-venue check off rather than assuming a $1 minimum.
        self.min_order_usd: float | None = (
            None if min_order_usd is None else float(min_order_usd)
        )
        self.maker_rebate_share_pct: float | None = (
            None if maker_rebate_share_pct is None else float(maker_rebate_share_pct)
        )
        self.days_to_resolution: float = float(days_to_resolution)
        # A book older than one reprice cadence cannot price a decision that
        # reprices at that cadence, so the cadence is the default bound; an
        # explicit value (measured or operator-set) wins.
        self.book_stale_seconds: float | None = (
            None if book_stale_seconds is None else float(book_stale_seconds)
        )
        self.merge_cooldown_seconds: float = float(merge_cooldown_seconds)

        # Sizing caps are built from the seed bankroll (the user's --max-budget or
        # --max-budget-percentage cap). A single-market engine can deploy up to
        # its full budget cap symmetrically on both legs.
        if quote_size is not None and float(quote_size) > 0.0:
            quote_share_cap = float(quote_size)
        else:
            quote_share_cap = None
        share_cap = max(float(quote_share_cap or 0.0), round(init_cash / 0.01, 1))
        # Portfolio/event inventory ceilings are wallet-level limits: the risk
        # gate sums them across every slot on the wallet. Seeding them with this
        # slot's slice made the shared event ceiling one slice's worth of
        # capital, so they are the account policy derived from the wallet (the
        # coordinator re-points them again on attach when it knows the live
        # wallet).
        account_wallet = (
            float(total_wallet_balance)
            if total_wallet_balance is not None and float(total_wallet_balance) > 0.0
            else init_cash
        )
        # The account's deployable book: a standalone engine quotes its whole
        # budget, so its portfolio ceiling is that budget, not a smaller
        # concentration fraction of the wallet it was given.
        account_budget = (
            float(max_budget)
            if max_budget is not None and float(max_budget) > 0.0
            else account_wallet * float(budget_pct or 1.0)
        )
        rm = risk_manager or RiskManager(
            RiskConfig(
                total_bankroll_usd=init_cash,
                # Jump threshold and cooldown are measured by the risk
                # manager's volatility monitor, never pinned here.
                price_jump_window_seconds=60.0,
                daily_loss_limit_usd=round(init_cash * 0.05, 2) if init_cash > 0 else 15.0,
                daily_loss_limit_pct=0.05,
                max_drawdown_usd=round(init_cash * 0.10, 2) if init_cash > 0 else 30.0,
                max_drawdown_pct=0.10,
                allow_short=False,
                min_merge_notional_usd=1.0,
                max_quote_size_shares=quote_share_cap,
                max_position_cost_per_market=init_cash,
                max_portfolio_inventory_usd=max(init_cash, account_budget),
                # Event ceilings for a standalone engine are its deployable
                # book, same basis as the portfolio ceiling above: seeding
                # them from the 50%-of-wallet concentration policy made the
                # expensive leg of a matched pair clamp at half the wallet
                # (2026-12-12 live: NO leg 24.73sh @ $0.877 against a 43.34sh
                # YES leg, $18.70 stranded). The coordinator re-points both
                # ceilings to the account policy on attach in portfolio mode.
                max_event_inventory_usd=max(init_cash, account_budget),
                max_event_position_cost_usd=max(init_cash, account_budget),
                max_position_shares_per_token=share_cap,
            )
        )
        rm.portfolio_state.bankroll_usd = init_cash
        rm.portfolio_state.day_start_equity_usd = init_cash
        rm.portfolio_state.peak_equity_usd = max(init_cash, rm.portfolio_state.peak_equity_usd)
        rm.portfolio_state.current_equity_usd = init_cash
        rm.portfolio_state.current_cash_usd = init_cash

        # The reserve held back for de-skewing is the risk layer's own measured
        # hedging reserve. Without one there is no defensible de-skew budget, so
        # construction refuses instead of assuming a number.
        cash_reserve_usd = rm.get_hedging_cash_reserve()
        if cash_reserve_usd is None:
            raise ValueError(
                "cash_reserve_usd is unmeasured: the risk layer reports no hedging "
                "reserve, so the de-skew optimizer has no budget to spend"
            )

        self.dry_run = bool(dry_run)
        self.clob_client = clob_client or LiveClobClient(dry_run=self.dry_run)
        self.ctf_client = ctf_client or PolygonCtfClient(dry_run=self.dry_run)
        if self.clob_client.dry_run or self.ctf_client.dry_run:
            self.dry_run = True

        effective_merge_threshold = auto_merge_threshold

        super().__init__(
            condition_id=condition_id,
            asset_id_yes=asset_id_yes,
            asset_id_no=asset_id_no,
            quote_size=quote_size,
            spread_offset_cents=spread_offset_cents,
            daily_reward_rate=daily_reward_rate,
            rewards_max_spread_cents=rewards_max_spread_cents,
            rewards_min_size=rewards_min_size,
            auto_merge_threshold=(
                None if effective_merge_threshold is None else float(effective_merge_threshold)
            ),
            institutional_mode=institutional_mode,
            gamma=gamma,
            competing_score_override=competing_score_override,
            db_path=db_path,
            ledger_path=ledger_path,
            deskew_optimizer=deskew_optimizer,
            migration_engine=migration_engine,
            governor=governor,
            risk_manager=rm,
            fee_schedule=fee_schedule,
            bankroll_usd=init_cash,
            cash_reserve_usd=float(cash_reserve_usd),
            market_question=market_question,
            market_category=market_category,
        )
        self.quote_tick_size = self.tick_size

        b_pct = float(budget_pct)
        if b_pct > 1.0:
            b_pct = b_pct / 100.0
        self.budget_pct: float = max(0.01, min(1.0, b_pct))
        self.max_budget: float | None = float(max_budget) if max_budget is not None else None

        self.initial_cash = init_cash
        self.total_wallet_balance: float = (
            float(total_wallet_balance) if total_wallet_balance is not None else init_cash
        )
        self.trading_bankroll: float = init_cash
        self.isolated_cash: float = max(0.0, self.total_wallet_balance - init_cash)

        # Wire Self-Trade Prevention (Wash Trading Guard)
        guard = getattr(self.clob_client, "self_trade_guard", None)
        if guard is None:
            try:
                guard = SelfTradeGuard()
                self.clob_client.self_trade_guard = guard
            except (AttributeError, TypeError):
                guard = None
        if guard is not None and hasattr(guard, "link_complementary_tokens"):
            guard.link_complementary_tokens(
                self.asset_id_yes, self.asset_id_no
            )

        # Settlement durability: the signed payload is stored in this engine's
        # database before it is broadcast, so a timed-out settlement survives a
        # restart and is resolved by hash instead of being merged again.
        if hasattr(self.ctf_client, "settlement_store"):
            self.ctf_client.settlement_store = PendingSettlementStore(
                self._conn, write_lock=self._db_write_lock()
            )

        if self.dry_run and hasattr(self.clob_client, "_mock_balance_usd"):
            self.clob_client._mock_balance_usd = self.total_wallet_balance

        # Inter-Domain Dynamic Liquidity Router
        self.router = router
        if self.router is not None and hasattr(self.router, "register_domain1"):
            self.router.register_domain1(self)

        # Wallet & Inventory State
        self.cash: float = self.initial_cash
        self.locked_cash: float = 0.0
        self.initial_equity: float = self.initial_cash
        # Capital that entered/left the venue without a fill. Booked only by an
        # explicit settled-balance sync, never by a free/locked collateral read.
        self.external_flows_usd: float = 0.0
        # Native POL balance diagnostic; ``None`` means no figure has been read
        # yet (never a fabricated placeholder). It never sizes or prices.
        self.pol_balance: float | None = None
        self.shares_yes: float = 0.0
        self.shares_no: float = 0.0
        self.avg_cost_yes: float = 0.0
        self.avg_cost_no: float = 0.0
        self._cost_basis_unknown: bool = False
        self.realized_pnl: float = 0.0
        self.total_volume_traded_usd: float = 0.0
        self.fees_paid_usd: float = 0.0
        self.total_merges: int = 0
        self.total_splits: int = 0

        # Cash-vs-locked calibration: None = not yet measured. Dry-run resting
        # orders never reserve simulated cash, so the balance already includes it.
        self._locked_already_in_balance: bool | None = True if self.dry_run else None
        self._book_ts: dict[str, float] = {"YES": 0.0, "NO": 0.0}
        # Last measured CLOB round trip (ms). Tier-2 crosses pay this before the
        # order can land; ``None`` means nothing has been measured yet and the
        # cross is refused rather than executed at zero latency.
        raw_clob_rtt = getattr(self.clob_client, "last_clob_rtt_ms", None)
        self._last_clob_rtt_ms: float | None = (
            float(raw_clob_rtt) if isinstance(raw_clob_rtt, (int, float)) and raw_clob_rtt > 0 else None
        )
        venue_state = getattr(self.clob_client, "state", None)
        if venue_state is not None and hasattr(venue_state, "register_market"):
            venue_state.register_market(
                self.condition_id,
                self.asset_id_yes,
                self.asset_id_no,
                tick_size=self.tick_size,
                fee_schedule=fee_schedule,
                daily_reward_rate=float(self.daily_reward_rate or 0.0),
                max_spread_cents=float(self.rewards_max_spread or 0.0),
                min_size=float(self.rewards_min_size or 0.0),
            )
        self._last_reward_sync: float = 0.0
        self._last_merge_ts: float = 0.0
        # Conditions with a settlement between claim and apply. The SQLite
        # PENDING row is the durable guard; this set keeps the in-process
        # claim -> receipt window single-flight without holding `self._lock`
        # across network I/O.
        self._settlement_inflight: set[str] = set()
        # Set by a fill that left a complete set; consumed by
        # ``run_pending_ctf_merge`` after the engine lock is released.
        self._merge_requested: bool = False
        self._deskew_order: dict[str, Any] | None = None
        self._last_deskew_attempt_ts: float = 0.0
        self._last_risk_block_ts: float = 0.0
        self.deskew_min_interval_s: float = 30.0
        # A freshly constructed engine must not quote until the supervisor has
        # completed preflight and seeded books: construction alone is not
        # evidence that the venue path is ready.
        self.trading_enabled: bool = False
        self.market_closed: bool = False
        self.halt_reason: str | None = None
        # True when the halt is the routine drain (``halt_trading(cancel=False)``):
        # quoting stops, but the emergency inventory exit must still run.
        self.drain_halt: bool = False
        self._lock = threading.RLock()

        # Ground-truth Polymarket Reward State
        self.actual_rewards_usd: float = 0.0
        self.actual_rebates_usd: float = 0.0
        # Maker rebates this engine itself credited to cash (cumulative). Unlike
        # ``actual_rebates_usd`` — which ``sync_rewards`` overwrites with the
        # venue's account-wide figure for reconciliation — this stays the sum of
        # the credits booked here, so the snapshot can report reward income
        # without double counting another session's rebates.
        self.rebates_credited_usd: float = 0.0
        self.actual_daily_rewards_usd: float = 0.0
        self.actual_market_reward_usd: float = 0.0
        self.actual_market_rewards_by_condition: dict[str, float] = {}
        self._active_reward_session_id: int | None = None
        self._last_logged_daily_rewards_usd: float | None = None
        self.reward_source: str = "simulated" if self.dry_run else "uninitialized"
        self.verified_scoring_orders: dict[str, bool] = {}

        # Histories
        self.fills_history: list[RealMoneyFillRecord] = []
        self.merges_history: list[MergeExecutionResult] = []

        # Measurement-only helpers (append-only writes; never feed decisions).
        self._markout_tracker = MarkoutTracker(
            conn=self._conn,
            mid_getter=self._fresh_mid,
            lock=self._lock,
            db_path=self.db_path,
        )

        if settlement_meta is not None:
            route = classify_merge_route(settlement_meta)
            if route is not SettlementRoute.UNSUPPORTED:
                self._settlement_route_cache = (route, settlement_meta)

        # Auto sync initial balances for live mode or configured credentials
        if not self.dry_run or (self.clob_client.credentials and self.clob_client.credentials.is_configured):
            self.sync_balances()
        if not self.dry_run:
            self.reconcile_startup()
        else:
            self.initial_equity = float(self.cash)

        logger.info(
            f"RealMoneyTradingEngine initialized for condition {self.condition_id[:14]}... | "
            f"Mode: {'DRY-RUN (Simulated)' if self.dry_run else 'LIVE REAL-MONEY'} | "
            f"Free cash: ${self.cash:.2f} | Locked: ${self.locked_cash:.2f} | "
            f"Equity: ${self.get_equity():.2f} | POL: "
            f"{'unmeasured' if self.pol_balance is None else format(self.pol_balance, '.4f')} | "
            f"order_version={self._order_version_safe()} tick={self.tick_size}"
        )
