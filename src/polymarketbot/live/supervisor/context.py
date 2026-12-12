"""The run record and the collaborators the runner façade binds.

Every field of :class:`RunContext` is a value the original single-coroutine
runner held in a local variable. It moved onto one object so the phases can
share it without threading a forty-argument call through each seam; the values
are written and read in exactly the order they were before.

:class:`Deps` exists for the names the runner module is patched on. The gating
tests and operator harnesses override ``runner.LiveClobClient``,
``runner.RealMoneyTradingEngine``, ``runner.resolve_market_details`` and
friends; those overrides must keep redirecting the phases that construct or
call them, so the façade reads its own module globals at entry and hands them
here instead of the phases importing the classes directly.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Deps:
    """Collaborators bound from the façade's module at run entry."""

    credentials_cls: Any
    clob_cls: Any
    ctf_cls: Any
    feed_cls: Any
    engine_cls: Any
    resolve_market_details: Callable[..., dict[str, Any]]
    derive_quote_size: Callable[..., float]
    optimize_spread_offset: Callable[..., Any]
    cancel_attempts: int
    cancel_backoff: float
    find_optimal_lp_markets: Any = None
    allow_multi_market: bool = False


@dataclass
class RunContext:
    """One live run's mutable state, shared by the supervision phases."""

    args: argparse.Namespace
    deps: Deps
    dry_run: bool

    # Venue clients.
    creds: Any = None
    clob_client: Any = None
    ctf_client: Any = None
    settlement_available: bool = False

    # Wallet and the sizing cap derived from it.
    total_wallet: float = 0.0
    budget_pct: float = 0.0
    max_budget: float | None = None
    trading_bankroll: float = 0.0
    equity_epoch: int = 0
    rescan_plan_budget_usd: float | None = None
    budget_rebalance_needed: bool = False
    quote_sz: float = 0.0
    spread_off: float = 0.0
    spread_policy: dict[str, Any] | None = None
    daily_rew: float = 0.0
    max_spr: float = 0.0
    min_sz: float = 0.0
    competing_override: bool = False
    comp_score: float | None = None

    # The market, the feed and the engine that trade it (multi-market populates ``slots`` + ``portfolio``).
    market: dict[str, Any] = field(default_factory=dict)
    feed: Any = None
    engine: Any = None
    slots: list[Any] = field(default_factory=list)
    portfolio: Any = None
    _feed_token_map: dict[str, tuple[Any, str]] = field(default_factory=dict)
    _last_portfolio_rewards_sync: float = 0.0
    _prefetched_scan_candidates: list[dict[str, Any]] | None = None
    recorder: Any = None
    order_version: int | None = None

    # Rolling evidence collection. The tape is the bot's permanent collector;
    # the monitor validates the loaded coefficients against it and refits.
    rolling_tape: Any = None
    rolling_tape_attachment: Any = None
    calibration_monitor: Any = None
    _micro_pulled: bool = False

    # Loop bookkeeping.
    l2_session: Any = None
    start_time: float = 0.0
    switcher: Any = None
    switch_excluded_conditions: set = field(default_factory=set)
    condition_cooldowns: dict[str, dict[str, Any]] = field(default_factory=dict)
    last_orders_sync: float = 0.0
    last_balance_sync: float = 0.0
    last_reward_refresh: float = 0.0
    last_market_check: float = 0.0
    last_market_switch_scan: float = 0.0
    rescan_task: Any = None
    milp_cache: Any = None
    milp_cache_task: Any = None
    last_milp_cache_refresh: float = 0.0
    last_render: float = 0.0
    last_quote_eval: float = 0.0
    last_redeem_attempt: float = 0.0
    last_refit_at: float = 0.0
    refit_task: Any = None
    refit_process: Any = None
    refit_failures: int = 0
    catalyst_coordinator: Any = None
    catalyst_db_path: str | None = None
    marginal_opportunities: list[dict[str, Any]] = field(default_factory=list)
    last_marginal_list_ts: float = 0.0
    _pending_catalyst_enqueue: list[Any] = field(default_factory=list)
    feed_halt_active: bool = False
    market_halt_done: bool = False
    quotes_cancelled: bool = False
    redeem_done: bool = False
    redeem_skip_warned: bool = False
    awaiting_ws_ready: bool = False
    running: bool = True

    # Outcome.
    final_telemetry: dict[str, Any] | None = None
    # Per-market shutdown-flatten reports, so the final summary can print why a
    # residual stayed open (reasons carry the book evidence).
    flatten_reports: list[dict[str, Any]] = field(default_factory=list)
    exit_code: int = 0
