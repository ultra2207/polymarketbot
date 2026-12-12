"""Venue clients, wallet, market selection, preflight and session recording.

Each function returns the exit code the runner must abort with, or ``None``
when the phase completed and the next one may run. The codes, log text and
ordering are the original supervision coroutine's.
"""

from __future__ import annotations

import asyncio
import inspect
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from polymarketbot.fees import FeeSchedule, FeeScheduleUnreadable, schedule_for_market
from polymarketbot.live.runner_market import (
    _coerce_float,
    _settlement_available,
    neg_risk_settlement_available,
)
from polymarketbot.live.runner_ui import write_banner
from polymarketbot.live.supervisor.helpers import (
    _close_engine_quietly,
    _thread_optional,
)
from polymarketbot.logs import get_logger
from polymarketbot.strategy.venue.clob import ClobAPIError

if TYPE_CHECKING:  # the run record only appears in annotations
    from polymarketbot.live.supervisor.context import RunContext

log = get_logger("real_money_trader")

#: The fitter's tape roots are the writer's hourly parts. The live bot is the
#: permanent collector, but it must never share the offline research tape: its
#: rolling window would otherwise mix into historical fit partitions.
TAPE_ROOT: Path | None = None
LIVE_TAPE_DIRNAME = "tape_live"
CALIBRATION_WINDOW_HOURS = 1.0
CALIBRATION_REFIT_HOURS = 12.0
CALIBRATION_POLL_INTERVAL_S = 60.0


def _tape_root() -> Any:
    """The live rolling tape root (``data/tape_live`` unless a test overrides it)."""
    if TAPE_ROOT is not None:
        return TAPE_ROOT
    from polymarketbot.live.rolling_tape import DEFAULT_ROOT

    return DEFAULT_ROOT.with_name(LIVE_TAPE_DIRNAME)


def _risk_calibration_path() -> Any:
    from polymarketbot.live.base import RISK_CALIBRATION_PATH

    return RISK_CALIBRATION_PATH


def _rolling_tape_classes() -> tuple[Any, Any]:
    from polymarketbot.live.rolling_tape import RollingTapeWriter, attach

    return RollingTapeWriter, attach


def _calibration_monitor_cls() -> Any:
    from polymarketbot.live.calibration_monitor import CalibrationMonitor

    return CalibrationMonitor


def _asset_condition_ids(ctx: RunContext) -> dict[str, str]:
    """``asset_id -> condition_id`` for every traded token, without the feed."""
    mapping: dict[str, str] = {}
    slots = getattr(ctx, "slots", None) or []
    if slots:
        for slot in slots:
            cid = str(getattr(slot, "condition_id", "") or "")
            engine = getattr(slot, "engine", None)
            if not cid or engine is None:
                continue
            for attr in ("asset_id_yes", "asset_id_no"):
                asset = getattr(engine, attr, None)
                if asset:
                    mapping[str(asset)] = cid
        return mapping
    cid = str(getattr(ctx, "market", {}).get("condition_id", "") or "")
    engine = getattr(ctx, "engine", None)
    if cid and engine is not None:
        for attr in ("asset_id_yes", "asset_id_no"):
            asset = getattr(engine, attr, None)
            if asset:
                mapping[str(asset)] = cid
    return mapping


class _GuardedTapeWriter:
    """Keep a malformed feed frame from escaping into the feed's dispatch.

    The writer is deliberately passive, but it parses snapshots; a venue frame
    the feed's own router tolerates must not kill a listener because the tape
    is stricter. Dropped rows are counted and logged, not raised.
    """

    def __init__(self, writer: Any) -> None:
        self.writer = writer
        self.book_errors = 0
        self.trade_errors = 0

    def on_book(self, snapshot: Any) -> None:
        try:
            self.writer.on_book(snapshot)
        except Exception as exc:  # noqa: BLE001 - the feed must keep dispatching
            self.book_errors += 1
            if self.book_errors == 1 or self.book_errors % 1000 == 0:
                log.warning(
                    f"Rolling tape dropped a book frame ({self.book_errors:,} total): {exc}"
                )

    def on_trade(self, trade: Any, condition_id: str | None) -> None:
        try:
            self.writer.on_trade(trade, condition_id)
        except Exception as exc:  # noqa: BLE001 - the feed must keep dispatching
            self.trade_errors += 1
            if self.trade_errors == 1 or self.trade_errors % 1000 == 0:
                log.warning(
                    f"Rolling tape dropped a trade frame ({self.trade_errors:,} total): {exc}"
                )


def _monitor_state_text(monitor: Any) -> str:
    try:
        state = monitor.snapshot()
    except Exception as exc:  # noqa: BLE001 - a log field must not stop startup
        return f"state unavailable ({exc})"
    fields = (
        ("pull", getattr(state, "pull", None)),
        ("validated", getattr(state, "validated", None)),
        ("n", getattr(state, "live_n", None)),
        ("statistic", getattr(state, "statistic", None)),
        ("threshold", getattr(state, "threshold", None)),
        ("error", getattr(state, "last_error", None)),
    )
    return " ".join(f"{name}={value}" for name, value in fields)


async def start_calibration_collection(ctx: RunContext) -> None:
    """Attach the rolling tape and start the calibration monitor.

    Both are evidence collection, not trading: any failure is logged and the
    run continues. The monitor is the only component that decides whether the
    loaded coefficients still match the live regime.
    """
    root = None
    ctx.rolling_tape = None
    ctx.rolling_tape_attachment = None
    try:
        root = _tape_root()
        writer_cls, attach = _rolling_tape_classes()
        writer = writer_cls(root)
        writer.start()
        try:
            attachment = attach(
                ctx.feed, _GuardedTapeWriter(writer), condition_ids=_asset_condition_ids(ctx)
            )
        except BaseException:
            stop = getattr(writer, "stop", None)
            if callable(stop):
                await asyncio.to_thread(stop)
            raise
        ctx.rolling_tape = writer
        ctx.rolling_tape_attachment = attachment
        log.info(f"[CALIBRATION] Rolling tape writing {root} while the bot runs.")
    except Exception as exc:  # noqa: BLE001 - the bot must run without its collector
        ctx.rolling_tape = None
        ctx.rolling_tape_attachment = None
        log.error(
            "Rolling tape failed to attach; the bot keeps trading without a permanent "
            f"collector: {exc}"
        )

    ctx.calibration_monitor = None
    try:
        monitor_cls = _calibration_monitor_cls()
        monitor = monitor_cls(
            artifact_path=str(_risk_calibration_path()),
            tape_root=str(root),
            window_hours=CALIBRATION_WINDOW_HOURS,
            refit_hours=CALIBRATION_REFIT_HOURS,
            poll_interval_s=CALIBRATION_POLL_INTERVAL_S,
        )
        started = monitor.start()
        if inspect.isawaitable(started):
            await started
        ctx.calibration_monitor = monitor
        log.info(
            "[CALIBRATION] Monitor started: validates the fitted gate against the "
            f"last {CALIBRATION_WINDOW_HOURS:g}h of live tape and refits at most every "
            f"{CALIBRATION_REFIT_HOURS:g}h ({_monitor_state_text(monitor)})."
        )
    except Exception as exc:  # noqa: BLE001 - the bot must run without its monitor
        ctx.calibration_monitor = None
        log.error(
            "Calibration monitor failed to start; the loaded gate stays as-is and no "
            f"live refit will be attempted: {exc}"
        )


async def stop_calibration_collection(ctx: RunContext) -> None:
    """Stop the monitor, then flush the rolling tape; never mask the exit code."""
    monitor = ctx.calibration_monitor
    ctx.calibration_monitor = None
    if monitor is not None:
        try:
            stop = monitor.stop
            result = stop()
            if inspect.isawaitable(result):
                await result
        except Exception as exc:  # noqa: BLE001 - shutdown must continue
            log.error(f"Calibration monitor stop failed: {exc}")

    writer = ctx.rolling_tape
    attachment = ctx.rolling_tape_attachment
    ctx.rolling_tape = None
    ctx.rolling_tape_attachment = None
    if attachment is not None:
        try:
            attachment.detach()
        except Exception as exc:  # noqa: BLE001 - the feed may already be stopped
            log.debug(f"Rolling tape listener detach failed: {exc}")
    if writer is not None:
        try:
            await asyncio.to_thread(writer.stop)
        except Exception as exc:  # noqa: BLE001 - shutdown must continue
            log.error(f"Rolling tape flush failed: {exc}")


async def ensure_ctf_approvals(ctx: RunContext) -> None:
    """Set the one-time CTF operator approvals the settlement routes need.

    ``setApprovalForAll`` can only be called by the holder, so the venue never
    does it for us and a missing approval silently blocks the first merge. Both
    operators are checked: the legacy NegRiskAdapter (direct EOA merge) and the
    relayer's CTF collateral adapter (gasless merge). Paper venues are skipped.
    """
    ctf_client = getattr(ctx, "ctf_client", None)
    if ctf_client is None or getattr(ctf_client, "is_simulated", False):
        return
    creds = getattr(ctx, "creds", None)
    holder = str(
        getattr(creds, "wallet_address", "") or getattr(creds, "address", "") or ""
    )
    if not holder:
        log.warning("[CTF APPROVAL] no holder address; approvals were not checked")
        return
    from polymarketbot.strategy.onchain.ctf.approvals import ensure_operator_approval
    from polymarketbot.strategy.onchain.settlement import NEGRISK_ADAPTER
    from polymarketbot.strategy.relayer import NEGRISK_CTF_COLLATERAL_ADAPTER

    for operator in (NEGRISK_ADAPTER, NEGRISK_CTF_COLLATERAL_ADAPTER):
        approved, note = await asyncio.to_thread(
            ensure_operator_approval, ctf_client, holder=holder, operator=operator
        )
        if approved:
            log.info(f"[CTF APPROVAL] {operator} {note}")
        else:
            log.warning(
                f"[CTF APPROVAL] {operator} not approved ({note}); a settlement "
                "through this route will be refused until it is set"
            )


async def prepare_venue(ctx: RunContext) -> int | None:
    """Build the clients and enforce the settlement gate before any money moves."""
    if bool(getattr(ctx.args, "fresh", False)):
        from polymarketbot.live.store import reset_run_journal

        removed = reset_run_journal(
            getattr(ctx.args, "db_path", ""),
            getattr(ctx.args, "ledger_path", None),
        )
        if removed:
            log.info(
                f"[FRESH] Cleared {removed} previous-run row(s) from {ctx.args.db_path} "
                "(preserved cached LLM catalyst analyses)."
            )
    journal_db = getattr(getattr(ctx, "engine", None), "db_path", None) or getattr(
        ctx.args, "db_path", None
    )
    from polymarketbot.live.store import (
        catalyst_cache_stats,
        resolve_catalyst_db_path,
        seed_catalyst_cache,
    )

    cat_db = resolve_catalyst_db_path(getattr(ctx, "catalyst_db_path", None))
    ctx.catalyst_db_path = cat_db
    # One shared analysis cache for paper and live runs; legacy per-journal files (and a
    # journal that still holds analyses) are merged in once, then never rewritten.
    seed_catalyst_cache(cat_db, from_db=journal_db)
    cache_stats = catalyst_cache_stats(cat_db)
    if cache_stats.get("rows"):
        log.info(
            f"[CATALYST] Shared cache {cat_db}: "
            f"{cache_stats['valid']}/{cache_stats['rows']} valid "
            f"(models={cache_stats['by_model']}, "
            f"prompt_versions={cache_stats['by_prompt_version']})."
        )
    if getattr(ctx.args, "paper", False):
        from polymarketbot.live.paper_venue import (
            PaperClobClient,
            PaperCtfClient,
            PaperVenueState,
        )

        initial_cash = _coerce_float(getattr(ctx.args, "initial_cash", None))
        if initial_cash is None or initial_cash <= 0.0:
            log.critical(
                f"--initial-cash/--capital must be positive for paper mode, got {getattr(ctx.args, 'initial_cash', None)!r}."
            )
            return 1
        relayer_env = bool(
            getattr(ctx.deps.credentials_cls.from_env(), "relayer_api_key", "")
        )
        assume_front = bool(getattr(ctx.args, "assume_queue_front", False))
        if assume_front and not getattr(ctx.args, "pin_markets", None):
            log.warning(
                "--assume-queue-front is honored only for pinned baskets; "
                "ignoring it for this run"
            )
            assume_front = False
        paper_state = PaperVenueState(
            initial_cash=float(initial_cash),
            uses_relayer=relayer_env,
            assume_front_of_queue=assume_front,
        )
        if paper_state.measured_rtt_seconds() is None:
            log.critical("Paper venue refused: cannot measure live CLOB /time RTT.")
            return 1
        ctx.clob_client = PaperClobClient(paper_state)
        ctx.ctf_client = PaperCtfClient(paper_state, uses_relayer=relayer_env)
        ctx.creds = ctx.clob_client.credentials
        ctx.dry_run = False
    else:
        ctx.creds = ctx.deps.credentials_cls.from_env()
        ctx.clob_client = ctx.deps.clob_cls(credentials=ctx.creds, dry_run=ctx.dry_run)
        ctx.ctf_client = ctx.deps.ctf_cls(
            rpc_url=ctx.args.rpc_url,
            private_key=ctx.creds.private_key,
            dry_run=ctx.dry_run,
            signature_type=ctx.creds.signature_type,
            relayer_api_key=getattr(ctx.creds, "relayer_api_key", ""),
            relayer_api_key_address=getattr(ctx.creds, "relayer_api_key_address", ""),
            wallet_address=(
                getattr(ctx.creds, "wallet_address", "") or ctx.creds.address
            ),
        )
    ctx.settlement_available = _settlement_available(ctx.ctf_client)
    uses_relayer = bool(getattr(ctx.ctf_client, "uses_relayer", False))
    relayer_configured = getattr(ctx.ctf_client, "relayer", None) is not None
    if ctx.settlement_available and uses_relayer:
        log.trace("[SETTLEMENT] On-chain CTF merge/redeem path: ENABLED (Polymarket Relayer, gasless pUSD).")
    elif ctx.settlement_available:
        log.trace("[SETTLEMENT] On-chain CTF merge/redeem path: ENABLED (EOA signer).")
    elif ctx.dry_run and relayer_configured:
        log.info("[SETTLEMENT] On-chain CTF merge/redeem path: SIMULATED (dry-run; Polymarket Relayer ready for --live).")
    elif ctx.dry_run:
        log.info("[SETTLEMENT] On-chain CTF merge/redeem path: SIMULATED (dry-run; no live settlement path configured).")
    else:
        log.error("[SETTLEMENT] On-chain CTF merge/redeem path: REFUSED (no relayer or no signing key).")
    if not ctx.dry_run and not ctx.settlement_available and not ctx.args.allow_no_settlement:
        log.critical(
            "Refusing live trading: no settlement path is available for this account "
            f"(signature_type={ctx.creds.signature_type}). Complete sets would hit the "
            "risk caps with no merge path. Configure the Polymarket Relayer for a "
            "Deposit Wallet, use an EOA signer, or re-run with --allow-no-settlement to "
            "quote anyway (inventory can then only be exited by selling on the CLOB)."
        )
        return 2
    if not ctx.dry_run and not ctx.settlement_available:
        log.critical(
            "[SETTLEMENT] Live quoting allowed by --allow-no-settlement, but on-chain "
            "merge/redeem is unavailable; inventory can only be exited by selling on the CLOB."
        )
    return None


async def resolve_wallet(ctx: RunContext) -> int | None:
    """Read the wallet the sizing cap is derived from."""
    # -- Wallet: the CLOB collateral balance is the wallet. -----------------
    if ctx.dry_run:
        dry_initial = _coerce_float(ctx.args.initial_cash)
        if dry_initial is None or dry_initial <= 0.0:
            log.critical(
                f"--initial-cash must be a positive number for dry-run, got {ctx.args.initial_cash!r}."
            )
            return 1
        ctx.total_wallet = dry_initial
        log.info(
            f"[DRY-RUN WALLET] Using --initial-cash ${ctx.total_wallet:.2f} as the simulated "
            "wallet. No CLOB collateral is queried for sizing."
        )
    else:
        try:
            balance = await asyncio.to_thread(ctx.clob_client.get_balance)
        except ClobAPIError as exc:
            log.critical(f"Cannot read the CLOB collateral balance; refusing to trade live: {exc}")
            return 1
        available_cash = _coerce_float((balance or {}).get("available"))
        locked_raw = _coerce_float((balance or {}).get("locked"))
        if available_cash is None:
            log.critical(
                f"CLOB /balance returned no usable 'available' amount: {balance!r}. Refusing to size."
            )
            return 1
        locked_cash = locked_raw or 0.0
        ctx.total_wallet = available_cash
        log.info(
            f"[LIVE WALLET] CLOB available collateral ${available_cash:.2f} "
            f"(locked ${locked_cash:.2f})."
        )

    return None


async def _build_pinned_basket(ctx: RunContext, pins: list[dict[str, Any]]) -> bool:
    """Build one slot per operator-pinned market (paper test baskets).

    Every pin is resolved through the same venue validation as a single
    pinned market, sized by an equal split of the sizing cap, and quoted at
    the operator-stated ``--spread-offset`` (a basket spanning unmeasured
    tape has no per-market fill table to optimize against). The portfolio
    re-solve stays disabled for the whole run (see ``rewards_rescan``), so
    the basket composition cannot drift between ticks.
    """
    from types import SimpleNamespace

    from polymarketbot.gamma import GammaClient
    from polymarketbot.live.runner_market import (
        resolve_candidate_market_details,
        resolve_market_details,
    )
    from polymarketbot.live.supervisor.portfolio import (
        MarketSlot,
        PortfolioCoordinator,
        build_engine_for_market,
    )

    if ctx.args.spread_offset is None:
        raise SystemExit(
            "A pinned basket requires --spread-offset: basket markets are "
            "not sized from a measured fill table."
        )
    allocated_each = round(float(ctx.trading_bankroll) / len(pins), 2)
    if allocated_each <= 0.0:
        raise SystemExit("Pinned basket allocation is non-positive at this bankroll.")
    # TEST-ONLY: --test-max-cross-spread pins the Tier-2 cross bound on every
    # basket engine without a per-pin capital cap, forcing DIRECT_CROSS SELL
    # decisions into the pre-flight defer + cooldown path. Capped pins keep
    # the real bound so their crosses execute (unfunded force-flatten proof).
    test_max_cross = getattr(ctx.args, "test_max_cross_spread", None)
    gamma = GammaClient()

    def _build_one(pin: dict[str, Any]) -> MarketSlot:
        cid = str(pin["condition_id"])
        pin_cap = pin.get("capital_usd")
        allocated = float(pin_cap) if pin_cap else allocated_each
        candidate: Any = None
        if pin.get("token_yes") and pin.get("token_no"):
            candidate = SimpleNamespace(
                tokens=[
                    SimpleNamespace(outcome="YES", token_id=str(pin["token_yes"])),
                    SimpleNamespace(outcome="NO", token_id=str(pin["token_no"])),
                ]
            )
        market = resolve_candidate_market_details(
            resolve_market_details,
            ctx.feed,
            ctx.clob_client,
            cid,
            allocated,
            candidate,
            gamma=gamma,
            ctf_client=getattr(ctx, "ctf_client", None),
        )
        quote_sz = ctx.deps.derive_quote_size(
            initial_cash=allocated,
            mid_price=float(market["mid_price"]),
            min_size=float(market["min_size"]),
            order_min_usd=market.get("order_min_usd"),
        )
        if quote_sz is None or float(quote_sz) <= 0.0:
            raise SystemExit(
                f"Pinned basket market {cid[:12]} derives no fundable quote "
                f"size inside its ${allocated:.2f} share"
            )
        eng = build_engine_for_market(
            ctx,
            market=market,
            allocated_capital_usd=allocated,
            quote_sz=float(quote_sz),
            spread_off=float(ctx.args.spread_offset),
            comp_score=market.get("competing_score_override"),
        )
        if test_max_cross is not None and not pin_cap:
            eng._test_max_cross_spread_override = float(test_max_cross)
            log.warning(
                f"TEST BEHAVIOR: {cid[:12]} Tier-2 max cross spread overridden "
                f"to ${float(test_max_cross):.3f} (pre-flight defer path "
                "exercised); not a live bound"
            )
        if pin_cap:
            eng._test_force_unfunded_with_inventory = True
            log.warning(
                f"TEST BEHAVIOR: {cid[:12]} will simulate an unfunded slot "
                "once it carries inventory (force-flatten path exercised)"
            )
        return MarketSlot(
            market=market,
            engine=eng,
            allocated_capital_usd=allocated,
            quote_sz=float(quote_sz),
            spread_off=float(ctx.args.spread_offset),
            spread_policy=market.get("live_spread_policy") or {},
            comp_score=market.get("competing_score_override"),
            expected_daily_usd=float(market.get("expected_payout_usd") or 0.0),
        )

    built_slots = await asyncio.to_thread(lambda: [_build_one(p) for p in pins])
    total_allocated = sum(float(s.allocated_capital_usd) for s in built_slots)
    coord = PortfolioCoordinator(
        budget_cap_usd=float(ctx.trading_bankroll),
        effective_portfolio_cap=max(
            float(ctx.trading_bankroll),
            min(float(ctx.total_wallet), round(total_allocated, 2)),
        ),
        total_wallet_usd=float(ctx.total_wallet),
        venue_free_cash=float(ctx.total_wallet),
        dry_run=ctx.dry_run,
    )
    for slot in built_slots:
        coord.attach_slot(slot)
    ctx.portfolio = coord
    ctx.slots = built_slots
    ctx.market = built_slots[0].market
    ctx.engine = built_slots[0].engine
    ctx.quote_sz = built_slots[0].quote_sz
    ctx.spread_off = built_slots[0].spread_off
    ctx.spread_policy = built_slots[0].spread_policy
    ctx.comp_score = built_slots[0].comp_score
    ctx.daily_rew = sum(float(s.market["daily_reward"]) for s in built_slots)
    ctx.max_spr = float(built_slots[0].market["max_spread"])
    ctx.min_sz = float(built_slots[0].market["min_size"])
    log.info(
        "[PIN BASKET] built %d slot(s) at $%.2f equal share (per-pin caps "
        "override; operator spread offset %.2fc): %s",
        len(built_slots),
        allocated_each,
        float(ctx.args.spread_offset),
        ", ".join(str(s.market.get("condition_id", ""))[:10] for s in built_slots),
    )
    return True


async def resolve_and_build_portfolio(ctx: RunContext) -> bool:
    """Plan and construct multiple slots via KKT water-filling when enabled.

    Returns ``True`` when ``>= 2`` slots were built, leaving single-market
    resolution/construction to the standard path whenever only 1 market fits or
    multi-market mode is disabled.
    """
    pin_markets = getattr(ctx.args, "pin_markets", None)
    if pin_markets:
        return await _build_pinned_basket(ctx, list(pin_markets))
    use_multi = bool(
        getattr(ctx.args, "multi_market", True)
        and getattr(ctx.deps, "allow_multi_market", False)
        and not ctx.args.condition_id
        and not ctx.args.token_yes
        and not ctx.args.token_no
        and ctx.args.quote_size is None
    )
    if not use_multi:
        return False

    from polymarketbot.live.supervisor.portfolio import (
        MarketSlot,
        PortfolioCoordinator,
        build_engine_for_market,
        plan_live_portfolio,
    )

    planned = await asyncio.to_thread(
        plan_live_portfolio,
        ctx,
        find_markets=getattr(ctx.deps, "find_optimal_lp_markets", None),
    )
    if len(planned) <= 1:
        return False

    total_allocated = sum(float(item["allocated_capital_usd"]) for item in planned)
    coord = PortfolioCoordinator(
        budget_cap_usd=float(ctx.trading_bankroll),
        effective_portfolio_cap=max(
            float(ctx.trading_bankroll),
            min(float(ctx.total_wallet), round(total_allocated, 2)),
        ),
        total_wallet_usd=float(ctx.total_wallet),
        venue_free_cash=float(ctx.total_wallet),
        dry_run=ctx.dry_run,
    )
    def _build_one(item: dict[str, Any]) -> MarketSlot:
        eng = build_engine_for_market(
            ctx,
            market=item["market"],
            allocated_capital_usd=float(item["allocated_capital_usd"]),
            quote_sz=float(item["quote_sz"]),
            spread_off=float(item["spread_off"]),
            comp_score=item["comp_score"],
        )
        return MarketSlot(
            market=item["market"],
            engine=eng,
            allocated_capital_usd=float(item["allocated_capital_usd"]),
            quote_sz=float(item["quote_sz"]),
            spread_off=float(item["spread_off"]),
            spread_policy=item["spread_policy"],
            comp_score=item["comp_score"],
            expected_daily_usd=float(item["market"].get("expected_payout_usd") or 0.0),
        )

    if len(planned) <= 2:
        built_slots = [_build_one(item) for item in planned]
    else:
        from concurrent.futures import ThreadPoolExecutor

        def _build_all() -> list[MarketSlot]:
            with ThreadPoolExecutor(
                max_workers=min(8, len(planned)),
                thread_name_prefix="build-engine",
            ) as pool:
                return list(pool.map(_build_one, planned))

        built_slots = await asyncio.to_thread(_build_all)

    slots: list[MarketSlot] = []
    for slot in built_slots:
        coord.attach_slot(slot)
        slots.append(slot)

    ctx.portfolio = coord
    ctx.slots = slots
    ctx.market = slots[0].market
    ctx.engine = slots[0].engine
    ctx.quote_sz = slots[0].quote_sz
    ctx.spread_off = slots[0].spread_off
    ctx.spread_policy = slots[0].spread_policy
    ctx.comp_score = slots[0].comp_score
    ctx.daily_rew = sum(float(s.market["daily_reward"]) for s in slots)
    ctx.max_spr = float(slots[0].market["max_spread"])
    ctx.min_sz = float(slots[0].market["min_size"])
    return True


async def resolve_market(ctx: RunContext) -> int | None:
    """Resolve the market and its real token ids, refusing an unmergeable one."""
    resolve_kwargs: dict[str, Any] = {}
    cached_scan = getattr(ctx, "_prefetched_scan_candidates", None)
    try:
        sig = inspect.signature(ctx.deps.resolve_market_details)
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        accepts_var_kw = any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
        if (
            cached_scan
            and ctx.args.condition_id is None
            and (accepts_var_kw or "find_markets" in sig.parameters)
        ):
            resolve_kwargs["find_markets"] = lambda **_kw: list(cached_scan)
        # The client decides which settlement paths exist; the market's
        # neg-risk admission must see it, not just the CLOB credentials.
        if accepts_var_kw or "ctf_client" in sig.parameters:
            resolve_kwargs["ctf_client"] = getattr(ctx, "ctf_client", None)
    ctx.market = await asyncio.to_thread(
        ctx.deps.resolve_market_details,
        ctx.feed,
        ctx.clob_client,
        ctx.args.condition_id,
        ctx.args.token_yes,
        ctx.args.token_no,
        ctx.trading_bankroll,
        ctx.args.min_size,
        ctx.args.max_spread,
        ctx.args.daily_reward,
        **resolve_kwargs,
    )

    if ctx.market["neg_risk"] and not ctx.dry_run:
        # Settlement implements exactly two account types: the direct EOA
        # (signature_type 0) and the Deposit Wallet batch (signature_type 3).
        # A neg-risk pair that cannot be merged would strand complete sets, so
        # the account type is checked here rather than discovered at merge time.
        # The paper venue simulates settlement and carries no CLOB credentials.
        if not bool(getattr(ctx.args, "paper", False)):
            signature_type = int(
                getattr(getattr(ctx, "creds", None), "signature_type", 0) or 0
            )
            if signature_type not in (0, 3):
                log.critical(
                    f"Refusing live trading on a neg-risk market: signature_type="
                    f"{signature_type} has no NegRiskAdapter settlement path. Only a "
                    "direct EOA (0) or a Deposit Wallet relayer (3) can merge a neg-risk "
                    "pair; pick a non-neg-risk market or change account type."
                )
                return 2
        if not neg_risk_settlement_available(
            ctx.clob_client, getattr(ctx, "ctf_client", None)
        ):
            log.critical(
                "Refusing live trading on a neg-risk market: neither the CTF EOA path "
                "nor the gasless relayer can settle a NegRiskAdapter merge. Configure "
                "on-chain settlement or pick a non-neg-risk market."
            )
            return 2
    return None


def _market_fee_schedule(ctx: RunContext) -> FeeSchedule:
    """The market's own published fee schedule, or a refusal.

    The Gamma payload carried by the resolved market is the authority: a
    schedule that is present but unreadable stops startup instead of quoting
    with an assumed fee, and so does a payload that says nothing about fees at
    all. ``FeeSchedule.zero()`` is accepted only when the venue itself declares
    the market fee-free (``feesEnabled: false``): a missing fee is unmeasured,
    not $0.00, and the taker side (hedge, exit) would be priced free.
    """
    payload = ctx.market.get("raw_market") or ctx.market
    try:
        schedule = schedule_for_market(payload)
    except FeeScheduleUnreadable as exc:
        log.critical(
            f"Refusing to trade {ctx.market.get('condition_id')}: {exc}"
        )
        raise SystemExit(1) from exc
    if schedule.source == "zero":
        # A zero schedule is only a *measured* zero when the venue declares the
        # market fee-free: ``feesEnabled: false`` or a non-positive published
        # ``fee_rate_bps``. Anything else - no fee field at all, or a positive
        # bps with no curve - leaves the taker fee unmeasured, and pricing it
        # at $0.00 would make every hedge and exit look free.
        declared_bps = _coerce_float(payload.get("fee_rate_bps"))
        declared_zero = declared_bps is not None and declared_bps <= 0.0
        if payload.get("feesEnabled") is not False and not declared_zero:
            log.critical(
                f"Refusing to trade {ctx.market.get('condition_id')}: the market payload "
                "does not state a measurable fee (no feeSchedule/feesEnabled=false and "
                f"fee_rate_bps={payload.get('fee_rate_bps')!r}), so the taker fee is "
                "unmeasured. A missing fee must not default to $0.00."
            )
            raise SystemExit(1)
    return schedule


def build_engine(ctx: RunContext) -> None:
    """Construct the single-market engine seeded with the sizing cap.

    The engine measures the microstructure gate from the live tape at
    construction; a tape that cannot support the fit refuses to start rather
    than running with the flow gate off.
    """
    from polymarketbot.live.base import RiskCalibrationUnavailable

    fee_schedule = _market_fee_schedule(ctx)
    try:
        ctx.engine = ctx.deps.engine_cls(
            condition_id=ctx.market["condition_id"],
            asset_id_yes=ctx.market["token_yes"],
            asset_id_no=ctx.market["token_no"],
            clob_client=ctx.clob_client,
            ctf_client=ctx.ctf_client,
            # Sizing seed for RiskConfig / quote sizing only. reconcile_startup()
            # replaces cash and the equity baseline with the venue's figures in live.
            initial_cash=ctx.trading_bankroll,
            total_wallet_balance=ctx.total_wallet,
            budget_pct=ctx.budget_pct,
            max_budget=ctx.max_budget,
            quote_size=ctx.quote_sz,
            spread_offset_cents=ctx.spread_off,
            daily_reward_rate=ctx.daily_rew,
            rewards_max_spread_cents=ctx.max_spr,
            rewards_min_size=ctx.min_sz,
            auto_merge_threshold=ctx.args.auto_merge_threshold,
            db_path=ctx.args.db_path,
            ledger_path=ctx.args.ledger_path,
            institutional_mode=not ctx.args.legacy_mode,
            competing_score_override=ctx.comp_score,
            tick_size=ctx.market["tick_size"],
            neg_risk=ctx.market["neg_risk"],
            event_id=ctx.market.get("event_id"),
            market_question=ctx.market.get("question"),
            market_category=ctx.market.get("category"),
            fee_rate_bps=ctx.market["fee_rate_bps"],
            min_order_usd=ctx.market["order_min_usd"],
            fee_schedule=fee_schedule,
            days_to_resolution=ctx.market["days_to_resolution"],
            book_stale_seconds=ctx.args.max_feed_staleness,
            dry_run=ctx.dry_run,
        )
    except RiskCalibrationUnavailable as exc:
        log.critical(
            "Refusing to start: the microstructure gate could not be measured "
            f"from the live tape ({exc}). The gate is never run degraded; "
            "record more tape under data/tape_live and retry."
        )
        raise SystemExit(1) from exc
    log.info(
        f"Fee schedule: rate={fee_schedule.rate} exponent={fee_schedule.exponent} "
        f"rebate_rate={fee_schedule.rebate_rate} source={fee_schedule.source}"
    )


async def run_startup_check(ctx: RunContext) -> int | None:
    """Reconcile against venue truth and refuse to trade on an unready preflight."""
    engines = [s.engine for s in ctx.slots] if getattr(ctx, "slots", None) else [ctx.engine]

    async def _abort_all() -> None:
        for eng in engines:
            await _close_engine_quietly(eng)

    paper_mode = bool(getattr(ctx.args, "paper", False))
    # The gate's coefficients are measured from the live tape inside the engine
    # constructor, which refuses to start when the fit is not identified. There
    # is no artifact age check here any more: an artifact is not the gate's
    # source, and a "disabled gate" state no longer exists.
    provisional = [
        eng
        for eng in engines
        if bool(getattr(eng, "micro_gate_active", False))
        and bool(getattr(eng, "micro_gate_provisional", False))
    ]
    if provisional:
        if ctx.dry_run or paper_mode:
            # Simulated trading validates the exit system, not the venue price
            # of the gate's coefficients; the drift is logged, not hidden.
            log.warning(
                f"{'PAPER' if paper_mode else 'DRY-RUN'}: microstructure gate is PROVISIONAL "
                f"on {len(provisional)} slot(s): the live monitor reloaded a "
                "calibration older than its measured window; refit it before live."
            )
        else:
            # A provisional fit is one whose age is unproven: the coefficients
            # were measured, but on a window that may already be a different
            # regime. Real money cannot start on it - the gate's coefficients
            # are the only measured defence against adverse selection.
            log.critical(
                f"Microstructure risk calibration is PROVISIONAL on {len(provisional)} "
                f"slot(s): {_risk_calibration_path()} is older than its measured window. "
                "Refusing to trade live until it is refit from fresh tape: "
                "python -m polymarketbot.tools.refit --artifact risk_calibration "
                "--max-partitions 0 --retry-failed."
            )
            await _abort_all()
            return 1

    # -- Startup reconciliation (venue truth) -------------------------------
    reconcile_sem = asyncio.Semaphore(16)

    async def _reconcile_one(eng: Any) -> Exception | None:
        async with reconcile_sem:
            try:
                await asyncio.to_thread(eng.reconcile_startup)
                return None
            except Exception as exc:  # noqa: BLE001 - caller checks abort policy
                return exc

    reconcile_errs = await asyncio.gather(*[_reconcile_one(eng) for eng in engines])
    for exc in reconcile_errs:
        if exc is None:
            continue
        if ctx.dry_run:
            log.warning(f"Startup reconciliation failed in dry-run ({exc}); continuing to inspect.")
        else:
            log.critical(f"Startup reconciliation failed; refusing to trade live: {exc}")
            await _abort_all()
            return 1

    if getattr(ctx, "portfolio", None) is not None and engines:
        ctx.portfolio.venue_free_cash = float(getattr(engines[0], "cash", ctx.total_wallet) or 0.0)
        for eng in engines:
            eng.cash = ctx.portfolio.venue_free_cash

    wallet_basis = float(getattr(ctx, "total_wallet", 0.0) or 0.0)
    preflight = await asyncio.to_thread(
        ctx.engine.preflight_check,
        cash_basis_override=(wallet_basis if wallet_basis > 0.0 else None),
    )
    if getattr(preflight, "order_version", None) in (1, 2):
        ctx.order_version = int(preflight.order_version)
    sys.stdout.write(f"\n{preflight.summary()}\n")
    sys.stdout.flush()
    if not ctx.dry_run and not preflight.ready_for_live:
        log.critical(
            "Preflight is NOT ready for live trading. Aborting without placing orders; "
            "the runner does not downgrade to dry-run."
        )
        await _abort_all()
        return 1

    # Rewards are paid per UTC day behind a $1 floor: settle any day that
    # already rolled over before the first quote, never mid-day.
    rewards_settled = 0.0
    for eng in engines:
        rewards_settled += float(await asyncio.to_thread(eng.settle_completed_reward_days) or 0.0)
    if rewards_settled > 0.0:
        log.info(f"Startup: settled rolled-over reward days for ${rewards_settled:.2f}")
    return None


async def start_recorder(ctx: RunContext) -> None:
    """Start the private session recorder; a failure never stops the run."""
    # -- Private session recording (non-blocking; the quote loop never waits) --
    ctx.recorder = None
    record_live_data = (
        ctx.args.record_live_data if ctx.args.record_live_data is not None else not ctx.dry_run
    )
    if record_live_data:
        try:
            from polymarketbot.live.recorder import LiveSessionRecorder

            is_simulated = bool(getattr(ctx.clob_client, "is_simulated", False))
            ctx.recorder = LiveSessionRecorder(
                db_path=ctx.args.db_path,
                clob=ctx.clob_client,
                market=ctx.market,
                dry_run=ctx.dry_run,
                ctf_client=ctx.ctf_client,
                feed_age_fn=lambda: ctx.feed.last_message_age_seconds,
                user_ws=not is_simulated,
                use_data_api=not is_simulated,
                engine_params={
                    "quote_size": ctx.quote_sz,
                    "spread_offset_cents": ctx.spread_off,
                    "bankroll_usd": ctx.trading_bankroll,
                    "budget_pct": ctx.budget_pct,
                    "institutional_mode": not ctx.args.legacy_mode,
                },
            )
            await asyncio.to_thread(ctx.recorder.start)
            for eng in ([s.engine for s in ctx.slots] if getattr(ctx, "slots", None) else [ctx.engine]):
                eng.event_hook = ctx.recorder.record_event
            log.info(f"Live session recording -> {ctx.recorder.out_dir}")
        except Exception as exc:  # noqa: BLE001 - recording must never stop the run
            log.error(f"Live session recorder failed to start; continuing without it: {exc}")
            ctx.recorder = None


async def resolve_order_version(ctx: RunContext) -> None:
    """Find the CLOB order version without letting a dry-run touch the venue."""
    if getattr(ctx, "order_version", None) in (1, 2):
        return
    ctx.order_version = None
    try:
        if ctx.dry_run:
            # Never trigger GET /version in a dry-run: previews stay offline.
            cached_version = getattr(ctx.clob_client, "_order_version", None)
            ctx.order_version = int(cached_version) if isinstance(cached_version, int) else None
        else:
            ctx.order_version = await asyncio.to_thread(lambda: ctx.clob_client.order_version)
    except ClobAPIError as exc:
        log.warning(f"Could not resolve the CLOB order version ({exc}); orders will resolve it on first use.")


def write_run_banner(ctx: RunContext) -> None:
    """Print the operator banner that states what this run may actually do."""
    slots = getattr(ctx, "slots", None) or []
    cid_label = (
        f"{len(slots)} markets (KKT water-filling)"
        if len(slots) > 1
        else str(ctx.market["condition_id"])
    )
    write_banner(
        dry_run=ctx.dry_run,
        order_version=ctx.order_version,
        signature_type=int(getattr(ctx.creds, "signature_type", 0) or 0),
        settlement_available=ctx.settlement_available,
        neg_risk=any(bool(s.market["neg_risk"]) for s in slots) if slots else bool(ctx.market["neg_risk"]),
        total_wallet=ctx.total_wallet,
        trading_bankroll=ctx.trading_bankroll,
        budget_pct=ctx.budget_pct,
        max_budget=ctx.max_budget,
        condition_id=cid_label,
        relayer_configured=getattr(ctx.ctf_client, "relayer", None) is not None,
        paper=bool(getattr(ctx.clob_client, "is_simulated", False)),
    )
