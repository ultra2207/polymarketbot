"""Venue clients, wallet, market selection, preflight and session recording.

Each function returns the exit code the runner must abort with, or ``None``
when the phase completed and the next one may run. The codes, log text and
ordering are the original supervision coroutine's.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import sys
import time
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
from polymarketbot.logs import console_write_lock, get_logger
from polymarketbot.strategy.venue.clob import ClobAPIError

if TYPE_CHECKING:  # the run record only appears in annotations
    from polymarketbot.live.supervisor.context import RunContext

log = get_logger("real_money_trader")

#: The fitter's tape roots are the writer's hourly parts. The live bot is the
#: permanent collector, but it must never share the offline research tape: its
#: rolling window would otherwise mix into historical fit partitions.
TAPE_ROOT: Path | None = None
LIVE_TAPE_DIRNAME = "tape_live"


def _tape_root() -> Any:
    """The live rolling tape root (``data/tape_live`` unless a test overrides it)."""
    if TAPE_ROOT is not None:
        return TAPE_ROOT
    from polymarketbot.live.rolling_tape import DEFAULT_ROOT

    return DEFAULT_ROOT.with_name(LIVE_TAPE_DIRNAME)


def _rolling_tape_classes() -> tuple[Any, Any]:
    from polymarketbot.live.rolling_tape import RollingTapeWriter, attach

    return RollingTapeWriter, attach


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


async def start_calibration_collection(ctx: RunContext) -> None:
    """Attach the rolling tape (evidence collection, not trading).

    Risk calibration was removed entirely (operator decision 2026-12-12):
    no OFI gate artifact, no live monitor, no freshness refusal. The
    rolling tape this attaches remains the evidence the measurement
    daemon's fitters measure from.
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

    # No calibration monitor any more: risk calibration is gone.
    ctx.calibration_monitor = None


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
        log.log("NOTIFY", "[SETTLEMENT] On-chain CTF merge/redeem path: SIMULATED (dry-run; Polymarket Relayer ready for --live).")
    elif ctx.dry_run:
        log.log("NOTIFY", "[SETTLEMENT] On-chain CTF merge/redeem path: SIMULATED (dry-run; no live settlement path configured).")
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


def _venue_positions_agg(ctx: RunContext) -> dict[str, dict[str, Any]] | None:
    """Venue positions grouped by condition (Data API v2 snake_case rows).

    Returns ``{cid: {"yes", "no", "yes_token", "no_token"}}``, or None when
    venue truth is unavailable (no maker address / query failed) so callers
    fall back to DB rows instead of treating unreadable as flat.
    """
    addr = str(getattr(getattr(ctx, "clob_client", None), "maker_address", "") or "")
    if not addr:
        return None
    try:
        from polymarketbot.dataapi import DataAPIClient

        rows = DataAPIClient().positions(addr, max_pages=5)
    except Exception as exc:  # noqa: BLE001 - caller falls back to DB rows
        log.debug(f"[LIVE WALLET] venue positions unreadable, using DB rows: {exc}")
        return None
    agg: dict[str, dict[str, Any]] = {}
    for row in rows or []:
        cid_raw = row.get("condition_id") or row.get("conditionId") or ""
        if not cid_raw:
            continue
        try:
            sz = float(row.get("current_size") or row.get("size") or 0.0)
        except (TypeError, ValueError):
            continue
        if sz <= 0.0:
            continue
        oi = row.get("outcome_index")
        if oi is None:
            oi = row.get("outcomeIndex")
        if oi is not None:
            try:
                is_yes = int(oi) == 0
            except (TypeError, ValueError):
                is_yes = str(row.get("outcome") or "").lower() == "yes"
        else:
            is_yes = str(row.get("outcome") or "").lower() == "yes"
        slot = agg.setdefault(
            str(cid_raw), {"yes": 0.0, "no": 0.0, "yes_token": "", "no_token": ""}
        )
        slot["yes" if is_yes else "no"] += sz
        tok = str(row.get("token_id") or row.get("asset") or row.get("tokenId") or "")
        if tok:
            slot["yes_token" if is_yes else "no_token"] = tok
    return agg


def _held_complete_sets_list(ctx: RunContext) -> list[tuple[str, float]]:
    """(condition_id, complete sets) from latest position rows, largest first.

    Complete sets are $1-redeemable capital held as ERC-1155 shares, not
    USDC: a wallet whose cash sits in sets reads $0.07 at the CLOB balance
    endpoint while holding $21.84 at par (2026-12-13 run 17). Sizing must
    see that capital or the deploy refusal strands it before the loop's
    merge path can ever run.
    """
    # Venue truth first: Data API positions by maker address (v2 snake_case
    # rows). DB rows are engine snapshots and can lag or be poisoned by a
    # zero-loaded engine (0/0 rows overwrote held sets on 2026-12-13).
    agg = _venue_positions_agg(ctx)
    if agg is not None:
        return sorted(
            (
                (cid, min(v["yes"], v["no"]))
                for cid, v in agg.items()
                if min(v["yes"], v["no"]) > 0.0
            ),
            key=lambda kv: -kv[1],
        )
    db_raw = getattr(ctx.args, "db_path", None) or getattr(ctx.args, "db", None)
    if not db_raw:
        return []
    from pathlib import Path

    db_path = Path(str(db_raw))
    if not db_path.exists():
        return []
    try:
        import sqlite3

        latest: dict[str, float] = {}
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10) as con:
            for cid, yes, no in con.execute(
                "SELECT condition_id, shares_yes, shares_no FROM positions ORDER BY id DESC"
            ):
                key = str(cid)
                if key not in latest:
                    try:
                        latest[key] = min(float(yes or 0.0), float(no or 0.0))
                    except (TypeError, ValueError):
                        latest[key] = 0.0
        return sorted(
            ((k, v) for k, v in latest.items() if v > 0.0), key=lambda kv: -kv[1]
        )
    except Exception as exc:  # noqa: BLE001 - wallet basis must never fail startup
        log.debug(f"[LIVE WALLET] held complete sets unreadable: {exc}")
        return []


def _held_complete_sets_par(ctx: RunContext) -> float:
    """Par value (USD) of held complete sets (see ``_held_complete_sets_list``)."""
    return sum(v for _, v in _held_complete_sets_list(ctx))


async def _attempt_startup_merges(ctx: RunContext) -> None:
    """Merge held complete sets before deploy sizing (best-effort per condition).

    A throwaway engine per condition (position loaded from the ledger DB)
    runs the force-merge path; success converts sets to USDC cash before
    the sizing cap is struck, failure leaves the par-value wallet basis.
    """
    from polymarketbot.gamma import GammaClient
    from polymarketbot.live.runner_market import (
        resolve_candidate_market_details,
        resolve_market_details,
    )
    from polymarketbot.live.supervisor.portfolio import build_engine_for_market

    held = _held_complete_sets_list(ctx)[:3]
    if not held:
        return
    gamma = GammaClient()
    for cid, sets in held:
        try:
            row = await asyncio.to_thread(gamma.market, cid)
            if not row:
                log.warning(f"[STARTUP MERGE] {cid[:12]} skipped: Gamma market unavailable")
                continue
            # Gamma rows are camelCase; the resolver's prefetched validation
            # reads snake_case condition_id (scanner rows already carry it).
            # rewards_min_size likewise: a non-rewards market publishes only
            # the venue order minimum (orderMinSize), which is the honest
            # floor for a merge-only engine that never quotes.
            row = dict(row)
            row.setdefault("condition_id", row.get("conditionId") or cid)
            if not row.get("rewards_min_size"):
                row["rewards_min_size"] = GammaClient.min_order_size(row)
            if (
                not row.get("rewards_max_spread")
                and row.get("rewardsMaxSpread") is not None
            ):
                # Gamma's actual rewards band (already cents). Clamp is for
                # this merge/flatten-only engine, which never quotes: the
                # [0.1, 10.0] validator range is a live-quoting gate and must
                # not strand complete sets (measured 2026-12-13: fallback to
                # the book-spread field derived 10.6c and the merge engine
                # was refused before it could merge).
                try:
                    row["rewards_max_spread"] = min(
                        10.0, max(0.1, float(row.get("rewardsMaxSpread")))  # type: ignore[arg-type]
                    )
                except (TypeError, ValueError):
                    pass
            if not row.get("rewards_max_spread"):
                _spr = (
                    row.get("spread")
                    or row.get("maxSpread")
                    or row.get("rewards_max_spread_cents")
                )
                try:
                    # Gamma publishes spread as a decimal fraction; the
                    # resolver validates cents in [0.1, 10.0].
                    _spr_f = float(_spr)  # type: ignore[arg-type]
                    row["rewards_max_spread"] = min(
                        10.0, max(0.1, _spr_f * 100.0 if _spr_f < 1.0 else _spr_f)
                    )  # clamp: merge/flatten-only engine never quotes
                except (TypeError, ValueError):
                    pass
            candidate = {"raw_market": row}
            market = await asyncio.to_thread(
                resolve_candidate_market_details,
                resolve_market_details,
                ctx.feed,
                ctx.clob_client,
                cid,
                float(sets),
                candidate,
                gamma=gamma,
                ctf_client=getattr(ctx, "ctf_client", None),
            )
            engine = build_engine_for_market(
                ctx,
                market=market,
                allocated_capital_usd=float(sets),
                quote_sz=float(sets),
                spread_off=0.0,
                comp_score=None,
            )
            result = await asyncio.to_thread(engine.trigger_ctf_merge, None, force=True)
            log.info(f"[STARTUP MERGE] {cid[:12]} sets={sets:.2f} result={result}")
        except SystemExit as exc:
            log.warning(f"[STARTUP MERGE] {cid[:12]} skipped: {exc}")
        except Exception as exc:  # noqa: BLE001 - startup merges are best-effort
            log.warning(f"[STARTUP MERGE] {cid[:12]} failed: {exc}")


def _flatten_book_feed(ctx: RunContext) -> Any:
    """Book-feed shim for resolver calls before the real feed exists.

    The wallet phase runs before create_feed, so ctx.feed is None; the
    resolver's mid-price fallback calls feed.get_book_sync(token). Measured
    2026-12-13: a Gamma row without a published mid crashed the orphan
    flatten on the None feed. Adapt the CLOB book read to the snapshot
    shape the resolver consumes (bids/asks levels with .price).
    """
    if getattr(ctx, "feed", None) is not None:
        return ctx.feed
    from types import SimpleNamespace

    def _get_book_sync(token_id: str, max_retries: int = 3) -> Any:
        book = ctx.clob_client.get_order_book(token_id) or {}
        bids = [
            SimpleNamespace(price=float(r.get("price") or 0.0))
            for r in (book.get("bids") or [])
        ]
        asks = [
            SimpleNamespace(price=float(r.get("price") or 0.0))
            for r in (book.get("asks") or [])
        ]
        if not bids or not asks:
            return None
        return SimpleNamespace(bids=bids, asks=asks)

    return SimpleNamespace(get_book_sync=_get_book_sync)


async def _attempt_startup_orphan_flattens(ctx: RunContext) -> float:
    """Sell one-sided remainders no deployed slot will manage (best-effort).

    Reconcile loads positions only for deployed markets, so inventory left
    by a killed/superseded run (measured 2026-12-13: 22.6 Kai NO after a YES
    deskew, ~$20.59 unmanaged while the next run deployed elsewhere) would
    sit until resolution. The caller merges complete sets first; here each
    single-leg remainder is sold at the best bid and the proceeds join the
    sizing basis via the caller's post-flatten balance refresh.
    """
    if ctx.dry_run or getattr(ctx.args, "paper", False):
        return 0.0
    agg = _venue_positions_agg(ctx)
    if not agg:
        return 0.0
    from polymarketbot.gamma import GammaClient
    from polymarketbot.live.runner_market import (
        resolve_candidate_market_details,
        resolve_market_details,
    )
    from polymarketbot.strategy.sizing import CLOB_MIN_ORDER_SHARES
    from polymarketbot.strategy.venue.clob.ticks import CLOB_MIN_ORDER_NOTIONAL_USD

    remainders: list[tuple[str, str, float]] = []  # (condition_id, token_id, size)
    for cid, v in agg.items():
        sets = min(float(v["yes"]), float(v["no"]))
        for side in ("yes", "no"):
            rem = float(v[side]) - sets
            if rem > 1e-9:
                remainders.append((cid, str(v[f"{side}_token"]), rem))
    if not remainders:
        return 0.0
    proceeds_usd = 0.0
    gamma = GammaClient()
    for cid, token_id, size in remainders[:3]:
        try:
            if not token_id:
                log.warning(
                    f"[STARTUP FLATTEN] {cid[:12]} skipped: no token id for remainder"
                )
                continue
            row = await asyncio.to_thread(gamma.market, cid)
            if not row:
                log.warning(f"[STARTUP FLATTEN] {cid[:12]} skipped: Gamma market unavailable")
                continue
            if row.get("closed"):
                # Resolved market: there is no book to sell into (GET /book
                # 404s), the remainder's only exit is redeemPositions at par
                # for the winning outcome (measured 2026-12-13: 5.43 YES on
                # a closed market stranded across restarts).
                ctf = getattr(ctx, "ctf_client", None)
                if ctf is None:
                    log.warning(
                        f"[STARTUP FLATTEN] {cid[:12]} skipped: closed market remainder "
                        f"{size:.2f} but no CTF client to redeem"
                    )
                    continue
                res = await asyncio.to_thread(
                    ctf.redeem_positions,
                    cid,
                    index_sets=[1, 2],
                    neg_risk=bool(row.get("negRisk") or row.get("neg_risk")),
                )
                log.info(
                    f"[STARTUP FLATTEN] {cid[:12]} redeemed closed-market remainder "
                    f"{size:.2f} result={res}"
                )
                continue
            # Same Gamma-row normalization as the startup merge pass: the
            # resolver reads snake_case condition_id / rewards fields.
            row = dict(row)
            row.setdefault("condition_id", row.get("conditionId") or cid)
            if not row.get("rewards_min_size"):
                row["rewards_min_size"] = GammaClient.min_order_size(row)
            if (
                not row.get("rewards_max_spread")
                and row.get("rewardsMaxSpread") is not None
            ):
                # Gamma's actual rewards band (already cents). Clamp is for
                # this merge/flatten-only engine, which never quotes: the
                # [0.1, 10.0] validator range is a live-quoting gate and must
                # not strand complete sets (measured 2026-12-13: fallback to
                # the book-spread field derived 10.6c and the merge engine
                # was refused before it could merge).
                try:
                    row["rewards_max_spread"] = min(
                        10.0, max(0.1, float(row.get("rewardsMaxSpread")))  # type: ignore[arg-type]
                    )
                except (TypeError, ValueError):
                    pass
            if not row.get("rewards_max_spread"):
                _spr = (
                    row.get("spread")
                    or row.get("maxSpread")
                    or row.get("rewards_max_spread_cents")
                )
                try:
                    _spr_f = float(_spr)  # type: ignore[arg-type]
                    row["rewards_max_spread"] = min(
                        10.0, max(0.1, _spr_f * 100.0 if _spr_f < 1.0 else _spr_f)
                    )  # clamp: merge/flatten-only engine never quotes
                except (TypeError, ValueError):
                    pass
            market = await asyncio.to_thread(
                resolve_candidate_market_details,
                resolve_market_details,
                _flatten_book_feed(ctx),
                ctx.clob_client,
                cid,
                float(size),
                {"raw_market": row},
                gamma=gamma,
                ctf_client=getattr(ctx, "ctf_client", None),
            )
            book = await asyncio.to_thread(ctx.clob_client.get_order_book, token_id)
            bids = [
                float(b.get("price") or 0.0)
                for b in ((book or {}).get("bids") or [])
                if float(b.get("price") or 0.0) > 0
            ]
            if not bids:
                log.warning(
                    f"[STARTUP FLATTEN] {cid[:12]} skipped: no bids to sell {size:.2f} into"
                )
                continue
            price = max(bids)
            sell_size = math.floor(size * 100.0 + 1e-9) / 100.0
            if sell_size < CLOB_MIN_ORDER_SHARES:
                # Sub-5-share unpaired remainder: maker orders cannot carry it
                # (5-share maker floor), but taker orders only face the $1
                # notional floor. Price both taker exits and execute the
                # cheaper: (a) taker-sell the residual at the displayed bid;
                # (b) synthetic merge - taker-buy the complement at the
                # displayed ask and merge the pairs at par (neg-risk merges
                # defer to the next startup's routed merge pass). If neither
                # is executable (no book / below $1 notional / venue refusal),
                # fall back to the recorded carry below.
                _side_label = (
                    "YES"
                    if str(market.get("token_yes") or "") == token_id
                    else "NO"
                )
                _other_token = str(
                    market.get("token_no") or ""
                    if _side_label == "YES"
                    else market.get("token_yes") or ""
                )
                _ask_other: float | None = None
                if _other_token:
                    _other_book = await asyncio.to_thread(
                        ctx.clob_client.get_order_book, _other_token
                    )
                    _asks = [
                        float(a.get("price") or 0.0)
                        for a in ((_other_book or {}).get("asks") or [])
                        if float(a.get("price") or 0.0) > 0
                    ]
                    if _asks:
                        _ask_other = min(_asks)
                try:
                    from polymarketbot.fees import (
                        schedule_for_market as _sched_for_market,
                    )
                    from polymarketbot.fees import taker_fee as _taker_fee_fn

                    _fee_sched = _sched_for_market(row)
                except Exception:  # noqa: BLE001 - fee-unknown: compare gross
                    _fee_sched = None

                def _taker_fee_est(sh: float, px: float) -> float:
                    return (
                        _taker_fee_fn(sh, px, _fee_sched)
                        if _fee_sched is not None
                        else 0.0
                    )

                _sell_net = (
                    sell_size * price - _taker_fee_est(sell_size, price)
                    if sell_size * price >= CLOB_MIN_ORDER_NOTIONAL_USD
                    else None
                )
                _merge_net = (
                    sell_size * 1.0
                    - sell_size * _ask_other
                    - _taker_fee_est(sell_size, _ask_other)
                    if _ask_other is not None
                    and sell_size * _ask_other >= CLOB_MIN_ORDER_NOTIONAL_USD
                    else None
                )
                _neg_risk_m = bool(market.get("neg_risk"))
                _action_pathway = "HOLD_STABLE"
                _action_side = "HOLD"
                _action_urgency = "LOW"
                _action_price = float(price)
                _reason = (
                    "CARRIED_DUST: sub-floor unpaired remainder; taker sell "
                    + ("unavailable" if _sell_net is None else "not cheaper")
                    + ", taker buy-complement "
                    + ("unavailable" if _merge_net is None else "not cheaper")
                    + "; carried to resolution redeem"
                )
                if _sell_net is not None or _merge_net is not None:
                    _choose_merge = _merge_net is not None and (
                        _sell_net is None or _merge_net > _sell_net
                    )
                    try:
                        if _choose_merge:
                            _buy_res = await asyncio.to_thread(
                                ctx.clob_client.place_order,
                                token_id=_other_token,
                                side="BUY",
                                price=float(_ask_other),
                                size=float(sell_size),
                                tick_size=float(market.get("tick_size") or 0.01),
                                neg_risk=_neg_risk_m,
                                fee_rate_bps=int(market.get("fee_rate_bps") or 0),
                                min_order_usd=CLOB_MIN_ORDER_NOTIONAL_USD,
                                post_only=False,
                            )
                            if getattr(_buy_res, "success", False):
                                _merge_note = (
                                    "routed merge deferred to next startup pass"
                                )
                                _ctf = getattr(ctx, "ctf_client", None)
                                if not _neg_risk_m and _ctf is not None:
                                    _merge_res = await asyncio.to_thread(
                                        _ctf.merge_positions,
                                        cid,
                                        float(sell_size),
                                        [1, 2],
                                        (
                                            str(market.get("token_yes") or ""),
                                            str(market.get("token_no") or ""),
                                        ),
                                        False,
                                    )
                                    _merge_note = (
                                        "merge success="
                                        f"{getattr(_merge_res, 'success', None)}"
                                    )
                                _action_pathway = "SYNTHETIC_MERGE"
                                _action_side = "BUY"
                                _action_urgency = "HIGH"
                                _action_price = float(_ask_other)
                                _reason = (
                                    "SUBFLOOR_SYNTHETIC_MERGE: taker-buy complement "
                                    f"{sell_size:.2f} @ {_ask_other:.3f} net "
                                    f"${_merge_net:.4f} vs taker-sell net "
                                    f"${(_sell_net or 0.0):.4f}; {_merge_note}"
                                )
                            else:
                                _reason = (
                                    "CARRIED_DUST: taker buy-complement refused ("
                                    f"{getattr(_buy_res, 'error_message', '') or getattr(_buy_res, 'status', '')}); "
                                    "carried to resolution redeem"
                                )
                        else:
                            _sell_res = await asyncio.to_thread(
                                ctx.clob_client.place_order,
                                token_id=token_id,
                                side="SELL",
                                price=float(price),
                                size=float(sell_size),
                                tick_size=float(market.get("tick_size") or 0.01),
                                neg_risk=_neg_risk_m,
                                fee_rate_bps=int(market.get("fee_rate_bps") or 0),
                                min_order_usd=CLOB_MIN_ORDER_NOTIONAL_USD,
                                post_only=False,
                            )
                            if getattr(_sell_res, "success", False):
                                _action_pathway = "DIRECT_CROSS"
                                _action_side = "SELL"
                                _action_urgency = "HIGH"
                                _action_price = float(price)
                                _reason = (
                                    "SUBFLOOR_TAKER_SELL: taker-sell residual "
                                    f"{sell_size:.2f} @ {price:.3f} net "
                                    f"${_sell_net:.4f} vs synthetic-merge net "
                                    f"${(_merge_net or 0.0):.4f}"
                                )
                            else:
                                _reason = (
                                    "CARRIED_DUST: taker sell refused ("
                                    f"{getattr(_sell_res, 'error_message', '') or getattr(_sell_res, 'status', '')}); "
                                    "carried to resolution redeem"
                                )
                    except Exception as _exec_exc:  # noqa: BLE001 - fall back to carry
                        _reason = (
                            "CARRIED_DUST: sub-floor taker exit failed "
                            f"({_exec_exc}); carried to resolution redeem"
                        )
                        _action_pathway = "HOLD_STABLE"
                        _action_side = "HOLD"
                        _action_urgency = "LOW"
                        _action_price = float(price)
                log.info(
                    f"[STARTUP FLATTEN] {cid[:12]} remainder {sell_size:.2f} below "
                    f"maker share floor of {CLOB_MIN_ORDER_SHARES:.0f} shares: {_reason}"
                )
                # Record the initiated deskew decision in deskew_events: with
                # no engine attached to this market, no de-skew evaluation ever
                # runs for the remainder (measured 2026-12-13: 3.26sh YES @
                # $0.33, zero deskew rows before this recording existed).
                try:
                    import sqlite3 as _sqlite3

                    _engines = [
                        s.engine for s in (getattr(ctx, "slots", None) or [])
                    ] or (
                        [ctx.engine]
                        if getattr(ctx, "engine", None) is not None
                        else []
                    )
                    _db_path = (
                        next(
                            (
                                getattr(e, "db_path", None)
                                for e in _engines
                                if getattr(e, "db_path", None)
                            ),
                            None,
                        )
                        or getattr(getattr(ctx, "args", None), "db_path", None)
                        or "data/real_money_trading.db"
                    )
                    _side_label = (
                        "YES"
                        if str(market.get("token_yes") or "") == token_id
                        else "NO"
                    )
                    with _sqlite3.connect(str(_db_path), timeout=10) as _con:
                        _con.execute(
                            "INSERT INTO deskew_events (timestamp, condition_id, "
                            "pathway, urgency, target_token, action_side, price, "
                            "size, savings_cents, reason) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                time.time(),
                                cid,
                                _action_pathway,
                                _action_urgency,
                                _side_label,
                                _action_side,
                                float(_action_price),
                                float(sell_size),
                                0.0,
                                _reason,
                            ),
                        )
                        _con.commit()
                except Exception as _rec_exc:  # noqa: BLE001 - record is best-effort
                    log.debug(
                        f"[STARTUP FLATTEN] {cid[:12]} carried-dust record failed: {_rec_exc}"
                    )
                continue
            if sell_size * price < CLOB_MIN_ORDER_NOTIONAL_USD:
                log.debug(
                    f"[STARTUP FLATTEN] {cid[:12]} remainder {sell_size:.2f} @ {price:.3f} "
                    "below venue notional floor; left held"
                )
                continue
            res = await asyncio.to_thread(
                ctx.clob_client.place_order,
                token_id=token_id,
                side="SELL",
                price=price,
                size=sell_size,
                tick_size=float(market.get("tick_size") or 0.01),
                neg_risk=bool(market.get("neg_risk")),
                fee_rate_bps=int(market.get("fee_rate_bps") or 0),
                min_order_usd=CLOB_MIN_ORDER_NOTIONAL_USD,
                post_only=False,
            )
            log.info(
                f"[STARTUP FLATTEN] {cid[:12]} SELL {sell_size:.2f} @ {price:.3f} "
                f"orphan remainder success={getattr(res, 'success', None)} "
                f"status={getattr(res, 'status', None)} "
                f"error={getattr(res, 'error_message', '') or ''}"
            )
            if getattr(res, "success", False):
                proceeds_usd += sell_size * price
        except SystemExit as exc:
            log.warning(f"[STARTUP FLATTEN] {cid[:12]} skipped: {exc}")
        except Exception as exc:  # noqa: BLE001 - startup flattens are best-effort
            log.warning(f"[STARTUP FLATTEN] {cid[:12]} failed: {exc}")
    return proceeds_usd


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
        sets_par = 0.0 if getattr(ctx.args, "paper", False) else _held_complete_sets_par(ctx)
        ctx.total_wallet = available_cash + sets_par
        log.info(
            f"[LIVE WALLET] CLOB available collateral ${available_cash:.2f} "
            f"(locked ${locked_cash:.2f})."
        )
        if sets_par > 0.0:
            log.warning(
                f"[LIVE WALLET] + ${sets_par:.2f} unmerged complete sets at par "
                f"(sizing basis ${ctx.total_wallet:.2f}); merging at startup, retries in-loop."
            )
            await _attempt_startup_merges(ctx)
            try:
                balance2 = await asyncio.to_thread(ctx.clob_client.get_balance)
                cash2 = _coerce_float((balance2 or {}).get("available"))
                if cash2 is not None:
                    ctx.total_wallet = cash2 + _held_complete_sets_par(ctx)
            except Exception as exc:  # noqa: BLE001 - basis refresh is best-effort
                log.debug(f"[LIVE WALLET] post-merge balance refresh failed: {exc}")
        _flat_proceeds = await _attempt_startup_orphan_flattens(ctx)
        try:
            # Flatten proceeds settle after placement (measured 2026-12-13:
            # a refresh 1s after the sell still read the pre-sell balance,
            # halving the deployable basis for that run). Poll briefly until
            # the expected proceeds are visible in available collateral.
            _flat_deadline = time.monotonic() + 6.0
            while True:
                balance3 = await asyncio.to_thread(ctx.clob_client.get_balance)
                cash3 = _coerce_float((balance3 or {}).get("available"))
                if cash3 is not None:
                    ctx.total_wallet = cash3 + _held_complete_sets_par(ctx)
                    if (
                        _flat_proceeds <= 0.0
                        or cash3 >= available_cash + _flat_proceeds * 0.95
                    ):
                        break
                if time.monotonic() >= _flat_deadline:
                    break
                await asyncio.sleep(0.5)
        except Exception as exc:  # noqa: BLE001 - basis refresh is best-effort
            log.debug(f"[LIVE WALLET] post-flatten balance refresh failed: {exc}")

    return None


def _open_order_ids(listed: Any) -> list[str]:
    ids: list[str] = []
    for info in listed or []:
        if not isinstance(info, dict):
            continue
        oid = str(info.get("id") or info.get("orderID") or info.get("order_id") or "")
        if oid:
            ids.append(oid)
    return ids


def _cancel_preexisting_open_orders_sync(ctx: RunContext) -> int | None:
    """Cancel every pre-existing open order on the wallet (thread worker).

    Per-engine startup reconciliation only sees its own market; orders a
    prior (possibly hard-killed) session left in markets this run did not
    select would otherwise stay live and fillable, untracked, forever.
    This sweep runs once after slots are built and before quoting starts:
    list ALL open orders, cancel each by id behind one measured flight,
    re-read, bounded by the shutdown cancel-attempt config. An unreadable
    listing or survivors after the attempts abort startup (fail closed,
    same posture as per-engine reconciliation) — trading with unmanaged
    live orders on the wallet is not an option.
    """
    client = ctx.clob_client
    eng = getattr(ctx, "engine", None)
    rtt_fn = getattr(eng, "_venue_rtt_s", None) if eng is not None else None
    attempts = max(1, int(getattr(ctx.deps, "cancel_attempts", 3) or 3))
    backoff_s = float(getattr(ctx.deps, "cancel_backoff", 0.0) or 0.0)
    rtt_s = None
    for attempt in range(1, attempts + 1):
        rtt_s = rtt_fn() if callable(rtt_fn) else None
        if rtt_s is not None:
            break
        # One transient probe failure (connection reset under a flapping
        # resolver) must not abort startup: each retry is a fresh genuine
        # single-attempt measurement, spaced by the configured backoff.
        # Still fail closed when every attempt leaves the RTT unmeasured.
        log.warning(
            f"[STARTUP] CLOB round-trip measurement attempt {attempt}/{attempts} "
            "unmeasured; retrying before the pre-existing order sweep."
        )
        if attempt < attempts and backoff_s > 0.0:
            time.sleep(backoff_s)
    if rtt_s is None:
        log.critical(
            "[STARTUP] Pre-existing order sweep refused: the CLOB round trip "
            "is unmeasured, so a cancel's landing cannot be timed."
        )
        return 1
    canceled_ids: list[str] = []
    ids: list[str] = []
    for attempt in range(1, attempts + 1):
        try:
            listed = client.get_open_orders()
        except ClobAPIError as exc:
            log.critical(
                "[STARTUP] Pre-existing order sweep cannot read the open-order "
                f"listing: {exc}; refusing to trade with unmanaged orders "
                "possibly live."
            )
            return 1
        ids = _open_order_ids(listed)
        if not ids:
            if canceled_ids:
                log.info(
                    f"[STARTUP] Cancelled {len(canceled_ids)} pre-existing open "
                    "order(s) from a prior session; venue listing confirmed "
                    f"empty: {', '.join(canceled_ids[:8])}"
                    + (
                        f" (+{len(canceled_ids) - 8} more)"
                        if len(canceled_ids) > 8
                        else ""
                    )
                )
            else:
                log.info("[STARTUP] No pre-existing open orders on the venue.")
            return None
        started = time.perf_counter()
        unacked = 0
        for oid in ids:
            try:
                acked = bool(client.cancel_order(oid))
            except Exception:  # noqa: BLE001 - the re-read below decides
                acked = False
            if acked:
                canceled_ids.append(oid)
            else:
                unacked += 1
        if unacked:
            log.warning(
                f"[STARTUP] Pre-existing sweep attempt {attempt}/{attempts}: "
                f"{unacked}/{len(ids)} cancel(s) unacknowledged; "
                "verifying by re-read."
            )
        remaining_s = float(rtt_s) - (time.perf_counter() - started)
        if remaining_s > 0:
            time.sleep(remaining_s)
    log.critical(
        "[STARTUP] Pre-existing open orders still live after "
        f"{attempts} sweep attempt(s): {', '.join(ids[:8])}; refusing to "
        "trade. Verify and cancel manually, then restart."
    )
    return 1


async def cancel_preexisting_open_orders(ctx: RunContext) -> int | None:
    """Wallet-wide pre-existing-order sweep; see the sync worker above."""
    if getattr(ctx, "dry_run", False):
        log.debug("[STARTUP] Pre-existing order sweep skipped (dry-run venue).")
        return None
    return await asyncio.to_thread(_cancel_preexisting_open_orders_sync, ctx)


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
    """The one deployment path: build 1..N slots, never a fallback.

    An explicit operator pin (``--condition-id``/tokens) builds exactly
    that market as a single slot through the same machinery; otherwise
    the MILP planner owns selection. Zero viable markets is a loud
    refusal (``SystemExit``) — there is no silent single-market
    auto-select fallback.
    """
    pin_markets = getattr(ctx.args, "pin_markets", None)
    if pin_markets:
        return await _build_pinned_basket(ctx, list(pin_markets))
    from polymarketbot.live.supervisor.milp_cache import create_pooled_http_session
    from polymarketbot.live.supervisor.portfolio import (
        MarketSlot,
        PortfolioCoordinator,
        build_engine_for_market,
        market_url,
        plan_live_portfolio,
        size_market_for_allocation,
    )

    def _finish(built_slots: list[MarketSlot]) -> bool:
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
        return True

    if ctx.args.condition_id or ctx.args.token_yes or ctx.args.token_no:
        # Explicit operator pin: exactly this market, one slot, same
        # machinery (measured sizing unless the operator stated a size).
        from polymarketbot.gamma import GammaClient
        from polymarketbot.live.runner_market import (
            resolve_candidate_market_details,
            resolve_market_details,
        )
        from polymarketbot.live.supervisor.sizing import apply_quote_sizing

        # Token bypass for conditions outside the rewards list: build the
        # same candidate shape the basket path uses, or the resolver's
        # --token-yes/--token-no escape never engages.
        pin_candidate = None
        if getattr(ctx.args, "token_yes", None) and getattr(ctx.args, "token_no", None):
            from types import SimpleNamespace

            pin_candidate = SimpleNamespace(
                tokens=[
                    SimpleNamespace(outcome="YES", token_id=str(ctx.args.token_yes)),
                    SimpleNamespace(outcome="NO", token_id=str(ctx.args.token_no)),
                ]
            )
        market = await asyncio.to_thread(
            resolve_candidate_market_details,
            resolve_market_details,
            ctx.feed,
            ctx.clob_client,
            ctx.args.condition_id,
            float(ctx.trading_bankroll),
            pin_candidate,
            gamma=GammaClient(),
            ctf_client=getattr(ctx, "ctf_client", None),
        )
        if market["neg_risk"] and not ctx.dry_run and not getattr(ctx.args, "paper", False):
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
                raise SystemExit(2)
        if market["neg_risk"] and not ctx.dry_run and not neg_risk_settlement_available(
            ctx.clob_client, getattr(ctx, "ctf_client", None)
        ):
            log.critical(
                "Refusing live trading on a neg-risk market: neither the CTF EOA path "
                "nor the gasless relayer can settle a NegRiskAdapter merge. Configure "
                "on-chain settlement or pick a non-neg-risk market."
            )
            raise SystemExit(2)
        ctx.market = market
        if ctx.args.quote_size is not None:
            abort = apply_quote_sizing(ctx)
            if abort is not None:
                raise SystemExit(abort)
            quote_sz = float(ctx.quote_sz)
            spread_off = float(ctx.spread_off)
            comp = ctx.comp_score
            effective = float(ctx.trading_bankroll)
            spread_policy = getattr(ctx, "spread_policy", None)
        else:
            session = create_pooled_http_session(64)
            try:
                sized = size_market_for_allocation(
                    ctx,
                    market=market,
                    allocation_usd=float(ctx.trading_bankroll),
                    remaining_wallet_slack_usd=max(
                        0.0, float(ctx.total_wallet) - float(ctx.trading_bankroll)
                    ),
                    http_session=session,
                )
            finally:
                session.close()
            if sized is None:
                log.critical(
                    f"[DEPLOY] explicit market {str(market.get('condition_id') or '')[:12]} "
                    "cannot be sized inside the cap; refusing to deploy"
                )
                raise SystemExit(1)
            quote_sz, spread_off, effective, spread_policy, comp = sized
        eng = build_engine_for_market(
            ctx,
            market=market,
            allocated_capital_usd=float(effective),
            quote_sz=float(quote_sz),
            spread_off=float(spread_off),
            comp_score=comp,
        )
        slot = MarketSlot(
            market=market,
            engine=eng,
            allocated_capital_usd=float(effective),
            quote_sz=float(quote_sz),
            spread_off=float(spread_off),
            spread_policy=spread_policy or {},
            comp_score=comp,
            expected_daily_usd=float(market.get("expected_payout_usd") or 0.0),
        )
        log.info(
            f"[DEPLOY] explicit single market built as one slot: "
            f"{str(market.get('question') or '')[:48]!r} "
            f"(${float(effective):.2f}, {float(quote_sz):.0f}sh @ {float(spread_off):.2f}c) "
            f"{market_url(market)}"
        )
        return _finish([slot])

    planned = await asyncio.to_thread(
        plan_live_portfolio,
        ctx,
        find_markets=getattr(ctx.deps, "find_optimal_lp_markets", None),
    )
    if not planned:
        log.critical(
            "[DEPLOY] MILP planner returned zero viable markets (calibrated "
            "viability, exit gate and sizing refused every candidate); "
            "refusing to deploy — there is no fallback selection"
        )
        raise SystemExit(1)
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

    return _finish(built_slots)


async def run_startup_check(ctx: RunContext) -> int | None:
    """Reconcile against venue truth and refuse to trade on an unready preflight."""
    engines = [s.engine for s in ctx.slots] if getattr(ctx, "slots", None) else [ctx.engine]

    async def _abort_all() -> None:
        for eng in engines:
            await _close_engine_quietly(eng)

    # No risk-calibration gate any more (removed 2026-12-12): nothing
    # provisional to check. The unified risk engine runs without OFI
    # flow coefficients; see _install_risk_gate in live/base.py.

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
    with console_write_lock():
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
    if len(slots) > 1:
        cid_label = f"{len(slots)} markets (MILP optimization)"
    else:
        from polymarketbot.live.supervisor.portfolio import market_url

        cid_label = market_url(ctx.market) or (
            str(ctx.market["condition_id"])[:18] + "..."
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
