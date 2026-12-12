"""Market status and redemption."""

from __future__ import annotations

import asyncio
import json
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

from polymarketbot.live.runner_market import MARKET_STATUS_INTERVAL, _coerce_float
from polymarketbot.live.supervisor.helpers import _thread_optional
from polymarketbot.logs import get_logger

if TYPE_CHECKING:  # the run record only appears in annotations
    from polymarketbot.live.supervisor.context import RunContext

log = get_logger("real_money_trader")

REDEEM_RETRY_INTERVAL = 60.0

# The values the venue publishes once UMA has finalised a question. ``closed``
# is the *trading* state: a market stops accepting orders at its end date but
# its condition stays unresolved until the oracle reports, and
# ``redeemPositions`` on an unresolved condition reverts (a reverting tx burns
# gas and pays nothing). Resolution is therefore a separate gate from ``closed``.
# Polymarket publishes ``uma_resolution_status`` on the CLOB market object and
# ``umaResolutionStatuses`` (a JSON-encoded list, one entry per dispute round)
# on the Gamma market object.
RESOLVED_STATUS_VALUES = frozenset({"resolved", "final", "settled"})


def _resolution_status(status: dict[str, Any] | None) -> str | None:
    """The market's UMA resolution status in lower case, or ``None`` if unpublished."""
    if not isinstance(status, dict):
        return None
    raw = status.get("raw") if isinstance(status.get("raw"), dict) else {}
    for key in ("uma_resolution_status", "umaResolutionStatus"):
        for source in (status, raw):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
    for key in ("umaResolutionStatuses", "uma_resolution_statuses"):
        for source in (status, raw):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                try:
                    decoded = json.loads(value)
                except ValueError:
                    return value.strip().strip('[]"').lower() or None
                if isinstance(decoded, list) and decoded:
                    # One entry per dispute round; the newest is last.
                    return str(decoded[-1]).strip().lower()
                return value.strip().lower()
            if isinstance(value, (list, tuple)) and value:
                return str(value[-1]).strip().lower()
    return None


def _market_resolved(status: dict[str, Any] | None) -> bool:
    """True only when the venue reports the question's outcome as final."""
    return _resolution_status(status) in RESOLVED_STATUS_VALUES


def _redeemable_shares(engine: Any) -> float:
    """Outcome-token inventory the redeem path would retire, in shares."""
    try:
        return max(0.0, float(getattr(engine, "shares_yes", 0.0) or 0.0)) + max(
            0.0, float(getattr(engine, "shares_no", 0.0) or 0.0)
        )
    except (TypeError, ValueError):
        return 0.0


def _redeem_neg_risk_kwargs(ctf_client: Any, neg_risk: bool) -> dict[str, Any]:
    """``neg_risk=`` for clients that gate the neg-risk redeem route.

    A live client must be told the condition is neg-risk, or it would sign the
    CTF ``redeemPositions`` call that cannot pay an adapter-owned question. The
    paper venue simulates settlement against its own ledger - it has no contract
    route to get wrong - and its ``redeem_positions`` does not take the flag, so
    a simulated client is called unchanged.
    """
    if not neg_risk or bool(getattr(ctf_client, "is_simulated", False)):
        return {}
    return {"neg_risk": True}


def _settle_redeemed_inventory(engine: Any) -> tuple[float, float]:
    """Zero the counters of a confirmed redemption; return the retired amounts.

    A confirmed ``redeemPositions`` burns **both** outcome balances: the winning
    tokens pay par and the losing ones pay nothing. The engine's local counters
    then describe inventory that no longer exists, and a later residual check
    would read a phantom position. The redeemed amounts are returned so callers
    can report what settled; the collateral itself arrives on chain and is
    reconciled by the wallet, so no cash figure is invented here.
    """
    lock = getattr(engine, "_lock", None)
    with (lock if lock is not None else nullcontext()):
        settled_yes = max(0.0, float(getattr(engine, "shares_yes", 0.0) or 0.0))
        settled_no = max(0.0, float(getattr(engine, "shares_no", 0.0) or 0.0))
        for name in ("shares_yes", "shares_no", "avg_cost_yes", "avg_cost_no"):
            try:
                setattr(engine, name, 0.0)
            except (AttributeError, TypeError) as exc:
                logger.warning(
                    f"Redeemed inventory could not be zeroed on "
                    f"{getattr(engine, 'condition_id', '?')!s}: {name}: {exc}"
                )
    return settled_yes, settled_no


async def redeem_resolved_positions_on_shutdown(
    ctx: RunContext, engines: list[Any]
) -> list[dict[str, Any]]:
    """Redeem every resolved condition that still holds outcome tokens.

    The shutdown flatten may leave a residual it cannot sell (below the venue
    minimum, no displayed depth, a market that already stopped trading). Once
    the market is *resolved* the winning tokens redeem for par on-chain, so
    shutdown retires them instead of leaving inventory that nothing will ever
    collect. A closed-but-unresolved market is skipped: its condition is not
    final and the redeem call would revert for gas.

    Returns one record per engine with the engine handle, ``condition_id``,
    ``attempted``, ``redeemed`` and a ``reason`` when it was skipped or failed.
    A caller deciding the process exit code keys on ``engine`` (identity), not
    on ``condition_id``: a market with an empty id would match every engine.
    """
    results: list[dict[str, Any]] = []
    for engine in engines:
        record: dict[str, Any] = {
            "engine": engine,
            "condition_id": str(getattr(engine, "condition_id", "") or ""),
            "attempted": False,
            "redeemed": False,
            "reason": "",
        }
        results.append(record)
        shares = _redeemable_shares(engine)
        if shares <= 1e-9:
            continue
        if not ctx.settlement_available:
            record["reason"] = "on-chain settlement is unavailable for this account"
            continue
        cid = record["condition_id"]
        status = await _thread_optional("Market status check", ctx.clob_client.get_market, cid)
        if not _market_resolved(status):
            record["reason"] = (
                "market is not resolved"
                + (
                    f" (uma_resolution_status={_resolution_status(status)!r})"
                    if _resolution_status(status)
                    else " (no resolution status published)"
                )
            )
            log.info(f"[SHUTDOWN REDEEM] {cid[:12]}: {record['reason']}; residual stays on chain.")
            continue
        record["attempted"] = True
        result = await _thread_optional(
            "CTF shutdown redeems",
            ctx.ctf_client.redeem_positions,
            cid,
            index_sets=[1, 2],
            neg_risk=bool(getattr(engine, "neg_risk", False)),
        )
        if result is not None and bool(getattr(result, "success", False)):
            record["redeemed"] = True
            settled_yes, settled_no = _settle_redeemed_inventory(engine)
            record["settled_yes"] = settled_yes
            record["settled_no"] = settled_no
            log.info(
                f"[SHUTDOWN REDEEM] {cid[:12]}: positions redeemed on-chain "
                f"(YES {settled_yes:.2f} / NO {settled_no:.2f} retired): "
                f"tx={getattr(result, 'tx_hash', '') or 'n/a'}."
            )
        else:
            record["reason"] = str(
                getattr(result, "error", None) or "redemption did not confirm"
            )
            log.warning(f"[SHUTDOWN REDEEM] {cid[:12]}: {record['reason']}.")
    return results


async def _check_one_slot_lifecycle(ctx: RunContext, slot: Any, now: float) -> None:
    if now - slot.last_market_check < MARKET_STATUS_INTERVAL:
        return
    slot.last_market_check = now
    cid = str(slot.market["condition_id"])
    status = await _thread_optional("Market status check", ctx.clob_client.get_market, cid)
    end_passed = now >= float(slot.market["end_timestamp"])
    closed = bool((status or {}).get("closed"))
    accepting = (status or {}).get("accepting_orders")
    reason: str | None = None
    if closed:
        reason = "market closed"
    elif accepting is False:
        reason = "market not accepting orders"
    elif end_passed:
        reason = "market end date passed"
    if reason is not None:
        if not slot.market_halt_done:
            slot.engine.halt_trading(reason, cancel=False)
            slot.engine.market_closed = True
            slot.market_halt_done = True
            slot.draining = True
            slot.drain_reason = reason
            slot.drain_finalize_kicked = False
            log.warning(f"[MARKET LIFECYCLE] {cid[:12]} {reason}. Quoting halted.")
        elif slot.engine.trading_enabled:
            slot.engine.halt_trading(reason, cancel=False)
        if not slot.quotes_cancelled:
            slot.quotes_cancelled = bool(await asyncio.to_thread(slot.engine.cancel_all_quotes))
            if slot.quotes_cancelled:
                log.info(f"[MARKET LIFECYCLE] {cid[:12]} quotes cancelled; venue confirmed empty.")
            else:
                log.critical(f"[MARKET LIFECYCLE] {cid[:12]} quote cancellation NOT confirmed by venue.")

    if (
        slot.market_halt_done
        and ctx.args.redeem_on_close
        and not slot.redeem_done
        and now - slot.last_redeem_attempt >= REDEEM_RETRY_INTERVAL
    ):
        resolved = _market_resolved(status)
        if not resolved:
            # A closed market is not a resolved one: the condition is final
            # only when UMA reports, and redeemPositions before that reverts.
            if not getattr(slot, "redeem_unresolved_warned", False):
                slot.redeem_unresolved_warned = True
                log.info(
                    f"[MARKET LIFECYCLE] {cid[:12]} is closed but not resolved "
                    f"(uma_resolution_status={_resolution_status(status)!r}); "
                    "redemption is deferred until the outcome is final."
                )
        else:
            slot.last_redeem_attempt = now
            if not ctx.settlement_available:
                if not slot.redeem_skip_warned:
                    slot.redeem_skip_warned = True
                    log.warning(
                        "--redeem-on-close: on-chain redemption is unavailable for this "
                        f"account (signature_type={getattr(ctx.creds, 'signature_type', 0)}, "
                        "dry-run, or no signing key). Positions can only be exited by selling on the CLOB."
                    )
            else:
                state = await _thread_optional("Telemetry read", slot.engine.get_telemetry)
                shares = 0.0
                if isinstance(state, dict):
                    shares = float(_coerce_float(state.get("shares_yes")) or 0.0) + float(
                        _coerce_float(state.get("shares_no")) or 0.0
                    )
                if shares <= 0.0:
                    log.info(f"[REDEEM] {cid[:12]} has no outcome-token inventory; nothing to redeem.")
                    slot.redeem_done = True
                else:
                    result = await _thread_optional(
                        "CTF redeems",
                        ctx.ctf_client.redeem_positions,
                        cid,
                        index_sets=[1, 2],
                        neg_risk=bool(slot.market.get("neg_risk")),
                    )
                    if result is not None:
                        if bool(getattr(result, "success", False)):
                            log.info(
                                f"[REDEEM] {cid[:12]} positions redeemed on-chain: "
                                f"tx={getattr(result, 'tx_hash', '') or 'n/a'}."
                            )
                            slot.redeem_done = True
                        else:
                            log.warning(
                                f"[REDEEM] {cid[:12]} redemption failed (retrying in "
                                f"{REDEEM_RETRY_INTERVAL:.0f}s): "
                                f"{getattr(result, 'error', None) or 'unknown error'}."
                            )


async def market_lifecycle(ctx: RunContext, now: float) -> None:
    """Halt on dead market(s), then redeem once closed."""
    slots = getattr(ctx, "slots", None)
    if slots and len(slots) > 1:
        sem = asyncio.Semaphore(16)

        async def _bounded_check(slot: Any) -> None:
            async with sem:
                await _check_one_slot_lifecycle(ctx, slot, now)

        await asyncio.gather(*[_bounded_check(slot) for slot in list(slots)])
        if all(s.market_halt_done for s in slots):
            ctx.market_halt_done = True
        return
    # -- Market lifecycle (every 60 s) ----------------------------------
    if now - ctx.last_market_check >= MARKET_STATUS_INTERVAL:
        ctx.last_market_check = now
        status = await _thread_optional(
            "Market status check", ctx.clob_client.get_market, ctx.market["condition_id"]
        )
        end_passed = now >= float(ctx.market["end_timestamp"])
        closed = bool((status or {}).get("closed"))
        accepting = (status or {}).get("accepting_orders")
        reason: str | None = None
        if closed:
            reason = "market closed"
        elif accepting is False:
            reason = "market not accepting orders"
        elif end_passed:
            reason = "market end date passed"
        if reason is not None:
            if not ctx.market_halt_done:
                # cancel=False keeps the blocking venue cancel off the event loop.
                ctx.engine.halt_trading(reason, cancel=False)
                ctx.engine.market_closed = True
                ctx.market_halt_done = True
                log.warning(f"[MARKET LIFECYCLE] {reason}. Quoting halted.")
            elif ctx.engine.trading_enabled:
                # Never let a breaker reset re-enable quoting on a dead market.
                ctx.engine.halt_trading(reason, cancel=False)
            if not ctx.quotes_cancelled:
                ctx.quotes_cancelled = bool(await asyncio.to_thread(ctx.engine.cancel_all_quotes))
                if ctx.quotes_cancelled:
                    log.info("[MARKET LIFECYCLE] Quotes cancelled; the venue confirmed empty.")
                else:
                    log.critical(
                        "[MARKET LIFECYCLE] Quote cancellation is NOT confirmed by the venue."
                    )

        # Redemption: once a minute until it succeeds or the run ends.
        if (
            ctx.market_halt_done
            and ctx.args.redeem_on_close
            and not ctx.redeem_done
            and now - ctx.last_redeem_attempt >= REDEEM_RETRY_INTERVAL
        ):
            if not _market_resolved(status):
                # Closed != resolved: the condition is final only when UMA
                # reports, and redeemPositions before that reverts for gas.
                if not getattr(ctx, "redeem_unresolved_warned", False):
                    ctx.redeem_unresolved_warned = True
                    log.info(
                        "[MARKET LIFECYCLE] Market is closed but not resolved "
                        f"(uma_resolution_status={_resolution_status(status)!r}); "
                        "redemption is deferred until the outcome is final."
                    )
            else:
                ctx.last_redeem_attempt = now
                if not ctx.settlement_available:
                    if not ctx.redeem_skip_warned:
                        ctx.redeem_skip_warned = True
                        log.warning(
                            "--redeem-on-close: on-chain redemption is unavailable for this "
                            f"account (signature_type={getattr(ctx.creds, 'signature_type', 0)}, "
                            "dry-run, or no signing key). Positions can only be exited by "
                            "selling on the CLOB."
                        )
                else:
                    state = await _thread_optional("Telemetry read", ctx.engine.get_telemetry)
                    shares = 0.0
                    if isinstance(state, dict):
                        shares = float(_coerce_float(state.get("shares_yes")) or 0.0) + float(
                            _coerce_float(state.get("shares_no")) or 0.0
                        )
                    if shares <= 0.0:
                        log.info("[REDEEM] No outcome-token inventory remains; nothing to redeem.")
                        ctx.redeem_done = True
                    else:
                        result = await _thread_optional(
                            "CTF redeems",
                            ctx.ctf_client.redeem_positions,
                            ctx.market["condition_id"],
                            index_sets=[1, 2],
                            neg_risk=bool(ctx.market.get("neg_risk")),
                        )
                        if result is not None:
                            if bool(getattr(result, "success", False)):
                                log.info(
                                    f"[REDEEM] Positions redeemed on-chain: "
                                    f"tx={getattr(result, 'tx_hash', '') or 'n/a'}."
                                )
                                ctx.redeem_done = True
                            else:
                                log.warning(
                                    f"[REDEEM] Redemption failed (retrying in "
                                    f"{REDEEM_RETRY_INTERVAL:.0f}s): "
                                    f"{getattr(result, 'error', None) or 'unknown error'}."
                                )
