"""Market status and redemption."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from polymarketbot.live.runner_market import MARKET_STATUS_INTERVAL, _coerce_float
from polymarketbot.live.supervisor.helpers import _thread_optional
from polymarketbot.logs import get_logger

if TYPE_CHECKING:  # the run record only appears in annotations
    from polymarketbot.live.supervisor.context import RunContext

log = get_logger("real_money_trader")

REDEEM_RETRY_INTERVAL = 60.0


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
