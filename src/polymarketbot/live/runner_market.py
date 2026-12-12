"""Market resolution and opportunistic rewards-market switching.

``resolve_market_details`` resolves the traded market, its real token ids and
execution metadata. The switching helpers decide whether an auto-selected
market should migrate and rebind the engine when it does. The command-line
coercion helpers they share live here too; ``polymarketbot.live.runner``
re-exports the names it uses.
"""

from __future__ import annotations

import inspect
import math
import re
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from polymarketbot.fees import FeeScheduleUnreadable, schedule_for_market
from polymarketbot.gamma import GammaClient
from polymarketbot.logs import get_logger
from polymarketbot.market import TokenConfig
from polymarketbot.strategy.reward.scanner import (
    MarketOpportunity,
    OpportunityScanner,
    find_optimal_lp_markets,
    validate_market_for_live,
)
from polymarketbot.strategy.reward.scanner.candidates import enrich_underlying_market
from polymarketbot.strategy.reward.switching import (
    OpportunisticSwitchingEngine,
    SwitchingConfig,
)
from polymarketbot.strategy.venue.clob import ClobAPIError
from polymarketbot.strategy.venue.feed import LivePolymarketFeed

if TYPE_CHECKING:  # the engine only appears in the rebind annotation
    from polymarketbot.live.engine import RealMoneyTradingEngine

log = get_logger("real_money_trader")

NUMERIC_TOKEN_PATTERN = re.compile(r"^\d+$")
# Market lifecycle and the opportunistic rewards-universe re-scan share this cadence.
MARKET_STATUS_INTERVAL = 60.0


# ---------------------------------------------------------------------------
# Small coercion helpers (never invent a value)
# ---------------------------------------------------------------------------
def _coerce_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def _numeric_token_id(value: Any) -> str | None:
    """Return a CLOB token id (plain decimal digits) or None."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value) if value > 0 else None
    if isinstance(value, str):
        stripped = value.strip()
        if NUMERIC_TOKEN_PATTERN.fullmatch(stripped):
            return stripped
    return None


# A binary market labels its legs differently per family: most publish
# ``YES``/``NO``, the crypto 5m/15m up-down markets publish ``Up``/``Down``.
# The engine's two legs are called YES and NO internally, so the mapping is by
# the venue's own label; an outcome this map does not know is left undiscovered
# and the operator must pass --token-yes/--token-no explicitly.
_YES_OUTCOMES = ("YES", "UP")
_NO_OUTCOMES = ("NO", "DOWN")


def _binary_outcome_tokens(
    tokens: Any,
) -> tuple[str | None, str | None, float | None]:
    """Map a binary payload's tokens onto the engine's (YES, NO) legs.

    Returns ``(yes_token, no_token, yes_price)``. ``yes_price`` is ``None`` when
    the YES/UP leg publishes no price in (0, 1) — the caller measures the mid
    from the book instead of assuming 0.50.
    """
    yes_token: str | None = None
    no_token: str | None = None
    yes_price: float | None = None
    for token in tokens or []:
        if not isinstance(token, dict):
            continue
        outcome = str(token.get("outcome", "")).strip().upper()
        if outcome in _YES_OUTCOMES and yes_token is None:
            yes_token = _numeric_token_id(token.get("token_id"))
            price = _coerce_float(token.get("price"))
            if price is not None and 0.0 < price < 1.0:
                yes_price = price
        elif outcome in _NO_OUTCOMES and no_token is None:
            no_token = _numeric_token_id(token.get("token_id"))
    return yes_token, no_token, yes_price


def _parse_iso_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _first_string(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _first_bool(*values: Any) -> bool | None:
    for value in values:
        if value is None:
            continue
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("true", "1", "yes"):
                return True
            if lowered in ("false", "0", "no"):
                return False
    return None


def _payload_is_neg_risk(payload: dict[str, Any] | None) -> bool:
    """Whether a payload states neg-risk; an absent flag is not a yes.

    Auto-selection skips a market only on a stated ``true``. A payload that
    omits the field is left in place and the startup/switch gate decides with
    the authoritative CLOB value.
    """
    if not payload:
        return False
    return _first_bool(payload.get("neg_risk"), payload.get("negRisk")) is True


def _reward_rate(raw_market: dict[str, Any]) -> float:
    config = raw_market.get("rewards_config")
    if isinstance(config, (list, tuple)) and config:
        first = config[0]
        if isinstance(first, dict):
            rate = _coerce_float(first.get("rate_per_day"))
            if rate is not None:
                return rate
    return _coerce_float(raw_market.get("rewards_daily_rate")) or 0.0


def _market_category(question: str) -> str:
    lowered = question.lower()
    if any(k in lowered for k in ("senate", "house", "president", "election", "democrat", "republican", "tax", "vote")):
        return "politics"
    if any(k in lowered for k in ("btc", "eth", "crypto", "bitcoin", "ethereum", "solana")):
        return "crypto"
    if any(k in lowered for k in ("nba", "nfl", "champion", "match", "cup")):
        return "sports"
    return "default"


# ---------------------------------------------------------------------------
# Gamma's authoritative execution metadata
# ---------------------------------------------------------------------------
# The CLOB rewards payload and ``GET /markets/{cid}`` publish ``fee_rate_bps``
# (an order-payload field) but not the fee *curve*. Gamma is the only source of
# ``feeSchedule`` (``{rate, exponent, takerOnly, rebateRate}``, e.g. the crypto
# up/down curve 0.07 / exponent 1 / rebate 0.2), of ``orderMinSize`` and of the
# reward campaign's own min size and max spread. Without them the engine books
# every taker fee as zero on a fee-charging market.
_GAMMA_FEE_FIELDS = ("feeSchedule", "feesEnabled", "feeType")
# Gamma's camelCase name -> the key the resolved payload (and its validators)
# read. ``orderMinSize`` keeps its own spelling because that is the key
# ``GammaClient.min_order_size`` reads.
_GAMMA_FIELD_MAP = {
    "orderMinSize": "orderMinSize",
    "orderPriceMinTickSize": "tick_size",
    "negRisk": "neg_risk",
    "rewardsMinSize": "rewards_min_size",
    "rewardsMaxSpread": "rewards_max_spread",
}
_PAYLOAD_FEE_FIELDS = ("feeSchedule", "fees", "feesEnabled", "feeType")


def _payload_declares_fees(payload: dict[str, Any]) -> bool:
    """True when the payload already states this market's fee treatment."""
    return any(payload.get(key) is not None for key in _PAYLOAD_FEE_FIELDS)


def _apply_gamma_metadata(
    raw_market: dict[str, Any],
    gamma: Any,
    *,
    live: bool,
    cid: str,
    clob_fee_rate_bps: float | None = None,
) -> None:
    """Fill the fee curve, order minimum and reward config from Gamma.

    The venue's own payload wins wherever it published a value; Gamma only
    fills what the payload does not carry. A fee-charging market whose curve
    cannot be read refuses startup instead of trading with a zero fee: a
    fabricated zero inflates the measured edge on exactly the markets the venue
    charges for (``docs/fees.md``).

    The read happens only in a live-money run. A dry-run never touches Gamma,
    and it says so: the simulated engine prices fees at zero because no fee
    curve was measured for it.
    """
    if not live:
        log.info(
            f"Dry-run: fee curve, order minimum and reward config for {cid} stay as the "
            "CLOB payload reports them (Gamma is not queried); fees are priced at zero."
        )
        return
    try:
        row = gamma.market(cid)
    except Exception as exc:  # noqa: BLE001 - a metadata read is a measurement
        row = None
        log.warning(f"Gamma market metadata read failed for {cid}: {exc}")
    if not isinstance(row, dict):
        if clob_fee_rate_bps is not None and clob_fee_rate_bps <= 0.0:
            log.warning(
                f"Gamma published no market row for {cid}; the CLOB itself reports a "
                "zero fee rate, so the market is treated as fee-free. The venue order "
                "minimum must come from the CLOB payload."
            )
            return
        raise SystemExit(
            f"Gamma published no market row for {cid}, so the fee curve and the venue "
            "order minimum cannot be resolved; refusing to trade a market whose fees "
            "are unmeasured."
        )

    for key in _GAMMA_FEE_FIELDS:
        value = row.get(key)
        if value is not None and raw_market.get(key) is None:
            raw_market[key] = value
    for source_key, target_key in _GAMMA_FIELD_MAP.items():
        value = row.get(source_key)
        if value is not None and raw_market.get(target_key) is None:
            raw_market[target_key] = value
    norm_fn = getattr(gamma, "normalize_market_meta", None) or GammaClient.normalize_market_meta
    settlement_meta = norm_fn(row, cid)
    if settlement_meta is not None:
        raw_market["_settlement_meta"] = settlement_meta

    try:
        schedule_for_market(raw_market)
    except FeeScheduleUnreadable as exc:
        raise SystemExit(
            f"Market {cid} declares fees that cannot be priced: {exc}. "
            "Refusing to trade a fee-charging market on an assumed zero."
        ) from exc


def _settlement_available(ctf_client: Any) -> bool:
    enabled = getattr(ctf_client, "is_settlement_enabled", False)
    if callable(enabled):
        enabled = enabled()
    return bool(enabled)


def neg_risk_settlement_available(clob: Any, ctf_client: Any | None = None) -> bool:
    """True when this account has any path that can settle a neg-risk pair.

    A direct EOA settles through ``NegRiskAdapter.mergePositions`` and needs the
    CTF client's live EOA path (``is_settlement_enabled``); a smart wallet needs
    the gasless relayer. Nothing here depends on ``negRiskMarketID``: only the
    cross-question conversion uses that grouping id.
    """
    ctf = ctf_client if ctf_client is not None else getattr(clob, "ctf_client", None)
    # The client owns the answer when it publishes one: it alone knows the
    # account's signature type and whether a live broadcast path exists, so a
    # bare ``uses_relayer`` flag must not admit an unsupported wallet.
    available = getattr(ctf, "neg_risk_settlement_available", None)
    if isinstance(available, bool):
        return available
    enabled = getattr(ctf, "is_settlement_enabled", False)
    if callable(enabled):
        enabled = enabled()
    if bool(enabled) or bool(getattr(ctf, "uses_relayer", False)):
        return True
    if ctf is not None:
        # A supplied client already answered the question; do not re-derive it
        # from credentials that cannot see a malformed private key.
        return False
    if bool(getattr(clob, "is_simulated", False)):
        # The paper venue is itself a settlement path (PaperCtfClient).
        return True
    creds = getattr(clob, "credentials", None)
    signature_type = int(getattr(creds, "signature_type", 0) or 0)
    if signature_type == 0:
        # A live EOA settles directly; the CLOB client is built from the same key.
        return bool(getattr(creds, "has_signing_key", False))
    return bool(getattr(creds, "relayer_api_key", ""))


# ---------------------------------------------------------------------------
# Opportunistic rewards-market switching
# ---------------------------------------------------------------------------
class MarketSwitchBlocked(RuntimeError):
    """The old market cannot be abandoned safely, so the migration is deferred."""


def market_opportunity(market: dict[str, Any], net_expected_yield: float) -> MarketOpportunity:
    """Describe the runner's active market as a scanner opportunity.

    The switching engine compares ``net_expected_yield`` against scanner-scored
    candidates, so the value must be the measured $/day of the active market.
    """
    mid = float(market.get("mid_price") or 0.5)
    return MarketOpportunity(
        condition_id=str(market["condition_id"]),
        question=str(market.get("question") or ""),
        rate_per_day=float(market.get("daily_reward") or 0.0),
        rewards_min_size=float(market.get("min_size") or 0.0),
        rewards_max_spread=float(market.get("max_spread") or 0.0),
        mid_price=mid,
        category=str(market.get("category") or "default"),
        tokens=[
            TokenConfig(token_id=str(market["token_yes"]), outcome="YES", price=mid),
            TokenConfig(token_id=str(market["token_no"]), outcome="NO"),
        ],
        event_id=market.get("event_id"),
        daily_reward_payout=float(market.get("daily_reward") or 0.0),
        net_expected_yield=float(net_expected_yield),
        passed_payout_floor=True,
    )


def build_switching_engine(
    market: dict[str, Any],
    *,
    bankroll_usd: float,
    live_yield: float,
) -> OpportunisticSwitchingEngine | None:
    """Build the rewards re-scan engine for an auto-selected market.

    A pinned ``--condition-id`` is an operator decision and never migrates.
    The hurdle and its amortisation horizon are not configured here: the engine
    solves both from measured quantities (round-trip cost per dollar moved and
    the payback period). This function supplies the one measurement the engine
    cannot take itself - the persisted CLOB round trip that prices the unquoted
    interval.
    """
    if not market.get("auto_selected"):
        return None
    from polymarketbot.live.engine.deskew import persisted_clob_rtt_s
    from polymarketbot.strategy.reward.capital_curve import dynamic_scan_interval

    interval = dynamic_scan_interval(float(bankroll_usd))
    if not math.isfinite(interval):
        # No usable capital curve and no measured scan pass yet: there is no
        # derived cadence to hand the switch engine (its quote horizon is
        # read at this interval), so refuse the engine instead of inventing
        # one. The supervisor's forced re-scans still run.
        log.error(
            "[SCAN POLICY] no derived re-scan interval (no usable capital "
            "curve, no measured scan pass); refusing the auto-switch engine - "
            "run polymarketbot.tools.measurement_daemon to build the curve"
        )
        return None
    log.info(
        f"[SCAN POLICY] bankroll ${float(bankroll_usd):,.2f} -> re-scan "
        f"interval {interval:.0f}s (max(near-set refresh time, 2x last measured pass))"
    )
    from polymarketbot.strategy.reward.fill_measurement import (
        seconds_to_reward_reset,
    )

    config = SwitchingConfig(
        scan_interval_seconds=interval,
        round_trip_latency_seconds=persisted_clob_rtt_s(),
        # The real hold horizon: a migrated dollar earns in the destination
        # only until the venue's 00:00 UTC payout reset, so a one-off switching
        # cost is amortised over the time actually left, not over the payback
        # point solved from the same cost (which made every positive delta its
        # own breakeven and let zero-margin churn through).
        amortization_horizon_hours=seconds_to_reward_reset() / 3600.0,
    )
    switcher = OpportunisticSwitchingEngine(
        scanner=OpportunityScanner(),
        config=config,
        bankroll_usd=bankroll_usd,
        concentration_pct=1.0,
    )
    switcher.set_active_market(market_opportunity(market, net_expected_yield=live_yield))
    return switcher


def rebind_engine_to_market(
    engine: RealMoneyTradingEngine,
    details: dict[str, Any],
    *,
    quote_size: float,
    spread_offset_cents: float,
) -> float:
    """Migrate a live engine from its current market to ``details``.

    The caller cancels the old quotes and halts quoting first; this function
    merges any complete sets it can, swaps every market-scoped field and clears
    book/microstructure state so the old market cannot price the new one.
    Returns the USDC unlocked by the merge (0.0 when there was nothing to merge).

    Raises:
        MarketSwitchBlocked: when the target market's fee schedule cannot be
            read, or when outcome-token inventory remains after the merge
            attempt. ``RealMoneyTradingEngine`` tracks one market's inventory
            at a time, so migrating with old shares would mark them against the
            new market.
    """
    # The switch is refused before anything on the engine is mutated: a market
    # with an unreadable fee curve cannot be priced, and the runner keeps the
    # old market rather than quoting the new one with stale fees.
    raw_market = details.get("raw_market")
    try:
        if not isinstance(raw_market, dict):
            raise FeeScheduleUnreadable(
                f"market {details.get('condition_id')!r} carries no raw market payload"
            )
        fee_schedule = schedule_for_market(raw_market)
    except FeeScheduleUnreadable as exc:
        log.error(f"[MARKET SWITCH] Refusing switch: {exc}")
        raise MarketSwitchBlocked(
            f"fee schedule for the target market is unreadable: {exc}"
        ) from exc

    unlocked_cash = 0.0
    try:
        merged = engine.trigger_ctf_merge()
    except Exception as exc:  # noqa: BLE001 - a failed merge must not leave quoting halted
        merged = None
        log.error(f"[MARKET SWITCH] Merge of the old market failed: {exc}")
    if merged is not None:
        unlocked_cash = float(getattr(merged, "usdc_unlocked", 0.0) or 0.0)

    remaining_yes = float(getattr(engine, "shares_yes", 0.0) or 0.0)
    remaining_no = float(getattr(engine, "shares_no", 0.0) or 0.0)
    if remaining_yes > 1e-9 or remaining_no > 1e-9:
        raise MarketSwitchBlocked(
            f"the old market still holds YES {remaining_yes:.6f} / "
            f"NO {remaining_no:.6f} after the complete-set merge"
        )

    old_cid = str(engine.condition_id)

    # Old-market fills queued for markout must stay NULL rather than be priced
    # against the new market's book.
    tracker = getattr(engine, "_markout_tracker", None)
    if tracker is not None:
        tracker.stop()

    engine.condition_id = details["condition_id"]
    engine.asset_id_yes = details["token_yes"]
    engine.asset_id_no = details["token_no"]
    engine.daily_reward_rate = float(details["daily_reward"])
    engine.rewards_max_spread = float(details["max_spread"])
    engine.rewards_min_size = float(details["min_size"])
    engine.quote_size = float(quote_size)
    engine.spread_offset_cents = float(spread_offset_cents)
    engine.tick_size = float(details["tick_size"])
    engine.quote_tick_size = engine.tick_size
    engine.market_question = (
        str(details.get("question") or raw_market.get("question") or "").strip() or None
    )
    engine.market_category = (
        str(details.get("category") or raw_market.get("category") or "").strip() or None
    )
    engine.neg_risk = bool(details["neg_risk"])
    engine.event_id = details.get("event_id")
    engine.fee_rate_bps = int(details["fee_rate_bps"])
    # Share count (``orderMinSize``); the engine attribute is a legacy name.
    engine.min_order_usd = float(
        details.get("order_min_shares", details["order_min_usd"])
    )
    # The target market's measured fee curve replaces the old market's; the
    # cached de-skew optimizer embeds that curve and its thresholds, so it must
    # be rebuilt against the new market on next use.
    engine.fee_schedule = fee_schedule
    engine._deskew_optimizer = None
    engine.days_to_resolution = float(details["days_to_resolution"])
    end_ts = details.get("end_timestamp")
    engine.resolution_ts = (
        float(end_ts) if isinstance(end_ts, (int, float)) else None
    )
    engine.competing_score_override = details.get("competing_score_override")
    engine.market_closed = False
    breakdown = getattr(engine, "actual_market_rewards_by_condition", None)
    engine.actual_market_reward_usd = (
        float(breakdown.get(engine.condition_id, 0.0) or 0.0)
        if isinstance(breakdown, dict)
        else 0.0
    )
    engine._last_settled_reward_daily_usd = 0.0
    # The old market is verified flat, so its cost basis must not carry over.
    engine.avg_cost_yes = 0.0
    engine.avg_cost_no = 0.0

    engine._best_bids.clear()
    engine._best_asks.clear()
    tape = getattr(engine, "kyle_tape", None)
    if tape is not None:
        # The old market's prints and mid path must not price the new one.
        tape.reset()
    engine._book_ts = {"YES": 0.0, "NO": 0.0}
    engine._rolling_price_ticks.clear()
    engine._volatility_cooldown_until = 0.0
    if hasattr(engine, "_market_reprice_timestamps"):
        engine._market_reprice_timestamps.clear()
    if hasattr(engine, "_market_suppress_timestamps"):
        engine._market_suppress_timestamps.clear()
    # A lot refusal belongs to the old market's capital: the new market gets a
    # fresh lot, so its refusal latch and rotation request start clear.
    engine._min_size_suppressed = False
    engine._quote_floor_unfunded = False
    engine._no_quotable_legs = False
    engine._min_size_rotation_pending = False
    engine._min_size_refusal_logged = False
    engine._market_entry_ts = time.time()
    engine._trigger_instant_scan = False
    engine._deskew_order = None
    engine._last_deskew_attempt_ts = 0.0
    engine.verified_scoring_orders.clear()
    engine.micro_risk.reset()
    engine.micro_risk.tick_size = engine.tick_size
    engine.latest_switching_cost = None
    engine.latest_hurdle_decision = None
    engine.governor.market_entry_times.pop(old_cid, None)
    engine.governor.market_entry_times[engine.condition_id] = time.time()
    engine.governor.current_allocations.pop(old_cid, None)
    # Imported here so the market module never depends on the engine module at
    # import time; ``live.engine`` re-exports MarkoutTracker for this path.
    from polymarketbot.live.engine import MarkoutTracker

    engine._markout_tracker = MarkoutTracker(
        conn=engine._conn,
        mid_getter=engine._fresh_mid,
        lock=engine._lock,
        db_path=getattr(engine, "db_path", None),
    )
    venue_state = getattr(getattr(engine, "clob_client", None), "state", None)
    if venue_state is not None and hasattr(venue_state, "register_market"):
        venue_state.register_market(
            engine.condition_id,
            engine.asset_id_yes,
            engine.asset_id_no,
            tick_size=engine.tick_size,
            fee_schedule=fee_schedule,
            daily_reward_rate=float(engine.daily_reward_rate or 0.0),
            max_spread_cents=float(engine.rewards_max_spread or 0.0),
            min_size=float(engine.rewards_min_size or 0.0),
        )
    return unlocked_cash


# ---------------------------------------------------------------------------
# Market resolution
# ---------------------------------------------------------------------------
def _resolve_token(requested: str | None, discovered: str | None, label: str, cid: str) -> str:
    """Resolve one token id, refusing a flag that disagrees with the CLOB.

    The CLOB market detail is authoritative: a stale ``--token-*`` (for example
    a Gamma snapshot taken before a market migration) must not silently place
    orders on a different asset. An explicit flag is allowed only when it
    matches the discovered token, or when the payload genuinely has none.
    """
    requested_token = _numeric_token_id(requested) if requested is not None else None
    if requested is not None and requested_token is None:
        raise SystemExit(
            f"--token-{label.lower()} is not a numeric CLOB token id: {requested!r}"
        )
    if discovered is not None:
        if requested_token is not None and requested_token != discovered:
            raise SystemExit(
                f"--token-{label.lower()} {requested_token} does not match the CLOB "
                f"{label} token {discovered} for {cid}; refusing to trade a stale token. "
                f"Omit --token-{label.lower()} to use the CLOB token."
            )
        return discovered
    if requested_token is not None:
        return requested_token
    raise SystemExit(
        f"Market {cid} has no numeric {label} token id in its payload. "
        f"Supply --token-{label.lower()} explicitly; token ids are never fabricated."
    )


def _passes_exit_gate(candidate: Any) -> bool:
    """Auto-select screen: the same exit gate the switch scan applies.

    Startup's single-market fallback picked near-resolution markets the
    gate evicts within a minute (2026-12-12: BoI, then 4+ ships) while
    the KKT path gates candidates at solve time. A candidate the gate
    cannot price or would immediately evict is never auto-selected; an
    unreadable gate verdict also fails closed (unmeasured is not passed).
    """
    try:
        from polymarketbot.live.supervisor.exit_gate import (
            exit_reason as _gate_exit_reason,
        )

        return _gate_exit_reason(candidate, time.time()) is None
    except Exception as exc:  # noqa: BLE001 - unpriceable candidate never auto-selected
        log.debug(f"[MARKET SELECT] exit-gate screen failed for candidate: {exc}")
        return False


def resolve_market_details(
    feed: LivePolymarketFeed,
    clob: Any,
    requested_cid: str | None = None,
    requested_yes: str | None = None,
    requested_no: str | None = None,
    bankroll: float = 150.0,
    min_size: float | None = None,
    max_spread: float | None = None,
    daily_reward: float | None = None,
    *,
    find_markets: Callable[..., Any] | None = None,
    gamma: Any | None = None,
    prefetched_market: Mapping[str, Any] | None = None,
    ctf_client: Any | None = None,
) -> dict[str, Any]:
    """Resolve the market, real token ids and execution metadata.

    ``find_markets`` lets the runner pass its own rewards-universe scan so an
    operator/test override of ``find_optimal_lp_markets`` on the runner module
    keeps working after the split. ``gamma`` supplies the authoritative fee
    curve, venue order minimum and reward campaign config that the CLOB payload
    does not publish; without it those stay exactly as the payload reports them.
    ``prefetched_market`` supplies an already-fetched raw market payload (e.g.
    from multi-page ``sampling-markets`` universe scans) when resolving a market
    outside page 1 of ``feed.get_rewards_markets_sync()``.

    Raises:
        SystemExit: when a market or token cannot be resolved, or when a live
            run cannot read the fee curve of a fee-charging market. Nothing is
            fabricated to keep the loop running.
    """
    scan_markets = find_markets or find_optimal_lp_markets
    log.info("Resolving market details from Polymarket CLOB API...")

    # ``clob.dry_run`` is False only in a real-money run. The neg-risk skip is
    # live-only and applies only when neither the EOA CTF settlement path nor
    # the relayer can close a neg-risk pair.
    live = not bool(getattr(clob, "dry_run", True))
    skip_neg_risk = live and not neg_risk_settlement_available(clob, ctf_client)
    markets: list[dict[str, Any]] = []
    target_market: dict[str, Any] | None = None
    competing_score_override: float | None = None
    daily_reward_override: float | None = None
    selected_range_1h: float | None = None
    selected_range_24h: float | None = None
    selected_fill_unmeasured: bool | None = None
    selected_trades_unmeasured: bool | None = None
    selected_p_fill: float | None = None
    selected_stay_fraction: float | None = None
    selected_fill_horizon_s: float | None = None
    selected_level_size_shares: float | None = None
    selected_intensity_lambda_day: float | None = None
    selected_fill_basis: str | None = None
    selected_spread_policy: dict[str, Any] | None = None
    selected_expected_payout: float | None = None

    if requested_cid:
        requested_lower = requested_cid.strip().lower()
        if (
            isinstance(prefetched_market, Mapping)
            and str(prefetched_market.get("condition_id", "")).strip().lower() == requested_lower
        ):
            target_market = dict(prefetched_market)
        else:
            markets = feed.get_rewards_markets_sync() or []
            for market in markets:
                if str(market.get("condition_id", "")).strip().lower() == requested_lower:
                    target_market = market
                    break
        if target_market is None and not (requested_yes and requested_no):
            raise SystemExit(
                f"Condition id {requested_cid!r} is not in the CLOB rewards list. "
                "Pass both --token-yes and --token-no to quote it anyway."
            )
    else:
        markets = feed.get_rewards_markets_sync() or []
        log.info(
            f"Auto-scanning the Polymarket universe for a market fitting a "
            f"${bankroll:.2f} sizing cap..."
        )
        try:
            scan_kwargs: dict[str, Any] = {"bankroll_usd": bankroll, "limit_output": 15}
            sig = inspect.signature(scan_markets)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            calm_opts: dict[str, Any] = {
                "exclude_catalysts": False,
                "max_range_1h_cents": None,
                "max_dust_mid_shift_ratio": 1.0,
                "use_live_microstructure": True,
            }
            for k, v in calm_opts.items():
                if accepts_var_kw or k in sig.parameters:
                    scan_kwargs[k] = v
            optimal_markets = scan_markets(**scan_kwargs)
        except Exception as exc:  # noqa: BLE001 - caller-supplied scan; fall back to rate sort
            log.warning(f"Optimal market scan failed ({exc}); falling back to the rewards rate sort.")
            optimal_markets = []
        if optimal_markets:
            # A live run skips a neg-risk candidate only when no settlement path
            # exists for it; a v1 neg-risk pair merges through the NegRiskAdapter
            # (EOA) or the relayer's CTF collateral adapter.
            best = None
            gated_out = 0
            for candidate in optimal_markets:
                if skip_neg_risk and _payload_is_neg_risk(candidate.get("raw_market")):
                    continue
                if candidate.get("event_denominator_unmeasured"):
                    # Neg-risk sibling competing unmeasured: the event
                    # denominator is unknown, so this candidate's share
                    # cannot be priced from its own book alone.
                    gated_out += 1
                    continue
                if not _passes_exit_gate(candidate):
                    gated_out += 1
                    continue
                best = candidate
                break
            if gated_out:
                log.info(
                    f"[MARKET SELECT] Skipped {gated_out} candidate(s) failing "
                    "the exit gate at auto-select."
                )
            if best is not None:
                target_market = best.get("raw_market")
                competing_score_override = _coerce_float(
                    best.get("conservative_competing_score") or best.get("competing_score")
                )
                daily_reward_override = _coerce_float(best.get("daily_pool"))
                if daily_reward_override:
                    # Price at realized epoch economics, not the list
                    # rate (daemon-measured venue/modelled ratio).
                    from polymarketbot.strategy.reward.realized_calibration import (
                        realized_ratio_for,
                    )

                    _ratio = realized_ratio_for(str(best.get("condition_id") or ""))
                    if _ratio is not None:
                        daily_reward_override *= _ratio
                selected_range_1h = _coerce_float(best.get("range_1h_cents"))
                selected_range_24h = _coerce_float(best.get("range_24h_cents"))
                selected_fill_unmeasured = bool(best.get("fill_unmeasured"))
                selected_trades_unmeasured = bool(best.get("trades_unmeasured"))
                selected_p_fill = _coerce_float(best.get("p_fill"))
                selected_stay_fraction = _coerce_float(best.get("stay_fraction"))
                selected_fill_horizon_s = _coerce_float(best.get("fill_horizon_s"))
                selected_level_size_shares = _coerce_float(best.get("level_size_shares"))
                selected_intensity_lambda_day = _coerce_float(best.get("intensity_lambda_day"))
                selected_fill_basis = best.get("fill_basis")
                live_pol = best.get("live_spread_policy")
                if isinstance(live_pol, dict):
                    selected_spread_policy = dict(live_pol)
                selected_expected_payout = _coerce_float(
                    best.get("conservative_net_daily") or best.get("real_daily_payout")
                )
                log.info(
                    f"Auto-selected: '{best.get('question', 'n/a')}' "
                    f"(Pool: ${daily_reward_override or 0.0:,.2f}/day, "
                    f"Competing depth: {best.get('qualifying_shares', 0.0):,.0f} sh)"
                )
        if target_market is None and markets:
            skipped_neg_risk = 0
            skipped_gate = 0
            for market in sorted(markets, key=_reward_rate, reverse=True):
                if market.get("closed") is True or market.get("archived") is True:
                    continue
                if skip_neg_risk and _payload_is_neg_risk(market):
                    skipped_neg_risk += 1
                    continue
                if not _passes_exit_gate(market):
                    skipped_gate += 1
                    continue
                tokens = market.get("tokens") or []
                if len(tokens) >= 2:
                    target_market = market
                    break
            if skipped_neg_risk:
                log.warning(
                    f"[MARKET SELECT] Skipped {skipped_neg_risk} neg-risk market(s): "
                    "no settlement path is available (neither EOA CTF settlement "
                    "nor the relayer)."
                )
            if skipped_gate:
                log.warning(
                    f"[MARKET SELECT] Skipped {skipped_gate} market(s) failing "
                    "the exit gate at auto-select."
                )
        if target_market is None:
            raise SystemExit(
                "No open rewards market could be resolved from the CLOB rewards list. "
                "Supply --condition-id with --token-yes and --token-no."
            )

    detail: dict[str, Any] = {}
    if target_market is not None:
        raw_market: dict[str, Any] = dict(target_market)
        cid = _first_string(raw_market.get("condition_id"), requested_cid)
        if cid is None:
            raise SystemExit("Resolved market payload has no condition_id.")
        try:
            detail = clob.get_market(cid) or {}
        except (ClobAPIError, ValueError) as exc:
            log.warning(
                f"GET /markets/{cid} failed ({exc}); using the rewards payload metadata. "
                "tick size / neg risk may be resolved per-token instead."
            )
    else:
        assert requested_cid is not None  # guarded above
        cid = requested_cid.strip()
        try:
            detail = clob.get_market(cid) or {}
        except Exception as exc:
            raise SystemExit(f"Cannot resolve market {cid!r} from the CLOB: {exc}") from exc
        question = _first_string((detail.get("raw") or {}).get("question"), detail.get("question"))
        raw_market = {
            "condition_id": cid,
            "question": question or f"Condition {cid}",
            "tokens": [
                {"outcome": "YES", "token_id": requested_yes},
                {"outcome": "NO", "token_id": requested_no},
            ],
            "rewards_min_size": min_size,
            "rewards_max_spread": max_spread,
            "rewards_daily_rate": daily_reward if daily_reward is not None else 0.0,
            "closed": detail.get("closed"),
            "accepting_orders": detail.get("accepting_orders"),
            "end_date_iso": detail.get("end_date_iso"),
            "neg_risk": detail.get("neg_risk"),
            "tick_size": detail.get("tick_size"),
            "fee_rate_bps": detail.get("fee_rate_bps"),
        }

    # The reward payload carries the event id; when the market came from a
    # bare CLOB lookup, fall back to the universe metadata table so the
    # correlated-event risk cap still applies.
    if not raw_market.get("event_id"):
        try:
            from polymarketbot.data.universe_metadata import load_rows

            raw_market["event_id"] = (
                load_rows().get(str(cid).lower()) or {}
            ).get("event_id")
        except Exception:  # noqa: BLE001 - metadata is advisory, not a startup gate
            raw_market["event_id"] = None

    # The CLOB market detail is authoritative for token ids. A rewards-payload
    # token or a CLI flag can be stale (Gamma snapshot, market migration).
    detail_raw = detail.get("raw") if isinstance(detail, dict) else None
    detail_tokens = detail_raw.get("tokens") if isinstance(detail_raw, dict) else None
    if not detail_tokens and isinstance(detail, dict):
        detail_tokens = detail.get("tokens")
    if detail_tokens:
        raw_market["tokens"] = [
            {
                "outcome": str(token.get("outcome", "")).strip().upper(),
                "token_id": token.get("token_id"),
                "price": token.get("price"),
            }
            for token in detail_tokens
            if isinstance(token, dict)
        ]

    # The fee curve, the venue order minimum and the reward campaign config are
    # Gamma-only fields; fill whatever the CLOB payload does not publish before
    # anything is validated or sized against it.
    if gamma is not None and not _payload_declares_fees(raw_market):
        _declared_bps = raw_market.get("fee_rate_bps")
        if _declared_bps is None:
            _declared_bps = detail.get("fee_rate_bps")
        _apply_gamma_metadata(
            raw_market,
            gamma,
            live=live,
            cid=cid,
            clob_fee_rate_bps=_coerce_float(_declared_bps),
        )

    # Token ids: the market payload is authoritative; an explicit flag must match.
    # The venue's leg labels decide the mapping, so an up/down market ("Up" /
    # "Down") resolves without the operator naming tokens by hand.
    discovered_yes, discovered_no, payload_mid = _binary_outcome_tokens(
        raw_market.get("tokens")
    )

    token_yes = _resolve_token(requested_yes, discovered_yes, "YES", cid)
    token_no = _resolve_token(requested_no, discovered_no, "NO", cid)

    mid_price = payload_mid
    if mid_price is None:
        try:
            book = feed.get_book_sync(token_yes)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            book = None
            log.warning(f"Could not fetch an order book for {token_yes}: {exc}")
        if book is not None and book.bids and book.asks:
            mid_price = (max(level.price for level in book.bids) + min(level.price for level in book.asks)) / 2.0
    if mid_price is None:
        raise SystemExit(
            f"No YES mid price available for token {token_yes}: the market payload "
            "carries no price and the order book is empty."
        )

    # Per-token fallback only when neither the payload nor GET /markets supplied metadata.
    tick_size = _coerce_float(raw_market.get("tick_size"))
    if tick_size is None:
        tick_size = _coerce_float(raw_market.get("minimum_tick_size"))
    if tick_size is None:
        tick_size = _coerce_float(detail.get("tick_size"))
    if tick_size is None or tick_size <= 0.0:
        try:
            tick_size = float(clob.get_tick_size(token_yes))
        except Exception as exc:
            raise SystemExit(f"Cannot resolve tick size for token {token_yes}: {exc}") from exc
    if tick_size is None or tick_size <= 0.0:
        raise SystemExit(f"Cannot resolve a positive tick size for token {token_yes}.")

    # The venue's own order minimum (Gamma ``orderMinSize``), a SHARE count
    # (the venue publishes 5), never a dollar notional. Required: a sub-minimum
    # order is rejected by the CLOB after a full signing and submit round trip,
    # and a guessed minimum would size the quote instead.
    min_order_shares = GammaClient.min_order_size(raw_market)
    if min_order_shares is None:
        min_order_shares = GammaClient.min_order_size(detail.get("raw") or {})
    if min_order_shares is None:
        min_order_shares = _coerce_float(detail.get("order_min_size"))
    if min_order_shares is None or min_order_shares <= 0.0:
        raise SystemExit(
            f"Market {cid} publishes no usable orderMinSize; refusing to size an "
            "order against an unknown venue minimum."
        )

    neg_risk = _first_bool(raw_market.get("neg_risk"), detail.get("neg_risk"))
    if neg_risk is None:
        try:
            neg_risk = bool(clob.get_neg_risk(token_yes))
        except Exception as exc:
            raise SystemExit(f"Cannot resolve neg_risk for token {token_yes}: {exc}") from exc

    fee_rate_bps_raw = raw_market.get("fee_rate_bps")
    if fee_rate_bps_raw is None:
        fee_rate_bps_raw = raw_market.get("taker_base_fee")
    if fee_rate_bps_raw is None:
        fee_rate_bps_raw = detail.get("fee_rate_bps")
    fee_value = _coerce_float(fee_rate_bps_raw)
    if fee_value is not None and fee_value < 0.0:
        raise SystemExit(f"Market {cid} reports a negative fee rate: {fee_rate_bps_raw!r}")
    fee_rate_bps = round(fee_value) if fee_value is not None else 0

    # The CLOB rewards payload publishes ``end_date``; gamma/CLOB detail may
    # publish either. Reading only ``end_date_iso`` rejected every rewarded
    # market the rewards list supplied.
    end_date_iso = _first_string(
        raw_market.get("end_date_iso"),
        raw_market.get("end_date"),
        detail.get("end_date_iso"),
        detail.get("end_date"),
    )
    # Recurring up/down windows publish a date-only CLOB ``end_date_iso``
    # (midnight UTC) while Gamma's ``endDate`` carries the actual window
    # end (measured 2026-12-12: CLOB btc-updown-15m end_date_iso
    # 2026-12-12T00:00:00Z vs Gamma endDate 07:00:00Z). A midnight value is
    # date granularity, not a close time: prefer Gamma's endDate whenever
    # the resolved value is missing or exactly midnight UTC.
    _end_parsed = _parse_iso_datetime(end_date_iso) if end_date_iso else None
    _end_is_midnight = (
        _end_parsed is not None
        and _end_parsed.hour == 0
        and _end_parsed.minute == 0
        and _end_parsed.second == 0
    )
    if gamma is not None and (end_date_iso is None or _end_is_midnight):
        try:
            _gamma_row = gamma.market(cid)
        except Exception as exc:  # noqa: BLE001 - metadata read, gate below decides
            _gamma_row = None
            log.warning(f"Gamma end-date read failed for {cid}: {exc}")
        if isinstance(_gamma_row, dict):
            _gamma_end = _first_string(
                _gamma_row.get("endDate"),
                _gamma_row.get("endDateIso"),
                _gamma_row.get("end_date"),
            )
            if _gamma_end is not None:
                end_date_iso = _gamma_end

    # Effective reward config: a documented ``--min-size`` / ``--max-spread``
    # override wins over the payload, and the payload is validated with those
    # effective values so an override can rescue a market whose raw payload
    # would be rejected by the gates wrong-side-out.
    #
    # Validate the payload we will actually trade, with resolved token ids and
    # the effective overrides.
    validated_payload: dict[str, Any] = dict(raw_market)
    validated_payload["tokens"] = [
        {"outcome": "YES", "token_id": token_yes, "price": mid_price},
        {"outcome": "NO", "token_id": token_no},
    ]
    validated_payload["end_date_iso"] = end_date_iso
    resolved_min_size = _coerce_float(min_size)
    if resolved_min_size is None:
        resolved_min_size = _coerce_float(validated_payload.get("rewards_min_size"))
    if resolved_min_size is not None:
        validated_payload["rewards_min_size"] = resolved_min_size
    resolved_max_spread = _coerce_float(max_spread)
    if resolved_max_spread is None:
        resolved_max_spread = _coerce_float(validated_payload.get("rewards_max_spread"))
    if resolved_max_spread is not None:
        validated_payload["rewards_max_spread"] = resolved_max_spread
    ok, reason = validate_market_for_live(validated_payload)
    if not ok:
        raise SystemExit(f"Market {cid} is not safe to quote live: {reason}")

    end_dt = _parse_iso_datetime(end_date_iso)
    if end_dt is None:
        raise SystemExit(f"Market {cid} end_date_iso is unparseable: {end_date_iso!r}")
    now_utc = datetime.now(UTC)
    days_to_resolution = (end_dt - now_utc).total_seconds() / 86400.0
    if days_to_resolution <= 0.0:
        # A market already past its venue close is not quoted at a fabricated
        # minimum horizon; the operator must pick a live market.
        raise SystemExit(
            f"Market {cid} has already passed its end date {end_date_iso!r}."
        )

    if resolved_min_size is None:
        raise SystemExit(f"Market {cid} has no rewards_min_size; supply --min-size.")
    if resolved_min_size <= 0.0:
        raise SystemExit(f"Market {cid} resolved a non-positive min size: {resolved_min_size}.")
    if resolved_max_spread is None:
        raise SystemExit(f"Market {cid} has no rewards_max_spread; supply --max-spread.")
    if resolved_max_spread <= 0.0:
        raise SystemExit(f"Market {cid} resolved a non-positive max spread: {resolved_max_spread}.")

    if daily_reward is not None:
        resolved_daily_reward = float(daily_reward)
    elif daily_reward_override is not None:
        resolved_daily_reward = daily_reward_override
    else:
        resolved_daily_reward = _reward_rate(raw_market)
    if resolved_daily_reward <= 0.0:
        log.warning(
            f"Market {cid} reports no daily reward pool; reward modelling will stay at zero."
        )

    question = _first_string(raw_market.get("question"), f"Condition {cid}")
    assert question is not None

    payload_spread_cents = _coerce_float(raw_market.get("spread"))
    if payload_spread_cents is not None:
        market_spread_cents = payload_spread_cents * 100.0
    else:
        market_spread_cents = tick_size * 100.0
        log.debug(f"No market spread in the payload for {cid}; using one tick as the estimate.")

    market_version = _first_string(
        detail_raw.get("version") if isinstance(detail_raw, dict) else None,
        detail.get("version") if isinstance(detail, dict) else None,
        raw_market.get("version"),
    )
    if (
        market_version is not None
        and market_version.strip().lower() == "v2"
        and callable(getattr(clob, "mark_v3_tokens", None))
    ):
        clob.mark_v3_tokens((token_yes, token_no))

    market = {
        "condition_id": cid,
        "question": question,
        "token_yes": token_yes,
        "token_no": token_no,
        "auto_selected": requested_cid is None,
        "daily_reward": resolved_daily_reward,
        "max_spread": resolved_max_spread,
        "min_size": resolved_min_size,
        "mid_price": mid_price,
        "market_spread_cents": market_spread_cents,
        "tick_size": tick_size,
        "tick_size_cents": tick_size * 100.0,
        "neg_risk": bool(neg_risk),
        "event_id": raw_market.get("event_id"),
        "fee_rate_bps": fee_rate_bps,
        # Share count (Gamma ``orderMinSize``), never dollars. The legacy key
        # keeps supervisor/startup/portfolio consumers working; the engine
        # attribute is likewise still named ``min_order_usd`` (quotes.py and
        # preflight.py read it as shares).
        "order_min_shares": min_order_shares,
        "order_min_usd": min_order_shares,
        "end_date_iso": end_date_iso,
        "end_timestamp": end_dt.timestamp(),
        "days_to_resolution": days_to_resolution,
        "category": _market_category(question),
        "competing_score_override": competing_score_override,
        "range_1h_cents": selected_range_1h,
        "range_24h_cents": selected_range_24h,
        "live_spread_policy": selected_spread_policy,
        "expected_payout_usd": selected_expected_payout,
        "fill_unmeasured": selected_fill_unmeasured,
        "trades_unmeasured": selected_trades_unmeasured,
        "p_fill": selected_p_fill,
        "stay_fraction": selected_stay_fraction,
        "fill_horizon_s": selected_fill_horizon_s,
        "level_size_shares": selected_level_size_shares,
        "intensity_lambda_day": selected_intensity_lambda_day,
        "fill_basis": selected_fill_basis,
        "settlement_meta": raw_market.pop("_settlement_meta", None),
        "raw_market": validated_payload,
    }
    # Bucket-A inputs for the exit gate: a clean price target (from the
    # question/tags) plus one cached public measurement per underlying.
    # Crypto uses Binance USDT klines; indices/stocks/FX/commodities use the
    # Yahoo v8 chart.  A failed feed leaves the inputs absent, never faked.
    enrich_underlying_market(market, now_utc.timestamp())
    return market


def resolve_candidate_market_details(
    resolve_fn: Callable[..., dict[str, Any]],
    feed: LivePolymarketFeed,
    clob: Any,
    condition_id: str,
    allocation_usd: float,
    candidate: Any = None,
    *,
    gamma: Any | None = None,
    ctf_client: Any | None = None,
) -> dict[str, Any]:
    """Invoke ``resolve_fn`` with already-scanned candidate payload/tokens when supported.

    KKT and single-market scanners pull up to thousands of markets across
    paginated CLOB responses, whereas ``feed.get_rewards_markets_sync()`` only
    returns page 1 (20 markets). Passing ``prefetched_market`` (for dict
    candidates carrying ``raw_market``) or token/reward fields (for
    ``MarketOpportunity`` objects) preserves full CLOB+Gamma validation while
    keeping compatibility with narrow mocked ``resolve_market_details`` signatures.
    """
    prefetched_market: dict[str, Any] | None = None
    yes_tok: str | None = None
    no_tok: str | None = None
    min_size: float | None = None
    max_spread: float | None = None
    daily_reward: float | None = None
    cid_lower = condition_id.strip().lower()

    if isinstance(candidate, Mapping):
        raw_m = candidate.get("raw_market")
        if (
            isinstance(raw_m, Mapping)
            and str(raw_m.get("condition_id", "")).strip().lower() == cid_lower
        ):
            prefetched_market = dict(raw_m)
    elif candidate is not None:
        for tok in getattr(candidate, "tokens", None) or ():
            outcome = str(getattr(tok, "outcome", "")).strip().upper()
            tid = _numeric_token_id(getattr(tok, "token_id", None))
            if tid is None:
                continue
            if outcome in _YES_OUTCOMES and yes_tok is None:
                yes_tok = tid
            elif outcome in _NO_OUTCOMES and no_tok is None:
                no_tok = tid
        if yes_tok and no_tok:
            min_size = _coerce_float(getattr(candidate, "rewards_min_size", None))
            max_spread = _coerce_float(getattr(candidate, "rewards_max_spread", None))
            daily_reward = _coerce_float(getattr(candidate, "rate_per_day", None))

    kwargs: dict[str, Any] = {}
    if prefetched_market is not None or gamma is not None or ctf_client is not None:
        try:
            sig = inspect.signature(resolve_fn)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if prefetched_market is not None and (accepts_var_kw or "prefetched_market" in sig.parameters):
                kwargs["prefetched_market"] = prefetched_market
            if gamma is not None and "gamma" in sig.parameters:
                kwargs["gamma"] = gamma
            if ctf_client is not None and (accepts_var_kw or "ctf_client" in sig.parameters):
                kwargs["ctf_client"] = ctf_client
        except (TypeError, ValueError):
            pass

    return resolve_fn(
        feed,
        clob,
        condition_id,
        yes_tok,
        no_tok,
        float(allocation_usd),
        min_size,
        max_spread,
        daily_reward,
        **kwargs,
    )
