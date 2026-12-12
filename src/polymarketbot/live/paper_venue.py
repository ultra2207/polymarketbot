"""Simulated CLOB + CTF venue backend for 1:1 paper execution under the live stack.

``PaperClobClient`` and ``PaperCtfClient`` expose the exact client interfaces used by
:class:`~polymarketbot.live.engine.RealMoneyTradingEngine` and the live supervisor
so paper trading runs the same async WS supervisor, MILP portfolio allocator,
Bonsai catalyst researcher, microstructure gate, quoting logic, and de-skew
pipelines — differing only at the venue boundary.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from decimal import ROUND_DOWN, Decimal
from typing import Any

import requests

from polymarketbot.execution.self_trade import STPAction, SelfTradeGuard
from polymarketbot.fees import FeeSchedule, maker_fee_rebate, taker_fee
from polymarketbot.gamma import GammaClient
from polymarketbot.logs import get_logger
from polymarketbot.net import (
    FailureSummary,
    LastKnownGood,
    RetryPolicy,
    call_with_retries,
    default_read_retry_policy,
)
from polymarketbot.risk.queue_position import QueuePositionTracker
from polymarketbot.strategy.latency import RttProbe
from polymarketbot.strategy.onchain.ctf import (
    MergeExecutionResult,
    RedeemExecutionResult,
)
from polymarketbot.strategy.onchain.ctf.measure import load_measured_block_interval_s
from polymarketbot.strategy.reward.accrual import (
    REWARD_ELIGIBILITY_SECONDS,
    PairLeg,
    RewardDayAccrual,
    measured_pair_accrual,
)
from polymarketbot.strategy.reward.competition import (
    CompetingScoreWindow,
    market_competing_detail,
)
from polymarketbot.strategy.venue.clob.common import (
    DEFAULT_CLOB_HOST,
    ClobAPIError,
    OrderPlacementResult,
)
from polymarketbot.strategy.venue.clob.http import (
    LAST_KNOWN_GOOD_AGE_KEY,
    MARKET_STATUS_STALE_AFTER_S,
)
from polymarketbot.strategy.venue.clob.ticks import _quantize, round_price_to_tick
from polymarketbot.strategy.venue.reads import Market

log = get_logger("paper_venue")

_STATUS_FAILURES = FailureSummary(log)
_STATUS_CACHE_LOCK = threading.Lock()

PAPER_MAKER_ADDRESS = "0xPAPER000000000000000000000000000000000001"


@dataclass(frozen=True)
class _PaperCredentials:
    """Synthetic credentials satisfying preflight without touching real secrets."""

    address: str = PAPER_MAKER_ADDRESS
    maker_address: str = PAPER_MAKER_ADDRESS
    signature_type: int = 0
    private_key: str = ""
    api_key: str = "paper"
    api_secret: str = "paper"
    api_passphrase: str = "paper"
    is_configured: bool = True
    has_signing_key: bool = True
    is_fully_configured: bool = True

    @staticmethod
    def validate_formatting() -> list[str]:
        return []


class _PaperChainClient:
    """Minimal chain health stub for simulated CTF settlement."""

    def __init__(self) -> None:
        self._block = 65_000_000

    def health_check(self) -> tuple[bool, str]:
        return True, "simulated-paper-chain"

    def block_number(self) -> int:
        self._block += 1
        return self._block


@dataclass
class _SimOrder:
    order_id: str
    condition_id: str
    token_id: str
    side: str
    price: float
    original_size: float
    created_ts: float
    placed_ts: float
    post_only: bool
    fee_schedule: FeeSchedule
    size_matched: float = 0.0
    locked_collateral_usd: float = 0.0
    locked_shares: float = 0.0
    status: str = "LIVE"


def _normalize_levels(raw: list[Any], *, descending: bool) -> list[tuple[float, float]]:
    levels: list[tuple[float, float]] = []
    for lvl in raw or []:
        try:
            if hasattr(lvl, "price") and hasattr(lvl, "size"):
                p, sz = float(lvl.price), float(lvl.size)
            elif isinstance(lvl, dict):
                p, sz = float(lvl.get("price", 0.0) or 0.0), float(lvl.get("size", 0.0) or 0.0)
            else:
                p, sz = float(lvl[0]), float(lvl[1])
        except (TypeError, ValueError, IndexError):
            continue
        if 0.0 < p < 1.0 and math.isfinite(sz) and sz > 0.0:
            levels.append((p, sz))
    levels.sort(key=lambda x: x[0], reverse=descending)
    return levels


def _merge_own_into_levels(
    levels: list[tuple[float, float]], own_orders: list[_SimOrder], *, descending: bool
) -> list[tuple[float, float]]:
    if not own_orders:
        return list(levels)
    by_price: dict[float, float] = {}
    for p, sz in levels:
        key = round(float(p), 6)
        by_price[key] = by_price.get(key, 0.0) + float(sz)
    for ord_obj in own_orders:
        rem = max(0.0, float(ord_obj.original_size) - float(ord_obj.size_matched))
        if rem <= 1e-9:
            continue
        key = round(float(ord_obj.price), 6)
        by_price[key] = by_price.get(key, 0.0) + rem
    return sorted(by_price.items(), key=lambda x: x[0], reverse=descending)


def _utc_day(ts: float) -> date:
    return datetime.fromtimestamp(float(ts), UTC).date()


@dataclass
class PaperVenueState:
    """Thread-safe simulated Polymarket CLOB + ERC-1155 state."""

    initial_cash: float
    #: TEST-ONLY: paper fills assume our orders sit at the front of the
    #: queue (first at-level print fills). Pinned-basket runs only.
    assume_front_of_queue: bool = False
    base_url: str = DEFAULT_CLOB_HOST
    rtt_probe: RttProbe | None = None
    uses_relayer: bool = False
    http_session: requests.Session | None = None
    free_usdc: float = field(init=False)
    locked_usdc: float = 0.0
    erc1155_balances: dict[str, float] = field(default_factory=dict)
    locked_shares: dict[str, float] = field(default_factory=dict)
    orders: dict[str, _SimOrder] = field(default_factory=dict)
    # Terminal snapshots (matched/cancelled) so ``get_order`` can answer for a
    # known order even after it leaves the live book, as the real CLOB's order
    # history does. Reconciliation must never read a cancelled/completed order
    # as an unknown id.
    terminal_orders: dict[str, _SimOrder] = field(default_factory=dict)
    queue_tracker: QueuePositionTracker = field(default_factory=QueuePositionTracker)
    books: dict[str, tuple[list[tuple[float, float]], list[tuple[float, float]]]] = field(
        default_factory=dict
    )
    token_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    markets_meta: dict[str, dict[str, Any]] = field(default_factory=dict)
    day_accruals: dict[str, RewardDayAccrual] = field(default_factory=dict)
    competing_window: CompetingScoreWindow = field(default_factory=CompetingScoreWindow)
    last_accrual_ts: float = field(default_factory=time.time)
    total_rebates_usd: float = 0.0
    total_rewards_settled_usd: float = 0.0
    #: Paid reward days, ``{"YYYY-MM-DD": {condition_id: usd}}``. A pending
    #: accrual is not money; only a day the venue actually paid belongs here.
    settled_days: dict[str, dict[str, float]] = field(default_factory=dict)
    _injected_rtt_ms: float | None = None
    _last_probe_ts: float = 0.0
    _rtt_refresh_s: float = 60.0
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def __post_init__(self) -> None:
        if self.assume_front_of_queue:
            self.queue_tracker = QueuePositionTracker(assume_front_of_queue=True)
            log.warning(
                "TEST BEHAVIOR: paper venue assumes front-of-queue fills "
                "(pinned basket only; not a market-realistic fill model)"
            )
        self.free_usdc = max(0.0, float(self.initial_cash))
        if self.http_session is None:
            from polymarketbot.net import configure_http_pool

            self.http_session = configure_http_pool(requests.Session(), pool_size=64)
        if self.rtt_probe is None:
            self.rtt_probe = RttProbe(self.base_url, self.http_session)

    def measured_rtt_seconds(self) -> float | None:
        if self._injected_rtt_ms is not None and self._injected_rtt_ms > 0.0:
            return float(self._injected_rtt_ms) / 1000.0
        if self.rtt_probe is None:
            return None
        with self._lock:
            now = time.monotonic()
            p50 = self.rtt_probe.p50()
            if p50 is None or p50 <= 0.0 or (now - self._last_probe_ts) >= self._rtt_refresh_s:
                measured = self.rtt_probe.measure()
                self._last_probe_ts = now
                if measured is not None and measured > 0.0:
                    return float(measured)
                p50 = self.rtt_probe.p50()
        return float(p50) if p50 is not None and p50 > 0.0 else None

    def register_market(
        self,
        condition_id: str,
        yes_token: str,
        no_token: str,
        *,
        tick_size: float = 0.01,
        fee_schedule: FeeSchedule | None = None,
        daily_reward_rate: float = 0.0,
        max_spread_cents: float = 0.0,
        min_size: float = 0.0,
    ) -> None:
        sched = fee_schedule or FeeSchedule.zero()
        with self._lock:
            self.markets_meta[str(condition_id)] = {
                "condition_id": str(condition_id),
                "yes_token": str(yes_token),
                "no_token": str(no_token),
                "tick_size": float(tick_size),
                "fee_schedule": sched,
                "daily_reward": float(daily_reward_rate or 0.0),
                "max_spread": float(max_spread_cents or 0.0),
                "min_size": float(min_size or 0.0),
            }
            for tok in (yes_token, no_token):
                if tok:
                    self.token_meta[str(tok)] = {
                        "condition_id": str(condition_id),
                        "tick": float(tick_size),
                        "fee_schedule": sched,
                    }

    def available_shares(self, token_id: str) -> float:
        with self._lock:
            held = float(self.erc1155_balances.get(str(token_id), 0.0))
            locked = float(self.locked_shares.get(str(token_id), 0.0))
            return max(0.0, held - locked)

    def _complement_token(self, token_id: str) -> str | None:
        """The other outcome token of this token's registered market."""
        tok = str(token_id)
        meta = self.token_meta.get(tok)
        if not meta:
            return None
        market = self.markets_meta.get(str(meta.get("condition_id") or ""))
        if not market:
            return None
        yes_tok, no_tok = str(market["yes_token"]), str(market["no_token"])
        if tok == yes_tok:
            return no_tok
        if tok == no_tok:
            return yes_tok
        return None

    def _mirror_depth(self, token_id: str, *, side: str) -> list[tuple[float, float]]:
        """Complementary depth mirrored onto one side of this token's book.

        On the binary CLOB a bid on YES at ``p`` is an ask on NO at ``1 - p``
        with the same size, and vice versa: the two tokens share one order
        book. A one-sided snapshot (``best_bid_ask`` frames whose prices were
        never sized) leaves the own side empty while the complement still
        displays the liquidity. Only consulted when the own side has no levels,
        so a fully two-sided book is never double-counted.
        """
        comp = self._complement_token(token_id)
        if comp is None:
            return []
        comp_bids, comp_asks = self.books.get(comp, ([], []))
        source = comp_asks if side == "bids" else comp_bids
        levels: list[tuple[float, float]] = []
        for price, size in source:
            mirrored = round(1.0 - float(price), 6)
            if 0.0 < mirrored < 1.0 and float(size) > 0.0:
                levels.append((mirrored, float(size)))
        levels.sort(key=lambda item: item[0], reverse=(side == "bids"))
        return levels

    def effective_book(self, token_id: str) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Book this token can actually be matched against (see ``_mirror_depth``)."""
        tok = str(token_id)
        bids, asks = self.books.get(tok, ([], []))
        if not bids:
            bids = self._mirror_depth(tok, side="bids")
        if not asks:
            asks = self._mirror_depth(tok, side="asks")
        return bids, asks

    def _raw_book_payload(self, token_id: str) -> dict[str, Any] | None:
        pair = self.books.get(str(token_id))
        if pair is None:
            return None
        bids, asks = pair
        return {
            "bids": [{"price": f"{p:.6f}", "size": f"{s:.6f}"} for p, s in bids],
            "asks": [{"price": f"{p:.6f}", "size": f"{s:.6f}"} for p, s in asks],
        }

    def _advance_reward_accruals(self, now: float) -> None:
        dt = max(0.0, float(now) - float(self.last_accrual_ts))
        if dt <= 0.0:
            self.last_accrual_ts = float(now)
            return
        self.last_accrual_ts = float(now)
        today = _utc_day(now)

        resting_by_cid: dict[str, dict[str, _SimOrder]] = {}
        for ord_obj in self.orders.values():
            if ord_obj.status != "LIVE" or ord_obj.side != "BUY":
                continue
            rem = ord_obj.original_size - ord_obj.size_matched
            if rem <= 1e-9:
                continue
            eligible_at = ord_obj.placed_ts + REWARD_ELIGIBILITY_SECONDS
            if now <= eligible_at:
                continue
            resting_by_cid.setdefault(ord_obj.condition_id, {})[ord_obj.token_id] = ord_obj

        for cid, by_tok in resting_by_cid.items():
            meta = self.markets_meta.get(cid)
            if not meta:
                continue
            pool = float(meta.get("daily_reward") or 0.0)
            max_spread = float(meta.get("max_spread") or 0.0)
            min_sz = float(meta.get("min_size") or 0.0)
            y_tok = str(meta["yes_token"])
            n_tok = str(meta["no_token"])
            y_book = self._raw_book_payload(y_tok)
            n_book = self._raw_book_payload(n_tok)
            if pool <= 0.0 or max_spread <= 0.0 or y_book is None or n_book is None:
                continue
            mkt_obj = Market(
                condition_id=cid,
                question="",
                outcomes=("Yes", "No"),
                token_ids=(y_tok, n_tok),
                tick=float(meta.get("tick_size") or 0.01),
                min_order=min_sz,
                daily_reward=pool,
                reward_max_spread_cents=max_spread,
                reward_min_size=min_sz,
                fee_schedule=meta.get("fee_schedule"),
                neg_risk=False,
                closed=False,
                uma_status="open",
            )
            detail = market_competing_detail(mkt_obj, {y_tok: y_book, n_tok: n_book})
            if detail is None or detail.effective_denominator <= 0.0:
                continue
            estimate = self.competing_window.observe(cid, detail.effective_denominator, float(now))
            legs: list[PairLeg] = []
            for tok, outcome in ((y_tok, "YES"), (n_tok, "NO")):
                ord_obj = by_tok.get(tok)
                if ord_obj is not None:
                    legs.append(
                        PairLeg(
                            outcome=outcome,
                            price=float(ord_obj.price),
                            shares=max(0.0, float(ord_obj.original_size) - float(ord_obj.size_matched)),
                        )
                    )
            if not legs:
                continue
            share = measured_pair_accrual(
                pool_usd_per_day=pool,
                max_spread_cents=max_spread,
                min_size=min_sz,
                yes_book=y_book,
                no_book=n_book,
                resting=tuple(legs),
                competing=estimate,
                books_include_our_order=False,
            )
            if share is None or not share.qualifies or share.usd_per_day <= 0.0:
                continue
            acc = self.day_accruals.setdefault(cid, RewardDayAccrual(cid))
            earliest_start = min(o.placed_ts + REWARD_ELIGIBILITY_SECONDS for o in by_tok.values())
            t0 = max(now - dt, earliest_start)
            if now > t0:
                if acc.last_ts is None or acc.last_ts < t0:
                    acc.record(t0, 0.0)
                acc.record(now, share.usd_per_day)

        completed_days = sorted(
            {
                d
                for acc in self.day_accruals.values()
                for d in acc.pending_days()
                if d < today
            }
        )
        for day_key in completed_days:
            # Pop every market's accrual for the day: the floor applies to the
            # day's account-wide total, so a market that contributes to a paid
            # day must still stop accruing it.
            per_market = {
                acc.condition_id: acc.pop_utc_day(day_key)
                for acc in self.day_accruals.values()
            }
            day_total = sum(per_market.values())
            if day_total > 0.0:
                self.free_usdc += day_total
                self.total_rewards_settled_usd += day_total
                # Keep the per-market split so the payout can be recorded as
                # money received (reward_payouts) rather than as an accrual.
                self.settled_days[day_key.isoformat()] = per_market

    def on_book(self, asset_id: str, bids: list[Any], asks: list[Any], ts: float | None = None) -> None:
        now = float(ts if ts is not None else time.time())
        tok = str(asset_id)
        bids_n = _normalize_levels(bids, descending=True)
        asks_n = _normalize_levels(asks, descending=False)
        with self._lock:
            self.books[tok] = (bids_n, asks_n)
            live_buys = [
                o for o in self.orders.values() if o.status == "LIVE" and o.token_id == tok and o.side == "BUY"
            ]
            live_sells = [
                o for o in self.orders.values() if o.status == "LIVE" and o.token_id == tok and o.side == "SELL"
            ]
            bids_q = _merge_own_into_levels(bids_n, live_buys, descending=True)
            asks_q = _merge_own_into_levels(asks_n, live_sells, descending=False)
            self.queue_tracker.on_book(tok, bids_q, asks_q, now)
            self._advance_reward_accruals(now)

    def on_trade(
        self, asset_id: str, price: float, size: float, side: str, ts: float | None = None
    ) -> list[tuple[str, float]]:
        now = float(ts if ts is not None else time.time())
        tok = str(asset_id)
        fills: list[tuple[str, float]] = []
        with self._lock:
            self.queue_tracker.on_trade(tok, float(price), float(size), str(side).upper(), now)
            for oid, ord_obj in list(self.orders.items()):
                if ord_obj.status != "LIVE" or ord_obj.token_id != tok:
                    continue
                prog = self.queue_tracker.progress(oid)
                if prog is None or not prog.filled:
                    continue
                if prog.traded_at_level <= prog.initial_ahead:
                    consumed = ord_obj.original_size
                else:
                    consumed = min(ord_obj.original_size, prog.traded_at_level - prog.initial_ahead)
                delta = min(
                    max(0.0, consumed - ord_obj.size_matched),
                    max(0.0, ord_obj.original_size - ord_obj.size_matched),
                )
                if delta <= 1e-9:
                    continue
                rebate = maker_fee_rebate(
                    price=ord_obj.price,
                    shares=delta,
                    schedule=ord_obj.fee_schedule,
                )
                if ord_obj.side == "BUY":
                    release = min(ord_obj.locked_collateral_usd, delta * ord_obj.price)
                    ord_obj.locked_collateral_usd = max(0.0, ord_obj.locked_collateral_usd - release)
                    self.locked_usdc = max(0.0, self.locked_usdc - release)
                    self.erc1155_balances[tok] = self.erc1155_balances.get(tok, 0.0) + delta
                else:
                    release_sh = min(ord_obj.locked_shares, delta)
                    ord_obj.locked_shares = max(0.0, ord_obj.locked_shares - release_sh)
                    self.locked_shares[tok] = max(0.0, self.locked_shares.get(tok, 0.0) - release_sh)
                    self.erc1155_balances[tok] = max(0.0, self.erc1155_balances.get(tok, 0.0) - delta)
                    self.free_usdc += delta * ord_obj.price
                if rebate > 0.0:
                    self.free_usdc += rebate
                    self.total_rebates_usd += rebate
                ord_obj.size_matched += delta
                fills.append((oid, delta))
                if ord_obj.size_matched >= ord_obj.original_size - 1e-9:
                    ord_obj.status = "MATCHED"
                    self.terminal_orders[oid] = replace(ord_obj)
                    self.queue_tracker.drop(tok, oid)
        return fills

    def reward_summary(self, now: float | None = None) -> dict[str, Any]:
        ts = float(now if now is not None else time.time())
        today = _utc_day(ts)
        with self._lock:
            self._advance_reward_accruals(ts)
            breakdown: list[dict[str, Any]] = []
            pending_today = 0.0
            for cid, acc in self.day_accruals.items():
                usd = acc.pending_utc_day(today)
                if usd > 0.0:
                    pending_today += usd
                    breakdown.append({"condition_id": cid, "earned_usd": round(usd, 6)})
            return {
                "daily_combined_usd": round(pending_today, 6),
                "total_settled_usd": round(self.total_rewards_settled_usd, 6),
                "maker_rebates_usd": round(self.total_rebates_usd, 6),
                "market_breakdown": breakdown,
                # Money the venue already paid, per UTC day and market. An
                # accrual for today is unpaid (`market_breakdown`), so it can
                # never be recorded as a payout.
                "settled_breakdown": [
                    {
                        "date": day,
                        "condition_id": cid,
                        "earned_usd": round(usd, 6),
                    }
                    for day, rows in sorted(self.settled_days.items())
                    for cid, usd in sorted(rows.items())
                    if usd > 0.0
                ],
                "source": "simulated",
            }


class PaperClobClient:
    """Drop-in simulated replacement for :class:`LiveClobClient` backed by :class:`PaperVenueState`."""

    dry_run: bool = False
    is_simulated: bool = True

    def __init__(
        self,
        state: PaperVenueState,
        *,
        self_trade_guard: SelfTradeGuard | None = None,
        order_version: int = 2,
    ) -> None:
        self.state = state
        self.credentials = _PaperCredentials()
        self.maker_address = PAPER_MAKER_ADDRESS
        self.signature_type = 0
        self.self_trade_guard = self_trade_guard or SelfTradeGuard()
        self._order_version = int(order_version)
        self._mock_balance_usd = state.free_usdc
        self._taker_delay_cache: dict[str, tuple[bool, float | None]] = {}

    @property
    def order_version(self) -> int:
        return self._order_version

    @property
    def last_clob_rtt_ms(self) -> float | None:
        rtt_s = self.state.measured_rtt_seconds()
        return round(rtt_s * 1000.0, 3) if rtt_s is not None else None

    def get_balance(self) -> dict[str, Any]:
        with self.state._lock:
            return {
                "available": round(float(self.state.free_usdc), 6),
                "locked": round(float(self.state.locked_usdc), 6),
                # Cumulative reward payouts paid into ``available``, read under
                # the same lock so a payout and the cash it paid are one atomic
                # observation: the portfolio books the payout as capital from
                # exactly this number.
                "settled_rewards_usd": round(float(self.state.total_rewards_settled_usd), 6),
            }

    def get_allowances(self) -> dict[str, Any]:
        return {
            "approved": True,
            "usdc_allowance": 1_000_000_000.0,
            "ctf_approved": True,
            "neg_risk_approved": True,
        }

    def _order_dict(self, o: _SimOrder) -> dict[str, Any]:
        return {
            "id": o.order_id,
            "orderID": o.order_id,
            "market": o.condition_id,
            "asset_id": o.token_id,
            "side": o.side,
            "price": f"{o.price:.6f}",
            "original_size": f"{o.original_size:.6f}",
            "size_matched": f"{o.size_matched:.6f}",
            "status": o.status,
            "maker_address": PAPER_MAKER_ADDRESS,
        }

    def get_order_book(self, token_id: str) -> dict[str, Any]:
        """REST-equivalent L2 book read from the simulated CLOB state.

        Returns the same ``{"bids": [{"price", "size"}], "asks": [...]}`` shape
        the public CLOB ``/book`` endpoint returns, so the engine's REST refresh
        path is exercised 1:1 against the paper venue. A one-sided token reads
        the complementary token's mirrored depth, which is the same liquidity
        the simulated matcher crosses; a token with no snapshot at all reads as
        an empty book, never a fabricated level.
        """
        with self.state._lock:
            bids, asks = self.state.effective_book(str(token_id))
            return {
                "bids": [{"price": f"{p:.6f}", "size": f"{s:.6f}"} for p, s in bids],
                "asks": [{"price": f"{p:.6f}", "size": f"{s:.6f}"} for p, s in asks],
            }

    def get_open_orders(self, market: str | None = None) -> list[dict[str, Any]]:
        with self.state._lock:
            return [
                self._order_dict(o)
                for o in self.state.orders.values()
                if o.status == "LIVE" and (not market or o.condition_id == str(market))
            ]

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        """One order record by id, including cancelled/completed orders.

        The CLOB keeps an order-history record after an order leaves the open
        list; ``None`` means the venue has no such order at all. Reading a
        cancelled order as ``None`` would make the engine treat a confirmed
        cancellation as an unexplained orphan.
        """
        oid = str(order_id or "")
        with self.state._lock:
            ord_obj = self.state.orders.get(oid) or self.state.terminal_orders.get(oid)
            return None if ord_obj is None else self._order_dict(ord_obj)

    def place_order(
        self,
        token_id: str,
        side: str,
        price: float,
        size: float,
        order_type: str = "GTC",
        tick_size: float | None = None,
        neg_risk: bool | None = None,
        fee_rate_bps: int | None = None,
        expiration: int = 0,
        min_order_usd: float | None = None,
        metadata: dict[str, Any] | None = None,
        builder_code: str | None = None,
        post_only: bool = True,
        condition_id: str | None = None,
        **_extra: Any,
    ) -> OrderPlacementResult:
        del order_type, neg_risk, fee_rate_bps, expiration, metadata, builder_code
        tok = str(token_id).strip()
        side_norm = str(side).upper()
        if not tok.isdigit() or side_norm not in ("BUY", "SELL"):
            return OrderPlacementResult(
                success=False, order_id="", status="REJECTED", side=side_norm,
                price=float(price), size=float(size), error_message="invalid token_id/side", is_dry_run=False,
            )

        with self.state._lock:
            tmeta = self.state.token_meta.get(tok, {})
            cid = str(condition_id or tmeta.get("condition_id") or "")
            eff_tick = float(tick_size or tmeta.get("tick") or 0.01)
            sched: FeeSchedule = tmeta.get("fee_schedule") or FeeSchedule.zero()
        rounded_price = float(round_price_to_tick(float(price), eff_tick))
        rounded_size = float(_quantize(Decimal(str(float(size))), 2, ROUND_DOWN))
        if not (0.0 < rounded_price < 1.0) or rounded_size <= 0.0:
            return OrderPlacementResult(
                success=False, order_id="", status="REJECTED", side=side_norm,
                price=rounded_price, size=rounded_size, error_message="invalid quantized price/size", is_dry_run=False,
            )
        if min_order_usd is not None and rounded_price * rounded_size + 1e-9 < float(min_order_usd):
            return OrderPlacementResult(
                success=False, order_id="", status="REJECTED", side=side_norm,
                price=rounded_price, size=rounded_size, error_message="below min_order_usd", is_dry_run=False,
            )

        if self.self_trade_guard is not None:
            stp = self.self_trade_guard.check_order(
                token_id=tok, side=side_norm, price=rounded_price, size=rounded_size, is_taker=not post_only
            )
            if not stp.allowed:
                if stp.action == STPAction.CANCEL_MAKER:
                    for crossing_ord in stp.crossing_orders:
                        self.cancel_order(crossing_ord.order_id)
                else:
                    return OrderPlacementResult(
                        success=False, order_id="", status="STP_REJECTED", side=side_norm,
                        price=rounded_price, size=rounded_size, error_message=stp.reason, is_dry_run=False,
                    )

        rtt_s = self.state.measured_rtt_seconds()
        if rtt_s is None or rtt_s <= 0.0:
            return OrderPlacementResult(
                success=False, order_id="", status="REJECTED", side=side_norm,
                price=rounded_price, size=rounded_size, error_message="unmeasured CLOB RTT", is_dry_run=False,
            )

        # Pay measured network flight before landing against the concurrent WS book.
        time.sleep(rtt_s)
        landing_ts = time.time()

        with self.state._lock:
            bids, asks = self.state.effective_book(tok)
            best_bid = bids[0][0] if bids else None
            best_ask = asks[0][0] if asks else None
            crosses = (
                (side_norm == "BUY" and best_ask is not None and rounded_price >= best_ask - 1e-12)
                or (side_norm == "SELL" and best_bid is not None and rounded_price <= best_bid + 1e-12)
            )
            if post_only and crosses:
                return OrderPlacementResult(
                    success=False, order_id="", status="REJECTED", side=side_norm,
                    price=rounded_price, size=rounded_size,
                    error_message="post_only order would cross the book at landing",
                    is_dry_run=False,
                )

            oid = f"paper_{uuid.uuid4().hex[:16]}"
            if not post_only and crosses:
                # Taker sweep against landing L2 levels.
                levels = asks if side_norm == "BUY" else bids
                rem = rounded_size
                filled = cost = fee = 0.0
                for lvl_px, lvl_sz in levels:
                    if (side_norm == "BUY" and lvl_px > rounded_price + 1e-12) or (
                        side_norm == "SELL" and lvl_px < rounded_price - 1e-12
                    ):
                        break
                    take = min(rem, lvl_sz)
                    if take <= 0.0:
                        continue
                    lvl_fee = taker_fee(take, lvl_px, sched)
                    if side_norm == "BUY":
                        if cost + fee + take * lvl_px + lvl_fee > self.state.free_usdc + 1e-9:
                            affordable = max(0.0, (self.state.free_usdc - cost - fee) / max(1e-9, lvl_px))
                            take = min(take, math.floor(affordable * 100.0) / 100.0)
                            if take <= 0.0:
                                break
                            lvl_fee = taker_fee(take, lvl_px, sched)
                    cost += take * lvl_px
                    fee += lvl_fee
                    filled += take
                    rem -= take
                    if rem <= 1e-9:
                        break
                if filled <= 0.0:
                    return OrderPlacementResult(
                        success=False, order_id="", status="REJECTED", side=side_norm,
                        price=rounded_price, size=rounded_size, error_message="no marketable liquidity", is_dry_run=False,
                    )
                vwap = cost / filled
                if side_norm == "BUY":
                    self.state.free_usdc = max(0.0, self.state.free_usdc - cost - fee)
                    self.state.erc1155_balances[tok] = self.state.erc1155_balances.get(tok, 0.0) + filled
                else:
                    owned = self.state.available_shares(tok)
                    if filled > owned + 1e-9:
                        return OrderPlacementResult(
                            success=False, order_id="", status="REJECTED", side=side_norm,
                            price=rounded_price, size=rounded_size, error_message="insufficient shares", is_dry_run=False,
                        )
                    self.state.erc1155_balances[tok] = max(0.0, self.state.erc1155_balances.get(tok, 0.0) - filled)
                    self.state.free_usdc += max(0.0, cost - fee)
                ord_obj = _SimOrder(
                    order_id=oid, condition_id=cid, token_id=tok, side=side_norm, price=vwap,
                    original_size=rounded_size, created_ts=landing_ts, placed_ts=landing_ts,
                    post_only=False, fee_schedule=sched, size_matched=filled, status="MATCHED",
                )
                self.state.orders[oid] = ord_obj
                self.state.terminal_orders[oid] = replace(ord_obj)
                return OrderPlacementResult(
                    success=True, order_id=oid, status="MATCHED", side=side_norm,
                    price=vwap, size=filled,
                    raw_response={"orderID": oid, "size_matched": filled, "avg_price": vwap},
                    is_dry_run=False,
                )

            # Resting maker quote: verify and reserve collateral/inventory at landing.
            if side_norm == "BUY":
                needed = rounded_size * rounded_price
                if needed > self.state.free_usdc + 1e-9:
                    return OrderPlacementResult(
                        success=False, order_id="", status="REJECTED", side=side_norm,
                        price=rounded_price, size=rounded_size,
                        error_message=f"insufficient paper USDC ({self.state.free_usdc:.2f} < {needed:.2f})",
                        is_dry_run=False,
                    )
                self.state.free_usdc = max(0.0, self.state.free_usdc - needed)
                self.state.locked_usdc += needed
                ord_obj = _SimOrder(
                    order_id=oid, condition_id=cid, token_id=tok, side=side_norm, price=rounded_price,
                    original_size=rounded_size, created_ts=landing_ts, placed_ts=landing_ts,
                    post_only=True, fee_schedule=sched, locked_collateral_usd=needed, status="LIVE",
                )
            else:
                avail_sh = self.state.available_shares(tok)
                if rounded_size > avail_sh + 1e-9:
                    return OrderPlacementResult(
                        success=False, order_id="", status="REJECTED", side=side_norm,
                        price=rounded_price, size=rounded_size,
                        error_message="insufficient paper shares to rest sell",
                        is_dry_run=False,
                    )
                self.state.locked_shares[tok] = self.state.locked_shares.get(tok, 0.0) + rounded_size
                ord_obj = _SimOrder(
                    order_id=oid, condition_id=cid, token_id=tok, side=side_norm, price=rounded_price,
                    original_size=rounded_size, created_ts=landing_ts, placed_ts=landing_ts,
                    post_only=True, fee_schedule=sched, locked_shares=rounded_size, status="LIVE",
                )
            self.state.orders[oid] = ord_obj
            self.state.queue_tracker.on_entry(
                oid, tok, side_norm, rounded_price, rounded_size, landing_ts, bids, asks
            )
            return OrderPlacementResult(
                success=True, order_id=oid, status="LIVE", side=side_norm,
                price=rounded_price, size=rounded_size,
                raw_response={"orderID": oid},
                is_dry_run=False,
            )

    def cancel_order(self, order_id: str) -> bool:
        oid = str(order_id or "")
        with self.state._lock:
            ord_obj = self.state.orders.get(oid)
            if ord_obj is None or ord_obj.status != "LIVE":
                return False
        rtt_s = self.state.measured_rtt_seconds()
        if rtt_s is None or rtt_s <= 0.0:
            return False
        # Leave resting order live and fillable during cancel RTT flight.
        time.sleep(rtt_s)
        with self.state._lock:
            ord_obj = self.state.orders.get(oid)
            if ord_obj is None or ord_obj.status != "LIVE":
                return False
            if ord_obj.locked_collateral_usd > 0.0:
                self.state.locked_usdc = max(0.0, self.state.locked_usdc - ord_obj.locked_collateral_usd)
                self.state.free_usdc += ord_obj.locked_collateral_usd
                ord_obj.locked_collateral_usd = 0.0
            if ord_obj.locked_shares > 0.0:
                self.state.locked_shares[ord_obj.token_id] = max(
                    0.0, self.state.locked_shares.get(ord_obj.token_id, 0.0) - ord_obj.locked_shares
                )
                ord_obj.locked_shares = 0.0
            ord_obj.status = "CANCELED"
            self.state.terminal_orders[oid] = replace(ord_obj)
            self.state.queue_tracker.drop(ord_obj.token_id, oid)
            return True

    def get_total_rewards(self) -> dict[str, Any]:
        summary = self.state.reward_summary()
        return {
            "reward_income_usd": summary["total_settled_usd"],
            "maker_rebates_usd": summary["maker_rebates_usd"],
            "source": "simulated",
        }

    def get_daily_rewards(self, limit: int = 100) -> dict[str, Any]:
        del limit
        return self.state.reward_summary()

    def get_order_scoring(self, order_id: str) -> dict[str, Any]:
        with self.state._lock:
            oid = str(order_id)
            ord_obj = self.state.orders.get(oid)
            if ord_obj is None or ord_obj.status != "LIVE":
                return {"scoring": False, "order_id": oid}
            rem = max(0.0, float(ord_obj.original_size) - float(ord_obj.size_matched))
            meta = self.state.markets_meta.get(ord_obj.condition_id, {})
            min_sz = float(meta.get("min_size") or 0.0)
            max_spread = float(meta.get("max_spread") or 0.0)
            if rem <= 1e-9 or (min_sz > 0.0 and rem + 1e-9 < min_sz):
                return {"scoring": False, "order_id": oid}
            if max_spread <= 0.0:
                return {"scoring": False, "order_id": oid}
            bids, asks = self.state.books.get(ord_obj.token_id, ([], []))
            if not bids or not asks:
                return {"scoring": False, "order_id": oid}
            mid = (float(bids[0][0]) + float(asks[0][0])) / 2.0
            dist_cents = abs(float(ord_obj.price) - mid) * 100.0
            return {"scoring": dist_cents <= max_spread + 1e-9, "order_id": oid}

    def get_taker_delay_s(self, condition_id: str) -> tuple[bool, float | None]:
        """Mirror ``LiveClobClient.get_taker_delay_s`` for published taker hold windows."""
        cid = str(condition_id or "").strip()
        if not cid:
            return False, None
        cached = self._taker_delay_cache.get(cid)
        if cached is not None:
            return cached
        try:
            resp = self.state.http_session.get(
                f"{self.state.base_url.rstrip('/')}/clob-markets/{cid}",
                timeout=4.0,
            )
            if resp.status_code != 200:
                res = (False, None)
                self._taker_delay_cache[cid] = res
                return res
            payload = resp.json()
        except Exception:
            return False, None
        if not isinstance(payload, dict):
            res = (False, None)
            self._taker_delay_cache[cid] = res
            return res
        applies = bool(payload.get("itode"))
        trading = payload.get("trading")
        if not isinstance(trading, dict):
            trading = payload
        delay_s: float | None = None
        for key in ("takerDelayMs", "taker_delay_ms"):
            val = trading.get(key)
            if val not in (None, ""):
                try:
                    delay_s = float(val) / 1000.0
                except (TypeError, ValueError):
                    delay_s = None
                break
        if delay_s is None:
            for key in ("secondsDelay", "seconds_delay"):
                val = trading.get(key)
                if val not in (None, ""):
                    try:
                        delay_s = float(val)
                    except (TypeError, ValueError):
                        delay_s = None
                    break
        if delay_s is not None and delay_s <= 0.0:
            delay_s = None
        if applies and delay_s is None:
            # Mirror LiveClobClient: documented protocol hold, never refused
            # and never zero (see reads.ITODE_TAKER_HOLD_S).
            from polymarketbot.strategy.venue.clob.reads import ITODE_TAKER_HOLD_S

            log.warning(
                f"{cid[:12]} applies the itode taker hold but publishes no "
                f"duration; using the documented protocol hold "
                f"{ITODE_TAKER_HOLD_S * 1000:.0f}ms"
            )
            delay_s = ITODE_TAKER_HOLD_S
        res = (applies or delay_s is not None, delay_s)
        self._taker_delay_cache[cid] = res
        return res

    def _read_retry_policy(self) -> RetryPolicy:
        """Retry policy for the idempotent status GET (overridable in tests)."""
        return default_read_retry_policy()

    def _market_status_lkg(self) -> LastKnownGood:
        cache = getattr(self, "_status_lkg", None)
        if cache is None:
            with _STATUS_CACHE_LOCK:
                cache = getattr(self, "_status_lkg", None)
                if cache is None:
                    cache = LastKnownGood(max_age_s=MARKET_STATUS_STALE_AFTER_S)
                    self._status_lkg = cache
        return cache

    def _last_known_market(self, condition_id: str, label: str) -> dict[str, Any] | None:
        """A fresh-enough last-known status, stamped with the age it was served at."""
        cached = self._market_status_lkg().get(str(condition_id))
        if cached is None or cached.stale or not isinstance(cached.value, dict):
            return None
        payload = dict(cached.value)
        payload[LAST_KNOWN_GOOD_AGE_KEY] = round(cached.age_s, 3)
        _STATUS_FAILURES.record(f"{label} last-known-good")
        return payload

    def get_market(self, condition_id: str) -> dict[str, Any] | None:
        """Fetch market status with bounded retries and a last-known-good fallback.

        The lifecycle reads ``closed``/``accepting_orders`` from this payload. A
        read that never completes must not silently look like "still open", so
        a fresh-enough last-known status is returned with its age stamped under
        ``LAST_KNOWN_GOOD_AGE_KEY``; past the staleness bound the failure is
        raised and the lifecycle reports an unknown status instead.
        """
        url = f"{self.state.base_url.rstrip('/')}/markets/{condition_id}"
        label = "GET /markets"

        def attempt() -> requests.Response:
            return self.state.http_session.get(url, timeout=4.0)

        try:
            resp, _retries = call_with_retries(
                attempt,
                policy=self._read_retry_policy(),
                label=label,
            )
        except requests.RequestException as exc:
            _STATUS_FAILURES.record(label)
            fallback = self._last_known_market(condition_id, label)
            if fallback is not None:
                return fallback
            raise ClobAPIError(str(exc)) from exc

        if resp.status_code != 200:
            if resp.status_code >= 500:
                fallback = self._last_known_market(condition_id, label)
                if fallback is not None:
                    return fallback
            return None
        try:
            body = resp.json()
        except ValueError as exc:
            raise ClobAPIError(f"GET {url} returned an unparseable body: {exc}") from exc
        if not isinstance(body, dict):
            return None
        self._market_status_lkg().put(str(condition_id), dict(body))
        return body


class PaperCtfClient:
    """Simulated Polygon CTF/Relayer settlement client backed by :class:`PaperVenueState`."""

    dry_run: bool = False
    is_simulated: bool = True
    is_settlement_enabled: bool = True
    collateral_address: str = "0xPAPERCOLLATERAL"

    def __init__(
        self,
        state: PaperVenueState,
        *,
        uses_relayer: bool | None = None,
    ) -> None:
        self.state = state
        self.uses_relayer = bool(state.uses_relayer if uses_relayer is None else uses_relayer)
        self.relayer = object() if self.uses_relayer else None
        self.chain_client = _PaperChainClient()
        self.settlement_store: Any | None = None

    @staticmethod
    def get_pol_balance(_address: str) -> float:
        return 100.0

    def get_usdc_balance(self, _address: str) -> float:
        with self.state._lock:
            return float(self.state.free_usdc)

    def get_position_balance(self, token_id: str, _address: str) -> float:
        with self.state._lock:
            return float(self.state.erc1155_balances.get(str(token_id), 0.0))

    def _simulate_merge(
        self,
        condition_id: str,
        amount_shares: float,
        token_ids: tuple[str, ...] | None = None,
    ) -> MergeExecutionResult:
        sets = float(amount_shares)
        if sets <= 0.0:
            return MergeExecutionResult(
                success=False, tx_hash="", condition_id=condition_id, complete_sets_merged=0.0,
                usdc_unlocked=0.0, error="non-positive sets", status="failed",
            )
        block_s = load_measured_block_interval_s()
        if block_s is not None and block_s > 0.0:
            time.sleep(float(block_s))

        with self.state._lock:
            if token_ids and len(token_ids) == 2:
                y_tok, n_tok = str(token_ids[0]), str(token_ids[1])
            else:
                meta = self.state.markets_meta.get(str(condition_id), {})
                y_tok, n_tok = str(meta.get("yes_token") or ""), str(meta.get("no_token") or "")
            if not y_tok or not n_tok:
                return MergeExecutionResult(
                    success=False, tx_hash="", condition_id=condition_id, complete_sets_merged=0.0,
                usdc_unlocked=0.0, error="unknown outcome tokens", status="failed",
                )
            y_bal = float(self.state.erc1155_balances.get(y_tok, 0.0))
            n_bal = float(self.state.erc1155_balances.get(n_tok, 0.0))
            if y_bal + 1e-9 < sets or n_bal + 1e-9 < sets:
                return MergeExecutionResult(
                    success=False, tx_hash="", condition_id=condition_id, complete_sets_merged=0.0,
                    usdc_unlocked=0.0,                    error=f"insufficient sets YES={y_bal:.4f} NO={n_bal:.4f}",
                    status="failed",
                )
            self.state.erc1155_balances[y_tok] = max(0.0, y_bal - sets)
            self.state.erc1155_balances[n_tok] = max(0.0, n_bal - sets)
            unlocked = sets * 1.0
            self.state.free_usdc = max(0.0, self.state.free_usdc + unlocked)
            txh = f"0xpaper_{uuid.uuid4().hex[:16]}"
            return MergeExecutionResult(
                success=True, tx_hash=txh, condition_id=condition_id, complete_sets_merged=sets,
                usdc_unlocked=unlocked,                is_dry_run=False, status="confirmed",
            )

    def merge_positions(
        self,
        condition_id: str,
        amount_shares: float,
        index_sets: list[int] | None = None,
        token_ids: tuple[str, ...] | None = None,
    ) -> MergeExecutionResult:
        del index_sets
        return self._simulate_merge(condition_id, amount_shares, token_ids=token_ids)

    def execute_settlement(
        self,
        calldata: str,
        *,
        to_address: str,
        condition_id: str,
        amount_shares: float,
        kind: str = "merge",
    ) -> MergeExecutionResult:
        del calldata, to_address, kind
        return self._simulate_merge(condition_id, amount_shares)

    def redeem_positions(
        self,
        condition_id: str,
        index_sets: list[int] | None = None,
        collateral_token: str | None = None,
        parent_collection_id: str = "",
    ) -> RedeemExecutionResult:
        del collateral_token, parent_collection_id
        indices = list(index_sets or [1, 2])
        meta = GammaClient().market_meta(condition_id)
        if not isinstance(meta, dict) or not bool(meta.get("closed")):
            return RedeemExecutionResult(
                success=False, tx_hash="", condition_id=condition_id, index_sets=indices,
                error="market not closed on Gamma", status="failed",
            )
        block_s = load_measured_block_interval_s()
        if block_s is not None and block_s > 0.0:
            time.sleep(float(block_s))
        with self.state._lock:
            m_info = self.state.markets_meta.get(str(condition_id), {})
            y_tok, n_tok = str(m_info.get("yes_token") or ""), str(m_info.get("no_token") or "")
            tokens = meta.get("tokens") or []
            payout = 0.0
            for tok_entry in tokens:
                tid = str(tok_entry.get("token_id") or "")
                winner = bool(tok_entry.get("winner"))
                if tid in (y_tok, n_tok) and tid:
                    bal = self.state.erc1155_balances.pop(tid, 0.0)
                    if winner and bal > 0.0:
                        payout += bal
            if payout <= 0.0 and y_tok and n_tok:
                # Clear resolved balances cleanly even if losing outcome.
                self.state.erc1155_balances.pop(y_tok, None)
                self.state.erc1155_balances.pop(n_tok, None)
            self.state.free_usdc = max(0.0, self.state.free_usdc + payout)
            return RedeemExecutionResult(
                success=True, tx_hash=f"0xpaper_{uuid.uuid4().hex[:16]}",
                condition_id=condition_id, index_sets=indices,
                is_dry_run=False, status="confirmed",
            )
