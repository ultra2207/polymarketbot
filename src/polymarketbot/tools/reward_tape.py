"""Trades-only tape for the liquidity-rewards universe.

Why this exists: the old collector was deleted in commit 999ec0a (43 files /
16,913 lines across eight streams) and the tape it wrote stopped at 2026-11-10
19:50 IST. The reward harvester reads ``data/tape/clob_trades`` for trailing
flow, and with the tape dead it quotes off stale inputs - the smoke run logs
``condition tape index behind ... (missing data, not zero flow)``.

What the harvester actually consumes, from ``strategy/reward/regime.py``:

    SELECT condition_id, recv_ts_ns, price, size
    FROM read_parquet('data/tape/clob_trades/**/*.parquet')

That is the whole contract. It does not read books, events, Binance, Kalshi,
funding or liquidations, so this recorder writes trades and nothing else. The
reader globs the table **without** ``union_by_name``, so the parts must carry the
existing 14-column schema or the read breaks; rows are emitted in that schema,
with the fields we cannot observe (``transaction_hash``, ``fee_rate_bps``,
``shard``) left null rather than invented.

    python -m polymarketbot.tools.reward_tape --duration 172800
    python -m polymarketbot.tools.reward_tape --probe      # discovery only

Discovery is a Gamma keyset walk on the venue's own ``rewardsDailyRate`` - the
field the reward economics are denominated in, and the filter the old collector
used (``> 15``). The walk is bounded per cycle (``--max-pages``) and resumable:
the keyset cursor and the markets found so far are persisted to
``data/derived/reward_tape_cursor.json``, so a restart continues where the last
cycle stopped instead of re-scanning 6,000 markets. The discovered set is
replaced only when a cycle reaches the end of the walk.

Expected cost, measured rather than assumed: a few hundred subscribed tokens,
~4 prints per second, so roughly 15k rows and 2-3 MB per hour, flushed once a
minute. A kill loses one minute.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import threading
import time
from contextlib import AsyncExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from polymarketbot.gamma import GammaClient, GammaError
from polymarketbot.logs import get_logger
from polymarketbot.strategy.venue.feed import LivePolymarketFeed
from polymarketbot.tools.expiry import parse_expiry_ms
from polymarketbot.tools.tape_buffer import MinuteParquetBuffer, minute_part

log = get_logger("reward_tape")

ROOT = Path(__file__).resolve().parents[3]
TAPE = ROOT / "data" / "tape" / "clob_trades"
EVENTS_TAPE = ROOT / "data" / "tape" / "clob_events"
#: Resumable discovery state: the keyset cursor plus the markets found so far.
CURSOR_PATH = ROOT / "data" / "derived" / "reward_tape_cursor.json"
#: Liveness state the supervisor reads: last flush, rows written, shard health.
HEARTBEAT_PATH = ROOT / "data" / "derived" / "reward_tape_heartbeat.json"

#: Set by SIGINT/SIGTERM; the recording loop exits normally so buffers flush.
_STOP = threading.Event()


def _on_stop(signum: int, _frame: object) -> None:
    if not _STOP.is_set():
        log.info(f"signal {signum}: flushing and stopping")
    _STOP.set()


def _write_heartbeat(**fields: Any) -> None:
    payload = {"ts": time.time(), **fields}
    try:
        HEARTBEAT_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = HEARTBEAT_PATH.with_name(f".{HEARTBEAT_PATH.name}.tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, HEARTBEAT_PATH)
    except OSError as exc:  # a heartbeat failure must not stop recording
        log.warning(f"heartbeat write failed: {exc}")

# Exactly the columns the existing parts carry; see the module docstring.
COLUMNS = [
    "recv_ts_ns", "recv_mono_ns", "venue_ts_ms", "shard", "condition_id",
    "asset_id", "price", "size", "side", "fee_rate_bps", "transaction_hash",
    "raw_json", "date", "hour",
]


# match the existing parts exactly, including the columns we cannot observe
DTYPES = {
    "recv_ts_ns": "int64", "recv_mono_ns": "int64", "venue_ts_ms": "Int64",
    "shard": "int16", "price": "float64", "size": "float64",
    "fee_rate_bps": "float64", "transaction_hash": "string", "hour": "int64",
}


def _json_list(value: Any) -> list[str]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    return [str(x) for x in value] if isinstance(value, list) else []


def _end_ms(market: dict[str, Any]) -> int | None:
    return parse_expiry_ms(market.get("endDateIso"), market.get("endDate"))


class RewardUniverse:
    """Active markets with a live reward campaign, ranked by daily rate.

    ``max_pages`` bounds one *cycle*, not the universe: a full keyset walk is
    ~6,000 markets and cost ~18 s of network per rediscovery at the recorder's
    own request budget. With ``cursor_path`` set, a cycle resumes from the page
    the previous one stopped at and the discovered markets accumulate until one
    cycle reaches the end of the walk; that final cycle replaces the set (so a
    market that lost its campaign is dropped). Without a cursor path every cycle
    is a full walk from the first page.
    """

    def __init__(self, client: GammaClient, min_rate: float, max_markets: int,
                 max_pages: int, *, cursor_path: Path | None = None) -> None:
        self.client = client
        self.min_rate = min_rate
        self.max_markets = max_markets
        self.max_pages = max_pages
        self.cursor_path = Path(cursor_path) if cursor_path else None

    # -- persisted discovery state ---------------------------------------
    def _load_state(self, now: float) -> dict[str, Any]:
        if self.cursor_path is None or not self.cursor_path.exists():
            return {"cursor": None, "markets": [], "cycles": 0}
        try:
            state = json.loads(self.cursor_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning(f"cursor {self.cursor_path} unreadable ({exc}); starting a fresh walk")
            return {"cursor": None, "markets": [], "cycles": 0}
        if not isinstance(state, dict):
            return {"cursor": None, "markets": [], "cycles": 0}
        markets = []
        for row in state.get("markets") or []:
            end = row.get("window_end_ms")
            if end is not None and end < (now - 120) * 1000:
                continue  # expired between cycles; nothing left to subscribe to
            seen = row.get("seen_at")
            if seen is not None and float(seen) < now - 6 * 3600:
                continue  # not re-found by any walk in six hours: stale
            markets.append(row)
        return {
            "cursor": state.get("cursor"),
            "markets": markets,
            "cycles": int(state.get("cycles") or 0),
        }

    def _save_state(self, cursor: str | None, markets: list[dict[str, Any]]) -> None:
        if self.cursor_path is None:
            return
        payload = {
            "updated_at": time.time(),
            "cursor": cursor,
            "cycles": self._cycles,
            "markets": markets,
        }
        try:
            self.cursor_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cursor_path.with_name(f".{self.cursor_path.name}.tmp")
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, self.cursor_path)
        except OSError as exc:
            # Losing the cursor costs a re-scan, never a subscription.
            log.warning(f"could not persist cursor {self.cursor_path}: {exc}")

    def _row(self, m: dict[str, Any]) -> dict[str, Any] | None:
        # the rate is not a top-level field: it lives in the campaign list
        rate = 0.0
        for camp in m.get("clobRewards") or []:
            try:
                rate += float(camp.get("rewardsDailyRate") or 0.0)
            except (TypeError, ValueError):
                continue
        if rate < self.min_rate:
            return None
        if m.get("closed") or m.get("active") is False:
            return None
        tokens = _json_list(m.get("clobTokenIds"))
        if len(tokens) != 2:
            return None
        labels = _json_list(m.get("outcomes"))
        condition_id = m.get("conditionId")
        if not condition_id:
            return None
        return {
            "condition_id": condition_id,
            "slug": m.get("slug") or condition_id,
            "min_size": m.get("rewardsMinSize"),
            "max_spread": m.get("rewardsMaxSpread"),
            "tokens": tokens,
            "sides": {t: (labels[i] if i < len(labels) else f"leg{i}")
                      for i, t in enumerate(tokens)},
            "window_end_ms": _end_ms(m),
            "reward_rate": rate,
        }

    def discover(self, now: float, *, resume: bool = True) -> list[dict[str, Any]]:
        state = self._load_state(now) if resume else {
            "cursor": None, "markets": [], "cycles": 0
        }
        self._cycles = state["cycles"] + 1
        cursor = state["cursor"]
        found: dict[str, dict[str, Any]] = {}
        complete = False
        pages = 0
        for _ in range(max(1, self.max_pages)):
            payload = self.client.markets_keyset(closed="false", after_cursor=cursor)
            pages += 1
            for m in payload.get("markets") or []:
                row = self._row(m)
                if row is not None:
                    found[row["condition_id"]] = row
            cursor = payload.get("next_cursor")
            if not cursor:
                complete = True
                break

        if complete:
            # One full pass: the set is exactly what the venue lists now.
            merged = found
            next_cursor = None
        else:
            merged = {row["condition_id"]: row for row in state["markets"]}
            merged.update(found)
            next_cursor = cursor
        for row in found.values():
            row["seen_at"] = now
        markets = sorted(merged.values(), key=lambda r: r["reward_rate"], reverse=True)
        self._save_state(next_cursor, markets)
        log.info(
            f"discover: {pages} page(s), {len(found)} market(s) this cycle, "
            f"{len(markets)} in the set, "
            + ("walk complete" if complete else f"cursor {str(next_cursor)[:12]}...")
        )
        return markets[: self.max_markets]


_LEVEL_STRUCT = pa.struct([("price", pa.float64()), ("size", pa.float64())])
_CHANGE_STRUCT = pa.struct([
    ("asset_id", pa.string()),
    ("price", pa.float64()),
    ("size", pa.float64()),
    ("side", pa.string()),
    ("best_bid", pa.float64()),
    ("best_ask", pa.float64()),
])
EVENTS_SCHEMA = pa.schema([
    ("recv_ts_ns", pa.int64()),
    ("asset_id", pa.string()),
    ("event_type", pa.string()),
    ("bids", pa.list_(_LEVEL_STRUCT)),
    ("asks", pa.list_(_LEVEL_STRUCT)),
    ("price_changes", pa.list_(_CHANGE_STRUCT)),
    ("best_bid", pa.float64()),
    ("best_ask", pa.float64()),
])


def _f(val: Any) -> float:
    try:
        return float(val) if val is not None else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _norm_levels(levels: list[Any]) -> list[dict[str, float]]:
    out: list[dict[str, float]] = []
    for lv in levels:
        if isinstance(lv, dict):
            out.append({"price": _f(lv.get("price")), "size": _f(lv.get("size"))})
    return out


def _norm_changes(changes: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ch in changes:
        if isinstance(ch, dict):
            out.append({
                "asset_id": str(ch.get("asset_id") or ch.get("assetId") or ""),
                "price": _f(ch.get("price")),
                "size": _f(ch.get("size")),
                "side": str(ch.get("side") or "").upper(),
                "best_bid": _f(ch.get("best_bid") or ch.get("bestBid")),
                "best_ask": _f(ch.get("best_ask") or ch.get("bestAsk")),
            })
    return out


class EventParquetBuffer:
    """Buffer raw L2 book/price_change/best_bid_ask events to minute parquet parts."""

    def __init__(self, out: Path) -> None:
        self.out = out
        self.rows: list[dict[str, Any]] = []
        self.written = 0
        self._lock = threading.Lock()

    def add(self, ev: dict[str, Any]) -> None:
        row = {
            "recv_ts_ns": int(ev["recv_ts_ns"]),
            "asset_id": str(ev.get("asset_id") or ""),
            "event_type": str(ev.get("event_type") or ""),
            "bids": _norm_levels(ev.get("bids") or []),
            "asks": _norm_levels(ev.get("asks") or []),
            "price_changes": _norm_changes(ev.get("price_changes") or []),
            "best_bid": float(ev["best_bid"]) if ev.get("best_bid") is not None else None,
            "best_ask": float(ev["best_ask"]) if ev.get("best_ask") is not None else None,
        }
        with self._lock:
            self.rows.append(row)

    def flush(self, now: float | None = None) -> int:
        with self._lock:
            if not self.rows:
                return 0
            batch = self.rows
            self.rows = []
        path = minute_part(self.out, time.time() if now is None else now)
        table = pa.Table.from_pylist(batch, schema=EVENTS_SCHEMA)
        if path.exists():
            try:
                prev = pq.read_table(path)
                table = pa.concat_tables([prev, table])
            except Exception as exc:  # noqa: BLE001
                log.warning(f"corrupt events part {path.name} ({exc}); overwriting")
        tmp = path.with_name(f".{path.stem}.tmp")
        pq.write_table(table, tmp)
        os.replace(tmp, path)
        self.written += len(batch)
        return len(batch)


def _meta(markets: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        tok: {"condition_id": m["condition_id"], "asset_id": tok,
              "window_end_ms": m["window_end_ms"]}
        for m in markets for tok in m["tokens"]
    }


async def run(args: argparse.Namespace) -> int:
    """Record trades across the reward universe, sharded over WS connections.

    Measured on the venue (2026-12-11): 1,000 assets per subscription frame
    are accepted; 5 sockets x 1,000 tokens stayed connected with zero drops
    and ~19 prints/min, while 160 sockets all timed out on handshake (each
    feed also runs a REST fallback poller). Fewer, fatter sockets win. The
    earlier "~336 tokens silently does nothing" observation was made with the
    trade-stream flag absent from the frame and is not a subscription limit.
    """
    TAPE.mkdir(parents=True, exist_ok=True)
    buf = MinuteParquetBuffer(TAPE, COLUMNS, DTYPES)
    ev_buf = EventParquetBuffer(EVENTS_TAPE) if args.with_events else None
    if ev_buf is not None:
        EVENTS_TAPE.mkdir(parents=True, exist_ok=True)
    universe = RewardUniverse(
        GammaClient(), args.min_rate, args.max_markets, args.max_pages,
        cursor_path=None if args.no_cursor else args.cursor,
    )

    shards: list[dict[str, Any]] = []

    def on_trade(trade: Any, shard: int = 0) -> None:
        recv_ns = time.time_ns()
        stamp = datetime.fromtimestamp(recv_ns / 1e9, UTC)
        buf.add(trade.asset_id, {
            "recv_ts_ns": recv_ns,
            "recv_mono_ns": time.perf_counter_ns(),
            "venue_ts_ms": int(trade.timestamp * 1000) if trade.timestamp else None,
            # The shard that observed the print, not a constant: with the old
            # literal 0 every row claimed shard 0, so a per-shard loss (the
            # measured WS-silence failure) could not be located in the tape.
            "shard": int(shard),
            "price": float(trade.price),
            "size": float(trade.size),
            "side": str(trade.side).upper(),
            "fee_rate_bps": None,
            "transaction_hash": None,
            "raw_json": json.dumps({
                "price": round(float(trade.price), 4),
                "size": round(float(trade.size), 4),
                "side": str(trade.side).upper(),
                "timestamp": int(trade.timestamp * 1000) if trade.timestamp else None,
                "trade_id": trade.trade_id,
                "source": getattr(trade, "source", ""),
            }),
            "date": stamp.date(),
            "hour": stamp.hour,
        })

    async def consumer(feed: LivePolymarketFeed, index: int) -> None:
        while True:
            event = await feed.get_next_event(timeout=0.5)
            if event is None:
                continue
            kind, payload = event
            if kind == "trade":
                on_trade(payload, index)

    async def add_shard(stack: AsyncExitStack) -> dict[str, Any] | None:
        if len(shards) >= args.max_shards:
            return None
        if shards:
            await asyncio.sleep(args.shard_stagger)
        feed = LivePolymarketFeed(
            fallback_poll_interval=args.poll_interval,
            on_raw_event=ev_buf.add if ev_buf is not None else None,
        )
        await stack.enter_async_context(feed)
        index = len(shards)
        shard = {"feed": feed, "index": index, "tokens": set(),
                 "task": asyncio.create_task(consumer(feed, index), name=f"tape-consumer-{index}")}
        shards.append(shard)
        log.info(f"shard {len(shards)} connected (tokens per shard <= {args.tokens_per_shard})")
        return shard

    state: dict[str, Any] = {"last_discover": 0.0, "last_flush": time.time(),
                             "last_report": time.time()}
    started = time.time()
    # ``--duration 0`` (or negative) records until a signal: the continuous mode
    # the supervisor runs. A positive duration stays available for bounded probes.
    forever = args.duration <= 0
    deadline = float("inf") if forever else started + args.duration
    for sig in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if sig is not None:
            try:
                signal.signal(sig, _on_stop)
            except (ValueError, OSError):
                pass  # not the main thread: the caller stops the task instead

    async with AsyncExitStack() as stack:
        await add_shard(stack)
        while time.time() < deadline and not _STOP.is_set():
            now = time.time()

            if now - state["last_discover"] >= args.rediscover:
                try:
                    markets = await asyncio.to_thread(universe.discover, now)
                except GammaError as exc:
                    has_tokens = any(s["tokens"] for s in shards)
                    retry_in = args.rediscover if has_tokens else min(30.0, args.rediscover)
                    log.warning(
                        f"discover failed ({exc}); keeping current subscriptions and retrying in {retry_in:.0f}s"
                    )
                    state["last_discover"] = now - args.rediscover + retry_in
                    markets = None
                if markets is not None:
                    meta = _meta(markets)
                    buf.set_meta(meta)
                    # Rate order, not token-id order: when the shard cap
                    # truncates, the highest-rate markets keep their book.
                    want = list(meta)
                    per = max(1, args.tokens_per_shard)
                    chunks = [want[i:i + per] for i in range(0, len(want), per)]
                    if len(chunks) > args.max_shards:
                        # `add_shard` refuses past the cap, so the old
                        # `while len(shards) < len(chunks)` never terminated once
                        # the universe needed more chunks than shards allowed.
                        unrecorded = sum(len(chunk) for chunk in chunks[args.max_shards:])
                        log.warning(
                            f"{len(chunks)} token chunks for {args.max_shards} shard(s): "
                            f"{unrecorded} tokens will not be recorded (raise --max-shards "
                            "or --tokens-per-shard)"
                        )
                        chunks = chunks[: args.max_shards]
                    while len(shards) < len(chunks):
                        if await add_shard(stack) is None:
                            break
                        # The ramp is the longest block in the loop; keep the
                        # liveness file moving or the supervisor kills it.
                        _write_heartbeat(
                            started=started, duration=args.duration,
                            written=buf.written,
                            events=ev_buf.written if ev_buf is not None else None,
                            shards_connected=sum(1 for s in shards if s["feed"].is_ws_connected),
                            shards=len(shards),
                            tokens=sum(len(s["tokens"]) for s in shards),
                            dropped=sum(s["feed"].event_dropped_count for s in shards),
                            markets=len(buf.meta) if hasattr(buf, "meta") else None,
                        )
                    assigned = set()
                    for i, chunk in enumerate(chunks):
                        shard = shards[i]
                        target = set(chunk)
                        if len(target - shard["tokens"]) + len(shard["tokens"] - target) > args.tokens_per_shard:
                            log.warning(f"shard {i + 1} churn {len(target)} tokens exceeds "
                                        f"{args.tokens_per_shard}; re-subscribing in place")
                        new = target - shard["tokens"]
                        drop = shard["tokens"] - target
                        if new:
                            shard["feed"].subscribe(sorted(new))
                        if drop:
                            shard["feed"].unsubscribe(sorted(drop))
                        shard["tokens"] = target
                        assigned |= target
                    for shard in shards[len(chunks):]:
                        if shard["tokens"]:
                            shard["feed"].unsubscribe(sorted(shard["tokens"]))
                            shard["tokens"] = set()
                    state["last_discover"] = now
                    top = markets[0]["reward_rate"] if markets else 0.0
                    log.info(f"discover: {len(markets)} markets (top ${top:.0f}/day), "
                             f"{len(assigned)} tokens over {len(chunks)} shard(s)")

            if now - state["last_flush"] >= args.flush:
                n = await asyncio.to_thread(buf.flush)
                ne = await asyncio.to_thread(ev_buf.flush) if ev_buf is not None else 0
                state["last_flush"] = now
                if n or ne:
                    log.info(
                        f"flush: {n} trades (total {buf.written})"
                        + (f", {ne} events (total {ev_buf.written})" if ev_buf is not None else "")
                    )

            if now - state["last_report"] >= 60:
                state["last_report"] = now
                conn = sum(1 for s in shards if s["feed"].is_ws_connected)
                held = sum(len(s["tokens"]) for s in shards)
                dropped = sum(s["feed"].event_dropped_count for s in shards)
                span = "forever" if forever else f"{args.duration}s"
                log.info(f"running {now - started:.0f}s/{span} "
                         f"shards={conn}/{len(shards)} tokens={held} "
                         f"buffered={len(buf.rows)} written={buf.written} dropped={dropped}")
                _write_heartbeat(
                    started=started, duration=args.duration, written=buf.written,
                    events=ev_buf.written if ev_buf is not None else None,
                    shards_connected=conn, shards=len(shards), tokens=held,
                    dropped=dropped, markets=len(buf.meta) if hasattr(buf, "meta") else None,
                )

            await asyncio.sleep(0.25)

        for shard in shards:
            shard["task"].cancel()
    await asyncio.to_thread(buf.flush)
    if ev_buf is not None:
        await asyncio.to_thread(ev_buf.flush)
    log.info(
        f"done: {buf.written} trades"
        + (f", {ev_buf.written} events" if ev_buf is not None else "")
        + f" after {time.time() - started:.0f}s"
    )
    return 0


def probe(args: argparse.Namespace) -> int:
    now = time.time()
    # A probe is a one-shot full walk: it must not advance or consume the
    # recorder's cursor, or the next recording cycle would skip a page range.
    markets = RewardUniverse(GammaClient(), args.min_rate, args.max_markets,
                             args.max_pages).discover(now, resume=False)
    log.info(f"probe: {len(markets)} markets with rewardsDailyRate >= "
             f"${args.min_rate}/day")
    for m in markets[:10]:
        log.info(f"  ${m['reward_rate']:>8.2f}/day  {m['slug']}")
    total = sum(m["reward_rate"] for m in markets)
    log.info(f"total recorded reward rate: ${total:.0f}/day across {len(markets)} markets")
    if markets:
        log.info(f"subscribing {2 * len(markets)} tokens")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Trades-only tape for reward pools")
    ap.add_argument("--duration", type=int, default=3600,
                    help="seconds to run; <=0 records until SIGINT/SIGTERM (continuous mode)")
    ap.add_argument("--flush", type=float, default=60.0)
    ap.add_argument("--rediscover", type=float, default=300.0)
    ap.add_argument("--min-rate", type=float, default=15.0,
                    help="rewardsDailyRate floor; the old collector cut on >15")
    ap.add_argument("--max-markets", type=int, default=250)
    ap.add_argument("--max-pages", type=int, default=60,
                    help="keyset pages per rediscovery cycle; the walk resumes at the "
                         "saved cursor on the next cycle")
    ap.add_argument("--cursor", type=Path, default=CURSOR_PATH,
                    help="persisted discovery cursor so a re-run does not re-scan")
    ap.add_argument("--no-cursor", action="store_true",
                    help="walk from the first page every cycle (ignores --cursor)")
    ap.add_argument("--tokens-per-shard", type=int, default=60,
                    help="one WS connection cannot hold the universe; 336 tokens "
                         "silently fall back to REST and deliver no trades")
    ap.add_argument("--max-shards", type=int, default=10)
    ap.add_argument("--shard-stagger", type=float, default=1.0,
                    help="seconds between connections; the venue resets bursts")
    ap.add_argument("--poll-interval", type=float, default=2.0)
    ap.add_argument("--with-events", dest="with_events", action="store_true", default=True,
                    help="also record raw L2 book/price_change/best_bid_ask events to "
                         "data/tape/clob_events (on by default: the fill and markout fits need them)")
    ap.add_argument("--no-events", dest="with_events", action="store_false",
                    help="trades only")
    ap.add_argument("--probe", action="store_true", help="discovery only, then exit")
    a = ap.parse_args()
    if a.max_shards < 1 or a.tokens_per_shard < 1:
        ap.error("--max-shards and --tokens-per-shard must be >= 1")
    if a.probe:
        return probe(a)
    log.info(f"reward tape: duration={a.duration}s flush={a.flush}s "
             f"rediscover={a.rediscover}s min_rate=${a.min_rate}/day "
             f"max_markets={a.max_markets} pages/cycle={a.max_pages} "
             f"cursor={'-' if a.no_cursor else a.cursor} out={TAPE}")
    return asyncio.run(run(a))


if __name__ == "__main__":
    raise SystemExit(main())
