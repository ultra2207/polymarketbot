"""Pinned-basket functionality harness (paper side).

Companion to ``polymarketbot.paper.main``, which mimics the live trader.
This module exists to exercise functionality the live-mimicking run cannot
reach on demand — there is no unit-test suite by design; the basket run IS
the test. It pins a fixed basket (the ten most volatile reward markets from
the local tape ranking plus the current BTC up/down 5m/15m/1h windows) with
test-only behaviors enabled, and asserts nothing: the evidence is in
``data/paper_engine.db`` (``fills`` / ``deskew_events``) and the per-module
logs, read after the run.

Scenarios exercised every run:

* **Deskew A/B** — ``--test-max-cross-spread 0.0`` on every uncapped slot
  forces each DIRECT_CROSS SELL decision through the pre-flight spread
  defer (no measured flight paid) and arms the refusal cooldown; deferral
  rows in ``deskew_events`` must be spaced by the re-attempt interval, not
  per-tick.
* **Deskew C** — the BTC 1h slot carries a $120 capital cap; the basket
  builder marks its engine with the test hook that simulates the
  marked-unfunded outcome once it holds inventory, and the slot must
  force-flatten (cross executed) instead of idling.
* **Front-of-queue fills** — ``--assume-queue-front`` makes paper fills
  land on the first at-level print so the scenarios trigger within
  minutes. Test-only; the live queue model is unchanged.
* **Taker-delay protocol hold** — BTC pins are ``itode`` markets whose
  payload publishes no duration; crosses must pay the documented 250ms
  protocol hold instead of refusing.

Run: ``uv run python -m polymarketbot.paper.basket``
(``--duration``/``--capital``/``--db``/``--interval`` override the defaults;
the run always starts from a fresh paper venue.)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

from polymarketbot.logs import get_logger
from polymarketbot.paper.main import main as paper_main

log = get_logger(__name__)

#: Ten most volatile liquid reward markets by YES-leg price stddev over the
#: captured Dec 2026 tape (see measurement history; tokens are re-read from
#: the universe cache at launch so they cannot go stale in this file).
TOP10 = [
    "0x857398c4502bc725fef7efb3cd503a30d3e18e486ab8173fdf505a76cf83b168",
    "0x68270a02c6e45e29f2417f7b30bba029d04eac33f316d5f74de337cb924de73d",
    "0x59b9450bf0f4c029c4992f4ade12f5b2484264ba9ec9cd2407c63b04ced05106",
    "0x506a2f7a1aae43e74f04d412afdc5982f669c7274c26463da72c23b28b2a6004",
    "0x4a5969c9ea3edaca58bce54c2d2bda9208802ce4672dd71bdab22a46b66753c3",
    "0x02d63d997997d948db04c1b10b458e09dd000a00000000000000000000000400",
    "0xc4b07998e8f9bf6b95f079d6dc0529f3c6f59698d4e168817ad5f99304de6c57",
    "0xe4f4b614a6c2b4ecd8eb700d19c0e6533d3fbd1bc28193b2255394ef74006e6f",
    "0x02d63d997997d948db04c1b10b458e09dd000a00000000000000000000000300",
    "0x00b35fec4622837e5ba5d158aea098cfeaeffb534a7f4a2365e54d903be6ec36",
]

UNIVERSE_CACHE = Path("data/derived/reward_universe_cache.json")

#: Deskew fix-C scenario: the BTC 1h slot's capital cap (see module docstring).
C_PIN_CAP_USD = 120


def _reward_pins() -> list[str]:
    uni = json.loads(UNIVERSE_CACHE.read_text(encoding="utf-8"))
    by_cond = {str(r["condition_id"]).lower(): r for r in uni.get("rows") or []}
    pins: list[str] = []
    for cid in TOP10:
        row = by_cond.get(cid.lower())
        if row is None:
            log.warning(f"basket pin missing from universe cache: {cid}")
            continue
        toks = {
            str(t.get("outcome")).lower(): str(t.get("token_id"))
            for t in row.get("tokens") or []
        }
        yes, no = toks.get("yes"), toks.get("no")
        if not (yes and no):
            log.warning(f"basket pin {cid[:12]} has no YES/NO tokens in cache")
            continue
        pins.append(f"{cid}:{yes}:{no}")
        log.info(f"pin reward: {cid[:14]} {str(row.get('question', ''))[:60]}")
    return pins


def _btc_pins() -> list[str]:
    pins: list[str] = []
    now = int(time.time())
    for label, span in (("5m", 300), ("15m", 900), ("1h", 3600)):
        # Pin the CURRENT window (already trading); the next window has no
        # tape until it starts and produced zero-fill runs. Near expiry
        # (<180s left) take the next window so the slot trades most of the run.
        start = (now // span) * span
        if start + span - now < 180:
            start += span
        slug = f"btc-updown-{label}-{start}"
        market = None
        for attempt in range(3):
            try:
                resp = requests.get(
                    "https://gamma-api.polymarket.com/events",
                    params={"slug": slug},
                    timeout=15,
                )
                resp.raise_for_status()
                events = resp.json()
                market = (events[0].get("markets") or [None])[0] if events else None
                break
            except Exception as exc:  # noqa: BLE001 - retry then skip the window
                log.warning(f"BTC {label} fetch attempt {attempt} failed: {exc}")
                time.sleep(2)
        if not market:
            log.warning(f"no BTC {label} window for {slug}")
            continue
        toks = market.get("clobTokenIds")
        if isinstance(toks, str):
            toks = json.loads(toks)
        cid = market.get("conditionId")
        if label == "1h":
            pins.append(f"{cid}:{toks[0]}:{toks[1]}:{C_PIN_CAP_USD}")
            log.info(
                f"pin btc C-scenario (capped ${C_PIN_CAP_USD}): {label} "
                f"{cid[:14]} end {market.get('endDate')}"
            )
        else:
            pins.append(f"{cid}:{toks[0]}:{toks[1]}")
            log.info(f"pin btc: {label} {cid[:14]} end {market.get('endDate')}")
    return pins


def build_argv(capital: float, duration: float, interval: float, db: str) -> list[str]:
    pins = _reward_pins() + _btc_pins()
    log.info(f"basket: {len(pins)} pins total")
    argv = [
        "--capital",
        str(capital),
        "--duration",
        str(duration),
        "--interval",
        str(interval),
        "--fresh",
        "--db",
        db,
        "--spread-offset",
        "0.5",
        "--assume-queue-front",
        # Deskew fixes A/B scenario (see module docstring).
        "--test-max-cross-spread",
        "0.0",
    ]
    for pin in pins:
        argv += ["--pin", pin]
    return argv


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capital", type=float, default=10000.0)
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--db", default="data/paper_engine.db")
    args = parser.parse_args(argv)
    return int(paper_main(build_argv(args.capital, args.duration, args.interval, args.db)))


if __name__ == "__main__":
    raise SystemExit(main())
