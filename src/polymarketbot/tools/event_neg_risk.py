"""Measure per-event neg-risk from Gamma for the reward census.

The CLOB rewards payload publishes no neg-risk flag, but Gamma's
``GET /events/{id}`` does (``negRisk``). For every distinct event among
reward-positive census rows, fetch it once and publish
``{event_id: neg_risk}`` to ``data/derived/event_neg_risk.json``
(atomically; the previous complete map stays live-readable until the
new one replaces it). Already-mapped events are never refetched, so
steady-state runs only measure newly appearing events; a failed fetch
stays unmapped and retries next run — missing is never coerced to
False.

Usage
-----
    uv run python -m polymarketbot.tools.event_neg_risk
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from polymarketbot.logs import get_logger

log = get_logger(__name__)

CENSUS_PATH = Path("data/derived/reward_universe_cache.json")
ARTIFACT_PATH = Path("data/derived/event_neg_risk.json")
GAMMA_EVENT_URL = "https://gamma-api.polymarket.com/events/{event_id}"
WORKERS = 8


def _census_event_ids(census_path: Path) -> set[str]:
    data = json.loads(census_path.read_text(encoding="utf-8"))
    rows = data.get("rows") or []
    return {
        str(r["event_id"])
        for r in rows
        if isinstance(r, dict)
        and r.get("event_id") is not None
        and (r.get("rate_per_day") or 0) > 0
    }


def _load_existing(path: Path) -> dict[str, bool]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    events = data.get("events") if isinstance(data, dict) else None
    if not isinstance(events, dict):
        return {}
    return {str(k): bool(v) for k, v in events.items()}


def _fetch_neg_risk(event_id: str) -> tuple[str, bool | None]:
    try:
        resp = requests.get(
            GAMMA_EVENT_URL.format(event_id=event_id), timeout=20
        )
        if resp.status_code == 200:
            return event_id, bool(resp.json().get("negRisk"))
    except (requests.RequestException, ValueError):
        pass
    return event_id, None


def build_map(census_path: Path, out_path: Path) -> dict:
    wanted = _census_event_ids(census_path)
    existing = _load_existing(out_path)
    missing = sorted(wanted - set(existing))
    failed = 0
    if missing:
        session = requests.Session()
        # Sequential retries ride the same pooled session; workers
        # parallelize the independent Gamma reads.
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            for event_id, neg in pool.map(_fetch_neg_risk, missing):
                if neg is None:
                    failed += 1
                else:
                    existing[event_id] = neg
        _ = session
    artifact = {
        "generated_ts": time.time(),
        "events": dict(sorted(existing.items())),
        "fetched_this_run": len(missing) - failed,
        "failed_this_run": failed,
        "wanted_events": len(wanted),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    tmp.write_text(json.dumps(artifact, indent=1), encoding="utf-8")
    os.replace(tmp, out_path)
    return artifact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--census", type=Path, default=CENSUS_PATH)
    parser.add_argument("--out", type=Path, default=ARTIFACT_PATH)
    args = parser.parse_args(argv)
    artifact = build_map(args.census, args.out)
    neg = sum(1 for v in artifact["events"].values() if v)
    log.info(
        f"event neg-risk map: {len(artifact['events'])} events "
        f"({neg} neg-risk), fetched={artifact['fetched_this_run']} "
        f"failed={artifact['failed_this_run']} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
