"""Measure realized-vs-modelled reward revenue from the live DBs.

For every (market, UTC day) with both a venue-settled payout
(``reward_payouts``, real CLOB source only — simulated rows never price
live pools) and modelled epoch rows (``reward_epochs``), the ratio
``venue_usd / modelled_usd`` is measured, where modelled integrates the
epoch projections (``projected_daily_usd`` per 60 s epoch, 1,440/day).
Per-market ratios are published where matched days exist, plus one
global ratio over all matched days. The allocator scales published
``rate_per_day`` pools by these measured ratios
(:mod:`polymarketbot.strategy.reward.realized_calibration`), so MILP
prices revenue the venue epoch actually pays.

Publishes one complete artifact atomically (sidecar tmp + replace on
the main path); a DB with no matched history publishes null ratios,
which loaders read as uncalibrated — never as a zero pool.

Usage
-----
    uv run python -m polymarketbot.tools.realized_calibration
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from collections import defaultdict
from datetime import UTC, date, datetime
from pathlib import Path

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.marginal import VENUE_MIN_DAILY_PAYOUT_USD

log = get_logger(__name__)

ARTIFACT_PATH = Path("data/derived/reward_realized_calibration.json")
DEFAULT_DB = Path("data/real_money_trading.db")
EPOCHS_PER_DAY = 1440.0


def _utc_day_of(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), UTC).date().isoformat()


def build_calibration(db_path: Path) -> dict:
    """Matched-day venue/modelled ratios from one live-trading DB."""
    venue: dict[tuple[str, str], float] = defaultdict(float)
    modelled: dict[tuple[str, str], float] = defaultdict(float)
    if not db_path.exists():
        log.warning(f"realized calibration: DB {db_path} missing; null ratios")
        return _artifact(venue, modelled)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "reward_payouts" in tables:
            for cid, day, usd in conn.execute(
                "SELECT condition_id, date, COALESCE(SUM(usd), 0.0)"
                " FROM reward_payouts"
                " WHERE source NOT LIKE '%simul%'"
                " GROUP BY condition_id, date"
            ):
                if cid and day and usd and float(usd) > 0.0:
                    venue[(str(cid), str(day))] += float(usd)
        if "reward_epochs" in tables:
            for cid, ts, projected in conn.execute(
                "SELECT condition_id, timestamp, projected_daily_usd"
                " FROM reward_epochs WHERE projected_daily_usd > 0"
            ):
                if cid and ts is not None and projected:
                    modelled[(str(cid), _utc_day_of(float(ts)))] += (
                        float(projected) / EPOCHS_PER_DAY
                    )
    finally:
        conn.close()
    return _artifact(venue, modelled)


def _artifact(
    venue: dict[tuple[str, str], float],
    modelled: dict[tuple[str, str], float],
) -> dict:
    per_cid_venue: dict[str, float] = defaultdict(float)
    per_cid_modelled: dict[str, float] = defaultdict(float)
    per_cid_days: dict[str, int] = defaultdict(int)
    total_venue = 0.0
    total_modelled = 0.0
    matched_days = 0
    for key in sorted(set(venue) & set(modelled)):
        v, m = venue[key], modelled[key]
        if v <= 0.0 or m <= 0.0:
            continue
        cid = key[0]
        per_cid_venue[cid] += v
        per_cid_modelled[cid] += m
        per_cid_days[cid] += 1
        total_venue += v
        total_modelled += m
        matched_days += 1
    global_ratio = (
        total_venue / total_modelled if total_modelled > 0.0 else None
    )
    # A per-market ratio is published only with material support: at
    # least one venue payout-floor unit ($1) of matched modelled mass.
    # Below that the ratio is a near-zero-denominator artifact — Le Pen
    # published 4.09 on ~$0.0004 modelled (2026-12-13), pricing its
    # $6/day pool as $24.6/day and dominating the solve with a phantom.
    # Unpublished cids price at the global ratio in the loader.
    # Published ratios still shrink toward the global ratio by measured
    # modelled mass: prior mass = the median published cid's modelled
    # total (a measured quantity, not a constant), so thin-but-published
    # markets sit near global while proven payers keep their own ratio.
    published = {
        cid: mass
        for cid, mass in per_cid_modelled.items()
        if mass >= VENUE_MIN_DAILY_PAYOUT_USD
    }
    per_cid_ratio: dict[str, float] = {}
    if global_ratio is not None and published:
        masses = sorted(published.values())
        prior_mass = float(masses[len(masses) // 2])
        per_cid_ratio = {
            cid: (per_cid_venue[cid] + global_ratio * prior_mass)
            / (published[cid] + prior_mass)
            for cid in sorted(published)
        }
    return {
        "generated_ts": time.time(),
        "global_ratio": global_ratio,
        "per_cid_ratio": per_cid_ratio,
        "per_cid_matched_days": dict(sorted(per_cid_days.items())),
        "per_cid_modelled_usd": dict(sorted(per_cid_modelled.items())),
        "matched_days": matched_days,
        "venue_total_usd": total_venue,
        "modelled_total_usd": total_modelled,
        "thin_cid_count": len(per_cid_modelled) - len(published),
    }


def publish(artifact: dict, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp")
    tmp.write_text(json.dumps(artifact, indent=1), encoding="utf-8")
    os.replace(tmp, out_path)
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--out", type=Path, default=ARTIFACT_PATH)
    args = parser.parse_args(argv)
    artifact = build_calibration(args.db)
    publish(artifact, args.out)
    log.info(
        f"realized calibration: global_ratio={artifact['global_ratio']} "
        f"per_cid={len(artifact['per_cid_ratio'])} "
        f"matched_days={artifact['matched_days']} "
        f"venue=${artifact['venue_total_usd']:.4f} "
        f"modelled=${artifact['modelled_total_usd']:.4f} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
