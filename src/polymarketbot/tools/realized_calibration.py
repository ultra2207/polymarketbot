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

import requests

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.marginal import VENUE_MIN_DAILY_PAYOUT_USD

log = get_logger(__name__)

ARTIFACT_PATH = Path("data/derived/reward_realized_calibration.json")
DEFAULT_DB = Path("data/real_money_trading.db")
EPOCHS_PER_DAY = 1440.0


def _utc_day_of(ts: float) -> str:
    return datetime.fromtimestamp(float(ts), UTC).date().isoformat()


def _live_pools(cids: set[str]) -> dict[str, float]:
    """Current live venue pools $/day for the given conditions.

    Bulk ``/rewards/markets/multi`` first (one call), then a definitive
    per-market ``/markets/{cid}`` rates read for conditions the bulk list
    does not carry. Unreadable conditions are simply absent from the
    result (missing is not zero).
    """
    pools: dict[str, float] = {}
    try:
        resp = requests.get(
            "https://clob.polymarket.com/rewards/markets/multi",
            params={"order_by": "rate_per_day", "position": "DESC", "page_size": 500},
            timeout=15,
        )
        if resp.status_code == 200:
            for row in (resp.json() or {}).get("data") or []:
                if not isinstance(row, dict):
                    continue
                cid = str(row.get("condition_id") or "")
                total = 0.0
                for camp in row.get("rewards_config") or []:
                    if isinstance(camp, dict) and camp.get("rate_per_day") is not None:
                        try:
                            total += float(camp["rate_per_day"])
                        except (TypeError, ValueError):
                            continue
                if cid and total > 0.0:
                    pools[cid] = total
    except Exception as exc:  # noqa: BLE001 - per-cid reads below still apply
        log.warning(f"realized calibration: bulk live pools fetch failed: {exc}")
    for cid in sorted(cids):
        if cid in pools:
            continue
        try:
            resp = requests.get(
                f"https://clob.polymarket.com/markets/{cid}", timeout=8
            )
        except Exception:
            continue
        if resp.status_code != 200:
            continue
        rates = ((resp.json() or {}).get("rewards") or {}).get("rates")
        if not rates:
            pools[cid] = 0.0
            continue
        total = 0.0
        for r in rates:
            if isinstance(r, dict):
                for k in ("rewards_daily_rate", "rate_per_day"):
                    if r.get(k) is not None:
                        try:
                            total += float(r[k])
                        except (TypeError, ValueError):
                            pass
                        break
        pools[cid] = total
    return pools


def _venue_finals(venue: dict[tuple[str, str], float], db_path: Path) -> None:
    """Replace recorder venue rows with the venue's final per-day earnings.

    The recorder inserts the first poll of each UTC day (``/rewards/user``
    returns intraday-growing accrual), truncating every market-day at its
    ~00:05 UTC snapshot. Completed days are re-fetched here so the fit
    measures model-vs-venue, not model-vs-first-poll. Today's incomplete
    day is dropped from the fit. Unfetchable dates keep their DB rows.
    """
    today = datetime.now(UTC).date().isoformat()
    for key in [k for k in venue if k[1] >= today]:
        del venue[key]
    dates = sorted({day for _cid, day in venue})
    if not dates:
        return
    try:
        from polymarketbot.strategy.venue.clob import (
            ClobAuthCredentials,
            LiveClobClient,
        )

        client = LiveClobClient(ClobAuthCredentials.from_env())
        if client.dry_run or not client.maker_address:
            log.warning("realized calibration: no live credentials; DB venue rows stand")
            return
    except Exception as exc:  # noqa: BLE001 - DB rows stand when unreadable
        log.warning(f"realized calibration: venue finals unavailable ({exc}); DB rows stand")
        return
    for day in dates:
        try:
            data = client.get_daily_rewards(day)
        except Exception as exc:  # noqa: BLE001 - per-date fallback below
            log.warning(f"realized calibration: finals fetch failed for {day}: {exc}")
            continue
        if not isinstance(data, dict) or data.get("source") != "clob_api":
            continue
        fetched: dict[str, float] = {}
        for row in data.get("market_breakdown") or []:
            if not isinstance(row, dict):
                continue
            cid = row.get("condition_id") or row.get("asset_address")
            usd = row.get("earned_usd", row.get("earnings_usd"))
            if cid and usd is not None:
                try:
                    fetched[str(cid)] = fetched.get(str(cid), 0.0) + float(usd)
                except (TypeError, ValueError):
                    continue
        for key in [k for k in venue if k[1] == day]:
            del venue[key]
        for cid, usd in fetched.items():
            if usd > 0.0:
                venue[(cid, day)] = usd
        # Backfill the DB rows with the finals (max semantics, matching the
        # recorder fix): the epoch-inputs builder derives venue share from
        # these rows, and first-poll-truncated historical rows would zero
        # every share until new correct rows accumulate.
        try:
            with sqlite3.connect(str(db_path), timeout=10) as backfill:
                backfill.executemany(
                    "INSERT INTO reward_payouts (date, condition_id, usd, source, observed_ts) "
                    "VALUES (?, ?, ?, 'clob_api', ?) "
                    "ON CONFLICT(date, condition_id, source) DO UPDATE SET "
                    "usd = excluded.usd, observed_ts = excluded.observed_ts "
                    "WHERE excluded.usd > reward_payouts.usd",
                    [
                        (day, cid, usd, time.time())
                        for cid, usd in fetched.items()
                        if usd > 0.0
                    ],
                )
                backfill.commit()
        except Exception as exc:  # noqa: BLE001 - fit already used the finals
            log.warning(f"realized calibration: DB backfill failed for {day}: {exc}")
        log.info(
            f"realized calibration: {day} venue finals refetched "
            f"({len(fetched)} market(s), ${sum(fetched.values()):.4f})"
        )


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
        epoch_rows: list[tuple] = []
        if "reward_epochs" in tables:
            epoch_rows = conn.execute(
                "SELECT condition_id, timestamp, projected_daily_usd, pool_share_pct"
                " FROM reward_epochs ORDER BY condition_id, timestamp"
            ).fetchall()
    finally:
        conn.close()
    # Venue side repriced from the venue's own per-day earnings: the DB rows
    # are recorder first-polls of an intraday-growing accrual (INSERT OR
    # IGNORE kept the ~00:05 UTC near-zero snapshot), so a ratio fitted on
    # them reads ~0.29 (measured 2026-12-13) regardless of model quality.
    # /rewards/user?date=<day> returns the final per-market earnings for
    # completed days; today's incomplete day is excluded from the fit.
    _venue_finals(venue, db_path)
    # Modelled revenue repriced on LIVE pools: the stored projections were
    # struck on scan-time pools that rot when campaigns end (measured
    # 2026-12-13: Emir modelled $38/day on a $43/day stale pool the venue
    # had zeroed; a ratio fitted on those projections absorbs the pool
    # fiction and then double-discounts once pools are live-verified).
    # Integrates each epoch's recorded share over its actual spacing.
    live_pools = (
        _live_pools({str(r[0]) for r in epoch_rows if r[0]}) if epoch_rows else {}
    )
    use_live = bool(live_pools)
    if not use_live and epoch_rows:
        log.warning(
            "realized calibration: live pools unreadable; falling back to "
            "stored epoch projections (stale-pool basis)"
        )
    prev_ts: dict[str, float] = {}
    for cid, ts, projected, share_pct in epoch_rows:
        if not cid or ts is None:
            continue
        cid_s = str(cid)
        ts_f = float(ts)
        if use_live:
            pool = live_pools.get(cid_s)
            if pool is None or share_pct is None:
                continue
            dt = 300.0
            if cid_s in prev_ts:
                dt = min(max(ts_f - prev_ts[cid_s], 0.0), 1800.0)
            prev_ts[cid_s] = ts_f
            modelled[(cid_s, _utc_day_of(ts_f))] += (
                pool * (float(share_pct) / 100.0) * dt / 86400.0
            )
        elif projected:
            modelled[(cid_s, _utc_day_of(ts_f))] += float(projected) / EPOCHS_PER_DAY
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
