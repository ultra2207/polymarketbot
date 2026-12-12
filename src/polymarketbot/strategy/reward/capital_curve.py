"""Measured reward universe -> KKT capital curve, persisted for steady state.

Two jobs, kept separate because one is network I/O and the other is compute:

1. ``--scan`` runs the production reward scan (``find_optimal_lp_markets``)
   with ``limit_output=None`` so every measured paying market is returned, and
   writes the per-market measurements to
   ``data/derived/reward_market_measurements.json``.  The scan is the only
   place the competing score, real mid, touch spread and measured fill side
   come from; the KKT never invents them.

2. ``--curve`` feeds those measured markets to the production KKT
   (``parse_candidates`` + ``solve_water_filling``) across a log-spaced capital
   sweep from ``--from`` (default $40) to ``--to`` (default $100M), recording
   the funded count, water level, gross/net annual return and the best markets
   at every level.  Each level is appended to
   ``data/derived/kkt_capital_curve.jsonl`` before the next solve, so a killed
   run resumes by skipping the levels already written.  The final aggregate is
   ``data/derived/kkt_capital_curve.json``.

The sweep is the reference the steady state reads instead of a hand-set scan
size: ``dynamic_scan_size`` interpolates the measured funded count (plus the
near-set margin) at the current capital.  A scan whose candidate set is smaller
than that would be truncating the optimum; larger only spends API budget.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.allocator_candidates import parse_candidates
from polymarketbot.strategy.reward.waterfill import (
    _marginal_at_lot,
    solve_water_filling,
)

log = get_logger(__name__)

SCAN_OUT = Path("data/derived/reward_market_measurements.json")
CURVE_JSONL = Path("data/derived/kkt_capital_curve.jsonl")
CURVE_OUT = Path("data/derived/kkt_capital_curve.json")


def log_spaced(lo: float, hi: float, points: int) -> list[float]:
    """``points`` levels from ``lo`` to ``hi`` inclusive, geometric spacing.

    Geometric, not linear: the interesting structure (a handful of markets at
    $40, thousands at $100M) lives on a multiplicative scale, so a linear grid
    would spend almost every point above $1M.
    """
    if points < 2:
        return [float(lo)]
    ratio = (float(hi) / float(lo)) ** (1.0 / (points - 1))
    return [float(lo) * ratio**index for index in range(points)]


def scan_universe(bankroll_usd: float, out: Path = SCAN_OUT) -> dict[str, Any]:
    """Run the production scan and persist every measured candidate."""
    from polymarketbot.strategy.reward.scanner import find_optimal_lp_markets

    started = time.time()
    log.info(
        f"[CAPITAL CURVE] scanning the paying universe at ${bankroll_usd:,.0f} "
        "bankroll (universe fetch is disk-cached for 1h; a stale census refetches "
        "under the scanner's 600s budget)"
    )
    # Cold tier by construction: books are audited live at scan time and the
    # fill side comes from the static measured fill table (hydrate), never
    # from the per-market /v2/trades pass. That pass is the hot tier the
    # steady-state scanner spends only on its near set; letting it overwrite
    # the fill yield for an arbitrary prefix here would mix the two tiers
    # inside the curve's inputs.
    candidates = find_optimal_lp_markets(
        bankroll_usd=float(bankroll_usd),
        limit_output=None,
        exclude_catalysts=False,
        max_dust_mid_shift_ratio=1.0,
        use_live_microstructure=False,
    )
    payload = {
        "fetched_at": time.time(),
        "bankroll_usd": float(bankroll_usd),
        "count": len(candidates),
        "candidates": candidates,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    # Atomic publish: the measurements file only ever holds a COMPLETE scan
    # (daemon writes full artifacts only; a kill mid-write leaves the
    # previous complete scan in place for the curve sweep to read).
    _tmp = out.with_name(f".{out.name}.tmp")
    _tmp.write_text(json.dumps(payload, default=str))
    _tmp.replace(out)
    log.info(
        f"[CAPITAL CURVE] wrote {len(candidates)} measured candidates -> {out} "
        f"in {time.time() - started:.1f}s"
    )
    return payload


def load_measurements(path: Path = SCAN_OUT) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(
            f"{path} does not exist; run --scan first so the curve is built on "
            "measured books rather than census assumptions"
        )
    return json.loads(path.read_text())


def _read_done(path: Path) -> set[float]:
    done: set[float] = set()
    if not path.exists():
        return done
    for line in path.read_text(errors="ignore").splitlines():
        try:
            done.add(round(float(json.loads(line)["capital"]), 6))
        except (ValueError, KeyError, TypeError):
            continue
    return done


def _best_markets(allocations: list[Any], limit: int = 5) -> list[dict[str, Any]]:
    ranked = sorted(
        allocations,
        key=lambda a: float(a.expected_total_yield_usd_per_day),
        reverse=True,
    )
    return [
        {
            "condition_id": a.condition_id,
            "question": (a.question or "")[:120],
            "allocated": float(a.allocated_capital),
            "gross_day": float(a.daily_reward_payout),
            "net_day": float(a.expected_total_yield_usd_per_day),
            "mid": float(a.mid_price),
            "competing": float(a.competing_depth),
            "pool": float(a.daily_pool),
        }
        for a in ranked[:limit]
    ]


def sweep(
    candidates: list[dict[str, Any]],
    levels: list[float],
    *,
    jsonl_path: Path = CURVE_JSONL,
    progress_every: int = 10,
    measurements_fetched_at: float | None = None,
) -> list[dict[str, Any]]:
    """Solve the KKT at every level, persisting each row before the next."""
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    done = _read_done(jsonl_path)
    rows: list[dict[str, Any]] = []
    started = time.time()
    # The lot/alpha/c_min screen is capital-independent except for the budget
    # filter the solver applies per level, so parse once at the largest level:
    # the per-level ``_viable_markets`` mask is what drops lots above a smaller
    # budget. Re-parsing 8k markets at every one of 160 levels was the bulk of
    # the sweep's cost.
    parsed_all, unmeasured = parse_candidates(
        candidates, max(levels), log_summary=False
    )
    with jsonl_path.open("a", encoding="utf-8") as handle:
        for index, capital in enumerate(levels, start=1):
            key = round(float(capital), 6)
            if key in done:
                continue
            trace: list[dict[str, Any]] = []
            result = solve_water_filling(
                parsed_all,
                float(capital),
                float(capital),
                0.0,
                trace=trace,
            )
            gross = sum(
                float(a.daily_reward_payout) for a in result.allocations
            )
            fill = sum(
                float(a.expected_fill_yield_usd_per_day) for a in result.allocations
            )
            net = sum(
                float(a.expected_total_yield_usd_per_day) for a in result.allocations
            )
            water = result.shadow_yield_floor_usd_per_usd_per_day
            near = (
                sum(1 for m in parsed_all if _marginal_at_lot(m) >= water)
                if water is not None
                else 0
            )
            row = {
                "measurements_fetched_at": measurements_fetched_at,
                "capital": round(float(capital), 6),
                "parsed": len(parsed_all),
                "unmeasured": int(unmeasured),
                "funded": result.active_markets_count,
                "allocated": float(result.total_allocated),
                "idle": round(float(capital) - float(result.total_allocated), 6),
                "water_usd_per_usd_per_day": water,
                "near": int(near),
                "gross_day": round(gross, 6),
                "fill_day": round(fill, 6),
                "net_day": round(net, 6),
                "gross_yr": round(gross * 365.0, 2),
                "net_yr": round(net * 365.0, 2),
                "gross_roi_pct_yr": round(gross * 365.0 / float(capital) * 100.0, 4)
                if capital > 0
                else 0.0,
                "net_roi_pct_yr": round(net * 365.0 / float(capital) * 100.0, 4)
                if capital > 0
                else 0.0,
                "best": _best_markets(result.allocations),
                "trace": trace,
            }
            handle.write(json.dumps(row) + "\n")
            handle.flush()
            rows.append(row)
            if index % progress_every == 0 or index == len(levels):
                log.info(
                    f"[CAPITAL CURVE] {index}/{len(levels)} "
                    f"capital=${capital:,.0f} funded={row['funded']} "
                    f"allocated=${row['allocated']:,.0f} "
                    f"net_yr=${row['net_yr']:,.0f} "
                    f"roi={row['net_roi_pct_yr']:.1f}%/yr "
                    f"elapsed={time.time() - started:.0f}s"
                )
    return rows


def aggregate(
    jsonl_path: Path = CURVE_JSONL,
    out: Path = CURVE_OUT,
    *,
    expected_points: int | None = None,
) -> dict[str, Any]:
    """Read the persisted rows back into one curve document.

    The JSONL is the sweep's sidecar (one row per level, written as it
    solves). Only a COMPLETE sweep — ``expected_points`` rows known to the
    caller — is promoted to the main curve file live readers size from;
    a partial aggregate goes to the ``.partial`` sidecar next to it and
    the previous complete curve stays in place (daemon writes full
    artifacts only). The publish itself is atomic (tmp + replace).
    """
    rows: list[dict[str, Any]] = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(errors="ignore").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    rows = [r for r in rows if isinstance(r, dict) and r.get("capital") is not None]
    rows.sort(key=lambda r: float(r["capital"]))
    document = {
        "generated_at": time.time(),
        "points": len(rows),
        "capital_min": rows[0]["capital"] if rows else None,
        "capital_max": rows[-1]["capital"] if rows else None,
        "rows": rows,
    }
    complete = expected_points is not None and len(rows) >= int(expected_points)
    target = out if complete else out.with_name(f"{out.stem}.partial{out.suffix}")
    target.parent.mkdir(parents=True, exist_ok=True)
    _tmp = target.with_name(f".{target.name}.tmp")
    _tmp.write_text(json.dumps(document, default=str))
    _tmp.replace(target)
    if complete:
        log.info(f"[CAPITAL CURVE] aggregate {len(rows)} levels -> {target}")
    else:
        log.warning(
            f"[CAPITAL CURVE] partial aggregate ({len(rows)} of "
            f"{expected_points} levels) -> {target}; previous complete "
            f"curve at {out} retained"
        )
    return document


# The curve is rebuilt by the measurement daemon on this interval; a curve
# older than twice the interval is stale and treated as absent, so the live
# path refuses to size its near set from an old measurement instead of
# pricing on it.
CURVE_REFRESH_INTERVAL_S: float = 86_400.0
CURVE_MAX_AGE_S: float = 2.0 * CURVE_REFRESH_INTERVAL_S


def dynamic_near_set(
    capital_usd: float, curve_path: Path = CURVE_OUT
) -> dict[str, Any] | None:
    """The measured near set at ``capital_usd``: size and water level.

    Uses the **next** checkpoint's row (at $75 the $100 row), so the set never
    under-covers a budget that is about to be reached. The size is the larger
    of the two measured quantities:

    * the funded count at that checkpoint inflated by the standing
      ``funded * 1.1 + 100`` floor (11% churn margin + 100-market discovery
      buffer) - the operator's sensible minimum, kept as a floor; and
    * the curve's own ``near`` count: how many markets' marginal yield at
      their lot reaches the water level at that capital. When the measured
      near count outgrows the floor, it governs.

    ``water`` is that checkpoint's shadow yield (USD per USD per day): a
    market outside the set whose cold-priced marginal yield reaches it is
    promoted into the live-measurement set by the scanner.

    ``None`` when no usable curve exists (missing, empty, or older than
    ``CURVE_MAX_AGE_S``): the caller keeps its own policy rather than reading
    a guessed zero off a stale file.
    """
    if not curve_path.exists():
        return None
    age_s = time.time() - curve_path.stat().st_mtime
    if age_s > CURVE_MAX_AGE_S:
        log.warning(
            f"[CAPITAL CURVE] {curve_path} is {age_s / 3600.0:.1f}h old "
            f"(> {CURVE_MAX_AGE_S / 3600.0:.0f}h freshness budget); treating "
            "the near set as unmeasured - run polymarketbot.tools.measurement_daemon"
        )
        return None
    document = json.loads(curve_path.read_text())
    rows = document.get("rows") or []
    if not rows:
        return None
    capital = max(0.0, float(capital_usd))
    row = next((r for r in rows if float(r["capital"]) >= capital), rows[-1])
    funded = float(row.get("funded") or 0.0)
    floor_size = int(math.ceil(funded * 1.1 + 100.0))
    near_count = int(row.get("near") or 0)
    water = row.get("water_usd_per_usd_per_day")
    return {
        "size": max(1, floor_size, near_count),
        "water_usd_per_usd_per_day": None if water is None else float(water),
        "funded": int(funded),
        "near": near_count,
        "checkpoint_capital": float(row["capital"]),
    }


def dynamic_scan_size(
    capital_usd: float, curve_path: Path = CURVE_OUT
) -> int | None:
    """The measured scan size the steady state should carry at ``capital_usd``.

    The near-set size from :func:`dynamic_near_set`; ``None`` when no usable
    curve exists.
    """
    near = dynamic_near_set(capital_usd, curve_path)
    return None if near is None else int(near["size"])


def near_refresh_s(size: int) -> float:
    """Seconds to live-refresh a near set of ``size`` markets.

    ``size`` markets x the /v2/trades pages read per market x the client
    pacing interval (``scanner.state.TRADES_PAGES`` /
    ``TRADES_MIN_INTERVAL_S``): the measured rate ceiling turns the set size
    into a duration with no hand-set constant. Cached windows cost nothing,
    so this is the all-uncached bound.
    """
    from polymarketbot.strategy.reward.scanner import state as _scanner_state

    return (
        float(size)
        * float(_scanner_state.TRADES_PAGES)
        * float(_scanner_state.TRADES_MIN_INTERVAL_S)
    )


def dynamic_scan_interval(
    capital_usd: float, curve_path: Path = CURVE_OUT
) -> float:
    """Re-scan cadence for ``capital_usd``.

    Measured twice over, floored at the near-set refresh time: twice the last
    scan pass's duration (so the next pass completes inside its own interval
    instead of overlapping), but never less than the time a full near-set
    live refresh takes at the measured /v2/trades pacing. Until a pass has
    been measured the refresh-time floor is the cadence.

    ``inf`` when neither a usable curve nor a measured pass exists: no
    derived cadence is available, and callers must not invent one.
    """
    from polymarketbot.strategy.reward.scanner import state as _scanner_state

    telemetry = getattr(_scanner_state, "GLOBAL_SCANNER_TELEMETRY", None)
    last = (
        float(getattr(telemetry, "last_scan_duration_s", 0.0) or 0.0)
        if telemetry
        else 0.0
    )
    near = dynamic_near_set(capital_usd, curve_path)
    floor_s = near_refresh_s(int(near["size"])) if near is not None else 0.0
    if last > 0.0:
        return max(floor_s, 2.0 * last)
    if floor_s > 0.0:
        return floor_s
    return float("inf")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scan", action="store_true", help="run the universe scan")
    parser.add_argument("--curve", action="store_true", help="build the capital curve")
    parser.add_argument("--bankroll", type=float, default=3000.0)
    parser.add_argument("--from", dest="lo", type=float, default=40.0)
    parser.add_argument("--to", dest="hi", type=float, default=100_000_000.0)
    parser.add_argument("--points", type=int, default=160)
    parser.add_argument("--reset", action="store_true", help="ignore prior JSONL rows")
    args = parser.parse_args(argv)

    if args.scan:
        scan_universe(args.bankroll)
    if args.curve:
        measurements = load_measurements()
        candidates = measurements.get("candidates") or []
        if not candidates:
            raise SystemExit("measurements file has no candidates; rerun --scan")
        fetched_at = measurements.get("fetched_at")
        if args.reset and CURVE_JSONL.exists():
            # Reset only across a measurements change: rows stamped with the
            # current scan are a resumable partial sweep (a killed daemon
            # job continues them), rows from an older scan are stale.
            stamped: Any = None
            try:
                first = CURVE_JSONL.read_text(errors="ignore").splitlines()[:1]
                stamped = json.loads(first[0]).get("measurements_fetched_at") if first else None
            except (OSError, ValueError, IndexError):
                stamped = None
            if stamped != fetched_at:
                CURVE_JSONL.unlink()
        levels = log_spaced(args.lo, args.hi, args.points)
        log.info(
            f"[CAPITAL CURVE] sweeping {len(levels)} levels "
            f"${args.lo:,.0f}..${args.hi:,.0f} over {len(candidates)} measured "
            f"markets (scan fetched {fetched_at})"
        )
        sweep(candidates, levels, measurements_fetched_at=fetched_at)
        aggregate(expected_points=len(levels))
    if not (args.scan or args.curve):
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
