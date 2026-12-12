"""Measured reward universe snapshot + steady-state scan policy helpers.

``--scan`` runs the production reward scan (``find_optimal_lp_markets``)
with ``limit_output=None`` and writes per-market measurements to
``data/derived/reward_market_measurements.json``. The capital-curve sweep
(KKT waterfill measurements) was retired with the waterfill solver; the
dynamic near-set/scan-interval helpers below remain for steady state and
fall back to their funded-count floor on a stale curve artifact.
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

    ``None`` only when no usable curve exists (missing or empty): the
    caller keeps its own policy rather than reading a guessed zero off a
    stale file. Age warns past 7 days but never refuses.
    """
    if not curve_path.exists():
        return None
    from polymarketbot.strategy.reward.artifact_freshness import warn_if_stale

    warn_if_stale(curve_path, "capital curve")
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
    parser.add_argument("--bankroll", type=float, default=3000.0)
    args = parser.parse_args(argv)
    if args.scan:
        scan_universe(args.bankroll)
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
