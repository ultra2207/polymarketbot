"""Measured fill economics for the reward EV: fills/day and routed loss/fill.

Why this module exists
----------------------
The quote EV used to be priced from a 400-second placement trial
(``spread_policy_fill_by_ticks.json``): ``p_fill`` within the trial scaled to a
day, and a markout measured 400 s after the fill. That trial length is a fitter
default, not a market property, and the EV then had to divide the day back down
into a holding time (``400 / p_fill``), which nothing measured per market.

This module reads the two artifacts that *are* long-window measurements:

* ``market_fill_intensity.json`` - per-market posterior fills/day (pooled
  negative-binomial fit over every market-day, updated with the market's own
  counts) including its 95 % predictive upper bound.
* ``ctf_maker_markout.json`` - the measured adverse drift per (quote distance,
  hold horizon), with print-replay cells out to 24 h.

The hold horizon is the time left until the venue's payout reset (00:00 UTC),
because a filled leg is carried until it is flattened or the day rolls. Expected
fills over that actual hold window scale the daily rate by the measured
hour-of-week profile (``hour_dow_profile.json``, UTC, mean 1) integrated over
the window; with no measured profile the uniform profile (exposure 1.0) is
used and the basis says so.

The per-fill loss is the *routed* de-skew cost, not a bare markout:

* ``maker_pair``  - rest the completing leg: measured drift + half-spread - rebate
* ``taker_pair``  - cross both legs: (mid-bid) + (opp ask - opp mid) + fee
* ``merge``       - measured gas per merge / shares in the batch
* ``hold_to_resolution`` - measured exit-calibration markout when the caller
  supplies ``tau_hours``; otherwise the theoretical worst case (the quote
  price per share, tagged ``hold=worstcase-bound`` in the basis). Never a
  silent ``None`` vetoing every market whose mix carries hold weight.

The route mix is the market's own fitted mix when it has matched round trips;
otherwise the measured cohort mix is used and the basis says so. Nothing here
is invented: a missing input refuses the depth with the reason.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.accrual import SECONDS_PER_DAY
from polymarketbot.strategy.reward.depth_economics import resolve_depth_economics
from polymarketbot.strategy.reward.deskew_cost import (
    PATHWAYS,
    expected_loss_per_share,
    hold_to_resolution_cost_per_share,
    load_deskew_diagnostics,
    load_pathway_artifact,
    maker_pair_cost_per_share,
    merge_cost_per_share,
    taker_pair_cost_per_share,
)
from polymarketbot.strategy.reward.exit_model.schedule import load_exit_calibration
from polymarketbot.strategy.reward.fill_measurement import seconds_to_reward_reset
from polymarketbot.strategy.reward.intensity_model import (
    ZERO_VOLUME_MIN_EXPOSURE_DAYS,
    load_market_intensity,
    rule_of_three_upper,
)
from polymarketbot.strategy.reward.measurement import (
    DEFAULT_MAKER_MARKOUT_PATH,
    load_maker_markout,
)

log = get_logger("strategy.fill_economics")

ROOT = Path(__file__).resolve().parents[4]
LOSS_24H_ARTIFACT = ROOT / "data" / "derived" / "market_fill_loss_24h.json"
HOUR_DOW_ARTIFACT = ROOT / "data" / "derived" / "hour_dow_profile.json"
TAPE_TRADES_GLOB = (ROOT / "data" / "tape" / "clob_trades").as_posix() + "/**/*.parquet"
_LIVE_WINDOW_CACHE: dict[tuple[str, int, float], Any] = {}
_LIVE_WINDOW_LOCK = threading.Lock()


@dataclass(frozen=True)
class LiveWindowFills:
    """Fillable prints counted on the live tape over one trailing 24 h window."""

    fills_per_day: float
    mean_size: float | None
    n: int
    flow: float


def live_window_fills(
    condition_id: str,
    *,
    rewards_min_size: float | None = None,
    now_ts: float | None = None,
) -> LiveWindowFills | None:
    """Count fillable prints for one market on the live tape, last 24 h.

    Same definition as ``fit_intensity_model`` as closely as the tape allows:
    size >= ``max(5, rewards_min_size)`` and the print hits a touch quote
    (SELL at/below the window median price, BUY at/above it), median taken
    over this market's prints in the window. Tape ONLY (no backfill union,
    which would double-count). Cached per (market, hour bucket, flow): one
    duckdb query per scan per market, never per tick/depth. Returns ``None``
    only when the tape itself cannot be read; a readable empty window is
    ``n=0``, which callers refuse by name - never a fabricated rate.
    """
    cid = str(condition_id or "").strip().lower()
    if not cid:
        return None
    end_s = time.time() if now_ts is None else float(now_ts)
    flow = 5.0
    if rewards_min_size is not None:
        try:
            flow = max(5.0, float(rewards_min_size))
        except (TypeError, ValueError):
            flow = 5.0
    hour_bucket = int(end_s // 3600)
    key = (cid, hour_bucket, flow)
    with _LIVE_WINDOW_LOCK:
        if key in _LIVE_WINDOW_CACHE:
            return _LIVE_WINDOW_CACHE[key]
    result: LiveWindowFills | None = None
    try:
        import duckdb

        start_s = end_s - SECONDS_PER_DAY
        start_date = datetime.fromtimestamp(start_s - 86400.0, UTC).date().isoformat()
        end_date = datetime.fromtimestamp(end_s + 86400.0, UTC).date().isoformat()
        con = duckdb.connect()
        try:
            row = con.execute(
                f"""
                WITH t AS (
                    SELECT price, size, side FROM read_parquet('{TAPE_TRADES_GLOB}')
                    WHERE condition_id = ? AND recv_ts_ns >= ? AND recv_ts_ns < ?
                      AND date >= CAST(? AS DATE) AND date <= CAST(? AS DATE)
                      AND price > 0 AND price < 1 AND size > 0
                ), med AS (SELECT median(price) AS m FROM t)
                SELECT count(*) FILTER (
                           WHERE t.size >= ? AND (
                               (upper(t.side) = 'SELL' AND t.price <= med.m)
                               OR (upper(t.side) = 'BUY' AND t.price >= med.m))
                       ) AS n,
                       avg(t.size) FILTER (
                           WHERE t.size >= ? AND (
                               (upper(t.side) = 'SELL' AND t.price <= med.m)
                               OR (upper(t.side) = 'BUY' AND t.price >= med.m))
                       ) AS mean_size
                FROM t CROSS JOIN med
                """,
                [cid, int(start_s * 1e9), int(end_s * 1e9), start_date, end_date, flow, flow],
            ).fetchone()
        finally:
            con.close()
        n = int(row[0] or 0) if row else 0
        mean_size = float(row[1]) if row and row[1] is not None else None
        result = LiveWindowFills(
            fills_per_day=float(n), mean_size=mean_size, n=n, flow=flow
        )
    except Exception as exc:  # noqa: BLE001 - unreadable tape is a refusal, not a rate
        log.warning(f"live-window tape query failed for {cid[:12]}: {exc}")
        result = None
    with _LIVE_WINDOW_LOCK:
        if len(_LIVE_WINDOW_CACHE) > 5000:
            _LIVE_WINDOW_CACHE.clear()
        _LIVE_WINDOW_CACHE[key] = result
    return result

_CENSUS_LISTING_PATH = ROOT / "data" / "derived" / "reward_market_measurements.json"
_CENSUS_LISTING_CACHE: tuple[dict[str, float], float] | None = None
_OBSERVABLE_CACHE: dict[tuple[str, int], tuple[float | None, str]] = {}
_TAPE_START_CACHE: dict[int, float | None] = {}


def _census_listing_ts(cid: str) -> float | None:
    """Listing time (``raw_market.created_at``) from the census, cached by mtime."""
    global _CENSUS_LISTING_CACHE
    try:
        mtime = _CENSUS_LISTING_PATH.stat().st_mtime
    except OSError:
        return None
    if _CENSUS_LISTING_CACHE is None or _CENSUS_LISTING_CACHE[1] != mtime:
        table: dict[str, float] = {}
        try:
            payload = json.loads(_CENSUS_LISTING_PATH.read_text(encoding="utf-8"))
            for row in payload.get("candidates") or []:
                raw = row.get("raw_market") if isinstance(row.get("raw_market"), dict) else {}
                stamp = raw.get("created_at")
                if not stamp:
                    for cfg in raw.get("rewards_config") or []:
                        if isinstance(cfg, dict) and cfg.get("start_date"):
                            stamp = cfg["start_date"]
                            break
                if not stamp:
                    continue
                try:
                    dt = datetime.fromisoformat(str(stamp))
                except ValueError:
                    continue
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                table[str(row.get("condition_id") or "").lower()] = dt.timestamp()
        except (OSError, ValueError):
            table = {}
        _CENSUS_LISTING_CACHE = (table, mtime)
    return _CENSUS_LISTING_CACHE[0].get(cid)


def live_tape_observable_days(
    condition_id: str, *, now_ts: float | None = None
) -> tuple[float | None, str]:
    """Days ``cid`` was observable on the live tape up to ``now_ts``.

    Intersection of ``[listing, now]`` with the tape's own coverage: the
    listing bound is the census ``created_at`` where available (basis
    ``census:created_at``), else the market's first print anywhere on the
    tape (basis ``tape:first_print`` - a conservative, shorter bound).
    Returns ``(None, reason)`` when neither bound nor the tape is readable.
    Cached per (market, hour bucket) like the live-window fallback.
    """
    cid = str(condition_id or "").strip().lower()
    if not cid:
        return None, "no-listing-bound"
    end_s = time.time() if now_ts is None else float(now_ts)
    hour_bucket = int(end_s // 3600)
    key = (cid, hour_bucket)
    with _LIVE_WINDOW_LOCK:
        if key in _OBSERVABLE_CACHE:
            return _OBSERVABLE_CACHE[key]
    result: tuple[float | None, str] = (None, "tape-unavailable")
    try:
        import duckdb

        with _LIVE_WINDOW_LOCK:
            tape_start = _TAPE_START_CACHE.get(hour_bucket, False)
        con = duckdb.connect()
        try:
            if tape_start is False:
                row = con.execute(
                    f"SELECT min(recv_ts_ns) FROM read_parquet('{TAPE_TRADES_GLOB}')"
                ).fetchone()
                tape_start = float(row[0]) / 1e9 if row and row[0] else None
                with _LIVE_WINDOW_LOCK:
                    _TAPE_START_CACHE[hour_bucket] = tape_start
            first_row = con.execute(
                f"SELECT min(recv_ts_ns) FROM read_parquet('{TAPE_TRADES_GLOB}') "
                "WHERE condition_id = ?",
                [cid],
            ).fetchone()
        finally:
            con.close()
        listing = _census_listing_ts(cid)
        basis = "census:created_at"
        if listing is None and first_row and first_row[0]:
            listing = float(first_row[0]) / 1e9
            basis = "tape:first_print"
        if listing is None:
            result = (None, "no-listing-bound")
        elif tape_start is None:
            result = (None, "tape-unavailable")
        else:
            start = max(listing, float(tape_start))
            result = (max(0.0, (end_s - start) / SECONDS_PER_DAY), basis)
    except Exception as exc:  # noqa: BLE001 - unreadable tape is not evidence
        log.warning(f"live-tape observable query failed for {cid[:12]}: {exc}")
        result = (None, "tape-unavailable")
    with _LIVE_WINDOW_LOCK:
        if len(_OBSERVABLE_CACHE) > 5000:
            _OBSERVABLE_CACHE.clear()
        _OBSERVABLE_CACHE[key] = result
    return result

_LOCK = threading.Lock()
_LOSS_24H: dict[str, dict[str, Any]] | None = None
_LOSS_24H_MTIME: float | None = None

#: Uniform hour-of-week profile (mean 1.0): the graceful fallback used only
#: when the measured profile artifact is missing or unusable. It is the
#: honest "no seasonality measured" prior, never a fabricated pattern.
_UNIFORM_PROFILE: tuple[tuple[float, ...], ...] = tuple(
    tuple(1.0 for _ in range(24)) for _ in range(7)
)
_PROFILE_CACHE: tuple[tuple[tuple[float, ...], ...], str] | None = None
_PROFILE_CACHE_MTIME: float | None = None
_PROFILE_WARNED_MTIME: float | None = None


def _valid_profile(raw: Any) -> tuple[tuple[float, ...], ...] | None:
    """A validated 7x24 (Monday=0, UTC hour) profile renormalised to mean 1."""
    if not isinstance(raw, list) or len(raw) != 7:
        return None
    rows: list[tuple[float, ...]] = []
    total = 0.0
    for row in raw:
        if not isinstance(row, list) or len(row) != 24:
            return None
        vals: list[float] = []
        for value in row:
            try:
                cell = float(value)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(cell) or cell < 0.0:
                return None
            vals.append(cell)
            total += cell
        rows.append(tuple(vals))
    mean = total / (7.0 * 24.0)
    if mean <= 0.0:
        return None
    if abs(mean - 1.0) > 1e-9:
        rows = [tuple(v / mean for v in row) for row in rows]
    return tuple(rows)


def _warn_profile_once(mtime: float | None, reason: str) -> None:
    global _PROFILE_WARNED_MTIME
    if _PROFILE_WARNED_MTIME != mtime:
        _PROFILE_WARNED_MTIME = mtime
        log.warning(
            "hour_of_week profile %s; fills priced with the uniform profile",
            reason,
        )


def load_hour_dow_profile() -> tuple[tuple[tuple[float, ...], ...], str]:
    """The measured 7x24 UTC hour-of-week fill profile, else uniform.

    Cached by file mtime like the other artifacts. A missing or malformed
    ``hour_dow_profile.json`` returns the uniform profile (exposure 1.0
    everywhere) and warns once per file state; a non-uniform profile is
    never fabricated trader-side.
    """
    global _PROFILE_CACHE, _PROFILE_CACHE_MTIME
    try:
        mtime = HOUR_DOW_ARTIFACT.stat().st_mtime
    except OSError:
        _warn_profile_once(None, "artifact missing")
        return _UNIFORM_PROFILE, "uniform-fallback"
    with _LOCK:
        if _PROFILE_CACHE is not None and _PROFILE_CACHE_MTIME == mtime:
            return _PROFILE_CACHE
    profile: tuple[tuple[float, ...], ...] | None = None
    basis = "uniform-fallback"
    try:
        payload = json.loads(HOUR_DOW_ARTIFACT.read_text(encoding="utf-8"))
        profile = _valid_profile(payload.get("profile"))
        if profile is not None:
            raw_basis = str(payload.get("basis") or "").strip()
            basis = raw_basis or "hour_dow_profile"
    except (OSError, ValueError):
        profile = None
    if profile is None:
        _warn_profile_once(mtime, "artifact unusable")
        profile = _UNIFORM_PROFILE
        basis = "uniform-fallback"
    with _LOCK:
        _PROFILE_CACHE = (profile, basis)
        _PROFILE_CACHE_MTIME = mtime
    return profile, basis


def _local_exposure_fraction(
    profile: tuple[tuple[float, ...], ...], start_ts: float, end_ts: float
) -> float:
    """Integral of ``profile`` over [start, end) UTC / window hours."""
    start = float(start_ts)
    end = float(end_ts)
    window_h = (end - start) / 3600.0
    if window_h <= 0.0:
        return 1.0
    total = 0.0
    t = start
    while t < end:
        stamp = datetime.fromtimestamp(t, tz=UTC)
        seg_end = min(end, (math.floor(t / 3600.0) + 1) * 3600.0)
        total += profile[stamp.weekday()][stamp.hour] * ((seg_end - t) / 3600.0)
        t = seg_end
    return total / window_h


def window_exposure_fraction(start_ts: float, end_ts: float) -> float:
    """Seasonal exposure of [start, end) under the measured hour-of-week profile.

    Delegates to ``intensity_model.exposure_fraction`` when the fitter's
    helper is present (the shared contract) and falls back to the identical
    local integral otherwise, so the trader never waits on the fitter.
    Uniform profile => 1.0.
    """
    profile, _ = load_hour_dow_profile()
    try:
        from polymarketbot.strategy.reward.intensity_model import (
            exposure_fraction as _shared_exposure,
        )
    except ImportError:
        return _local_exposure_fraction(profile, start_ts, end_ts)
    return float(_shared_exposure(profile, start_ts, end_ts))


def _load_loss_24h() -> dict[str, dict[str, Any]]:
    """Per-market long-window fill/loss rows; empty when the fit has not run."""
    global _LOSS_24H, _LOSS_24H_MTIME
    try:
        mtime = LOSS_24H_ARTIFACT.stat().st_mtime
    except OSError:
        return {}
    with _LOCK:
        if _LOSS_24H is not None and _LOSS_24H_MTIME == mtime:
            return _LOSS_24H
    try:
        payload = json.loads(LOSS_24H_ARTIFACT.read_text(encoding="utf-8"))
        rows = payload.get("markets") or {}
        table = {str(k): v for k, v in rows.items() if isinstance(v, dict)}
    except (OSError, ValueError):
        table = {}
    with _LOCK:
        _LOSS_24H = table
        _LOSS_24H_MTIME = mtime
    return table


_MARKOUT = None
_MARKOUT_MTIME: float | None = None


def _maker_markout():
    """The measured markout table, cached by file mtime (it is read per depth)."""
    global _MARKOUT, _MARKOUT_MTIME
    try:
        mtime = DEFAULT_MAKER_MARKOUT_PATH.stat().st_mtime
    except OSError:
        return None
    with _LOCK:
        if _MARKOUT is not None and _MARKOUT_MTIME == mtime:
            return _MARKOUT
    table = load_maker_markout()
    with _LOCK:
        _MARKOUT = table
        _MARKOUT_MTIME = mtime
    return table


def _finite_positive(value: Any) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0.0
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class FillEconomics:
    """One market's measured fills/day and routed per-fill loss at one depth."""

    condition_id: str
    fills_per_day: float
    fills_per_day_risk: float
    hold_horizon_s: float
    loss_per_share: float
    routes: Mapping[str, float]
    basis: str
    adverse_drift_usd: float
    #: Measured hour-of-week exposure of the hold window [window_start_ts,
    #: window_start_ts + hold_horizon_s): 1.0 under a uniform profile.
    exposure_fraction: float = 1.0
    window_start_ts: float | None = None
    refusal: str | None = None
    mean_fill_size: float | None = None

    @property
    def measured(self) -> bool:
        return self.refusal is None and math.isfinite(self.loss_per_share)

    def _exposure_over(self, seconds: float, start_ts: float | None) -> float:
        start = (
            float(start_ts)
            if start_ts is not None
            else self.window_start_ts
        )
        if start is None or seconds <= 0.0:
            return 1.0
        return window_exposure_fraction(start, start + seconds)

    def fills_over(
        self, seconds: float, start_ts: float | None = None
    ) -> float:
        """Expected fills in ``seconds`` at the measured daily rate (mean).

        Seasonally scaled: ``fills_day * (window_h/24) * exposure`` where the
        exposure integrates the measured hour-of-week profile over the actual
        window (default: from this row's resolve time). Uniform => unscaled.
        """
        secs = max(0.0, float(seconds))
        return (
            max(0.0, self.fills_per_day)
            * secs
            / SECONDS_PER_DAY
            * self._exposure_over(secs, start_ts)
        )

    def fills_over_risk(
        self, seconds: float, start_ts: float | None = None
    ) -> float:
        """Upper-bound expected fills in ``seconds`` used to price risk."""
        secs = max(0.0, float(seconds))
        return (
            max(0.0, self.fills_per_day_risk)
            * secs
            / SECONDS_PER_DAY
            * self._exposure_over(secs, start_ts)
        )


def _category_cohort(category: str | None) -> str:
    name = str(category or "").strip().lower()
    if not name:
        return "default"
    if name in {"crypto", "politics", "geopolitics"}:
        return name
    return "default"


def resolve_fill_economics(
    *,
    condition_id: str,
    mid: float,
    price: float,
    fee_rate_bps: float | None,
    quote_size: float,
    tick: float,
    category: str | None = None,
    maker_rebate_usd_per_share: float = 0.0,
    now_ts: float | None = None,
    rewards_min_size: float | None = None,
    tau_hours: float | None = None,
) -> FillEconomics:
    """Resolve the measured fills/day and routed loss for one quote depth.

    ``price`` is the depth being priced, so the taker cost is the measured
    distance to the mid on both legs and the maker cost uses the half-spread at
    that same distance. A missing artifact, mix or route cost returns a refusal
    naming the term; it is never replaced by the 400 s trial table.
    """
    cid = str(condition_id or "")
    window_start = time.time() if now_ts is None else float(now_ts)
    hold_s = float(seconds_to_reward_reset(window_start))
    _profile, profile_basis = load_hour_dow_profile()
    exposure = window_exposure_fraction(window_start, window_start + hold_s)
    season_tag = f"hour_dow:{profile_basis}"
    d = max(0.0, float(mid) - float(price))
    if not cid or not 0.0 < float(mid) < 1.0 or not 0.0 < float(price) < 1.0:
        return FillEconomics(
            condition_id=cid,
            fills_per_day=0.0,
            fills_per_day_risk=0.0,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={},
            basis="unmeasured",
            adverse_drift_usd=float("nan"),
            exposure_fraction=exposure,
            window_start_ts=window_start,
            refusal="no measured mid/price",
        )

    # ---- fills/day: long-window posterior, else the 24 h measure ----
    # Zero-volume split: a market observable >= threshold with zero fillable
    # prints is MEASURED zero - price it at ci95_hi, which the fitter sets to
    # the rule-of-three upper bound 3/exposure (free rewards, never infinite,
    # never the prior mean). A short-exposure zero is insufficient data: its
    # posterior lambda is prior-only, so skip it and fall through to the
    # live-window split below, which refuses distinctly.
    intensity = load_market_intensity().get(cid) or {}
    lambda_day = intensity.get("lambda_day")
    lambda_hi = intensity.get("ci95_hi")
    exp_days_raw = intensity.get("exposure_days")
    exp_days = float(exp_days_raw) if _finite_positive(exp_days_raw) else 0.0
    observed_fillable = intensity.get("observed_fillable")
    is_zero_measured = bool(intensity.get("zero_volume")) or (
        intensity.get("zero_class") == "zero_volume_measured"
    )
    is_insufficient = bool(intensity.get("insufficient_data")) or (
        intensity.get("zero_class") == "insufficient_data"
    )
    if (
        not is_zero_measured
        and not is_insufficient
        and observed_fillable is not None
        and float(observed_fillable) == 0.0
        and exp_days < ZERO_VOLUME_MIN_EXPOSURE_DAYS
    ):
        # Legacy artifact without the flags: a zero with short exposure is
        # insufficient data, not a measurement.
        is_insufficient = True
    mean_fill_size = (
        float(intensity["mean_print_size"])
        if _finite_positive(intensity.get("mean_print_size"))
        else None
    )
    basis = "intensity"
    fills_day: float | None = None
    fills_risk: float | None = None
    if is_zero_measured:
        upper = (
            float(lambda_hi)
            if lambda_hi is not None and _finite_positive(lambda_hi)
            else rule_of_three_upper(exp_days)
        )
        if math.isfinite(upper) and upper > 0.0:
            fills_day = upper
            fills_risk = upper
            basis = (
                f"zero-volume measured (exposure {exp_days:.1f}d, "
                f"upper 3/{exp_days:.1f}={upper:.4f}/day)"
            )
    elif not is_insufficient:
        fills_day = float(lambda_day) if _finite_positive(lambda_day) else None
        fills_risk = (
            float(lambda_hi)
            if lambda_hi is not None and _finite_positive(lambda_hi)
            else None
        )
    if fills_day is None:
        row24 = _load_loss_24h().get(cid) or {}
        f24 = row24.get("fills_day")
        if _finite_positive(f24):
            fills_day = float(f24)
            fills_risk = float(f24)
            basis = "market_fill_loss_24h"
    if fills_day is None:
        fb = live_window_fills(
            cid, rewards_min_size=rewards_min_size, now_ts=window_start
        )
        if fb is not None and fb.n > 0 and fb.fills_per_day > 0.0:
            fills_day = fb.fills_per_day
            fills_risk = fb.fills_per_day
            basis = f"live-window fallback (tape 24h, n={fb.n})"
            mean_fill_size = fb.mean_size
        elif fb is not None and fb.n == 0:
            obs_days, obs_basis = live_tape_observable_days(cid, now_ts=window_start)
            if obs_days is not None and obs_days >= ZERO_VOLUME_MIN_EXPOSURE_DAYS:
                # Same split as the fitter: observable >= threshold with zero
                # fillable prints on the live tape is measured zero, priced
                # conservatively at the rule-of-three upper bound.
                fills_day = rule_of_three_upper(obs_days)
                fills_risk = fills_day
                basis = (
                    f"zero-volume measured (live tape observable {obs_days:.1f}d "
                    f"via {obs_basis}, upper 3/{obs_days:.1f}={fills_day:.4f}/day)"
                )
                mean_fill_size = fb.mean_size
            else:
                obs_text = (
                    f"{obs_days:.1f}d via {obs_basis}"
                    if obs_days is not None
                    else obs_basis
                )
                return FillEconomics(
                    condition_id=cid,
                    fills_per_day=0.0,
                    fills_per_day_risk=0.0,
                    hold_horizon_s=hold_s,
                    loss_per_share=float("nan"),
                    routes={},
                    basis="unmeasured",
                    adverse_drift_usd=float("nan"),
                    exposure_fraction=exposure,
                    window_start_ts=window_start,
                    refusal=(
                        "insufficient_data: live tape 24h n=0 and observable "
                        f"{obs_text} < {ZERO_VOLUME_MIN_EXPOSURE_DAYS:g}d "
                        "(or no listing bound); no measured fills/day"
                    ),
                )
        else:
            n_evidence = fb.n if fb is not None else "tape-unavailable"
            return FillEconomics(
                condition_id=cid,
                fills_per_day=0.0,
                fills_per_day_risk=0.0,
                hold_horizon_s=hold_s,
                loss_per_share=float("nan"),
                routes={},
                basis="unmeasured",
                adverse_drift_usd=float("nan"),
                exposure_fraction=exposure,
                window_start_ts=window_start,
                refusal=(
                    "no measured fills/day (intensity or 24 h artifact; "
                    f"live-window fallback (tape 24h, n={n_evidence}))"
                ),
            )

    # ---- adverse drift at the hold horizon for this quote distance ----
    try:
        markout = _maker_markout()
        if markout is None:
            raise FileNotFoundError("markout artifact missing")
    except Exception as exc:  # noqa: BLE001 - a stale/missing table is a refusal
        return FillEconomics(
            condition_id=cid,
            fills_per_day=fills_day,
            fills_per_day_risk=fills_risk or fills_day,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={},
            basis=f"{basis}+{season_tag}",
            adverse_drift_usd=float("nan"),
            exposure_fraction=exposure,
            window_start_ts=window_start,
            refusal=f"markout table unusable: {exc}",
        )
    drift = markout.markout(hold_s, float(tick))
    if drift is None:
        return FillEconomics(
            condition_id=cid,
            fills_per_day=fills_day,
            fills_per_day_risk=fills_risk or fills_day,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={},
            basis=f"{basis}+{season_tag}",
            adverse_drift_usd=float("nan"),
            exposure_fraction=exposure,
            window_start_ts=window_start,
            refusal=(
                f"no measured markout at {d * 100:g}c depth and "
                f"{hold_s / 3600.0:.2f}h hold"
            ),
        )
    adverse_drift = max(0.0, float(drift))

    # ---- the market's measured route mix (per market, else its cohort) ----
    artifact = load_pathway_artifact()
    weights: Mapping[str, float] | None = None
    mix_basis = "unmeasured"
    if artifact is not None:
        own = artifact.markets.get(cid)
        # The artifact carries a per-market posterior mix for every market:
        # its cohort prior updated by its own matched round trips (empirical
        # Bayes). A market with no round trips therefore keeps the cohort
        # exactly; a market with many is almost entirely its own counts.
        if own is not None and own.complete():
            weights = own.weights
            mix_basis = own.basis or f"posterior:n={own.sample}"
        else:
            cohort = _category_cohort(category)
            pooled = artifact.cohorts.get(cohort) or artifact.cohorts.get("default")
            if pooled is not None:
                weights = pooled
                mix_basis = f"pooled:{cohort}"
    if weights is None:
        return FillEconomics(
            condition_id=cid,
            fills_per_day=fills_day,
            fills_per_day_risk=fills_risk or fills_day,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={},
            basis=f"{basis}+{season_tag}+no-mix",
            adverse_drift_usd=adverse_drift,
            exposure_fraction=exposure,
            window_start_ts=window_start,
            refusal="no measured de-skew pathway mix",
        )

    # ---- routed per-share costs at this depth ----
    taker = taker_pair_cost_per_share(
        mid_held=mid,
        bid_held=price,
        mid_opp=1.0 - mid,
        ask_opp=1.0 - price,
        fee_rate_bps=fee_rate_bps,
    )
    maker = maker_pair_cost_per_share(
        adverse_drift_usd_per_share=adverse_drift,
        half_spread_usd_per_share=d,
        maker_rebate_usd_per_share=maker_rebate_usd_per_share,
    )
    diagnostics = load_deskew_diagnostics()
    merge = merge_cost_per_share(
        gas_cost_usd_per_merge=(
            diagnostics.gas_cost_usd_per_merge if diagnostics is not None else None
        ),
        merge_shares=max(float(quote_size), 1e-9),
    )
    hold_cost: float | None = None
    hold_tag = "+hold=worstcase-bound"
    if tau_hours is not None:
        try:
            hold_cost = hold_to_resolution_cost_per_share(
                calibration=load_exit_calibration(),
                mid_held=mid,
                tau_hours=tau_hours,
                category=category,
            )
        except Exception as exc:  # noqa: BLE001 - bound below; logged
            log.warning(f"hold cost unmeasured for {cid[:12]}: {exc}")
        if hold_cost is not None:
            hold_tag = ""
    if hold_cost is None:
        # Worst case: a leg carried to settlement loses at most its quote
        # price per share. Conservative by construction, tagged in basis.
        hold_cost = float(price)
    costs: dict[str, float | None] = {
        "maker_pair": maker,
        "taker_pair": taker,
        "merge": merge,
        "hold_to_resolution": hold_cost,
    }
    loss, reason = expected_loss_per_share(weights, costs)
    if loss is None or not math.isfinite(float(loss)):
        return FillEconomics(
            condition_id=cid,
            fills_per_day=fills_day,
            fills_per_day_risk=fills_risk or fills_day,
            hold_horizon_s=hold_s,
            loss_per_share=float("nan"),
            routes={p: float(costs[p]) if costs.get(p) is not None else float("nan") for p in PATHWAYS},
            basis=f"{basis}+{mix_basis}+{season_tag}{hold_tag}",
            adverse_drift_usd=adverse_drift,
            exposure_fraction=exposure,
            window_start_ts=window_start,
            refusal=reason or "routed cost unmeasured",
        )
    # ---- per-market print-size depth (depth_economics hook) ----
    # Delimited hook at this success return only: when depth is measured
    # for this market, the fill size priced below is this market's shrunk
    # E[min(fillable print size, quote_size)] instead of the pooled mean
    # print size. Depth refusal (e.g. zero fillable prints) leaves the
    # pooled value and basis untouched; it never overrides the
    # zero-volume / refusal paths above.
    depth = resolve_depth_economics(
        cid,
        quote_size=float(quote_size),
        category=category,
        fills_per_day=fills_day,
    )
    depth_tag = ""
    if depth.measured and depth.expected_filled_shares_per_fill is not None:
        mean_fill_size = depth.expected_filled_shares_per_fill
        depth_tag = f"+depth:n={depth.n_fillable}"
    return FillEconomics(
        condition_id=cid,
        fills_per_day=fills_day,
        fills_per_day_risk=fills_risk or fills_day,
        hold_horizon_s=hold_s,
        loss_per_share=max(0.0, float(loss)),
        routes={p: float(weights.get(p, 0.0)) for p in PATHWAYS},
        basis=f"{basis}+{mix_basis}+{season_tag}{hold_tag}{depth_tag}",
        adverse_drift_usd=adverse_drift,
        exposure_fraction=exposure,
        window_start_ts=window_start,
        mean_fill_size=mean_fill_size,
    )
