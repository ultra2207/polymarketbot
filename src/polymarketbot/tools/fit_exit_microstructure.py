"""Fit the exit gate's microstructure circuit-breaker ratio thresholds.

The deterministic exit gate's three overrides compare a live reading to a
baseline the caller measured for that market:

* ``kyle_lambda_spike`` - live price impact per unit flow over its baseline,
* ``spread_expansion`` - live touch spread over the baseline stored on entry,
* ``pool_share_spike`` - live reward-pool share over the share expected at the
  current capital.

Each breaker needs the ratio above which a reading is a spike.  This tool
measures those ratios from the tape and the live telemetry the engine already
persists, at one stated quantile (default p95), and writes
``data/derived/exit_microstructure.json``.  Nothing here is a default: a
breaker with too little support is written with ``null`` and the reason, and
the gate leaves it disabled.

Estimators
----------
``kyle_lambda_ratio``
    The gate consumes ``live.kyle.KyleLambdaTracker``, so the threshold is
    measured on the tracker's own statistic: the through-origin OLS slope
    ``sum(flow*dmid)/sum(flow^2)`` per 5-minute market window, where one
    observation is a 60 s bucket of ``data/tape/clob_events`` (first-to-last
    mid) joined to ``data/tape/clob_trades`` (signed notional, taker ``BUY``
    positive).  The market's baseline is the mean of its completed window
    slopes; a market needs at least two completed windows and a positive
    baseline.  The threshold is the p95 of ``window_lambda / baseline``.

    The 5-minute partition is the shortest the tape supports: a 1-minute
    window contains a single 60 s bucket, so its slope has one observation and
    is not identified.  Measured over the six archived tape hours:

    =========  =========  =========  =============
    window     windows    ratios     markets
    =========  =========  =========  =============
    1 min      1014       568        78 (1 bucket/window)
    5 min      766        486        76
    10 min     655        392        72
    15 min     582        342        72
    30 min     475        260        66
    60 min     384        190        61
    =========  =========  =========  =============

    A 5-minute window also lets a 10-minute paper run complete the two windows
    the baseline requires; the previous clock-hour window needed two hours.

    ``fit_kyle_ratio`` keeps the hourly event-study estimator over
    ``data/derived/kyle_fit`` as a provenance cross-check (mid move at +60 s
    against depth-normalised level-1 OFI per hour partition); its value is
    recorded under ``cross_checks`` and is not the gate's threshold.

``spread_expansion_ratio``
    Top-of-book states are reconstructed from ``data/tape/clob_events`` with
    ``fit_risk_calibration._tob_states`` over the same hour partitions as the
    Kyle sample.  Spread is ``(ask - bid) * 100`` cents.  The live gate stores
    the first observed spread as the candidate's baseline
    (``exit_gate._exit_spread_baseline_cents``), so the measured ratio is each
    subsequent state's spread over that market's first observed spread; the
    threshold is its p95.

``pool_share_ratio``
    ``data/live_tape/*/reward_epochs`` persists one row per reward epoch with
    ``condition_id``, ``session_id`` and ``pool_share_pct``.  When no such
    parquet exists (short live probes), the paper engine's
    ``data/paper_engine.db`` ``reward_epochs`` table is read instead, with the
    session taken from the ``reward_market_sessions`` row bracketing the epoch
    timestamp (override the path with ``--reward-db``).  The live baseline is
    the modelled share at the current capital (the caller supplies it), so the
    measured proxy is the epoch's share over that market-session's median
    share; the threshold is the p95 of that ratio.  The source actually read is
    recorded in provenance.

Every result carries its source, sample size, quantile and estimator in the
artifact's ``provenance`` block.  ``live_inputs`` records whether the production
engine publishes the reading each breaker needs; the gate refuses to run a
breaker whose input is not published.

Usage::

    uv run python -m polymarketbot.tools.fit_exit_microstructure
    uv run python -m polymarketbot.tools.fit_exit_microstructure --quantile 0.99
"""

from __future__ import annotations

import argparse
import inspect
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from polymarketbot.live.kyle import REGRESSION_SECONDS as _LIVE_KYLE_WINDOW_SECONDS
from polymarketbot.logs import get_logger

log = get_logger("fit_exit_microstructure")

_REPO_ROOT = Path(__file__).resolve().parents[3]
KYLE_DIR = _REPO_ROOT / "data" / "derived" / "kyle_fit"
TAPE_EVENTS = _REPO_ROOT / "data" / "tape" / "clob_events"
TAPE_TRADES = _REPO_ROOT / "data" / "tape" / "clob_trades"
REWARD_EPOCH_GLOB = "data/live_tape/*/reward_epochs/*.parquet"
REWARD_DB = _REPO_ROOT / "data" / "paper_engine.db"
ARTIFACT = _REPO_ROOT / "data" / "derived" / "exit_microstructure.json"

QUANTILE = 0.95
#: A ratio quantile over fewer samples than this is the maximum of a handful of
#: noisy observations, not a measured tail; the breaker is recorded unavailable.
MIN_RATIO_SAMPLES = 30
#: Three markets is the same minimum cohort the exit calibration requires before
#: a measured bucket may be quoted.
MIN_MARKETS = 3
KYLE_HORIZON = 60
#: The gate's regression partition: the live tracker's own constant, so a
#: threshold measured here cannot drift from the window the engine reads.
KYLE_WINDOW_SECONDS = int(_LIVE_KYLE_WINDOW_SECONDS)
#: One observation per 60 s of book and print tape.
KYLE_BUCKET_SECONDS = 60


def _quantile(values: np.ndarray, quantile: float) -> float | None:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < MIN_RATIO_SAMPLES:
        return None
    value = float(np.quantile(arr, quantile))
    # A ratio at or below zero cannot be a "widen/spike above baseline" cut-off.
    return value if value > 0.0 else None


def _window_label(path: Path) -> str:
    """``date=YYYY-MM-DD/hour=HH.parquet`` -> ``YYYY-MM-DDTHH``."""
    date = path.parent.name.split("=", 1)[-1]
    hour = path.stem.split("=", 1)[-1]
    return f"{date}T{hour}"


def _kyle_frames(paths: list[Path]) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    for path in paths:
        table = pq.read_table(
            path, columns=["asset", f"flow_{KYLE_HORIZON}", f"dmid_{KYLE_HORIZON}"]
        )
        frame = table.to_pandas()
        frame = pd.DataFrame(
            {
                "asset": frame["asset"].to_numpy(dtype=object),
                "flow": frame[f"flow_{KYLE_HORIZON}"].to_numpy(dtype=np.float64),
                "dmid": frame[f"dmid_{KYLE_HORIZON}"].to_numpy(dtype=np.float64),
            }
        )
        frame["window"] = _window_label(path)
        keep = (
            np.isfinite(frame["flow"])
            & np.isfinite(frame["dmid"])
            & (frame["flow"] != 0.0)
        )
        frames.append(frame[keep])
    return frames


def fit_kyle_ratio(paths: list[Path], *, quantile: float = QUANTILE) -> dict[str, Any]:
    """p-quantile of each market-hour Kyle lambda over its mean window lambda."""
    frames = _kyle_frames(paths)
    result: dict[str, Any] = {
        "value": None,
        "n": 0,
        "markets": 0,
        "windows": 0,
        "quantile": quantile,
        "estimator": (
            "through-origin OLS slope sum(flow_60*dmid_60)/sum(flow_60^2) per "
            "market-hour window; baseline is the market's mean window lambda; "
            "ratio is the p-quantile of window/baseline for markets with >=2 "
            "windows and a positive baseline"
        ),
        "source": "data/derived/kyle_fit/date=*/hour=*.parquet",
        "reason": None,
    }
    if not frames:
        result["reason"] = "no calibrated kyle_fit rows"
        return result
    df = pd.concat(frames, ignore_index=True)
    df["xy"] = df["flow"] * df["dmid"]
    df["xx"] = df["flow"] * df["flow"]
    windows = (
        df.groupby(["asset", "window"], sort=True)
        .agg(xy=("xy", "sum"), xx=("xx", "sum"), prints=("flow", "size"))
        .reset_index()
    )
    windows = windows[windows["xx"] > 0.0].copy()
    windows["lambda"] = windows["xy"] / windows["xx"]
    counts = windows.groupby("asset")["lambda"].transform("size")
    baseline = windows.groupby("asset")["lambda"].transform("mean")
    usable = windows[(counts >= 2) & (baseline > 0.0)]
    ratios = (usable["lambda"] / baseline[usable.index]).to_numpy(dtype=float)
    value = _quantile(ratios, quantile)
    result.update(
        {
            "value": value,
            "n": int(np.isfinite(ratios).sum()),
            "markets": int(usable["asset"].nunique()),
            "windows": int(len(windows)),
        }
    )
    if value is None:
        markets = int(usable["asset"].nunique())
        result["reason"] = (
            f"no usable measured ratio quantile (n={result['n']}, "
            f"markets={markets}; need n>={MIN_RATIO_SAMPLES}, "
            f"markets>={MIN_MARKETS})"
        )
    elif result["markets"] < MIN_MARKETS:
        result["value"] = None
        result["reason"] = (
            f"only {result['markets']} markets carry a measured ratio; need "
            f">= {MIN_MARKETS}"
        )
    return result


def _kyle_bucket_frame(
    date: str, hour: str, event_files: list[Path], *, trade_dir: Path
) -> pd.DataFrame | None:
    """One hour of 60 s bucket observations of the live Kyle regressor.

    Each bucket is the unit ``live.kyle.KyleLambdaTracker`` accumulates: the
    signed notional traded in it (``price * size``, taker ``BUY`` positive) and
    the mid of its first book state minus the mid of its last.  A bucket with
    flow but no observed book state is dropped, exactly as the tracker drops a
    bucket whose ``first_mid`` was never set.
    """
    from polymarketbot.tools.fit_risk_calibration import _tob_states

    ts_parts: list[np.ndarray] = []
    mid_parts: list[np.ndarray] = []
    asset_parts: list[np.ndarray] = []
    for path in sorted(event_files):
        states = _tob_states(path)
        if states["ts"].size == 0:
            continue
        ts_parts.append(np.asarray(states["ts"], dtype=np.int64))
        mid_parts.append(
            (np.asarray(states["bid"], dtype=np.float64)
             + np.asarray(states["ask"], dtype=np.float64)) / 2.0
        )
        asset_parts.append(np.asarray(states["asset"], dtype=object))
    trade_folder = trade_dir / f"date={date}" / f"hour={hour}"
    trade_files = sorted(trade_folder.glob("*.parquet"))
    if not ts_parts or not trade_files:
        return None
    ts = np.concatenate(ts_parts)
    states = pd.DataFrame(
        {
            "token": np.concatenate(asset_parts),
            "ts": ts,
            "bucket": (ts.astype(np.float64) * 1e-9 // KYLE_BUCKET_SECONDS).astype(
                np.int64
            ),
            "mid": np.concatenate(mid_parts),
        }
    ).sort_values("ts", kind="stable")
    mids = (
        states.groupby(["token", "bucket"], sort=False)["mid"]
        .agg(first="first", last="last")
        .reset_index()
    )

    tokens: list[np.ndarray] = []
    buckets: list[np.ndarray] = []
    flows: list[np.ndarray] = []
    for path in trade_files:
        table = pq.read_table(
            path, columns=["recv_ts_ns", "asset_id", "price", "size", "side"]
        )
        price = table["price"].to_numpy().astype(np.float64)
        size = table["size"].to_numpy().astype(np.float64)
        side = np.char.upper(np.asarray(table["side"].to_pylist(), dtype=np.str_))
        keep = (
            np.isfinite(price)
            & (price > 0.0)
            & np.isfinite(size)
            & (size > 0.0)
            & np.isin(side, ("BUY", "SELL"))
        )
        if not keep.any():
            continue
        signed = np.where(
            side[keep] == "BUY", price[keep] * size[keep], -(price[keep] * size[keep])
        )
        tokens.append(np.asarray(table["asset_id"].to_pylist(), dtype=object)[keep])
        buckets.append(
            (
                table["recv_ts_ns"].to_numpy().astype(np.float64)[keep] * 1e-9
                // KYLE_BUCKET_SECONDS
            ).astype(np.int64)
        )
        flows.append(signed)
    if not flows:
        return None
    trades = pd.DataFrame(
        {
            "token": np.concatenate(tokens),
            "bucket": np.concatenate(buckets),
            "flow": np.concatenate(flows),
        }
    )
    trades = trades.groupby(["token", "bucket"], sort=False)["flow"].sum().reset_index()
    buckets_df = mids.merge(trades, on=["token", "bucket"], how="inner")
    buckets_df = buckets_df[buckets_df["flow"] != 0.0]
    buckets_df["dmid"] = buckets_df["last"] - buckets_df["first"]
    return buckets_df[["token", "bucket", "flow", "dmid"]]


def _kyle_window_sample(
    buckets: pd.DataFrame, window_seconds: int
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Window lambdas, usable windows and their ratio to the market baseline.

    ``lambda = sum(flow*dmid) / sum(flow^2)`` over the buckets of each
    ``(market, window)``; a market's baseline is the mean of its completed
    window lambdas and a market needs two of them, exactly the tracker's
    :data:`~polymarketbot.live.kyle.MIN_WINDOWS` rule.
    """
    per_window = int(window_seconds) // KYLE_BUCKET_SECONDS
    if per_window < 1 or int(window_seconds) % KYLE_BUCKET_SECONDS:
        raise ValueError(
            f"window_seconds must be a positive multiple of {KYLE_BUCKET_SECONDS}"
        )
    frame = buckets.assign(
        window=(buckets["bucket"] // per_window).astype(np.int64),
        xy=buckets["flow"] * buckets["dmid"],
        xx=buckets["flow"] * buckets["flow"],
    )
    windows = (
        frame.groupby(["token", "window"], sort=True)
        .agg(xy=("xy", "sum"), xx=("xx", "sum"))
        .reset_index()
    )
    windows = windows[windows["xx"] > 0.0].copy()
    windows["lambda"] = windows["xy"] / windows["xx"]
    counts = windows.groupby("token")["lambda"].transform("size")
    baseline = windows.groupby("token")["lambda"].transform("mean")
    usable = windows[(counts >= 2) & (baseline > 0.0)]
    ratios = (usable["lambda"] / baseline[usable.index]).to_numpy(dtype=np.float64)
    return windows, usable, ratios


def fit_kyle_live_ratio(
    event_paths: list[Path],
    *,
    window_seconds: int = KYLE_WINDOW_SECONDS,
    trade_dir: Path = TAPE_TRADES,
    quantile: float = QUANTILE,
) -> dict[str, Any]:
    """p-quantile of the live tracker's window lambda over its baseline.

    The sample is built from ``data/tape/clob_events`` and
    ``data/tape/clob_trades`` with the same 60 s buckets, 5-minute window and
    mean-of-completed-windows baseline ``live.kyle.KyleLambdaTracker`` uses, so
    the threshold is measured on the statistic the gate consumes.
    """
    result: dict[str, Any] = {
        "value": None,
        "n": 0,
        "markets": 0,
        "windows": 0,
        "buckets": 0,
        "window_seconds": int(window_seconds),
        "window_minutes": int(window_seconds) / 60.0,
        "quantile": quantile,
        "estimator": (
            "through-origin OLS slope sum(flow*dmid)/sum(flow^2) per "
            f"{int(window_seconds)} s market window over 60 s buckets; flow is "
            "signed notional (price*size, taker BUY positive), dmid is the "
            "bucket's last minus first observed mid; baseline is the market's "
            "mean completed window lambda; ratio is the p-quantile of "
            "window/baseline for markets with >=2 completed windows and a "
            "positive baseline"
        ),
        "source": "data/tape/clob_events + data/tape/clob_trades",
        "reason": None,
    }
    groups: dict[tuple[str, str], list[Path]] = {}
    for path in event_paths:
        date = path.parent.parent.name.split("=", 1)[-1]
        hour = path.parent.name.split("=", 1)[-1]
        groups.setdefault((date, hour), []).append(path)
    frames = [
        frame
        for (date, hour), files in sorted(groups.items())
        if (frame := _kyle_bucket_frame(date, hour, files, trade_dir=trade_dir))
        is not None
    ]
    if not frames:
        result["reason"] = "no 60 s bucket observations in the tape"
        return result
    buckets = pd.concat(frames, ignore_index=True)
    windows, usable, ratios = _kyle_window_sample(buckets, window_seconds)
    value = _quantile(ratios, quantile)
    result.update(
        {
            "value": value,
            "n": int(np.isfinite(ratios).sum()),
            "markets": int(usable["token"].nunique()),
            "windows": int(len(windows)),
            "buckets": int(len(buckets)),
        }
    )
    if value is None:
        result["reason"] = (
            f"no usable measured ratio quantile (n={result['n']}, "
            f"markets={result['markets']}; need n>={MIN_RATIO_SAMPLES}, "
            f"markets>={MIN_MARKETS})"
        )
    elif result["markets"] < MIN_MARKETS:
        result["value"] = None
        result["reason"] = (
            f"only {result['markets']} markets carry a measured ratio; need "
            f">= {MIN_MARKETS}"
        )
    return result


def _spread_states(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    """Top-of-book spreads (cents) and integer asset codes, in tape order."""
    from polymarketbot.tools.fit_risk_calibration import _tob_states

    asset_codes: dict[str, int] = {}
    codes: list[np.ndarray] = []
    spreads: list[np.ndarray] = []
    for path in paths:
        states = _tob_states(path)
        if states["ts"].size == 0:
            continue
        spread = (np.asarray(states["ask"]) - np.asarray(states["bid"])) * 100.0
        keep = np.isfinite(spread) & (spread > 0.0)
        if not keep.any():
            continue
        assets = np.asarray(states["asset"], dtype=object)[keep]
        unique, inverse = np.unique(assets, return_inverse=True)
        mapped = np.fromiter(
            (asset_codes.setdefault(str(token), len(asset_codes)) for token in unique),
            dtype=np.int32,
            count=unique.size,
        )
        codes.append(mapped[inverse])
        spreads.append(spread[keep].astype(np.float64))
    if not codes:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)
    return np.concatenate(codes), np.concatenate(spreads)


def fit_spread_ratio(
    paths: list[Path], *, quantile: float = QUANTILE
) -> dict[str, Any]:
    """p-quantile of top-of-book spread over each market's first observed spread."""
    result: dict[str, Any] = {
        "value": None,
        "n": 0,
        "markets": 0,
        "states": 0,
        "quantile": quantile,
        "estimator": (
            "top-of-book spread (ask-bid)*100 cents from "
            "fit_risk_calibration._tob_states; baseline is the first observed "
            "spread of the market (the live gate stores the first observation); "
            "ratio is the p-quantile of state/baseline"
        ),
        "source": "data/tape/clob_events/date=*/hour=*",
        "reason": None,
    }
    if not paths:
        result["reason"] = "no clob_events partitions"
        return result
    codes, spreads = _spread_states(paths)
    if codes.size == 0:
        result["reason"] = "no usable top-of-book spread states"
        return result
    first = pd.Series(spreads).groupby(codes, sort=False).transform("first").to_numpy()
    keep = np.isfinite(first) & (first > 0.0)
    ratios = spreads[keep] / first[keep]
    value = _quantile(ratios, quantile)
    result.update(
        {
            "value": value,
            "n": int(np.isfinite(ratios).sum()),
            "markets": int(np.unique(codes[keep]).size),
            "states": int(codes.size),
        }
    )
    if value is None:
        result["reason"] = (
            f"no usable measured ratio quantile (n={result['n']}; need "
            f">= {MIN_RATIO_SAMPLES})"
        )
    elif result["markets"] < MIN_MARKETS:
        result["value"] = None
        result["reason"] = (
            f"only {result['markets']} markets carry a measured ratio; need "
            f">= {MIN_MARKETS}"
        )
    return result


_POOL_SHARE_DB_SQL = """
SELECT e.condition_id AS condition_id,
       s.id AS session_id,
       e.epoch_index AS epoch_index,
       e.pool_share_pct AS pool_share_pct
FROM reward_epochs AS e
LEFT JOIN reward_market_sessions AS s
  ON s.condition_id = e.condition_id
 AND e.timestamp BETWEEN s.started_ts AND s.ended_ts
WHERE s.id IS NOT NULL
ORDER BY e.condition_id, s.id, e.epoch_index
"""


def _pool_share_db_frame(db_path: Path) -> pd.DataFrame:
    """Reward epochs of the paper engine's SQLite store, with their sessions.

    The live-tape probes persist ``reward_epochs`` parquet; a paper engine run
    persists the same epochs in ``data/paper_engine.db``.  The session is the
    ``reward_market_sessions`` row whose start/end brackets the epoch
    timestamp, which is the same (condition, session) key the parquet carries.
    """
    with sqlite3.connect(db_path) as connection:
        return pd.read_sql_query(_POOL_SHARE_DB_SQL, connection)


def fit_pool_share_ratio(
    files: list[Path],
    *,
    quantile: float = QUANTILE,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """p-quantile of each epoch's pool share over its market-session median.

    Prefers the live-tape parquet when present; otherwise falls back to the
    paper engine's SQLite ``reward_epochs`` table.  The source actually read is
    recorded in ``source``.
    """
    result: dict[str, Any] = {
        "value": None,
        "n": 0,
        "markets": 0,
        "sessions": 0,
        "quantile": quantile,
        "estimator": (
            "pool_share_pct / per-(condition_id, session_id) median pool_share_pct "
            "over reward epochs; the live gate's baseline is the modelled share "
            "at current capital, which this median proxies; ratio is the "
            "p-quantile"
        ),
        "source": None,
        "reason": None,
    }
    if files:
        frames = [
            pq.read_table(
                path,
                columns=[
                    "condition_id",
                    "session_id",
                    "epoch_index",
                    "pool_share_pct",
                ],
            ).to_pandas()
            for path in files
        ]
        df = pd.concat(frames, ignore_index=True)
        result["source"] = "data/live_tape/*/reward_epochs/*.parquet"
    elif db_path is not None and db_path.is_file():
        df = _pool_share_db_frame(db_path)
        try:
            label = db_path.resolve().relative_to(_REPO_ROOT).as_posix()
        except ValueError:
            label = db_path.as_posix()
        result["source"] = f"sqlite:{label}:reward_epochs"
    else:
        result["reason"] = (
            "no persisted reward-epoch telemetry (live_tape parquet and "
            "paper_engine.db both absent)"
        )
        return result
    df = df.sort_values(["condition_id", "session_id", "epoch_index"], kind="stable")
    df["pool_share_pct"] = pd.to_numeric(df["pool_share_pct"], errors="coerce")
    df = df[np.isfinite(df["pool_share_pct"]) & (df["pool_share_pct"] > 0.0)]
    if df.empty:
        result["reason"] = "no positive measured pool shares"
        return result
    key = ["condition_id", "session_id"]
    median = df.groupby(key, sort=False)["pool_share_pct"].transform("median")
    usable = median > 0.0
    ratios = (df.loc[usable, "pool_share_pct"] / median[usable]).to_numpy(dtype=float)
    value = _quantile(ratios, quantile)
    result.update(
        {
            "value": value,
            "n": int(np.isfinite(ratios).sum()),
            "markets": int(df.loc[usable, "condition_id"].nunique()),
            "sessions": int(df.loc[usable, "session_id"].nunique()),
        }
    )
    if value is None:
        result["reason"] = (
            f"no usable measured ratio quantile (n={result['n']}; need "
            f">= {MIN_RATIO_SAMPLES})"
        )
    elif result["markets"] < MIN_MARKETS:
        result["value"] = None
        result["reason"] = (
            f"only {result['markets']} markets carry a measured ratio; need "
            f">= {MIN_MARKETS}"
        )
    return result


def measure_live_inputs(
    thresholds: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    """Whether the production engine publishes each breaker's live reading.

    ``pool_share_available`` is ``True`` only when the engine publishes the
    reading *and* a measured ratio exists (``thresholds["pool_share_ratio"]``
    is not ``None``); a null threshold is not a live-available breaker.
    """
    from polymarketbot.live.base import BaseMarketMakingEngine

    source = inspect.getsource(BaseMarketMakingEngine)
    spread = callable(getattr(BaseMarketMakingEngine, "get_best_bid_ask", None))
    pool = '"pool_share_pct"' in source
    kyle = '"kyle_lambda"' in source
    pool_ratio = None if thresholds is None else thresholds.get("pool_share_ratio")
    return {
        "kyle_lambda_available": bool(kyle),
        "spread_expansion_available": bool(spread),
        "pool_share_available": bool(pool and pool_ratio is not None),
        "notes": {
            "kyle_lambda": (
                "the live engine publishes kyle_lambda / kyle_lambda_baseline "
                "from KyleLambdaTracker (src/polymarketbot/live/kyle.py, "
                "BaseMarketMakingEngine.kyle_lambda_reading) over the same "
                "300 s window; the breaker stays silent until at least two "
                "completed windows exist"
            ),
            "spread_expansion": (
                "BaseMarketMakingEngine.get_best_bid_ask publishes the live "
                "touch (src/polymarketbot/live/base.py:934)"
            ),
            "pool_share": (
                "the reward epoch result carries pool_share_pct "
                "(src/polymarketbot/live/base.py:1278)"
            ),
        },
    }


def build_artifact(
    *,
    quantile: float = QUANTILE,
    kyle_dir: Path = KYLE_DIR,
    tape_dir: Path = TAPE_EVENTS,
    trade_dir: Path = TAPE_TRADES,
    reward_glob: str = REWARD_EPOCH_GLOB,
    reward_db: Path = REWARD_DB,
    artifact: Path = ARTIFACT,
) -> dict[str, Any]:
    kyle_paths = sorted(kyle_dir.glob("date=*/hour=*.parquet"))
    partitions = {_window_label(path) for path in kyle_paths}
    tape_paths = [
        path
        for label in sorted(partitions)
        for date, hour in (label.split("T", 1),)
        if (tape_dir / f"date={date}" / f"hour={hour}").is_dir()
        for path in sorted((tape_dir / f"date={date}" / f"hour={hour}").glob("*.parquet"))
    ]
    reward_files = sorted(Path(_REPO_ROOT).glob(reward_glob))

    log.info(
        f"kyle partitions={len(kyle_paths)} tape parts={len(tape_paths)} "
        f"reward epoch files={len(reward_files)} quantile={quantile} "
        f"kyle window={KYLE_WINDOW_SECONDS}s"
    )
    kyle = fit_kyle_live_ratio(
        tape_paths, window_seconds=KYLE_WINDOW_SECONDS, trade_dir=trade_dir,
        quantile=quantile,
    )
    # Hourly event study over kyle_fit: the same slope at the producer's hour
    # partition, kept as a provenance cross-check rather than the gate's cut-off.
    kyle_hourly = fit_kyle_ratio(kyle_paths, quantile=quantile)
    spread = fit_spread_ratio(tape_paths, quantile=quantile)
    pool = fit_pool_share_ratio(
        reward_files, quantile=quantile, db_path=reward_db
    )

    thresholds = {
        "kyle_lambda_ratio": kyle["value"],
        "spread_expansion_ratio": spread["value"],
        "pool_share_ratio": pool["value"],
    }
    live = measure_live_inputs(thresholds)
    payload = {
        "schema_version": 1,
        "measured_ts": datetime.now(UTC).isoformat(),
        "thresholds": thresholds,
        "provenance": {
            "kyle_lambda_ratio": kyle,
            "spread_expansion_ratio": spread,
            "pool_share_ratio": pool,
        },
        "cross_checks": {"kyle_lambda_ratio_hourly_event_study": kyle_hourly},
        "live_inputs": live,
    }
    artifact.parent.mkdir(parents=True, exist_ok=True)
    temporary = artifact.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    temporary.replace(artifact)
    log.info(
        f"wrote {artifact}: thresholds={thresholds} "
        "live="
        + str(
            {
                key: live[key]
                for key in (
                    "kyle_lambda_available",
                    "spread_expansion_available",
                    "pool_share_available",
                )
            }
        )
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quantile", type=float, default=QUANTILE, help="measured ratio quantile"
    )
    parser.add_argument("--kyle-dir", type=Path, default=KYLE_DIR)
    parser.add_argument("--tape-dir", type=Path, default=TAPE_EVENTS)
    parser.add_argument(
        "--reward-db",
        type=Path,
        default=REWARD_DB,
        help="paper engine SQLite store used when no live_tape reward epochs exist",
    )
    parser.add_argument("--artifact", type=Path, default=ARTIFACT)
    args = parser.parse_args()
    if not 0.5 <= args.quantile < 1.0:
        parser.error("--quantile must be in [0.5, 1.0)")
    build_artifact(
        quantile=args.quantile,
        kyle_dir=args.kyle_dir,
        tape_dir=args.tape_dir,
        reward_db=args.reward_db,
        artifact=args.artifact,
    )


if __name__ == "__main__":
    main()
