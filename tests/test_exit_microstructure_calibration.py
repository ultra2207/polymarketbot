"""Tests for the measured microstructure-breaker artifact and its loader.

The exit gate's three circuit breakers are only allowed to run when the
artifact carries a measured ratio *and* the production engine publishes the
live reading the breaker compares.  These tests drive the real loader and the
real breaker function, not a reimplementation.
"""

from __future__ import annotations

import json
import os
import sqlite3

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from polymarketbot.live.supervisor import exit_gate
from polymarketbot.strategy.reward.exit_model.microstructure import (
    KYLE_LAMBDA_SPIKE,
    POOL_SHARE_SPIKE,
    SPREAD_EXPANSION,
    override_reason,
)
from polymarketbot.tools import fit_exit_microstructure

THRESHOLDS = {
    "kyle_lambda_ratio": 3.25,
    "spread_expansion_ratio": 4.5,
    "pool_share_ratio": 1.25,
}
LIVE = {
    "kyle_lambda_available": True,
    "spread_expansion_available": True,
    "pool_share_available": True,
}


def _payload(*, thresholds=None, live=None) -> dict:
    return {
        "schema_version": 1,
        "measured_ts": "2026-12-09T00:00:00+00:00",
        "thresholds": dict(THRESHOLDS if thresholds is None else thresholds),
        "provenance": {},
        "live_inputs": dict(LIVE if live is None else live),
    }


def _write(path, payload) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def artifact(tmp_path, monkeypatch):
    path = tmp_path / "exit_microstructure.json"
    monkeypatch.setattr(exit_gate, "_MICRO_ARTIFACT_PATH", path)
    return path


# --------------------------------------------------------------------------- load
def test_measured_artifact_loads_every_live_breaker(artifact) -> None:
    _write(artifact, _payload())
    thresholds = exit_gate._micro_thresholds()
    assert thresholds is not None
    assert thresholds.kyle_lambda_ratio == pytest.approx(THRESHOLDS["kyle_lambda_ratio"])
    assert thresholds.spread_expansion_ratio == pytest.approx(
        THRESHOLDS["spread_expansion_ratio"]
    )
    assert thresholds.pool_share_ratio == pytest.approx(THRESHOLDS["pool_share_ratio"])


def test_loader_reloads_when_artifact_mtime_changes(artifact) -> None:
    _write(artifact, _payload(thresholds={**THRESHOLDS, "kyle_lambda_ratio": 2.0}))
    assert exit_gate._micro_thresholds().kyle_lambda_ratio == pytest.approx(2.0)
    _write(artifact, _payload(thresholds={**THRESHOLDS, "kyle_lambda_ratio": 5.0}))
    # Same byte length: force a distinct mtime so the cache key cannot coincide.
    stamp = artifact.stat().st_mtime_ns + 1_000_000_000
    os.utime(artifact, ns=(stamp, stamp))
    assert exit_gate._micro_thresholds().kyle_lambda_ratio == pytest.approx(5.0)


# --------------------------------------------------------------------------- fire
def test_loaded_ratio_fires_at_and_above_and_not_below(artifact) -> None:
    _write(artifact, _payload())
    thresholds = exit_gate._micro_thresholds()
    cases = (
        (thresholds.kyle_lambda_ratio, KYLE_LAMBDA_SPIKE, "kyle_lambda"),
        (thresholds.spread_expansion_ratio, SPREAD_EXPANSION, "spread_cents"),
        (thresholds.pool_share_ratio, POOL_SHARE_SPIKE, "pool_share"),
    )
    for ratio, reason, field in cases:
        kwargs = {
            "kyle_lambda": None,
            "kyle_baseline": None,
            "spread_cents": None,
            "spread_baseline_cents": None,
            "pool_share": None,
            "pool_share_baseline": None,
            "thresholds": thresholds,
        }
        base_field = {
            "kyle_lambda": "kyle_baseline",
            "spread_cents": "spread_baseline_cents",
            "pool_share": "pool_share_baseline",
        }[field]
        kwargs[base_field] = 1.0
        kwargs[field] = ratio
        assert override_reason(**kwargs) is None  # equality is not a spike
        kwargs[field] = ratio * 1.001
        assert override_reason(**kwargs) == reason
        kwargs[field] = ratio * 0.999
        assert override_reason(**kwargs) is None


# --------------------------------------------------------------------------- disable
def test_unpublished_live_input_disables_breaker_even_with_ratio(artifact) -> None:
    _write(
        artifact,
        _payload(
            live={**LIVE, "kyle_lambda_available": False},
        ),
    )
    thresholds = exit_gate._micro_thresholds()
    assert thresholds.kyle_lambda_ratio is None
    assert thresholds.spread_expansion_ratio is not None
    assert (
        override_reason(
            kyle_lambda=1_000.0,
            kyle_baseline=1.0,
            spread_cents=None,
            spread_baseline_cents=None,
            pool_share=None,
            pool_share_baseline=None,
            thresholds=thresholds,
        )
        is None
    )


def test_missing_availability_flag_disables_breaker(artifact) -> None:
    live = {k: v for k, v in LIVE.items() if k != "spread_expansion_available"}
    _write(artifact, _payload(live=live))
    thresholds = exit_gate._micro_thresholds()
    assert thresholds.spread_expansion_ratio is None


def test_missing_measured_ratio_disables_breaker(artifact) -> None:
    _write(artifact, _payload(thresholds={**THRESHOLDS, "pool_share_ratio": None}))
    thresholds = exit_gate._micro_thresholds()
    assert thresholds.pool_share_ratio is None
    assert (
        override_reason(
            kyle_lambda=None,
            kyle_baseline=None,
            spread_cents=None,
            spread_baseline_cents=None,
            pool_share=9.0,
            pool_share_baseline=1.0,
            thresholds=thresholds,
        )
        is None
    )


def test_non_positive_measured_ratio_disables_breaker(artifact) -> None:
    _write(artifact, _payload(thresholds={**THRESHOLDS, "kyle_lambda_ratio": 0.0}))
    assert exit_gate._micro_thresholds().kyle_lambda_ratio is None


# --------------------------------------------------------------------------- absent/malformed
def test_absent_artifact_is_honest_disabled(artifact) -> None:
    assert not artifact.exists()
    assert exit_gate._micro_thresholds() is None
    assert (
        override_reason(
            kyle_lambda=1_000.0,
            kyle_baseline=1.0,
            spread_cents=None,
            spread_baseline_cents=None,
            pool_share=None,
            pool_share_baseline=None,
            thresholds=None,
        )
        is None
    )


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        "[]",
        {"thresholds": {}, "live_inputs": {}},
        {"schema_version": 99, "thresholds": {}, "live_inputs": {}},
        {"schema_version": 1, "thresholds": [], "live_inputs": {}},
        {"schema_version": 1, "thresholds": {}, "live_inputs": None},
    ],
)
def test_malformed_artifact_raises(artifact, payload) -> None:
    _write(artifact, payload)
    with pytest.raises(ValueError):
        exit_gate._micro_thresholds()


# --------------------------------------------------------------------------- fitter
def test_fit_kyle_ratio_reports_measured_quantile(tmp_path) -> None:
    """The tool's p95 is the empirical quantile of the measured ratios."""
    root = tmp_path / "kyle_fit"
    lambdas: dict[str, list[float]] = {
        "a": [1.0] * 19 + [4.0],
        "b": [2.0] * 19 + [2.5],
        "c": [0.5] * 19 + [1.5],
    }
    for hour in range(20):
        folder = root / "date=2026-01-01"
        folder.mkdir(parents=True, exist_ok=True)
        table = pa.table(
            {
                "asset": list(lambdas),
                "flow_60": [1.0] * len(lambdas),
                "dmid_60": [lambdas[asset][hour] for asset in lambdas],
            }
        )
        pq.write_table(table, folder / f"hour={hour:02d}.parquet")

    result = fit_exit_microstructure.fit_kyle_ratio(
        sorted(root.glob("date=*/hour=*.parquet"))
    )
    ratios = []
    for values in lambdas.values():
        baseline = float(np.mean(values))
        ratios.extend(value / baseline for value in values)
    expected = float(np.quantile(ratios, 0.95))
    assert result["n"] == len(ratios)
    assert result["markets"] == 3
    assert result["value"] == pytest.approx(expected)


def test_fit_pool_share_ratio_falls_back_to_paper_db(tmp_path) -> None:
    """With no live-tape parquet, the paper engine's SQLite epochs are used."""
    db = tmp_path / "paper_engine.db"
    values = [1.0 + 0.05 * epoch for epoch in range(20)]
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE reward_market_sessions "
            "(id INTEGER, condition_id TEXT, started_ts REAL, ended_ts REAL)"
        )
        conn.execute(
            "CREATE TABLE reward_epochs "
            "(epoch_index INTEGER, timestamp REAL, condition_id TEXT, "
            "pool_share_pct REAL)"
        )
        for market in range(3):
            condition_id = f"0x{market}"
            conn.execute(
                "INSERT INTO reward_market_sessions VALUES (?, ?, ?, ?)",
                (market + 1, condition_id, 0.0, 100.0),
            )
            for epoch, value in enumerate(values):
                conn.execute(
                    "INSERT INTO reward_epochs VALUES (?, ?, ?, ?)",
                    (epoch, 50.0, condition_id, value),
                )

    result = fit_exit_microstructure.fit_pool_share_ratio([], db_path=db)

    median = float(np.median(values))
    ratios = [value / median for value in values for _ in range(3)]
    assert result["source"].startswith("sqlite:")
    assert result["n"] == 60
    assert result["markets"] == 3
    assert result["sessions"] == 3
    assert result["value"] == pytest.approx(float(np.quantile(ratios, 0.95)))


def test_live_inputs_pool_available_tracks_measured_ratio() -> None:
    """A null pool-share threshold is not reported as a live input."""
    assert (
        fit_exit_microstructure.measure_live_inputs(
            {"pool_share_ratio": 1.25}
        )["pool_share_available"]
        is True
    )
    assert (
        fit_exit_microstructure.measure_live_inputs(
            {"pool_share_ratio": None}
        )["pool_share_available"]
        is False
    )
