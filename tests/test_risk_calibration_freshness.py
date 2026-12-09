"""The microstructure gate refuses a risk calibration measured on old tape.

The artifact is the only evidence for the coefficients, so a fit older than
twice its own measured window span is treated like a missing fit: the gate is
disabled and the staleness is logged.  Live startup already refuses a disabled
gate; dry-run continues with the hard breakers.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from polymarketbot.live.base import (
    RISK_CALIBRATION_STALENESS_SPANS,
    load_risk_calibration,
    risk_calibration_freshness,
)

SPAN = timedelta(hours=10.0)


def _ofi_block() -> dict[str, float]:
    return {
        "c_depth": 0.4,
        "z_score": 2.37,
        "v_ref": 1_200.0,
        "beta_vol": 0.12,
        "pull_multiplier": 2.0,
        "widen_offset_multiplier": 1.0,
        "consecutive_fills_threshold": 3,
    }


def _write_artifact(
    tmp_path,
    *,
    window_end: datetime,
    span: timedelta = SPAN,
    generated_at: datetime | None = None,
):
    path = tmp_path / "risk_calibration.json"
    path.write_text(
        json.dumps(
            {
                "generated_at": (generated_at or window_end).isoformat(),
                "window": {
                    "start": (window_end - span).isoformat(),
                    "end": window_end.isoformat(),
                },
                "sample_size": {"windows": 100, "hours": 6},
                "ofi": _ofi_block(),
            }
        ),
        encoding="utf-8",
    )
    return path


def test_a_fresh_artifact_loads(tmp_path):
    now = datetime.now(UTC)
    path = _write_artifact(tmp_path, window_end=now - timedelta(hours=1.0))

    calibration = load_risk_calibration(path)

    assert calibration is not None
    assert calibration.c_depth == pytest.approx(0.4)
    assert calibration.consecutive_fills_threshold == 3


def test_an_artifact_older_than_the_bound_is_rejected(tmp_path):
    now = datetime.now(UTC)
    bound = SPAN * RISK_CALIBRATION_STALENESS_SPANS
    path = _write_artifact(
        tmp_path,
        window_end=now - bound - timedelta(hours=1.0),
        generated_at=now,
    )

    assert load_risk_calibration(path) is None


def test_regenerating_old_tape_does_not_refresh_the_window(tmp_path):
    """A fresh ``generated_at`` cannot make an old measured window current."""
    now = datetime.now(UTC)
    path = _write_artifact(
        tmp_path,
        window_end=now - timedelta(days=5),
        generated_at=now,
    )

    assert load_risk_calibration(path) is None


def test_a_missing_artifact_disables_the_gate(tmp_path):
    assert load_risk_calibration(tmp_path / "absent.json") is None


def test_a_stale_artifact_warns_once_per_artifact(tmp_path):
    from loguru import logger

    now = datetime.now(UTC)
    bound = SPAN * RISK_CALIBRATION_STALENESS_SPANS
    path = _write_artifact(tmp_path, window_end=now - bound - timedelta(hours=1.0))

    messages: list[str] = []
    sink = logger.add(
        lambda message: messages.append(str(message)),
        level="WARNING",
        format="{message}",
    )
    try:
        assert load_risk_calibration(path) is None
        assert load_risk_calibration(path) is None
    finally:
        logger.remove(sink)

    assert sum("is STALE" in message for message in messages) == 1


def test_an_artifact_without_a_measured_window_is_rejected(tmp_path):
    path = tmp_path / "risk_calibration.json"
    path.write_text(
        json.dumps({"generated_at": datetime.now(UTC).isoformat(), "ofi": _ofi_block()}),
        encoding="utf-8",
    )

    assert load_risk_calibration(path) is None


def test_the_staleness_bound_is_twice_the_measured_window_span():
    end = datetime(2026, 12, 7, 5, 45, tzinfo=UTC)
    payload = {
        "window": {
            "start": (end - SPAN).isoformat(),
            "end": end.isoformat(),
        }
    }

    freshness = risk_calibration_freshness(payload, now=end)

    assert freshness is not None
    assert freshness.age_s == pytest.approx(0.0)
    assert freshness.max_age_s == pytest.approx(
        SPAN.total_seconds() * RISK_CALIBRATION_STALENESS_SPANS
    )
    assert not freshness.stale

    at_bound = risk_calibration_freshness(
        payload, now=end + timedelta(seconds=freshness.max_age_s)
    )
    assert at_bound is not None
    assert not at_bound.stale

    past_bound = risk_calibration_freshness(
        payload, now=end + timedelta(seconds=freshness.max_age_s + 1.0)
    )
    assert past_bound is not None
    assert past_bound.stale


def _startup_context(*, dry_run: bool):
    from polymarketbot.live.supervisor.context import Deps, RunContext

    class Engine:
        micro_gate_active = False

        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

        def reconcile_startup(self) -> None:
            return None

        def preflight_check(self):
            return SimpleNamespace(
                order_version=2,
                ready_for_live=False,
                summary=lambda: "preflight stub",
            )

        def settle_completed_reward_days(self) -> float:
            return 0.0

    engine = Engine()
    ctx = RunContext(
        args=SimpleNamespace(),
        deps=Deps(
            credentials_cls=None,
            clob_cls=None,
            ctf_cls=None,
            feed_cls=None,
            engine_cls=None,
            resolve_market_details=None,
            derive_quote_size=None,
            optimize_spread_offset=None,
            cancel_attempts=1,
            cancel_backoff=0.0,
        ),
        dry_run=dry_run,
        engine=engine,
    )
    return ctx, engine


def test_live_startup_still_refuses_a_disabled_gate():
    from polymarketbot.live.supervisor.startup import run_startup_check

    ctx, engine = _startup_context(dry_run=False)

    assert asyncio.run(run_startup_check(ctx)) == 1
    assert engine.closed is True


def test_dry_run_continues_past_a_disabled_gate():
    from polymarketbot.live.supervisor.startup import run_startup_check

    ctx, engine = _startup_context(dry_run=True)

    assert asyncio.run(run_startup_check(ctx)) is None
    assert engine.closed is False
