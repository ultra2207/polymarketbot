"""The live calibration monitor validates, refits or pulls the loaded gate."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from polymarketbot.live.calibration_monitor import (
    CalibrationMonitor,
    LiveMeasurement,
    MonitorState,
    live_ofi_consistency,
    live_partitions,
    row_budget_eta,
    structural_drift,
)
from polymarketbot.strategy.reward.risk_calibration_sketch import (
    FEATURES,
    QUANTILE_GRID,
)

GRID = list(QUANTILE_GRID)
THRESHOLD = 0.05


def _ofi_block() -> dict[str, float]:
    return {
        "c_depth": 0.40,
        "z_score": 2.37,
        "v_ref": 1_200.0,
        "beta_vol": 0.12,
        "pull_multiplier": 2.0,
        "widen_offset_multiplier": 1.0,
        "consecutive_fills_threshold": 3,
    }


def _reference_model() -> dict:
    """The artifact's measured OFI intervals, as the fitter publishes them."""
    return {
        "c_depth": 0.40,
        "c_depth_ci": [0.30, 0.50],
        "beta_vol": 0.12,
        "beta_vol_ci": [0.02, 0.20],
        "v_ref": 1_200.0,
    }


def _artifact_payload(*, window_end: str = "2026-12-07T05:45:00+00:00") -> dict:
    return {
        "generated_at": "2026-12-07T06:00:00+00:00",
        "window": {"start": "2026-12-06T20:00:00+00:00", "end": window_end},
        "sample_size": {"windows": 54_048},
        "ofi": _ofi_block(),
        "ofi_model": _reference_model(),
        "sketch": _sketch(54_048),
        "drift": {
            "threshold": THRESHOLD,
            "threshold_curve": {
                "sizes": [64, 128, 1024],
                "thresholds": [THRESHOLD, THRESHOLD, THRESHOLD],
            },
        },
    }


def _sketch(n: int, *, shift: float = 0.0) -> dict:
    return {
        "features": list(FEATURES),
        "quantiles": GRID,
        "n": int(n),
        "values": {
            feature: [1.0 + index + shift for index in range(len(GRID))]
            for feature in FEATURES
        },
        "scales": {feature: 1.0 for feature in FEATURES},
    }


def _artifact(path: Path, *, window_end: str = "2026-12-07T05:45:00+00:00") -> Path:
    path.write_text(
        json.dumps(_artifact_payload(window_end=window_end)), encoding="utf-8"
    )
    return path


def _label(stamp: datetime) -> str:
    return f"{stamp:%Y-%m-%d}T{stamp:%H}"


def _partition(stamp: datetime) -> tuple[str, str]:
    return (f"{stamp:%Y-%m-%d}", f"{stamp:%H}")


def _touch_partition(root: Path, stamp: datetime) -> None:
    partition = root / f"date={stamp:%Y-%m-%d}" / f"hour={stamp:%H}"
    partition.mkdir(parents=True, exist_ok=True)
    (partition / "minute=00.parquet").touch()


def _monitor(tmp_path: Path) -> CalibrationMonitor:
    tape = tmp_path / "tape_live"
    events = tape / "clob_events"
    trades = tape / "clob_trades"
    now = datetime.now(UTC)
    for offset in (0, 1):
        _touch_partition(events, now - timedelta(hours=offset))
    trades.mkdir(parents=True)
    return CalibrationMonitor(
        artifact_path=_artifact(tmp_path / "risk_calibration.json"),
        tape_root=tape,
        window_hours=1.0,
        refit_hours=12.0,
        poll_interval_s=60.0,
    )


def _measure(
    monitor: CalibrationMonitor,
    sketch: dict,
    *,
    ofi=None,
    z=None,
    span_hours: float = 1.0,
    panel=None,
    hours: tuple[tuple[str, str], ...] = (),
) -> None:
    measurement = LiveMeasurement(
        sketch=sketch,
        n=int(sketch["n"]),
        ofi=ofi,
        z_score=z,
        span_hours=span_hours,
        hours=hours,
        panel=panel,
    )
    monitor._measure_live = lambda hours: measurement  # type: ignore[method-assign]


def _consistent_ofi() -> dict:
    return {
        "identified": True,
        "windows": 500,
        "volume_windows": 400,
        "c_depth": 0.42,
        "c_depth_ci": [0.30, 0.55],
        "beta_vol": 0.10,
        "beta_vol_ci": [0.02, 0.20],
        "v_ref": 1_400.0,
    }

def _live_panel(*, span_hours: float = 1.2, rows: int = 80) -> "pd.DataFrame":
    """A minimal measured live panel spanning ``span_hours``."""
    end = datetime.now(UTC)
    start = end - timedelta(hours=span_hours)
    stamps = [start + (end - start) * index / (rows - 1) for index in range(rows)]
    return pd.DataFrame(
        {
            "ts_ns": [int(stamp.timestamp() * 1e9) for stamp in stamps],
            "asset": ["a" if index % 2 else "b" for index in range(rows)],
            "ofi_sum": [0.10 + 0.001 * index for index in range(rows)],
            "n_events": [10] * rows,
            "d_harm": [100.0] * rows,
            "micro0": [0.50] * rows,
            "mid0": [0.50] * rows,
        }
    )


def _research_payload() -> dict:
    """The all-market research artifact: a different selected universe."""
    payload = _artifact_payload()
    payload["ofi"].update({"c_depth": 18.83, "beta_vol": -0.0017})
    payload["ofi_model"].update(
        {
            "c_depth": 18.83,
            "c_depth_ci": [15.0, 23.6],
            "beta_vol": -0.0017,
            "beta_vol_ci": [-0.0496, 0.0462],
        }
    )
    return payload


def _incident_live_fit(*, c_depth: float, beta_vol: float) -> dict:
    """A stable, sane live-selected fit from the 03:50 run."""
    return {
        **_consistent_ofi(),
        "c_depth": c_depth,
        "c_depth_ci": [c_depth * 0.72, c_depth * 1.62],
        "beta_vol": beta_vol,
        "beta_vol_ci": [max(0.001, beta_vol - 0.03), beta_vol + 0.03],
        "v_ref": 1_600.0,
        "coef_log_x": 0.08,
        "coef_log_x_se": 0.02,
    }


def _incident_live_hours() -> tuple[tuple[str, str], ...]:
    now = datetime.now(UTC)
    return tuple(_partition(now - timedelta(hours=offset)) for offset in (0, 1))


def test_a_partial_window_stays_provisional_and_never_refits_or_pulls(tmp_path):
    monitor = _monitor(tmp_path)
    # A drifted sketch and a full row count would normally refit/pull; a
    # partial tape must not be evaluated at all.
    _measure(monitor, _sketch(2_000, shift=1.0), span_hours=10.0 / 60.0)
    refits: list[dict] = []

    def _refit(**kwargs):
        refits.append(kwargs)
        return True, None

    monitor._run_refit = _refit  # type: ignore[method-assign]

    for _ in range(2):
        state = monitor.poll_once()

    assert state.pull is False
    assert state.validated is False
    assert refits == []
    assert "configured 60 min window" in (state.last_error or "")
    assert "ETA 50 min" in (state.last_error or "")


def test_a_full_window_is_evaluated(tmp_path):
    monitor = _monitor(tmp_path)
    _measure(
        monitor, _sketch(2_000), ofi=_consistent_ofi(), z=2.40, span_hours=1.0
    )

    state = monitor.poll_once()

    assert state.validated is True
    assert state.pull is False


def test_live_partitions_use_the_real_lookback_and_contiguous_run(tmp_path):
    now = datetime(2026, 12, 9, 18, 30, tzinfo=UTC)
    root = tmp_path / "events"
    for offset in (
        timedelta(0),
        timedelta(hours=1),
        timedelta(hours=2),
        timedelta(days=3),
        timedelta(hours=-1),
    ):
        _touch_partition(root, now - offset)

    assert live_partitions(root, 1.0, now) == [
        _partition(now - timedelta(hours=1)),
        _partition(now),
    ]
    assert live_partitions(root, 3.0, now) == [
        _partition(now - timedelta(hours=2)),
        _partition(now - timedelta(hours=1)),
        _partition(now),
    ]

    gapped = tmp_path / "gapped"
    _touch_partition(gapped, now)
    _touch_partition(gapped, now - timedelta(hours=2))
    assert live_partitions(gapped, 3.0, now) == [_partition(now)]


def test_historical_plus_short_current_root_stays_provisional(tmp_path):
    monitor = _monitor(tmp_path)
    historical = datetime.now(UTC) - timedelta(days=30)
    _touch_partition(monitor.events_root, historical)
    measurement = LiveMeasurement(
        sketch=_sketch(2_000, shift=1.0),
        n=2_000,
        ofi=None,
        z_score=None,
        span_hours=10.0 / 60.0,
    )
    seen: dict[str, list] = {}

    def _measure_short(hours):
        seen["hours"] = list(hours)
        return measurement

    monitor._measure_live = _measure_short  # type: ignore[method-assign]
    refits: list[dict] = []

    def _refit(**kwargs):
        refits.append(kwargs)
        return True, None

    monitor._run_refit = _refit  # type: ignore[method-assign]

    state = monitor.poll_once()

    assert state.pull is False
    assert state.validated is False
    assert refits == []
    assert "configured 60 min window" in (state.last_error or "")
    assert _label(historical) not in [_label_from_partition(p) for p in seen["hours"]]
    assert _label(historical) not in [
        _label_from_partition(p) for p in monitor._refit_partitions(time.time())
    ]


def _label_from_partition(partition: tuple[str, str]) -> str:
    date, hour = partition
    return f"{date}T{hour}"


def test_a_mixed_refit_is_not_published(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from polymarketbot.live import calibration_monitor as module

    monitor = _monitor(tmp_path)
    before = monitor.artifact_path.read_text(encoding="utf-8")

    def _fake_run(command, **kwargs):
        first = command.index("--hours") + 1
        hours = []
        for token in command[first:]:
            if token == "--output":
                break
            hours.append(token)
        output = Path(command[command.index("--output") + 1])
        payload = _refit_payload(["2026-12-06T20", *hours])
        output.write_text(json.dumps(payload), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="wrote", stderr="")

    monkeypatch.setattr(module.subprocess, "run", _fake_run)

    ok, error = monitor._run_refit(previous_end=0.0, need=64)

    assert ok is False
    assert "mixes hours outside the live lookback" in (error or "")
    assert monitor.artifact_path.read_text(encoding="utf-8") == before
    assert monitor._backup_path.read_text(encoding="utf-8") == before


def test_a_failed_refit_keeps_the_artifact_and_a_backup(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from polymarketbot.live import calibration_monitor as module

    monitor = _monitor(tmp_path)
    before = monitor.artifact_path.read_text(encoding="utf-8")

    def _fake_run(command, **kwargs):
        output = Path(command[command.index("--output") + 1])
        output.write_text(
            json.dumps({"partial": True, "stage": "replay"}), encoding="utf-8"
        )
        return SimpleNamespace(returncode=0, stdout="partial", stderr="")

    monkeypatch.setattr(module.subprocess, "run", _fake_run)

    ok, error = monitor._run_refit(previous_end=0.0, need=64)

    assert ok is False
    assert "partial" in (error or "")
    assert monitor.artifact_path.read_text(encoding="utf-8") == before
    assert monitor._backup_path.read_text(encoding="utf-8") == before


def test_a_structural_match_alone_does_not_validate_an_inconclusive_fit(tmp_path):
    """The sketch is context, not a fallback verdict without a healthy OFI fit."""
    monitor = _monitor(tmp_path)
    _measure(monitor, _sketch(2_000))
    refits: list[dict] = []
    monitor._run_refit = lambda **kwargs: refits.append(kwargs) or (True, None)  # type: ignore[method-assign]

    state = monitor.poll_once()

    assert state.validated is False
    assert state.pull is False
    assert refits == []
    assert "OFI fit inconclusive" in (state.last_error or "")


def test_a_consistent_live_ofi_fit_validates_a_shifted_sketch(tmp_path):
    """Selection moves the pooled sketch; coefficient consistency must win."""
    monitor = _monitor(tmp_path)
    _measure(monitor, _sketch(2_000, shift=1.0), ofi=_consistent_ofi(), z=2.40)
    refits: list[dict] = []

    def _refit(**kwargs):
        refits.append(kwargs)
        return True, None

    monitor._run_refit = _refit  # type: ignore[method-assign]

    state = monitor.poll_once()

    assert state.validated is True
    assert state.pull is False
    assert refits == []


def test_a_disjoint_ofi_fit_refits_and_validates(tmp_path):
    monitor = _monitor(tmp_path)
    _measure(
        monitor,
        _sketch(2_000, shift=1.0),
        ofi={**_consistent_ofi(), "c_depth": 1.5, "c_depth_ci": [1.2, 1.8]},
        z=2.40,
    )
    refits: list[dict] = []

    def _refit(**kwargs):
        refits.append(kwargs)
        return True, None

    monitor._run_refit = _refit  # type: ignore[method-assign]

    first = monitor.poll_once()
    assert first.pull is False
    assert first.validated is False
    state = monitor.poll_once()

    assert state.validated is True
    assert state.pull is False
    assert state.last_error is None
    assert len(refits) == 1
    assert refits[0]["need"] == 64


def test_a_failed_refit_pulls_every_quote(tmp_path):
    monitor = _monitor(tmp_path)
    _measure(
        monitor,
        _sketch(2_000, shift=1.0),
        ofi={**_consistent_ofi(), "c_depth": 1.5, "c_depth_ci": [1.2, 1.8]},
        z=2.40,
    )
    monitor._run_refit = lambda **kwargs: (False, "fitter exit 1")  # type: ignore[method-assign]

    assert monitor.poll_once().pull is False
    state = monitor.poll_once()

    assert state.pull is True
    assert state.validated is False
    assert "live refit failed" in (state.last_error or "")


def test_a_quiet_full_window_never_pulls(tmp_path):
    monitor = _monitor(tmp_path)
    _measure(monitor, _sketch(10))

    for _ in range(2):
        state = monitor.poll_once()

    assert state.pull is False
    assert state.validated is False
    assert "smallest measured n" in (state.last_error or "")
    assert monitor._last_row_log > 0.0


def test_insufficient_rows_without_an_expired_budget_stay_provisional(tmp_path):
    monitor = _monitor(tmp_path)
    _measure(monitor, _sketch(10))

    state = monitor.poll_once()

    assert state.pull is False
    assert state.validated is False
    assert "smallest measured n" in (state.last_error or "")
    assert state.pull is False


def test_an_inconsistent_live_ofi_fit_refits_even_when_the_sketch_matches(tmp_path):
    monitor = _monitor(tmp_path)
    _measure(
        monitor,
        _sketch(2_000),
        ofi={**_consistent_ofi(), "c_depth": 1.5, "c_depth_ci": [1.2, 1.8]},
        z=2.40,
    )
    refits: list[dict] = []

    def _refit(**kwargs):
        refits.append(kwargs)
        return True, None

    monitor._run_refit = _refit  # type: ignore[method-assign]

    assert monitor.poll_once().validated is False
    state = monitor.poll_once()

    assert state.validated is True
    assert state.pull is False
    assert len(refits) == 1


def test_a_consistent_ofi_fit_validates_without_a_drift_curve(tmp_path):
    monitor = _monitor(tmp_path)
    payload = json.loads(monitor.artifact_path.read_text(encoding="utf-8"))
    payload.pop("drift")
    monitor.artifact_path.write_text(json.dumps(payload), encoding="utf-8")
    _measure(monitor, _sketch(2_000, shift=1.0), ofi=_consistent_ofi(), z=2.40)
    monitor._run_refit = lambda **kwargs: (_ for _ in ()).throw(  # type: ignore[method-assign]
        AssertionError("a consistent OFI fit must not refit")
    )

    state = monitor.poll_once()

    assert state.validated is True
    assert state.pull is False


def test_a_measurement_error_never_raises_and_keeps_the_state(tmp_path):
    monitor = _monitor(tmp_path)

    def _boom(hours):
        raise RuntimeError("tape unreadable")

    monitor._measure_live = _boom  # type: ignore[method-assign]

    state = monitor.poll_once()

    assert state.pull is False
    assert state.validated is False
    assert "tape unreadable" in (state.last_error or "")


def test_the_0350_stable_live_selected_fit_is_adopted_not_pulled(tmp_path):
    """The selected universe differs persistently; publish its own reference.

    Run 3 measured a sane, stable live fit (c_depth 5.78-6.24 vs the research
    18.83, disjoint) for the whole session.  Comparing it with the all-market
    research intervals is the wrong test: the live universe is selected.  One
    poll is not enough (a noisy fit could differ once); the second consecutive
    fit, consistent with the first under its own measured intervals, publishes
    the live-scoped reference with the research artifact kept as the prior.
    """
    monitor = _monitor(tmp_path)
    monitor.artifact_path.write_text(
        json.dumps(_research_payload()), encoding="utf-8"
    )
    panel = _live_panel()
    hours = _incident_live_hours()
    refits: list[dict] = []
    monitor._run_refit = lambda **kwargs: refits.append(kwargs) or (  # type: ignore[method-assign]
        False,
        "not enough live fills for the streak replay",
    )

    _measure(
        monitor,
        _sketch(2_000, shift=1.0),
        ofi=_incident_live_fit(c_depth=5.78, beta_vol=0.036),
        z=5.1,
        span_hours=1.2,
        panel=panel,
        hours=hours,
    )
    first = monitor.poll_once()

    assert first.pull is False
    assert first.validated is False
    assert refits == []
    assert "reproduced by the previous poll" in (first.last_error or "")
    assert "INCONSISTENT" not in (first.last_error or "")

    _measure(
        monitor,
        _sketch(2_000, shift=1.0),
        ofi=_incident_live_fit(c_depth=6.10, beta_vol=0.09),
        z=5.1,
        span_hours=1.2,
        panel=panel,
        hours=hours,
    )
    second = monitor.poll_once()

    assert second.validated is True
    assert second.pull is False
    assert second.last_error is None
    assert len(refits) == 1

    published = json.loads(monitor.artifact_path.read_text(encoding="utf-8"))
    assert published["live_scoped"] is True
    assert published["ofi"]["c_depth"] == pytest.approx(6.10)
    assert published["ofi"]["beta_vol"] == pytest.approx(0.09)
    # The research policy is retained verbatim, and the prior is stored.
    assert published["ofi"]["pull_multiplier"] == pytest.approx(2.0)
    assert published["ofi"]["consecutive_fills_threshold"] == 3
    assert published["prior"]["ofi"]["c_depth"] == pytest.approx(18.83)
    assert published["prior"]["ofi"]["beta_vol"] == pytest.approx(-0.0017)
    # Its own measured window/sample, not the research window.
    window_start = datetime.fromisoformat(published["window"]["start"])
    window_end = datetime.fromisoformat(published["window"]["end"])
    assert (window_end - window_start).total_seconds() == pytest.approx(
        1.2 * 3600.0, abs=1.0
    )
    assert published["sample_size"]["hours"] == [
        f"{date}T{hour}" for date, hour in hours
    ]
    assert published["ofi_model"]["c_depth_ci"] == pytest.approx(
        [6.10 * 0.72, 6.10 * 1.62]
    )

    backup = json.loads(monitor._backup_path.read_text(encoding="utf-8"))
    assert backup["ofi"]["c_depth"] == pytest.approx(18.83)

    # The live-scoped reference now validates the same live regime itself;
    # no further refit or pull is needed.
    third = monitor.poll_once()
    assert third.validated is True
    assert third.pull is False
    assert len(refits) == 1
    again = json.loads(monitor.artifact_path.read_text(encoding="utf-8"))
    assert again["ofi"]["c_depth"] == pytest.approx(6.10)


def test_a_quiet_window_after_a_pull_is_not_sticky(tmp_path):
    """A provisional window keeps quoting: only an explicit pull may cancel."""
    monitor = _monitor(tmp_path)
    monitor._publish(MonitorState(pull=True, last_error="refit failed"))
    _measure(monitor, _sketch(10))

    state = monitor.poll_once()

    assert state.pull is False
    assert state.validated is False


def test_live_ofi_consistency_accepts_overlapping_measured_intervals():
    verdict = live_ofi_consistency(
        _consistent_ofi(), 2.40, _artifact_payload()
    )

    assert verdict.consistent is True
    assert "overlap" in verdict.detail


def test_live_ofi_consistency_rejects_disjoint_measured_intervals():
    verdict = live_ofi_consistency(
        {
            **_consistent_ofi(),
            "c_depth": 1.50,
            "c_depth_ci": [1.20, 1.80],
        },
        2.40,
        _artifact_payload(),
    )

    assert verdict.consistent is False
    assert "no overlap" in verdict.detail


def test_a_degenerate_interval_is_inconclusive_by_standard_error():
    degenerate = {
        **_consistent_ofi(),
        "c_depth": 3.42e4,
        "c_depth_ci": [316.0, 3.7e6],
    }

    verdict = live_ofi_consistency(degenerate, 5.1, _artifact_payload())

    assert verdict.status == "inconclusive"
    assert "not significant at 5 %" in verdict.detail


def test_a_slope_not_significant_at_five_percent_is_inconclusive():
    live = {
        **_consistent_ofi(),
        "coef_log_x": 0.0107,
        "coef_log_x_se": 0.01,
    }

    verdict = live_ofi_consistency(live, 2.40, _artifact_payload())

    assert verdict.status == "inconclusive"
    assert "not significant at 5 %" in verdict.detail


def test_a_slope_significant_at_five_percent_is_consistent():
    live = {
        **_consistent_ofi(),
        "coef_log_x": 0.05,
        "coef_log_x_se": 0.02,
    }

    verdict = live_ofi_consistency(live, 2.40, _artifact_payload())

    assert verdict.status == "consistent"


def test_a_near_singular_logistic_fit_is_unidentified():
    import numpy as np
    import pandas as pd

    from polymarketbot.tools.fit_risk_calibration import fit_ofi

    rng = np.random.default_rng(7)
    count = 800
    tick = 0.01
    panel = pd.DataFrame(
        {
            "tick": np.full(count, tick),
            "d_harm": np.full(count, 100.0),
            "ofi_sum": rng.choice([-1.0, 1.0], count)
            * rng.uniform(50.0, 500.0, count),
            "mid0": np.full(count, 0.5),
            "mid1": 0.5 + rng.choice([-2.0, 2.0], count) * tick,
            "asset": ["a"] * count,
            "volume_24h": rng.uniform(100.0, 10_000.0, count),
        }
    )

    fit = fit_ofi(panel)

    assert fit["identified"] is False
    assert "not significant at 5 %" in fit["why_not_identified"]
    assert "c_depth" not in fit
    assert live_ofi_consistency(fit, 2.4, _artifact_payload()).status == "inconclusive"


def test_an_unidentified_fit_is_inconclusive_not_inconsistent():
    verdict = live_ofi_consistency(
        {**_consistent_ofi(), "identified": False},
        5.1,
        _artifact_payload(),
    )

    assert verdict.status == "inconclusive"


def test_the_live_degenerate_sequence_keeps_a_validated_gate(tmp_path):
    """01:14 consistent -> 01:16 degenerate fit + structural breach: keep gate."""
    monitor = _monitor(tmp_path)
    _measure(monitor, _sketch(2_000, shift=1.0), ofi=_consistent_ofi(), z=2.40)
    first = monitor.poll_once()
    assert first.validated is True

    # A singular logistic fit reports an order-spanning c_depth interval while
    # the selection-biased sketch breaches structurally; neither may pull.
    degenerate = {
        **_consistent_ofi(),
        "c_depth": 3.42e4,
        "c_depth_ci": [316.0, 3.7e6],
    }
    _measure(monitor, _sketch(2_000, shift=5.0), ofi=degenerate, z=5.1)
    refits: list[dict] = []
    monitor._run_refit = lambda **kwargs: refits.append(kwargs) or (False, "should not run")  # type: ignore[method-assign]

    second = monitor.poll_once()

    assert second.validated is True
    assert second.pull is False
    assert refits == []
    assert "OFI fit inconclusive" in (second.last_error or "")


def test_the_live_overflow_sequence_keeps_a_validated_gate(tmp_path):
    monitor = _monitor(tmp_path)
    _measure(monitor, _sketch(2_000), ofi=_consistent_ofi(), z=2.40)
    assert monitor.poll_once().validated is True

    def _overflow(hours):
        raise OverflowError("math range error")

    monitor._measure_live = _overflow  # type: ignore[method-assign]
    refits: list[dict] = []
    monitor._run_refit = lambda **kwargs: refits.append(kwargs) or (False, "should not run")  # type: ignore[method-assign]

    state = monitor.poll_once()

    assert state.validated is True
    assert state.pull is False
    assert refits == []
    assert "OverflowError" in (state.last_error or "")


def test_a_z_score_or_v_ref_shift_alone_does_not_flip_the_verdict():
    verdict = live_ofi_consistency(
        {**_consistent_ofi(), "v_ref": 1.0e12},
        1.0e6,
        _artifact_payload(),
    )

    assert verdict.consistent is True
    assert "informational" in verdict.detail


def test_a_missing_live_or_reference_interval_is_inconclusive():
    live = _consistent_ofi()
    live.pop("c_depth_ci")
    assert live_ofi_consistency(live, 2.40, _artifact_payload()).status == "inconclusive"

    reference = _artifact_payload()
    reference.pop("ofi_model")
    verdict = live_ofi_consistency(_consistent_ofi(), 2.40, reference)
    assert verdict.status == "inconclusive"
    assert not verdict.inconsistent


def test_no_invented_consistency_band_remains():
    from polymarketbot.live import calibration_monitor as module

    for name in (
        "Z_SCORE_RELATIVE_TOLERANCE",
        "V_REF_FACTOR_TOLERANCE",
        "C_DEPTH_FACTOR_FALLBACK",
        "BETA_VOL_ABS_FALLBACK",
    ):
        assert not hasattr(module, name)


def test_structural_drift_excludes_the_price_level():
    reference = _sketch(54_048)
    live = _sketch(2_000)
    # Only mid0 moves; the structural features are unchanged.
    live["values"]["mid0"] = [value + 5.0 for value in live["values"]["mid0"]]

    statistic, threshold, breach = structural_drift(
        live,
        reference,
        {"threshold_curve": {"sizes": [64, 128], "thresholds": [THRESHOLD, THRESHOLD]}},
        2_000,
    )

    assert statistic == pytest.approx(0.0)
    assert threshold == pytest.approx(THRESHOLD)
    assert breach == ""


def test_a_valid_refit_subprocess_is_published(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from polymarketbot.live import calibration_monitor as module

    monitor = _monitor(tmp_path)
    commands: list[list[str]] = []

    def _fake_run(command, **kwargs):
        commands.append(list(command))
        first = command.index("--hours") + 1
        hours = []
        for token in command[first:]:
            if token == "--output":
                break
            hours.append(token)
        output = Path(command[command.index("--output") + 1])
        end = datetime.now(UTC)
        output.write_text(
            json.dumps(
                {
                    "window": {
                        "start": (end - timedelta(hours=12)).isoformat(),
                        "end": end.isoformat(),
                    },
                    "sample_size": {"hours": hours, "windows": 5_000},
                    "ofi": _ofi_block(),
                    "sketch": _sketch(5_000),
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="wrote", stderr="")

    monkeypatch.setattr(module.subprocess, "run", _fake_run)

    ok, error = monitor._run_refit(previous_end=0.0, need=64)

    assert ok is True
    assert error is None
    assert monitor._staging_path.exists() is False
    published = json.loads(monitor.artifact_path.read_text(encoding="utf-8"))
    assert published["ofi"]["c_depth"] == pytest.approx(0.4)
    # The previous artifact is kept as the backup beside the new one.
    backup = json.loads(monitor._backup_path.read_text(encoding="utf-8"))
    assert backup["window"]["end"] == "2026-12-07T05:45:00+00:00"
    assert published["window"]["end"] != backup["window"]["end"]
    assert published["live_scoped"] is True
    assert published["prior"]["ofi"]["c_depth"] == pytest.approx(0.40)
    assert published["prior"]["artifact"] == str(monitor.artifact_path)
    command = commands[0]
    assert "--panel-only" not in command
    assert command[command.index("--streak-horizon") + 1] == "225"


def test_row_budget_eta_is_informational_only():
    eta_s = row_budget_eta(10, 64, observed_hours=1.0)

    assert eta_s == pytest.approx(54 * 360.0)
    assert row_budget_eta(0, 64, observed_hours=1.0) is None


def _refit_payload(hours: list[str], *, span_hours: float = 12.0) -> dict:
    end = datetime.now(UTC)
    return {
        "window": {
            "start": (end - timedelta(hours=span_hours)).isoformat(),
            "end": end.isoformat(),
        },
        "sample_size": {"hours": list(hours), "windows": 5_000},
        "ofi": _ofi_block(),
        "sketch": _sketch(5_000),
    }


def _validate(
    monitor, payload, *, previous_span=1.0, previous_end=0.0, live_scoped=False
):
    return monitor._validate_refit(
        payload,
        previous_end=previous_end,
        previous_span_hours=previous_span,
        need=64,
        live_hours=["2026-12-09T00", "2026-12-09T01"],
        live_scoped=live_scoped,
    )


def test_refit_validation_rejects_partial_or_unadvanced_artifacts(tmp_path):
    monitor = _monitor(tmp_path)
    payload = _refit_payload(["2026-12-09T00", "2026-12-09T01"])

    assert _validate(monitor, payload) is None
    assert "partial" in (
        _validate(monitor, {**payload, "partial": True}) or ""
    )
    assert "sketch" in (
        _validate(monitor, {**payload, "sketch": _sketch(10)}) or ""
    )
    assert "did not advance" in (
        _validate(monitor, payload, previous_end=2.0e10) or ""
    )
    missing = dict(payload)
    missing["ofi"] = {key: value for key, value in _ofi_block().items() if key != "c_depth"}
    assert "missing measured OFI" in (
        _validate(monitor, missing) or ""
    )


def test_refit_validation_rejects_mixed_hours_and_a_smaller_window(tmp_path):
    monitor = _monitor(tmp_path)
    mixed = _refit_payload(["2026-12-06T20", "2026-12-09T00", "2026-12-09T01"])
    assert "mixes hours outside the live lookback" in (
        _validate(monitor, mixed) or ""
    )

    without_hours = _refit_payload([])
    without_hours["sample_size"].pop("hours")
    assert "no measured hour list" in (
        _validate(monitor, without_hours) or ""
    )

    smaller = _refit_payload(["2026-12-09T00", "2026-12-09T01"], span_hours=1.0)
    assert "smaller than the published" in (
        _validate(monitor, smaller, previous_span=9.0) or ""
    )
    # A live-scoped refit has its own measured window: the research artifact's
    # 9 h span is a prior, not a minimum the live window must reproduce.
    assert (
        _validate(
            monitor, smaller, previous_span=9.0, live_scoped=True
        )
        is None
    )
