"""The fitter measures its panel from the roots it is given, not the defaults.

The live bot streams the same public book and trades the fit consumes, so the
rolling tape under its own root must be measurable on its own: the panel and
the sketch come from the custom root, and no published per-hour cache is read
or written.
"""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from polymarketbot.tools import fit_risk_calibration

_LEVEL = pa.struct([("price", pa.float64()), ("size", pa.float64())])
_CHANGE = pa.struct(
    [
        ("asset_id", pa.string()),
        ("price", pa.float64()),
        ("size", pa.float64()),
        ("side", pa.string()),
        ("best_bid", pa.float64()),
        ("best_ask", pa.float64()),
    ]
)
_EVENTS_SCHEMA = pa.schema(
    [
        ("recv_ts_ns", pa.int64()),
        ("asset_id", pa.string()),
        ("event_type", pa.string()),
        ("bids", pa.list_(_LEVEL)),
        ("asks", pa.list_(_LEVEL)),
        ("price_changes", pa.list_(_CHANGE)),
        ("best_bid", pa.float64()),
        ("best_ask", pa.float64()),
    ]
)
_TRADES_SCHEMA = pa.schema(
    [
        ("recv_ts_ns", pa.int64()),
        ("asset_id", pa.string()),
        ("side", pa.string()),
        ("price", pa.float64()),
        ("size", pa.float64()),
    ]
)

_DATE = "2026-12-08"
_HOUR = "09"
_TOKEN = "rolling-token"


def _write_tape(tmp_path: Path) -> tuple[Path, Path]:
    """One event part that yields measured OFI windows and one trade part."""
    events_root = tmp_path / "events"
    trades_root = tmp_path / "trades"
    event_dir = events_root / f"date={_DATE}" / f"hour={_HOUR}"
    trade_dir = trades_root / f"date={_DATE}" / f"hour={_HOUR}"
    event_dir.mkdir(parents=True)
    trade_dir.mkdir(parents=True)

    start_ns = 1_796_720_400_000_000_000  # 2026-12-08T09:00:00Z
    rows = []
    bid, ask = 0.40, 0.42
    for index in range(240):
        timestamp = start_ns + index * 500_000_000
        if index % 20 == 10:
            bid = round(bid + 0.001, 3)
            side, price, size = "BUY", bid, 300.0 + 7 * index
        elif index % 20 == 15:
            ask = round(ask + 0.001, 3)
            side, price, size = "SELL", ask, 300.0 + 5 * index
        elif index % 2 == 0:
            side, price, size = "BUY", bid, 200.0 + (index * 37) % 800
        else:
            side, price, size = "SELL", ask, 200.0 + (index * 53) % 800
        rows.append(
            {
                "recv_ts_ns": timestamp,
                "asset_id": _TOKEN,
                "event_type": "price_change",
                "bids": [],
                "asks": [],
                "price_changes": [
                    {
                        "asset_id": _TOKEN,
                        "price": price,
                        "size": size,
                        "side": side,
                        "best_bid": bid,
                        "best_ask": ask,
                    }
                ],
                "best_bid": bid,
                "best_ask": ask,
            }
        )
    pq.write_table(
        pa.Table.from_pylist(rows, schema=_EVENTS_SCHEMA),
        event_dir / "part-0.parquet",
    )

    trades = [
        {
            "recv_ts_ns": start_ns + index * 1_000_000_000,
            "asset_id": _TOKEN,
            "side": "SELL",
            "price": 0.40,
            "size": 100.0,
        }
        for index in range(30)
    ]
    pq.write_table(
        pa.Table.from_pylist(trades, schema=_TRADES_SCHEMA),
        trade_dir / "minute=0.parquet",
    )
    # The trailing-24h volume the panel frame attaches is read from the prior
    # hour, so it proves the measurement used the given trades root.
    prior_dir = trades_root / f"date={_DATE}" / "hour=08"
    prior_dir.mkdir(parents=True)
    pq.write_table(
        pa.Table.from_pylist(trades, schema=_TRADES_SCHEMA),
        prior_dir / "minute=0.parquet",
    )
    return events_root, trades_root


def test_measure_panel_reads_only_the_given_roots(tmp_path, monkeypatch):
    events_root, trades_root = _write_tape(tmp_path)
    # Any touch of the published caches would create these sentinels.
    monkeypatch.setattr(fit_risk_calibration, "PANEL_CACHE", tmp_path / "published_panel")
    monkeypatch.setattr(fit_risk_calibration, "EVENTS_ROOT", tmp_path / "published_events")

    panel, standardised = fit_risk_calibration.measure_panel(
        events_root, trades_root, [(_DATE, _HOUR)]
    )

    assert not panel.empty
    assert set(panel["asset"]) == {_TOKEN}
    assert panel["ts_ns"].min() >= 1_796_720_400_000_000_000
    # 30 prints of 100 shares in the prior hour, read through the given root.
    assert set(panel["volume_24h"].dropna()) == {3000.0}
    assert set(panel["volume_coverage_hours"]) == {1}
    assert len(standardised) > 0
    assert not (tmp_path / "published_panel").exists()
    assert not (tmp_path / "published_events").exists()


def test_panel_only_writes_the_sketch_from_the_rolling_root(tmp_path):
    events_root, trades_root = _write_tape(tmp_path)
    panel_path = tmp_path / "derived" / "panel.parquet"
    output = tmp_path / "derived" / "artifact.json"
    # A published artifact: panel-only must attach the sketch, not replace the
    # measured coefficients.
    output.parent.mkdir(parents=True)
    output.write_text(
        json.dumps({"generated_at": "2026-12-07T00:00:00+00:00", "ofi": {"c_depth": 12.5}}),
        encoding="utf-8",
    )

    status = fit_risk_calibration.main(
        [
            "--events-root",
            str(events_root),
            "--trades-root",
            str(trades_root),
            "--panel-path",
            str(panel_path),
            "--hours",
            f"{_DATE}T{_HOUR}",
            "--panel-only",
            "--output",
            str(output),
        ]
    )

    assert status == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["ofi"] == {"c_depth": 12.5}
    assert payload["sketch"]["n"] > 0
    assert payload["sketch"]["features"] == [
        "abs_ofi_sum",
        "n_events",
        "d_harm",
        "micro0",
        "mid0",
    ]
    assert payload["drift"]["threshold_curve"]["sizes"][-1] == payload["sketch"]["n"]
    assert payload["drift"]["threshold"] > 0.0
    assert payload["panel_measurement"]["source"]["events"] == str(events_root)
    assert panel_path.exists()
