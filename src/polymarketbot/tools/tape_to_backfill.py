"""Adapt live tape prints into the static backfill part layout.

The existing backfill consumers (``fit_intensity_model``,
``markout_from_prints``) read every ``*.parquet`` under
``data/raw/polymarket_history/backfill/`` and expect the schema written by
``backfill_history``. Live prints land instead in the recorder tape
(``data/tape/clob_trades/date=*/hour=*/*.parquet``, minute parts). This tool
projects the tape rows newer than a persisted watermark onto the backfill
schema and writes one new part per run, so those consumers pick live prints
up unchanged on their next run.

Schema mapping (tape -> backfill, column order matches ``TRADES_SCHEMA``)::

    recv_ts_ns        -> recv_ts_ns        (kept as-is)
    venue_ts_ms/1000  -> timestamp         (int64 epoch seconds) when the
                         venue_ts_ms absent or recv_ts_ns/1e9 otherwise
    condition_id      -> condition_id      (lower-cased, as backfill root)
    asset_id          -> token_id
    price, size, side -> price, size, side
    transaction_hash  -> transaction_hash  (nullable on tape)
    raw_json          -> raw_json          (kept as-is; tape carries the
                                            trade dict JSON, as backfill does)

Watermark semantics
-------------------

State lives in ``data/derived/tape_to_backfill_state.json`` as
``{"max_recv_ts_ns": int}``. Only rows with ``recv_ts_ns`` strictly greater
than the watermark are adapted, and the watermark is advanced (atomically,
after the new part is in place) to the largest ``recv_ts_ns`` actually
written. A re-run with no newer rows writes nothing and leaves the state
file untouched.

Assumption: ``recv_ts_ns`` is unique per recorded print (the recorder stamps
each print at receipt). The strictly-greater-than predicate then never
re-emits a row and never skips one at the boundary. If two prints ever did
share a ``recv_ts_ns``, the later one would be lost on the next run; the
recorder's nanosecond clock makes that a non-event in practice.

First run (no state file): the watermark starts at 0, but the scan is
bounded to the last ``--max-hours`` hours (default 48) of ``recv_ts_ns`` so
the first run cannot become a giant backfill of the whole retained tape.
Tape rows older than that lookback are deliberately never adapted; they
remain in the tape and in any earlier static backfill parts. Once a state
file exists the watermark alone governs and ``--max-hours`` is ignored.

Failure handling: if the tape cannot be read (missing directory, malformed
part, unreadable state file) the tool exits nonzero and does *not* advance
the watermark or leave a partial part behind (the parquet is written to a
temporary name in the output directory and ``os.replace``d into place, and
the state file is written the same way only after that replace).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb

from polymarketbot.logs import get_logger

log = get_logger("tools.tape_to_backfill")

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TAPE = ROOT / "data" / "tape" / "clob_trades"
DEFAULT_OUT_DIR = ROOT / "data" / "raw" / "polymarket_history" / "backfill"
DEFAULT_STATE = ROOT / "data" / "derived" / "tape_to_backfill_state.json"

#: Slack kept when pruning tape partitions by their date=/hour= names: a
#: row is flushed into the minute part of the wall-clock minute at flush
#: time, so a partition can in principle hold rows received slightly
#: before its hour began. One hour of slack keeps pruning conservative.
_PRUNE_SLACK_S = 3600.0

#: Backfill column projection, in ``backfill_history.TRADES_SCHEMA`` order.
#: ``timestamp`` prefers the venue clock: ``venue_ts_ms`` is present on most
#: tape parts (older parts may lack the column entirely; ``union_by_name``
#: yields NULL for it there) and is the epoch the static backfill uses.
_PROJECTION = """
SELECT
    CAST(recv_ts_ns AS BIGINT) AS recv_ts_ns,
    CAST(
        CASE
            WHEN venue_ts_ms IS NOT NULL AND venue_ts_ms > 0
            THEN CAST(venue_ts_ms / 1000 AS BIGINT)
            ELSE CAST(recv_ts_ns / 1000000000 AS BIGINT)
        END
    AS BIGINT) AS timestamp,
    CAST(lower(condition_id) AS VARCHAR) AS condition_id,
    CAST(asset_id AS VARCHAR) AS token_id,
    CAST(price AS DOUBLE) AS price,
    CAST(size AS DOUBLE) AS size,
    CAST(side AS VARCHAR) AS side,
    CAST(transaction_hash AS VARCHAR) AS transaction_hash,
    CAST(raw_json AS VARCHAR) AS raw_json
FROM read_parquet({files}, union_by_name=true)
WHERE recv_ts_ns > {floor}
ORDER BY recv_ts_ns
"""


def _resolve(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def _read_watermark(state_path: Path) -> int:
    """Persisted watermark, or 0 when no state file exists yet."""
    if not state_path.exists():
        return 0
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    return int(payload["max_recv_ts_ns"])


def _partition_hour_end(path: Path) -> float | None:
    """Epoch seconds at the end of a part's date=/hour= partition, if named."""
    date_part = next((p for p in path.parts if p.startswith("date=")), None)
    hour_part = next((p for p in path.parts if p.startswith("hour=")), None)
    if date_part is None or hour_part is None:
        return None
    try:
        day = datetime.strptime(date_part[5:], "%Y-%m-%d").replace(tzinfo=UTC)
        return (day + timedelta(hours=int(hour_part[5:]) + 1)).timestamp()
    except ValueError:
        return None


def _candidate_files(tape: Path, floor_ns: int) -> list[Path]:
    """Tape parts that can hold rows newer than ``floor_ns``."""
    cutoff_s = floor_ns / 1e9 - _PRUNE_SLACK_S
    files: list[Path] = []
    for path in sorted(tape.rglob("*.parquet")):
        hour_end = _partition_hour_end(path)
        if hour_end is not None and hour_end <= cutoff_s:
            continue
        files.append(path)
    return files


def _file_list_literal(files: list[Path]) -> str:
    rendered = ", ".join(
        f"'{p.as_posix().replace(chr(39), chr(39) * 2)}'" for p in files
    )
    return f"[{rendered}]"


def _write_state(state_path: Path, max_recv_ts_ns: int) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = state_path.with_name(f".{state_path.name}.tmp")
    tmp.write_text(
        json.dumps({"max_recv_ts_ns": int(max_recv_ts_ns)}), encoding="utf-8"
    )
    os.replace(tmp, state_path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tape", default=str(DEFAULT_TAPE), help="tape root (clob_trades)")
    ap.add_argument(
        "--out-dir", default=str(DEFAULT_OUT_DIR), help="backfill output dir"
    )
    ap.add_argument("--state", default=str(DEFAULT_STATE), help="watermark state file")
    ap.add_argument(
        "--max-hours",
        type=float,
        default=48.0,
        help="first-run lookback bound in hours (only when no state file exists)",
    )
    args = ap.parse_args(argv)
    if args.max_hours <= 0:
        log.error(f"max-hours must be positive, got {args.max_hours}")
        return 2

    tape = _resolve(args.tape)
    out_dir = _resolve(args.out_dir)
    state_path = _resolve(args.state)

    try:
        watermark = _read_watermark(state_path)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.error(f"unreadable state file {state_path}: {exc} (watermark not advanced)")
        return 1
    has_state = state_path.exists()

    if has_state:
        floor_ns = watermark
    else:
        floor_ns = int((time.time() - args.max_hours * 3600.0) * 1e9)
    log.info(
        f"tape_to_backfill: tape={tape} out_dir={out_dir} state={state_path} "
        f"watermark_before={watermark} floor_ns={floor_ns} "
        f"({'state watermark' if has_state else f'first run, {args.max_hours:g}h lookback'})"
    )

    if not tape.is_dir():
        log.error(f"tape directory missing: {tape} (watermark not advanced)")
        return 1

    files = _candidate_files(tape, floor_ns)
    if not files:
        log.info("tape_to_backfill: no candidate tape parts; rows_in=0 rows_out=0")
        return 0

    con = duckdb.connect()
    con.execute("SET threads=4")
    files_sql = _file_list_literal(files)
    try:
        rows_in, rows_out, max_recv = con.execute(
            f"""
            SELECT count(*),
                   count(*) FILTER (WHERE recv_ts_ns > {floor_ns}),
                   max(recv_ts_ns) FILTER (WHERE recv_ts_ns > {floor_ns})
            FROM read_parquet({files_sql}, union_by_name=true)
            """
        ).fetchone()
    except Exception as exc:  # noqa: BLE001 - unreadable tape is a clean nonzero exit, no state advance
        log.error(f"unreadable tape under {tape}: {exc} (watermark not advanced)")
        return 1

    if not rows_out:
        log.info(
            f"tape_to_backfill: rows_in={rows_in:,} rows_out=0 "
            f"watermark unchanged={watermark}"
        )
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    dest = out_dir / f"live_{stamp}.parquet"
    tmp = out_dir / f".live_{stamp}.parquet.tmp"
    try:
        con.execute(
            f"COPY ({_PROJECTION.format(files=files_sql, floor=floor_ns)}) "
            f"TO '{tmp.as_posix().replace(chr(39), chr(39) * 2)}' (FORMAT PARQUET)"
        )
        written, written_max = con.execute(
            f"SELECT count(*), max(recv_ts_ns) FROM read_parquet('{tmp.as_posix()}')"
        ).fetchone()
    except Exception as exc:  # noqa: BLE001 - a failed part write must not advance the watermark
        tmp.unlink(missing_ok=True)
        log.error(f"failed writing backfill part: {exc} (watermark not advanced)")
        return 1

    # ``written`` may exceed the earlier count if the recorder flushed a new
    # minute part between the count and the COPY; the part is still a clean
    # snapshot and the watermark below is taken from the part itself, so no
    # row is duplicated or skipped either way.
    if not written or written_max is None:
        tmp.unlink(missing_ok=True)
        log.error(
            f"written part empty: counted rows_out={rows_out} max={max_recv}, "
            f"part rows={written} max={written_max} (watermark not advanced)"
        )
        return 1

    os.replace(tmp, dest)
    new_watermark = int(written_max)
    _write_state(state_path, new_watermark)
    log.info(
        f"tape_to_backfill: rows_in={rows_in:,} rows_out={int(written):,} (counted={int(rows_out):,}) "
        f"wrote {dest.name} watermark_before={watermark} watermark_after={new_watermark}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
