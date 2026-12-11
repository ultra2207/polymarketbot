"""Paths and measured constants of the queue-model fit."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DERIVED = ROOT / "data" / "derived"
TAPE = ROOT / "data" / "tape"
CENSUS = DERIVED / "ctf_census" / "universe.jsonl"
QUEUE_FIT = DERIVED / "queue_fit.json"
QUEUE_VALUE = DERIVED / "queue_value.json"
MARKOUT = DERIVED / "ctf_maker_markout.json"
FILL_HORIZON = DERIVED / "ctf_quote_fill_horizon.json"

YEAR_SECONDS = 365.25 * 86_400.0
BUCKET_SECONDS = 60.0


KYLE_HORIZONS = (10.0, 60.0)
# An edge whose newest top-of-book state is older than this is unmeasured: a
# stale mid reads as no move, which is a measurement of nothing.
KYLE_EDGE_STALE_S = 60.0
KYLE_MIN_EVENTS = 1000
KYLE_BOOTSTRAP_DRAWS = 200
KYLE_CACHE = DERIVED / "kyle_fit"
KYLE_WORKERS = 4
