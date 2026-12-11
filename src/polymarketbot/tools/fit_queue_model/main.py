"""Orchestration and entry point of the queue-model fit."""

from __future__ import annotations

import time
from pathlib import Path

from polymarketbot.logs import get_logger
from polymarketbot.tools.tape_reader import tape_files

from .artifacts import _load_json, _write_json_atomic
from .cli import _parse_args
from .config import FILL_HORIZON, TAPE
from .fields import measure_cancellations, measure_touch_rate, measure_volatility
from .hurdle import measure_capital_hurdle
from .kyle_events import collect_kyle_events
from .kyle_evidence import summarize_kyle
from .report import (
    accrual_field,
    apply_window,
    build_output,
    build_value_output,
    cancellation_field,
    hurdle_field,
    kyle_field,
    touch_field,
    volatility_field,
)
from .tape import _latest_partition, load_books, load_prints, load_universe, mid_series
from .value import replay_queue_value

log = get_logger("fit_queue_model")


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    started = time.time()
    deadline = started + max(1.0, float(args.budget_seconds))

    def remaining() -> float:
        return deadline - time.time()

    def log_stage(stage: str, before: int, after: int, extra: str = "") -> None:
        log.info(
            f"stage {stage}: rows_in={before:,} rows_out={after:,} "
            f"elapsed={time.time() - started:.1f}s remaining={remaining():.0f}s {extra}"
        )

    all_event_files = tape_files(TAPE, table="clob_events")
    all_trade_files = tape_files(TAPE, table="clob_trades")
    if not all_event_files or not all_trade_files:
        raise FileNotFoundError("no clob_events or clob_trades parts under data/tape")
    date = args.date or _latest_partition(all_event_files)
    hours = args.hours or [all_event_files[-1].parent.name.split("=", 1)[1]]
    event_files = [
        path
        for path in all_event_files
        if path.parent.parent.name == f"date={date}" and path.parent.name in {f"hour={h}" for h in hours}
    ]
    trade_files = [
        path
        for path in all_trade_files
        if path.parent.parent.name == f"date={date}" and path.parent.name in {f"hour={h}" for h in hours}
    ]
    if not event_files or not trade_files:
        raise FileNotFoundError(
            f"no parts for date={date} hours={hours} "
            f"(events={len(event_files)}, trades={len(trade_files)})"
        )
    print(
        f"queue fit: date={date} hours={hours} events={len(event_files)} part(s) "
        f"trades={len(trade_files)} part(s) budget={args.budget_seconds:.0f}s"
    )

    output = build_output(event_files, trade_files)
    value_output = build_value_output(output)

    # Stage 1: universe
    universe = load_universe()
    output["sample_size"]["rewarded_markets"] = len(universe)

    # Stage 2: prints
    before = sum(1 for _ in trade_files)
    prints = load_prints(trade_files)
    output["sample_size"]["prints"] = prints["rows"]
    log_stage("prints", before, prints["rows"])

    # Stage 3: books and quotes
    books = load_books(event_files)
    output["sample_size"]["book_snapshots"] = books["book_count"]
    output["sample_size"]["quote_updates"] = books["quote_count"]
    apply_window(output, value_output, books, prints)
    log_stage("books", books["rows"], books["book_count"] + books["quote_count"])

    book_assets = set(books["book_rows"])
    quote_assets = set(books["quote_rows"])
    output["sample_size"]["assets_with_books"] = len(book_assets)
    output["sample_size"]["assets_with_quotes"] = len(quote_assets)

    if remaining() <= 0:
        output["partial"] = True
    else:
        series = mid_series(books)
        output["sample_size"]["assets_with_mid_series"] = len(series)

        volatility = measure_volatility(series)
        output["volatility_annualized"] = volatility["value"]
        output["fields"]["volatility_annualized"] = volatility_field(output, volatility)
        print(f"volatility: {volatility}")
        log_stage("volatility", len(series), volatility.get("returns") or 0)

    if remaining() <= 0:
        output["partial"] = True
    else:
        cancels = measure_cancellations(books, prints)
        output["cancellation_rate_intensity"] = cancels["value"]
        output["fields"]["cancellation_rate_intensity"] = cancellation_field(
            output, cancels
        )
        print(f"cancels: {cancels}")
        log_stage("cancels", len(books["book_rows"]), cancels["intervals"])

    if remaining() <= 0:
        output["partial"] = True
    else:
        touch = measure_touch_rate(books, prints)
        output["trade_arrival_rate_shares_sec"] = touch["value"]
        output["fields"]["trade_arrival_rate_shares_sec"] = touch_field(output, touch)
        print(f"touch: {touch}")
        log_stage("touch", touch["prints"], touch["touch_prints"])

    # The fill/markout horizons are read from the measured artifacts, never set
    # here: the trial horizon is the longest measured fill horizon and the
    # markout horizon is the measured cell nearest it.
    fill_payload = _load_json(FILL_HORIZON) or {}
    fill_horizons = [
        float(cell["horizon_s"])
        for cell in fill_payload.get("cells") or []
        if cell.get("horizon_s") is not None
    ]
    trial_horizon = max(fill_horizons) if fill_horizons else 300.0
    value_output["trial_horizon_s"] = trial_horizon
    value_output["markout_horizon_s"] = trial_horizon

    if remaining() <= 0:
        output["partial"] = True
        value_output["partial"] = True
    else:
        hurdle = measure_capital_hurdle(universe, books, args.max_markets, trial_horizon)
        output["annual_capital_hurdle_rate"] = hurdle["value"]
        output["fields"]["annual_capital_hurdle_rate"] = hurdle_field(output, hurdle)
        print(f"capital hurdle: {hurdle['value']} over {hurdle['markets']} markets")
        log_stage("capital_hurdle", len(universe), hurdle["markets"])

    if remaining() <= 0:
        value_output["partial"] = True
    else:
        queue_value = replay_queue_value(
            universe, books, prints, series, trial_horizon, args.max_trials
        )
        value_output.update(
            {
                "sample_size": queue_value["trials"],
                "trials_with_accrual": queue_value["trials_with_accrual"],
                "trials_filled": queue_value["trials_filled"],
                "p_fill": queue_value["p_fill"],
                "distribution": queue_value["distribution"],
                "by_price_offset_ticks": queue_value["by_price_offset_ticks"],
                "by_size_multiple": queue_value["by_size_multiple"],
                "finding": queue_value["finding"],
                "sample": queue_value["sample"],
            }
        )
        print(
            f"queue value: {queue_value['trials']} trials, p_fill={queue_value['p_fill']:.4f}, "
            f"distribution={queue_value['distribution']}"
        )
        log_stage("queue_value", queue_value["trials"], queue_value["trials"])
        accrual = queue_value.get("reward_accrual_usd_per_share_sec") or {}
        output["reward_accrual_usd_per_share_sec"] = accrual.get("p50")
        output["fields"]["reward_accrual_usd_per_share_sec"] = accrual_field(
            output, queue_value
        )
        value_output["reward_accrual_usd_per_share_sec"] = accrual

    # The print-level Kyle fit runs last on its own budget: it reads every event
    # partition of every date (the state cost of the whole tool), while the
    # stages above read one day of books.
    dates = args.kyle_dates or sorted(
        folder.name.split("=", 1)[1]
        for folder in (TAPE / "clob_events").glob("date=*")
        if folder.is_dir()
    )
    kyle_hours: list[tuple[str, str]] | None = None
    if args.kyle_hours:
        kyle_hours = []
        for value in args.kyle_hours:
            if "T" not in value:
                raise ValueError(f"--kyle-hours expects YYYY-MM-DDTHH, got {value!r}")
            date_part, hour_part = value.split("T", 1)
            kyle_hours.append((date_part, hour_part))
        dates = sorted({date_part for date_part, _hour in kyle_hours})
    events, kyle_state = collect_kyle_events(
        dates,
        hours=kyle_hours,
        workers=args.kyle_workers,
        rebuild=args.rebuild_kyle,
        budget_s=float(args.kyle_budget_seconds),
    )
    kyle = summarize_kyle(events, kyle_state)
    output["kyle_lambda"] = float(kyle["value"])
    output["fields"]["kyle_lambda"] = kyle_field(
        output, kyle, kyle_state, dates, kyle_hours
    )
    if kyle_state.get("partial"):
        output["partial"] = True
        value_output["partial"] = True
    print(
        f"kyle: identified={kyle.get('identified')} value={kyle.get('value')!r} "
        f"estimator={kyle.get('estimator')!r} over {kyle.get('sample_size')} events"
    )
    log_stage("kyle", len(dates), kyle.get("sample_size") or 0)

    elapsed = time.time() - started
    for payload in (output, value_output):
        payload["elapsed_s"] = round(elapsed, 2)
        payload["budget_seconds"] = float(args.budget_seconds)
    out_path = Path(args.out)
    value_path = Path(args.value_out)
    _write_json_atomic(out_path, output)
    _write_json_atomic(value_path, value_output)
    print(f"wrote {out_path} and {value_path} in {elapsed:.1f}s (partial={output['partial']})")
    return 0
