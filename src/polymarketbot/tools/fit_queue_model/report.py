"""Artifact payloads: definition blocks, sample sizes and per-field records."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import CENSUS, FILL_HORIZON, MARKOUT
from .numeric import _iso

LEARNERS = (
    "trade_arrival_rate_shares_sec",
    "cancellation_rate_intensity",
    "kyle_lambda",
    "volatility_annualized",
    "annual_capital_hurdle_rate",
)

DEFINITIONS = {
    "trade_arrival_rate_shares_sec": (
        "shares printed at the touch per second per active market; EWMA "
        "(alpha=2/(n+1)) over 60 s buckets"
    ),
    "cancellation_rate_intensity": (
        "shares removed from a level between consecutive full book "
        "snapshots, net of prints in the same interval, divided by "
        "mean displayed depth and elapsed seconds"
    ),
    "kyle_lambda": (
        "event-study slope of the mid change at +10 s / +60 s on the "
        "signed print size per 1000 shares (taker side signs it), with "
        "the depth-normalised level-1 OFI of the same window as a "
        "second regressor, a Huber and a median fit for tail prints, "
        "and per-market fixed effects; the value is the first positive "
        "specification (fixed effects first), else 0"
    ),
    "volatility_annualized": (
        "sqrt(sum(log(mid_t/mid_t-1)^2)/sum(dt) * 365.25*86400); "
        "zero-mean realised variance, 24/7 calendar"
    ),
    "annual_capital_hurdle_rate": (
        "90th percentile (explicit target) of the net annualised yield "
        "of a rewarded pool at one common deployable capital (the "
        "largest venue-minimum notional in the sample): pool rate x "
        "measured share / capital, net of the measured markout x "
        "measured fill rate"
    ),
}

VALUE_DEFINITIONS = {
    "observation": (
        "a resting buy at a grid of prices/sizes on a full book "
        "snapshot; FIFO position replayed with QueuePositionTracker "
        "over the next measured fill horizon"
    ),
    "value": (
        "reward accrual per share while resting + filled fraction x "
        "(entry edge - adverse markout); divided by the trial horizon"
    ),
    "adverse_markout": "mid(at fill) - mid(at fill + trial horizon)",
}


def build_output(event_files: list[Path], trade_files: list[Path]) -> dict[str, Any]:
    """The queue-fit artifact with the measured fields left unset."""
    output: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "window": {"start": None, "end": None},
        "sample_size": {},
        "source": {
            "events": [str(path) for path in event_files],
            "trades": [str(path) for path in trade_files],
            "census": str(CENSUS),
            "markout": str(MARKOUT),
            "fill_horizon": str(FILL_HORIZON),
        },
        "definition": dict(DEFINITIONS),
        "partial": False,
    }
    for key in LEARNERS:
        output[key] = None
    output["fields"] = {key: {"value": None} for key in LEARNERS}
    return output


def build_value_output(output: dict[str, Any]) -> dict[str, Any]:
    """The queue-value artifact, sharing the fit's window and source."""
    return {
        "generated_at": output["generated_at"],
        "window": output["window"],
        "source": output["source"],
        "definition": dict(VALUE_DEFINITIONS),
        "partial": False,
    }


def apply_window(
    output: dict[str, Any],
    value_output: dict[str, Any],
    books: dict[str, Any],
    prints: dict[str, Any],
) -> None:
    """Stamp the measured window on both artifacts when any event was read."""
    timestamps = [
        row[0] for snaps in books["book_rows"].values() for row in snaps
    ] + [row[0] for rows_ in books["quote_rows"].values() for row in rows_]
    timestamps += [p[0] for rows_ in prints["by_asset"].values() for p in rows_]
    if not timestamps:
        return
    output["window"] = {
        "start": _iso(int(min(timestamps) * 1e9)),
        "end": _iso(int(max(timestamps) * 1e9)),
    }
    value_output["window"] = output["window"]


def volatility_field(output: dict[str, Any], volatility: dict[str, Any]) -> dict[str, Any]:
    return {
        "value": volatility["value"],
        "sample_size": volatility.get("returns"),
        "window": output["window"],
        "definition": output["definition"]["volatility_annualized"],
        "source": "clob_events best_bid_ask / book mids",
        "estimator": "pooled zero-mean realised variance per second",
        "assets": volatility.get("assets"),
        "seconds": volatility.get("seconds"),
    }


def cancellation_field(output: dict[str, Any], cancels: dict[str, Any]) -> dict[str, Any]:
    return {
        "value": cancels["value"],
        "sample_size": cancels["intervals"],
        "window": output["window"],
        "definition": output["definition"]["cancellation_rate_intensity"],
        "source": "clob_events book snapshots net of clob_trades prints",
        "estimator": "cancelled shares / (mean depth x elapsed seconds)",
        "cancelled_shares": cancels["cancelled_shares"],
        "depth_seconds": cancels["depth_seconds"],
        "assets": cancels["assets"],
    }


def touch_field(output: dict[str, Any], touch: dict[str, Any]) -> dict[str, Any]:
    return {
        "value": touch["value"],
        "sample_size": touch["buckets"],
        "window": output["window"],
        "definition": output["definition"]["trade_arrival_rate_shares_sec"],
        "source": "clob_trades prints at clob_events best bid/ask",
        "estimator": "EWMA over 60 s buckets",
        "touch_prints": touch["touch_prints"],
        "prints_with_a_quote": touch["prints_with_a_quote"],
        "prints": touch["prints"],
        "touch_shares": touch["touch_shares"],
        "active_asset_seconds": touch["active_asset_seconds"],
    }


def hurdle_field(output: dict[str, Any], hurdle: dict[str, Any]) -> dict[str, Any]:
    return {
        "value": hurdle["value"],
        "sample_size": hurdle["markets"],
        "window": output["window"],
        "definition": output["definition"]["annual_capital_hurdle_rate"],
        "source": "ctf_census reward parameters x clob_events books x measured markout/fill cells",
        "estimator": "90th percentile of net annualised pool yields at common capital",
        "target_quantile": hurdle["target_quantile"],
        "common_capital_usd": hurdle["common_capital_usd"],
        "distribution": hurdle["distribution"],
        "market_yields": hurdle["market_yields"],
        "net_basis": hurdle["net_basis"],
        "best_market": hurdle["best_market"],
    }


def accrual_field(output: dict[str, Any], queue_value: dict[str, Any]) -> dict[str, Any]:
    accrual = queue_value.get("reward_accrual_usd_per_share_sec") or {}
    return {
        "value": accrual.get("p50"),
        "sample_size": queue_value.get("trials_with_accrual"),
        "window": output["window"],
        "definition": (
            "reward payout a resting bid at the venue minimum size earns per "
            "share per second, from the measured pool rate x measured share "
            "over the trial's resting seconds"
        ),
        "source": "ctf_census reward parameters x clob_events books (both legs)",
        "estimator": "median over accrual-measured queue-value trials",
        "distribution": accrual,
        "values": queue_value.get("reward_accrual_values"),
    }


def kyle_field(
    output: dict[str, Any],
    kyle: dict[str, Any],
    kyle_state: dict[str, Any],
    dates: list[str],
    kyle_hours: list[tuple[str, str]] | None,
) -> dict[str, Any]:
    return {
        "value": float(kyle["value"]),
        # Not `sample_size`: the refit combiner sums every key with that name,
        # and this sample is the same pooled pool in each partial, so summing
        # it would report five copies of the events.
        "events": kyle.get("sample_size"),
        "markets": kyle.get("markets"),
        "window": output["window"],
        "definition": output["definition"]["kyle_lambda"],
        "source": (
            "clob_events price_change top-of-book states + clob_trades public "
            f"prints, date partitions {','.join(dates)}"
        ),
        "estimator": kyle.get("estimator") or "rejected (lambda = 0)",
        "identified": bool(kyle.get("identified")),
        "valuation_term": (
            f"priced: lambda * quote_size / 1000 per share ({kyle.get('estimator')})"
            if kyle.get("identified")
            else "removed: lambda = 0, so the Kyle adverse-selection term is "
            "exactly zero and the queue valuation prices no impact"
        ),
        "partitions": [f"{date}T{hour}" for date, hour in kyle_hours]
        if kyle_hours
        else dates,
        "horizons_s": kyle.get("horizons_s"),
        "specifications": kyle.get("specifications"),
        "rejection": kyle.get("rejection"),
        "ci95": kyle.get("ci95"),
        "r2": kyle.get("r2"),
        "state": kyle_state,
    }
