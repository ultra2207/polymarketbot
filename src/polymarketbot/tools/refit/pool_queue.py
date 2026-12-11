"""Per-field pooling of the queue fit and queue valuation artifacts."""

from __future__ import annotations

import copy
import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any

from polymarketbot.tools.refit.pool_common import _carry_previous
from polymarketbot.tools.refit.values import (
    _numeric,
    _numeric_sum,
    _path_get,
    _path_set,
    _quantile_value,
)


def _pool_queue_fields(
    combined: dict[str, Any],
    payloads: Sequence[Mapping[str, Any]],
    previous: Mapping[str, Any] | None,
    pooling: dict[str, str],
    unreconciled: dict[str, str],
) -> None:
    # Cancellation intensity is a ratio of two measured totals, both additive
    # over disjoint time partitions.  Pooling the rate itself is not the same
    # number and is biased by the per-partition depth.
    cancelled = _numeric_sum(payloads, "fields", "cancellation_rate_intensity", "cancelled_shares")
    depth_seconds = _numeric_sum(payloads, "fields", "cancellation_rate_intensity", "depth_seconds")
    if depth_seconds > 0.0:
        value = cancelled / depth_seconds
        _path_set(combined, ("cancellation_rate_intensity",), value)
        _path_set(combined, ("fields", "cancellation_rate_intensity", "value"), value)
        _path_set(combined, ("fields", "cancellation_rate_intensity", "cancelled_shares"), cancelled)
        _path_set(combined, ("fields", "cancellation_rate_intensity", "depth_seconds"), depth_seconds)
        pooling["cancellation_rate_intensity"] = (
            "ratio of summed cancelled shares to summed depth-seconds"
        )

    # Realised variance is additive: sum(r^2)/sum(dt).  Each partial reports
    # its annualised value and the elapsed seconds, so the pooled annualised
    # value is the seconds-weighted root-mean-square of those values.
    squared_seconds = 0.0
    seconds = 0.0
    for payload in payloads:
        field = _path_get(payload, ("fields", "volatility_annualized"))
        value = _numeric(field.get("value")) if isinstance(field, Mapping) else None
        elapsed = _numeric(field.get("seconds")) if isinstance(field, Mapping) else None
        if value is None or elapsed is None or elapsed <= 0.0:
            continue
        squared_seconds += value * value * elapsed
        seconds += elapsed
    if seconds > 0.0:
        value = math.sqrt(squared_seconds / seconds)
        _path_set(combined, ("volatility_annualized",), value)
        _path_set(combined, ("fields", "volatility_annualized", "value"), value)
        _path_set(combined, ("fields", "volatility_annualized", "seconds"), seconds)
        pooling["volatility_annualized"] = (
            "sqrt(sum(value^2 * seconds) / sum(seconds)) over pooled returns"
        )

    # Kyle lambda is a fitted coefficient, not an averageable rate.  The
    # pooled artifact can carry the coefficient only when every contribution
    # identified it; otherwise the definition says the term is exactly zero
    # and the per-partition event-study evidence stays under ``fields``.
    diagnostics = [
        field
        for field in (_path_get(payload, ("fields", "kyle_lambda")) for payload in payloads)
        if isinstance(field, Mapping)
    ]
    identified = [field.get("identified") for field in diagnostics]
    if diagnostics and not all(value is True for value in identified):
        source = next(
            (field for field in diagnostics if field.get("identified") is not True),
            diagnostics[0],
        )
        carried = copy.deepcopy(source)
        carried["value"] = 0.0
        carried["identified"] = False
        carried["estimator"] = "rejected (lambda = 0)"
        carried["valuation_term"] = (
            "removed: lambda = 0, so the Kyle adverse-selection term is exactly "
            "zero and the queue valuation prices no impact"
        )
        carried["partitions"] = [
            str(label) for label in combined.get("partitions") or []
        ]
        carried["events"] = _numeric_sum(payloads, "fields", "kyle_lambda", "events")
        carried["markets"] = _numeric_sum(payloads, "fields", "kyle_lambda", "markets")
        combined_window = _path_get(combined, ("fields", "kyle_lambda", "window"))
        if combined_window is not None:
            carried["window"] = copy.deepcopy(combined_window)
        carried["pooling"] = (
            "top-level forced to 0.0: at least one partition rejected the "
            "signed-size slope, so the pooled identification is rejected; the "
            "specifications and rejection evidence are the first rejected "
            "partition's, not an average of coefficients"
        )
        _path_set(combined, ("kyle_lambda",), 0.0)
        _path_set(combined, ("fields", "kyle_lambda"), carried)
        pooling["kyle_lambda"] = "rejected -> exactly 0.0 (never average a rejected coefficient)"
        unreconciled.pop("kyle_lambda", None)
    elif diagnostics:
        weights = [
            _numeric(_path_get(payload, ("sample_size", "prints"))) or 1.0
            for payload in payloads
        ]
        numbers = [
            _numeric(_path_get(payload, ("kyle_lambda",))) for payload in payloads
        ]
        total = sum(weight for number, weight in zip(numbers, weights) if number is not None)
        value = (
            sum(number * weight for number, weight in zip(numbers, weights) if number is not None)
            / total
            if total > 0.0
            else None
        )
        if value is not None:
            _path_set(combined, ("kyle_lambda",), value)
            _path_set(combined, ("fields", "kyle_lambda", "value"), value)
            pooling["kyle_lambda"] = "sample-weighted mean of identified coefficients"

    # Arrival is shares/time, so only the two totals pool it; the partial's
    # EWMA value is not a total and a mean of EWMAs is not a pooled rate.
    touch_shares = 0.0
    asset_seconds = 0.0
    complete = True
    for payload in payloads:
        field = _path_get(payload, ("fields", "trade_arrival_rate_shares_sec"))
        shares = _numeric(field.get("touch_shares")) if isinstance(field, Mapping) else None
        elapsed = _numeric(field.get("active_asset_seconds")) if isinstance(field, Mapping) else None
        if shares is None or elapsed is None:
            complete = False
            break
        touch_shares += shares
        asset_seconds += elapsed
    if complete and asset_seconds > 0.0:
        value = touch_shares / asset_seconds
        _path_set(combined, ("trade_arrival_rate_shares_sec",), value)
        _path_set(combined, ("fields", "trade_arrival_rate_shares_sec", "value"), value)
        _path_set(combined, ("fields", "trade_arrival_rate_shares_sec", "touch_shares"), touch_shares)
        _path_set(
            combined,
            ("fields", "trade_arrival_rate_shares_sec", "active_asset_seconds"),
            asset_seconds,
        )
        pooling["trade_arrival_rate_shares_sec"] = (
            "ratio of summed touch shares to summed active asset-seconds"
        )
    else:
        _carry_previous(
            combined,
            previous,
            field="trade_arrival_rate_shares_sec",
            top_path=("trade_arrival_rate_shares_sec",),
            note=(
                "the partials record an EWMA rate and print counts, not total "
                "touch shares and active asset-seconds, so a mean of rates is "
                "not the pooled per-second rate"
            ),
            pooling=pooling,
            unreconciled=unreconciled,
        )

    # Capital hurdle is a p90 at one common deployable capital.  Pooling is
    # exact only when the partials carry the per-market yields and their
    # capital bases; otherwise retain the last whole-sample value.
    market_yields: list[dict[str, Any]] = []
    complete = True
    for payload in payloads:
        field = _path_get(payload, ("fields", "annual_capital_hurdle_rate"))
        entries = field.get("market_yields") if isinstance(field, Mapping) else None
        if not isinstance(entries, list):
            complete = False
            break
        market_yields.extend(entry for entry in entries if isinstance(entry, Mapping))
    if complete and market_yields:
        capitals = [
            _numeric(entry.get("capital")) for entry in market_yields
        ]
        capital = max((value for value in capitals if value is not None), default=None)
        yields: list[float] = []
        if capital and capital > 0.0:
            for entry in market_yields:
                quote = _numeric(entry.get("quote"))
                base_capital = _numeric(entry.get("capital"))
                gross = _numeric(entry.get("gross_usd_per_day"))
                share = _numeric(entry.get("share"))
                competing = _numeric(entry.get("competing_score"))
                cost = _numeric(entry.get("cost_usd_per_day")) or 0.0
                if (
                    quote is None
                    or base_capital is None
                    or base_capital <= 0.0
                    or gross is None
                    or competing is None
                    or share is None
                ):
                    continue
                if share >= 1.0:
                    gross_at = gross
                elif share <= 0.0:
                    # Outside the reward band or below the venue minimum: the
                    # measured payout is exactly zero at every capital.
                    gross_at = 0.0
                else:
                    our_score = share * competing / (1.0 - share)
                    scaled_score = our_score * capital / base_capital
                    gross_at = (gross / share) * scaled_score / (competing + scaled_score)
                scaled_cost = cost * capital / base_capital
                yields.append((gross_at - scaled_cost) / capital * 365.25)
        value = _quantile_value(yields, 0.9)
        if value is not None:
            _path_set(combined, ("annual_capital_hurdle_rate",), value)
            _path_set(combined, ("fields", "annual_capital_hurdle_rate", "value"), value)
            _path_set(
                combined,
                ("fields", "annual_capital_hurdle_rate", "common_capital_usd"),
                capital,
            )
            _path_set(
                combined,
                ("fields", "annual_capital_hurdle_rate", "distribution"),
                {
                    "p10": _quantile_value(yields, 0.1),
                    "p50": _quantile_value(yields, 0.5),
                    "p90": value,
                    "mean": sum(yields) / len(yields),
                    "min": min(yields),
                    "max": max(yields),
                    "count": len(yields),
                },
            )
            _path_set(
                combined,
                ("fields", "annual_capital_hurdle_rate", "sample_size"),
                len(yields),
            )
            _path_set(
                combined,
                ("fields", "annual_capital_hurdle_rate", "market_yields"),
                None,
            )
            pooling["annual_capital_hurdle_rate"] = (
                "p90 of the pooled per-market net yields recomputed at the "
                f"global common capital {capital:g}"
            )
            unreconciled.pop("annual_capital_hurdle_rate", None)
    if "annual_capital_hurdle_rate" not in pooling:
        _carry_previous(
            combined,
            previous,
            field="annual_capital_hurdle_rate",
            top_path=("annual_capital_hurdle_rate",),
            note=(
                "a pooled p90 needs the per-market net-yield distribution at "
                "one common capital; the partials carry only their own p90 at "
                "their own capital"
            ),
            pooling=pooling,
            unreconciled=unreconciled,
        )

    # Reward accrual is a median over measured trials.  Summary quantiles
    # cannot be pooled into a median; use the raw values when a partial has
    # them, otherwise retain the last whole-sample value.
    accrual_values: list[float] = []
    complete = True
    for payload in payloads:
        field = _path_get(payload, ("fields", "reward_accrual_usd_per_share_sec"))
        raw = field.get("values") if isinstance(field, Mapping) else None
        if not isinstance(raw, list):
            complete = False
            break
        accrual_values.extend(
            value for value in (_numeric(item) for item in raw) if value is not None
        )
    if complete and accrual_values:
        value = statistics.median(accrual_values)
        _path_set(combined, ("reward_accrual_usd_per_share_sec",), value)
        _path_set(combined, ("fields", "reward_accrual_usd_per_share_sec", "value"), value)
        pooling["reward_accrual_usd_per_share_sec"] = (
            "median of the pooled accrual-measured trial values"
        )
    else:
        _carry_previous(
            combined,
            previous,
            field="reward_accrual_usd_per_share_sec",
            top_path=("reward_accrual_usd_per_share_sec",),
            note=(
                "the definition is a median over accrual-measured trials; the "
                "partials carry summary quantiles, not the trial values"
            ),
            pooling=pooling,
            unreconciled=unreconciled,
        )
