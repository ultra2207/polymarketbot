"""Integration layer for the deterministic reward-exit gate.

The gate replaces the language-model catalyst exit: a reward market is kept
(or a slot is drained) only when the measured hourly adverse-selection loss of
its inventory is below the hourly liquidity-reward yield, after live
microstructure circuit breakers.  No language model is consulted on this path.

This module owns the *sourcing* of :class:`MarketExitInputs` from what the live
loop already has:

* ``resolution_ts`` - the deterministic event timestamp the scanner wrote onto
  the candidate when it came from the question parser, else
  :func:`polymarketbot.strategy.reward.market_end.resolve_market_end` over the
  question plus the Gamma row (the API ``endDate`` is only an outer bound and
  is known to be late).  A missing timestamp stays missing and the kernel exits
  conservatively.
* ``hourly_lr_yield_usd`` - the live engine's measured reward payout for the
  current quotes (``get_current_daily_yield`` / the last reward epoch), else the
  candidate/allocator measured reward yield (``daily_reward_payout``,
  ``net_yield_per_dollar``, or the modelled pool share from the measured pool,
  competing score and quote distance) divided by 24.
* ``position_notional_usd`` - *net directional* held notional (``abs(yes -
  no)`` marked at its own leg's mid): an equal YES/NO pair redeems for $1 at
  resolution and carries no directional jump risk.  While flat, the planned
  quote notional is used instead.  Gross pair notional is never charged as an
  adverse directional loss.
* ``time_to_flatten_s`` - the measured fill-rate telemetry: expected wait for
  one fill is ``-fill_horizon_s / ln(1 - p_fill)`` under the exponential
  arrival implied by ``data/derived/ctf_quote_fill_horizon.json``
  (``p_fill`` is P(fill within ``fill_horizon_s``)); multiply by the number of
  fills needed to clear the inventory, then add this engine's measured CLOB
  round trip (``_venue_rtt_s`` / the client's ``last_clob_rtt_ms`` or
  ``measure_clob_rtt_ms()``).  The persisted ``data/derived/clob_rtt.json``
  p50 is not a substitute for this venue's flight; a real venue that cannot be
  timed stays ``None`` and the kernel refuses.  The print-conditional
  ``fill_model.json`` has no arrival rate and is therefore not used as a
  clock: a missing ``p_fill``/horizon stays ``None`` and the kernel exits
  conservatively.
* ``class_cutoff_hours`` - the per-category empirical scheduled-catalyst
  cutoff from ``artifact["categories"][category]["cutoff_hours"]`` (null when
  no bucket with a measured cohort crossed the reward yield).  A null or
  unknown category means the schedule bucket has no measured cutoff and the
  kernel fails safe.  The schedule component prices the market's own measured
  category curve; the pooled curve is used only when the artifact does not
  carry that category at all.
* ``inventory_shares`` - the engine's *net* held shares (``abs(yes - no)``),
  not the planned quote: an equal YES/NO pair carries no midpoint variance, so
  only the directional residual enters the variance term. Flat inventory
  contributes zero and needs no coefficients.
* ``sigma_p_hour`` - the contract price standard deviation per hour from the
  classified payoff model: ``binary.contract_sigma_hour`` =
  ``phi(d2)/sqrt(tau)`` for a diffusive underlying (spot/strike/IV enriched by
  ``exit_model/underlying.py``), the measured realised variance of the current
  schedule bucket for a scheduled catalyst, and the first-passage jump variance
  ``lambda (1-P)^2`` for deadline/open-ended markets.
* ``gamma_per_usd`` - the dollar risk-aversion coefficient.  First the measured
  allocator marginal inversion persisted by
  ``polymarketbot.tools.derive_exit_gamma`` in
  ``data/derived/exit_gamma.json`` (marginal reward per share at the allocated
  size divided by ``sigma_p_hour^2 * q*``); if that artifact is absent, a live
  inversion on the candidate's own measured marginal yield and held size; if
  still unidentifiable, the explicitly labeled ``configs/risk.yaml`` appetite
  preference.  A held position with no sigma/gamma exits conservatively with
  ``missing_inventory_variance_inputs`` rather than pricing the risk at zero.

Every threshold is measured or derived; this module never substitutes a
default for a missing measurement.  The live microstructure breakers read
their measured ratio thresholds from ``data/derived/exit_microstructure.json``
(written by ``polymarketbot.tools.fit_exit_microstructure``).  A breaker whose
ratio is missing, or whose live input the engine does not publish, stays
disabled and the active/disabled set is logged once; an absent artifact is an
honest disable, a malformed one is an error.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from polymarketbot.logs import get_logger
from polymarketbot.strategy.reward.exit_model import (
    ExitDecision,
    MarketExitInputs,
    classify_payoff,
    decide,
)
from polymarketbot.strategy.reward.exit_model import binary, deadline, schedule
from polymarketbot.strategy.reward.exit_model.inventory import (
    gamma_per_usd_from_milp,
    marginal_reward_per_share_usd_hour,
    risk_appetite_gamma_per_usd,
)
from polymarketbot.strategy.reward.exit_model.microstructure import (
    BREAKER_RATIO_QUANTILE,
    MicrostructureThresholds,
    override_reason,
)
from polymarketbot.strategy.reward.marginal import (
    calculate_alpha,
    evaluate_market_payout,
    marginal_total_yield,
)
from polymarketbot.strategy.reward.scanner.candidates import infer_market_category

log = get_logger("exit_gate")

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CALIBRATION_PATH = _REPO_ROOT / "data" / "derived" / "exit_calibration.json"
_MICRO_ARTIFACT_PATH = _REPO_ROOT / "data" / "derived" / "exit_microstructure.json"
_GAMMA_PATH = _REPO_ROOT / "data" / "derived" / "exit_gamma.json"
_RISK_CONFIG_PATH = _REPO_ROOT / "configs" / "risk.yaml"
_SECONDS_PER_HOUR = 3600.0
_NAN = float("nan")

_MICRO_SCHEMA_VERSION = 1
#: (threshold field, live-input availability flag) for each breaker.
_MICRO_BREAKERS = (
    ("kyle_lambda_ratio", "kyle_lambda_available"),
    ("spread_expansion_ratio", "spread_expansion_available"),
    ("pool_share_ratio", "pool_share_available"),
)
_MICRO_CACHE_KEY: tuple[str, int | None, int | None] | None = None
_MICRO_CACHE_VALUE: MicrostructureThresholds | None = None
_MICRO_LOGGED: tuple[Any, ...] | None = None
_RESOLUTION_LOGGED: set[str] = set()
_GAMMA_LOGGED: set[str] = set()
#: Last logged Kyle-unavailable reason per condition id; a quiet market must
#: not emit the same line on every gate tick.
_KYLE_LOGGED: dict[str, str] = {}


# ---------------------------------------------------------------------------
# small measured-input readers
# ---------------------------------------------------------------------------
def _num(value: Any) -> float | None:
    """Finite float or ``None``; never coerces a missing value into zero."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _first_num(mapping: Any, keys: tuple[str, ...]) -> float | None:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        number = _num(mapping.get(key))
        if number is not None:
            return number
    return None


_OBJECT_MARKET_FIELDS = (
    "condition_id",
    "question",
    "category",
    "mid_price",
    "real_mid",
    "mid_yes",
    "daily_reward",
    "rate_per_day",
    "rewards_min_size",
    "min_size",
    "rewards_max_spread",
    "max_spread",
    "competing_score",
    "conservative_competing_score",
    "net_expected_yield",
    "net_yield_per_dollar",
    "daily_reward_payout",
    "gross_reward_payout",
    "allocated_capital_usd",
    "quote_horizon_s",
    "tick_size",
    "level_size_shares",
    "quote_size",
    "p_fill",
    "stay_fraction",
    "fill_yield_usd_per_usd_per_day",
    "fill_horizon_s",
    "explicit_event_ts",
    "explicit_event_utc",
    "explicit_event_source",
    "days_left",
    "raw_market",
    "tags",
)


def _market_of(source: Any) -> dict[str, Any]:
    """A dict view of a candidate dict, a MarketSlot, or a MarketOpportunity."""
    if isinstance(source, dict):
        return source
    market = getattr(source, "market", None)
    if isinstance(market, dict):
        return market
    cached = getattr(source, "_exit_gate_market", None)
    if isinstance(cached, dict):
        return cached
    view: dict[str, Any] = {}
    for field_name in _OBJECT_MARKET_FIELDS:
        value = getattr(source, field_name, None)
        if value is not None:
            view[field_name] = value
    measured = getattr(source, "measured_inputs", None)
    if isinstance(measured, dict):
        for key in (
            "p_fill",
            "stay_fraction",
            "fill_yield_usd_per_usd_per_day",
            "fill_horizon_s",
            "expected_fills_per_day",
        ):
            if key not in view and measured.get(key) is not None:
                view[key] = measured[key]
    try:
        setattr(source, "_exit_gate_market", view)
    except (AttributeError, TypeError):
        pass
    return view


def _engine_of(source: Any, engine: Any) -> Any:
    return engine if engine is not None else getattr(source, "engine", None)


def _stored(source: Any, name: str) -> Any:
    if isinstance(source, dict):
        return source.get(name)
    return getattr(source, name, None)


def _store(source: Any, name: str, value: Any) -> None:
    if isinstance(source, dict):
        source[name] = value
        return
    try:
        setattr(source, name, value)
    except (AttributeError, TypeError):
        pass


def _parse_ts(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = _num(value)
        return number if number and number > 0.0 else None
    text = str(value).strip()
    if not text:
        return None
    try:
        from datetime import UTC, datetime

        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.timestamp()
    except ValueError:
        return None


def _tags(market: dict[str, Any]) -> tuple[str, ...]:
    raw = market.get("tags")
    if raw is None:
        raw_market = market.get("raw_market")
        raw = raw_market.get("tags") if isinstance(raw_market, dict) else None
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,)
    out: list[str] = []
    for item in raw:
        if isinstance(item, dict):
            label = item.get("label") or item.get("slug") or item.get("name")
        else:
            label = item
        if label:
            out.append(str(label))
    return tuple(out)


def _category(market: dict[str, Any], question: str) -> str:
    category = str(market.get("category") or "").strip()
    return category or infer_market_category(question)


def _log_resolution(
    condition_id: str,
    question: str,
    ts: float,
    source: str,
    confidence: float,
    market: dict[str, Any] | None = None,
) -> None:
    """Log a resolution source/confidence once per market (late/conflicted visible)."""
    key = condition_id or question
    if key in _RESOLUTION_LOGGED:
        return
    _RESOLUTION_LOGGED.add(key)
    at_risk = _num((market or {}).get("allocated_capital_usd")) or 0.0
    if at_risk <= 0.0:
        # Screening derivation: no capital rides on this boundary yet, so
        # there is no operator event to warn about (startup screening
        # derives ~3,000 of these in seconds). Held/funded evaluations set
        # allocated_capital_usd on the gate view and log below; screened-out
        # markets surface via gate rejection counts instead.
        return
    if (
        source.endswith("_conflict")
        or source.endswith("_later")
        or source.endswith("unanchored")
        or confidence <= 0.80
    ):
        log.warning(
            f"[EXIT GATE] resolution for {key[:12]} from {source} "
            f"(confidence={confidence:.2f}, ts={ts:.0f}): question and venue date "
            "disagree or the venue bound is late; using the earlier deterministic date."
        )
    else:
        log.debug(
            f"[EXIT GATE] resolution for {key[:12]} from {source} "
            f"(confidence={confidence:.2f}, ts={ts:.0f})"
        )


def _resolution_ts(
    market: dict[str, Any],
    question: str,
    now: float,
    condition_id: str = "",
) -> float:
    """Deterministic resolution timestamp; ``nan`` when no usable date exists.

    :func:`market_end.resolve_market_end` is the single authority.  The
    candidate's scanner date is only an *input* to it: an intraday clock
    window the day+month parser cannot express, or the scanner's own parse.
    It is capped by Gamma's ``endDate`` (the venue close) and by the question
    date there, so a candidate date can never extend the boundary past the
    venue's own close.  A missing date stays missing and the kernel fails safe.
    """
    explicit_source = str(market.get("explicit_event_source") or "")
    explicit_ts: float | None = None
    if explicit_source != "market_end_date":
        explicit_ts = _first_num(market, ("explicit_event_ts",))
        if explicit_ts is None or explicit_ts <= 0.0:
            explicit_ts = _parse_ts(market.get("explicit_event_utc"))
        if explicit_ts is not None and explicit_ts <= 0.0:
            explicit_ts = None

    from polymarketbot.strategy.reward.market_end import resolve_market_end

    gamma_row = market.get("raw_market")
    date_keys = ("endDate", "end_date", "endDateIso", "end_date_iso")
    if isinstance(gamma_row, dict):
        # A resolved market can carry a minimal ``raw_market`` plus its own
        # authoritative ``end_date_iso`` at the top level. Preferring the
        # bare dict dropped the only date the market had.
        if not any(gamma_row.get(key) for key in date_keys):
            top_level = {
                key: market[key]
                for key in date_keys
                if market.get(key) is not None
            }
            if top_level:
                gamma_row = {**gamma_row, **top_level}
    elif any(market.get(key) for key in date_keys):
        gamma_row = market
    try:
        estimate = resolve_market_end(
            question, gamma_row, now, question_hint_ts=explicit_ts
        )
    except (TypeError, ValueError):
        estimate = None
    if estimate is not None and estimate.ts is not None and float(estimate.ts) > 0.0:
        ts = float(estimate.ts)
        _log_resolution(condition_id, question, ts, estimate.source, float(estimate.confidence), market)
        if str(estimate.source).endswith("unanchored"):
            # The question names a resolution event (a nomination decided at a
            # convention) that precedes the venue's padded date, and the class
            # cohort is too small to apply a measured lag. An unanchored
            # boundary understates hazard; return missing so the kernel exits.
            log.debug(
                f"[EXIT GATE] {condition_id[:12]}: resolution boundary unanchored "
                "for this question class; treating time-to-resolution as missing"
            )
            return _NAN
        return ts
    return _NAN


def _mid_of(market: dict[str, Any]) -> float:
    mid = _first_num(market, ("real_mid", "mid_yes", "mid_price", "mid"))
    return mid if mid is not None and 0.0 < mid < 1.0 else _NAN


def _held_notional(engine: Any, mid: float) -> tuple[float, float, float, float, float] | None:
    """``(net notional, gross notional, total shares, net shares, leg mid)``.

    Adverse selection and resolution jumps price the *directional* residual: an
    equal YES/NO pair is worth $1 at resolution regardless of the midpoint, so
    only ``abs(yes - no)`` is at risk.  The net notional is that residual
    marked at its own leg (YES mid when YES-heavy, NO mid when NO-heavy); the
    gross pair notional is not a directional exposure and must not be charged
    as one, but it remains the capital on which the reward accrues.  Total
    shares stay available for flatten sizing.
    """
    if engine is None or not math.isfinite(mid):
        return None
    yes = _num(getattr(engine, "shares_yes", None))
    no = _num(getattr(engine, "shares_no", None))
    if yes is None or no is None:
        getter = getattr(engine, "get_position", None)
        if getter is None:
            return None
        try:
            position = getter()
        except Exception:  # noqa: BLE001 - an unread position is missing data
            return None
        yes = _num(getattr(position, "shares_yes", None))
        no = _num(getattr(position, "shares_no", None))
    if yes is None or no is None:
        return None
    yes = max(0.0, yes)
    no = max(0.0, no)
    net_shares = abs(yes - no)
    leg_mid = mid if yes >= no else 1.0 - mid
    gross_notional = yes * mid + no * (1.0 - mid)
    return net_shares * leg_mid, gross_notional, yes + no, net_shares, leg_mid


def _planned_notional(source: Any, market: dict[str, Any], mid: float) -> float | None:
    if not math.isfinite(mid):
        return None
    quote_size = _first_num(market, ("quote_size",))
    if quote_size is None:
        quote_size = _num(getattr(source, "quote_sz", None))
    if quote_size is not None and quote_size > 0.0:
        return quote_size * mid
    allocated = _first_num(market, ("allocated_capital_usd",))
    if allocated is None:
        allocated = _num(getattr(source, "allocated_capital_usd", None))
    if allocated is not None and allocated > 0.0:
        return allocated / 2.0
    capital_required = _first_num(market, ("capital_required",))
    if capital_required is not None and capital_required > 0.0:
        return capital_required / 2.0
    # A candidate that publishes only its venue minimum still has a measured
    # planned position: the smallest quotable leg at the mark.
    min_size = _first_num(market, ("min_size", "rewards_min_size"))
    if min_size is not None and min_size > 0.0:
        return min_size * mid
    return None


def _share_count(held_shares: float, notional: float, mid: float) -> float:
    shares = max(0.0, held_shares)
    if math.isfinite(mid) and mid > 0.0 and math.isfinite(notional):
        shares = max(shares, max(0.0, notional) / mid)
    return shares


def _measured_clob_rtt_s(engine: Any) -> float | None:
    """This engine's measured CLOB round trip in seconds, or ``None``.

    The persisted ``data/derived/clob_rtt.json`` p50 is deliberately not a
    substitute: it is a different process's sample on a different network, not
    this venue's round trip now.  Sources, in order: the engine's realized
    place/cancel flight (``_venue_rtt_s``, which itself falls back to the
    client's own ``GET /time`` sample and probe), the client's
    ``last_clob_rtt_ms``, then a live ``measure_clob_rtt_ms()``.

    ``0.0`` when there is no wire to pay (no engine, or a dry-run/offline
    double).  A real venue that cannot be timed returns ``None`` so the caller
    refuses to price the flatten at zero latency.
    """
    if engine is None:
        return 0.0
    venue = getattr(engine, "_venue_rtt_s", None)
    if callable(venue):
        try:
            return _num(venue())
        except Exception:  # noqa: BLE001 - a failed measurement is unmeasured
            return None
    client = getattr(engine, "clob_client", None)
    if client is None:
        return 0.0
    if getattr(engine, "dry_run", True) or getattr(client, "dry_run", False):
        # A simulated venue has no wire to pay a round trip on.
        return 0.0
    has_sample = hasattr(client, "last_clob_rtt_ms")
    probe = getattr(client, "measure_clob_rtt_ms", None)
    if not has_sample and not callable(probe):
        return 0.0
    for value in (
        getattr(engine, "_last_clob_rtt_ms", None),
        getattr(client, "last_clob_rtt_ms", None),
    ):
        milliseconds = _num(value)
        if milliseconds is not None and milliseconds > 0.0:
            return milliseconds / 1000.0
    if callable(probe):
        try:
            milliseconds = _num(probe())
        except Exception:  # noqa: BLE001 - a failed probe is unmeasured
            milliseconds = None
        if milliseconds is not None and milliseconds > 0.0:
            return milliseconds / 1000.0
    return None

def _measured_taker_delay_s(engine: Any) -> float | None:
    """This engine's measured taker delay in seconds, or ``None``.

    Mirrors the deskew engine's own flight accounting: the taker delay is
    whatever the venue measured for this engine (``_taker_delay_s``), and an
    unmeasured delay refuses the taker route rather than pricing it at zero.
    """
    if engine is None:
        return None
    fn = getattr(engine, "_taker_delay_s", None)
    if not callable(fn):
        return None
    try:
        value = float(fn())
    except Exception:  # noqa: BLE001 - a failed measurement is unmeasured
        return None
    return value if math.isfinite(value) and value >= 0.0 else None



def _expected_fill_wait_s(horizon_s: float, p_fill: float) -> float | None:
    """Exponential expected wait from a measured horizon fill probability."""
    if not (math.isfinite(horizon_s) and horizon_s > 0.0):
        return None
    if not (math.isfinite(p_fill) and 0.0 < p_fill < 1.0):
        return None
    return -horizon_s / math.log1p(-p_fill)


@lru_cache(maxsize=1)
def _quote_fill_table() -> Any:
    from polymarketbot.strategy.reward.measurement import load_quote_fill_horizon

    return load_quote_fill_horizon()


def _measured_fill_rate(
    market: dict[str, Any],
) -> tuple[float, float] | None:
    """``(p_fill, horizon_s)`` from candidate telemetry, else the tape table."""
    p_fill = _first_num(market, ("p_fill",))
    horizon_s = _first_num(market, ("fill_horizon_s",))
    if p_fill is not None and horizon_s is not None:
        return p_fill, horizon_s
    tick = _first_num(market, ("tick_size",))
    flow = _first_num(market, ("min_size", "rewards_min_size"))
    if tick is None or tick <= 0.0 or flow is None or flow <= 0.0:
        return None
    try:
        table = _quote_fill_table()
    except (OSError, ValueError, TypeError):
        return None
    bound = table.horizon_bound(tick, flow)
    if bound is None:
        return None
    lam = _first_num(market, ("intensity_lambda_day",))
    if lam is not None and lam > 0.0:
        # Per-market posterior mean fills/day at the table horizon:
        # the market's own measured pace, not the cohort cell.
        return 1.0 - math.exp(-lam * float(bound) / 86_400.0), bound
    measured = table.p_fill(bound, tick, flow)
    if measured is None:
        return None
    return measured, bound


def _time_to_flatten_s(
    source: Any,
    market: dict[str, Any],
    shares: float,
    mid: float,
    *,
    held_shares: float = 0.0,
    rtt_s: float | None = 0.0,
    taker_delay_s: float | None = None,
) -> float | None:
    """Measured time to clear ``shares``, or ``None`` when the telemetry is absent."""
    if shares <= 0.0:
        return 0.0
    quote_size = _first_num(market, ("quote_size",))
    if quote_size is None:
        quote_size = _num(getattr(source, "quote_sz", None))
    if quote_size is None:
        quote_size = _first_num(market, ("min_size", "rewards_min_size"))
    rate = _measured_fill_rate(market)
    if quote_size is None or quote_size <= 0.0 or rate is None:
        return None
    p_fill, horizon_s = rate
    # Taker route: crossing the touch clears up to the measured touch depth
    # (``level_size_shares``) in one measured flight (RTT + taker delay);
    # any remainder beyond that depth waits on passive fills at the measured
    # rate. The EV already charges the crossing cost on this route, so the
    # lead time must price the fastest *available* unwind, not only the
    # passive one - otherwise quiet free-LR markets (near-zero fill rate,
    # deep book) are excluded by construction.
    depth = _first_num(market, ("level_size_shares",))
    taker_flight_s: float | None = None
    if (
        rtt_s is not None
        and taker_delay_s is not None
        and math.isfinite(rtt_s)
        and math.isfinite(taker_delay_s)
        and depth is not None
        and depth > 0.0
    ):
        taker_flight_s = float(rtt_s) + float(taker_delay_s)
    if p_fill <= 0.0:
        # A measured zero fill probability means a resting quote never builds
        # inventory; there is nothing to flatten.  With held inventory the
        # passive route is closed, but a taker flight that covers the whole
        # position at the touch still unmeasured-flow markets safely.
        if held_shares <= 0.0:
            return 0.0
        if taker_flight_s is not None and depth is not None and depth >= shares:
            return taker_flight_s
        return None
    wait_s = _expected_fill_wait_s(horizon_s, p_fill)
    if wait_s is None:
        return None
    if rtt_s is None:
        # A real venue that cannot be timed is a missing measurement; the
        # kernel must refuse rather than price the unwind at zero latency.
        return None
    fills_needed = max(1, math.ceil(shares / quote_size - 1e-9))
    total_s = fills_needed * wait_s
    if math.isfinite(rtt_s) and rtt_s > 0.0:
        total_s += rtt_s
    if taker_flight_s is not None and depth is not None:
        taker_total_s = taker_flight_s
        remainder = shares - depth
        if remainder > 0.0:
            taker_total_s += max(1, math.ceil(remainder / quote_size - 1e-9)) * wait_s
        total_s = min(total_s, taker_total_s)
    return total_s


def _modelled_share(
    market: dict[str, Any],
    notional: float,
    mid: float,
) -> tuple[float | None, float | None]:
    """``(pool share at ``notional``, model-implied daily reward)``."""
    pool = _first_num(
        market, ("daily_pool", "daily_reward", "rewards_daily_rate", "rate_per_day", "daily_reward_rate")
    )
    competing = _first_num(
        market,
        (
            "conservative_competing_score",
            "competing_score",
            "competing_depth",
            "competing_score_override",
        ),
    )
    max_spread = _first_num(market, ("max_spread", "rewards_max_spread", "max_spread_cents"))
    offset = _first_num(market, ("spread_offset_cents",))
    tick = _first_num(market, ("tick_size",))
    if offset is None and tick is not None:
        offset = tick * 100.0 / 2.0
    if pool is None or competing is None or max_spread is None or offset is None:
        return None, None
    score_per_usd = _first_num(market, ("score_per_usd",))
    if score_per_usd is None:
        pair_cost = _first_num(market, ("capital_per_share", "pair_cost"))
        if pair_cost is None or pair_cost <= 0.0:
            pair_cost = 1.0
        score_per_usd = 1.0 / pair_cost
    alpha = calculate_alpha(max_spread, offset) * score_per_usd
    if alpha <= 0.0 or competing <= 0.0 or pool <= 0.0:
        return None, None
    user_score = alpha * max(0.0, notional)
    denom = competing + user_score
    if denom <= 0.0:
        return None, None
    share = user_score / denom
    payout = evaluate_market_payout(max(0.0, notional), pool, competing, alpha)
    return share, payout


def _hourly_lr_yield_usd(
    source: Any,
    market: dict[str, Any],
    engine: Any,
    mid: float,
    notional: float,
) -> float:
    """Measured hourly reward payout, else ``nan`` (kernel must fail safe)."""
    if engine is not None:
        daily: float | None = None
        last = getattr(engine, "_last_reward_epoch", None)
        if isinstance(last, dict):
            daily = _num(last.get("projected_daily_usd"))
        if daily is None:
            getter = getattr(engine, "get_current_daily_yield", None)
            if getter is not None:
                try:
                    daily = _num(getter())
                except Exception:  # noqa: BLE001 - unmeasured yield stays missing
                    daily = None
        if daily is not None:
            # Only a *positive* epoch projection is a measurement of payout. A
            # zero read is either the pre-accrual path or our own halted quotes,
            # and returning it would evict every freshly funded slot before its
            # first accrual window exists; fall through to the selection yield.
            if daily > 0.0:
                return daily / 24.0
            # A zero read while nothing rests measures our own cancelled
            # quotes (a breaker trip or a drain), not the market's payout:
            # fall through to the candidate's measured reward instead of
            # evicting the market on the engine's silence.

    # The slot's selection-time payout: the allocator's allocated capital against this
    # measured number, so it is evidence, not a guess.
    slot_expected = _num(getattr(source, "expected_daily_usd", None))
    if slot_expected is not None and slot_expected > 0.0:
        return slot_expected / 24.0

    for key in (
        "daily_reward_payout",
        "raw_daily_payout",
        "opt_reward_daily",
        "expected_payout_usd",
        "conservative_net_daily",
        "net_expected_yield",
    ):
        daily = _first_num(market, (key,))
        if daily is not None and daily > 0.0:
            return daily / 24.0

    per_dollar = _first_num(market, ("net_yield_per_dollar",))
    if per_dollar is not None and per_dollar > 0.0 and notional > 0.0:
        return per_dollar * notional / 24.0

    if math.isfinite(mid):
        share, payout = _modelled_share(market, notional, mid)
        stay = _first_num(market, ("stay_fraction",))
        if payout is not None and stay is not None and stay >= 0.0:
            return payout * stay / 24.0
    return _NAN


def _live_spread_cents(engine: Any, market: dict[str, Any]) -> float | None:
    if engine is not None:
        getter = getattr(engine, "get_best_bid_ask", None)
        if getter is not None:
            try:
                bid, ask = getter("YES")
            except Exception:  # noqa: BLE001 - an unread book is missing data
                bid = ask = None
            if bid is not None and ask is not None:
                spread = (float(ask) - float(bid)) * 100.0
                return spread if math.isfinite(spread) and spread >= 0.0 else None
    return _first_num(market, ("touch_spread_cents", "spread_cents"))


def _live_pool_share(engine: Any) -> float | None:
    if engine is None:
        return None
    last = getattr(engine, "_last_reward_epoch", None)
    if not isinstance(last, dict):
        return None
    pct = _num(last.get("pool_share_pct"))
    if pct is None:
        return None
    return pct / 100.0


def _live_kyle_lambda(
    engine: Any, market: dict[str, Any], now: float
) -> tuple[float | None, float | None]:
    """The engine's live ``(lambda, baseline)``, or a logged missing pair.

    The engine measures the lambda from its own book and trade stream
    (``live.kyle.KyleLambdaTracker``) with the fitter's through-origin slope per
    market-hour window.  A scanner-provided ``kyle_lambda`` field is not a live
    producer and is deliberately not read.  Without two completed windows the
    fitter's baseline does not exist, so the breaker is skipped and the reason
    is logged instead of comparing the reading with itself.
    """
    condition_id = str(market.get("condition_id") or "")
    engine_cid = str(getattr(engine, "condition_id", "") or "")
    if engine is None:
        # Candidate screening: no engine, no position, no breaker to
        # disable. Screening is not a breaker event — return unmeasured
        # silently. Live slot evaluation passes its own engine and still
        # logs below when its tape is genuinely insufficient.
        return None, None
    getter = getattr(engine, "kyle_lambda_reading", None)
    value: float | None = None
    baseline: float | None = None
    reason = ""
    if getter is None:
        reason = "engine publishes no live Kyle lambda"
    elif engine_cid and condition_id and engine_cid != condition_id:
        # Another slot's engine during screening: likewise not this
        # market's breaker state. Silent for the same reason.
        return None, None
    else:
        reading: Any = None
        try:
            reading = getter("YES", now=now)
        except TypeError:
            try:
                reading = getter("YES")
            except Exception:  # noqa: BLE001 - an unreadable reading is missing data
                reading = None
        except Exception:  # noqa: BLE001 - telemetry must not block the gate
            reading = None
        windows = reading.get("kyle_windows") if isinstance(reading, dict) else None
        if isinstance(reading, dict):
            value = _num(reading.get("kyle_lambda"))
            baseline = _num(reading.get("kyle_lambda_baseline"))
        if value is None:
            reason = (
                f"no completed 5-minute window with signed flow yet (windows={windows})"
            )
        elif baseline is None:
            reason = f"baseline needs >=2 completed 5-minute windows (windows={windows})"
        elif baseline <= 0.0:
            reason = f"measured baseline {baseline:.6g} is not positive"

    if reason:
        if _KYLE_LOGGED.get(condition_id) != reason:
            _KYLE_LOGGED[condition_id] = reason
            # INFO, once per (cid, reason) per process: a breaker that is
            # disabled until 2 completed windows exist is the normal startup
            # state, not a warning (operator directive 2026-12-13 superseding
            # the same-day WARNING decision).
            log.info(
                f"[EXIT GATE] {condition_id[:12] or 'market'} Kyle breaker "
                f"disabled: {reason}"
            )
    else:
        _KYLE_LOGGED.pop(condition_id, None)
    return value, baseline


@lru_cache(maxsize=1)
def _derived_gamma_record() -> dict[str, Any] | None:
    """Load the measured allocator-implied risk aversion, once per process.

    ``data/derived/exit_gamma.json`` is written by
    ``polymarketbot.tools.derive_exit_gamma`` by inverting the allocator's MILP
    condition at the size it actually allocated.  The provenance (market, size,
    marginal reward, sigma model and formula) is logged here and carried in
    the artifact; an unreadable/invalid artifact is treated as missing so the
    gate falls through to the labeled preference or a conservative exit.
    """
    try:
        payload = json.loads(_GAMMA_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    gamma = _num(payload.get("gamma_per_usd"))
    if gamma is None or gamma <= 0.0:
        log.warning(
            f"[EXIT GATE] invalid gamma in {_GAMMA_PATH}: "
            f"{payload.get('gamma_per_usd')!r}"
        )
        return None
    log.info(
        f"[EXIT GATE] inventory variance gamma={gamma:.6g} 1/$ "
        f"from {_GAMMA_PATH}: {payload.get('basis') or payload.get('definition') or 'no basis'}"
    )
    return payload


@lru_cache(maxsize=1)
def _risk_appetite_usd() -> float | None:
    """Documented risk appetite from ``configs/risk.yaml``, or ``None``.

    This is an explicit human preference, not a measurement; the caller labels
    any coefficient derived from it.  A missing config value is missing data.
    """
    try:
        import yaml
    except ImportError:  # pragma: no cover - PyYAML is a project dependency
        return None
    try:
        payload = yaml.safe_load(_RISK_CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    section = payload.get("settlement_harvester")
    if not isinstance(section, dict):
        return None
    appetite = _num(section.get("risk_appetite_usd"))
    if appetite is None or appetite <= 0.0:
        return None
    log.info(
        f"[EXIT GATE] inventory variance fallback gamma from documented risk "
        f"appetite ${appetite:.2f} ({_RISK_CONFIG_PATH})"
    )
    return appetite


def _modelled_marginal_yield_per_dollar_day(
    market: dict[str, Any], capital: float | None
) -> float | None:
    """Allocator marginal reward at ``capital``: dR/dc * stay + fill, per day.

    Uses the measured pool, competing score and score-per-dollar the allocator
    itself consumes.  Missing pieces return ``None``; nothing is defaulted to a
    fabricated yield.
    """
    if capital is None or capital <= 0.0:
        return None
    pool = _first_num(market, ("daily_pool", "daily_reward", "rate_per_day", "daily_reward_rate"))
    competing = _first_num(
        market,
        (
            "conservative_competing_score",
            "competing_score",
            "competing_depth",
            "competing_score_override",
        ),
    )
    max_spread = _first_num(market, ("max_spread", "rewards_max_spread", "max_spread_cents"))
    offset = _first_num(market, ("spread_offset_cents",))
    tick = _first_num(market, ("tick_size",))
    if offset is None and tick is not None:
        offset = tick * 100.0 / 2.0
    if pool is None or competing is None or max_spread is None or offset is None:
        return None
    score_per_usd = _first_num(market, ("score_per_usd",))
    if score_per_usd is None:
        pair_cost = _first_num(market, ("capital_per_share", "pair_cost"))
        if pair_cost is None or pair_cost <= 0.0:
            return None
        score_per_usd = 1.0 / pair_cost
    alpha = calculate_alpha(max_spread, offset) * score_per_usd
    if alpha <= 0.0:
        return None
    stay = _first_num(market, ("stay_fraction",))
    fill = _first_num(market, ("fill_yield_usd_per_usd_per_day",))
    try:
        marginal = marginal_total_yield(
            capital,
            pool,
            competing,
            alpha,
            stay if stay is not None else 1.0,
            fill if fill is not None else 0.0,
        )
    except (TypeError, ValueError):
        return None
    return marginal if math.isfinite(marginal) and marginal > 0.0 else None


def _gamma_per_usd(
    market: dict[str, Any],
    *,
    tau_hours: float,
    sigma_p_hour: float | None,
    inventory_shares: float,
) -> tuple[float | None, str]:
    """Risk-aversion coefficient and its provenance label.

    Priority: a live inversion on this candidate's own measured marginal
    reward at the *held* size (the allocator's MILP condition at the inventory
    actually carried), then the persisted allocator marginal inversion
    (``data/derived/exit_gamma.json``, a measured default for candidates that
    lack the live inputs), then the explicitly labeled ``configs/risk.yaml``
    appetite.  ``(None, "")`` means unidentifiable; the kernel then exits
    conservatively when inventory is held.

    The live inversion is first on purpose: the persisted artifact was fitted
    at one measured allocation, and a fixed gamma applied to a much larger
    inventory overstates the variance term by the size ratio.  Inverting at the
    held size keeps ``1/2 * gamma * sigma^2 * q^2`` equal to half the marginal
    reward at that size, which is the scale-consistent MILP condition.
    """
    if sigma_p_hour is not None and inventory_shares > 0.0:
        allocated = _first_num(
            market, ("allocated_capital_usd", "existing_capital_usd", "current_invested_usd")
        )
        capital_per_share = _first_num(market, ("capital_per_share", "pair_cost"))
        if allocated is None and capital_per_share is not None and capital_per_share > 0.0:
            allocated = inventory_shares * capital_per_share
        marginal_day = _first_num(market, ("marginal_yield_per_dollar_day",))
        if marginal_day is None:
            marginal_day = _modelled_marginal_yield_per_dollar_day(market, allocated)
        if marginal_day is not None and capital_per_share is not None:
            marginal_share_hour = marginal_reward_per_share_usd_hour(
                marginal_yield_per_dollar_day=marginal_day,
                capital_per_share=capital_per_share,
            )
            gamma = gamma_per_usd_from_milp(
                marginal_reward_per_share_usd_hour=marginal_share_hour,
                sigma_p_hour=sigma_p_hour,
                inventory_shares=inventory_shares,
            )
            if gamma is not None:
                return gamma, "candidate_marginal_milp"

    record = _derived_gamma_record()
    if record is not None:
        gamma = _num(record.get("gamma_per_usd"))
        if gamma is not None and gamma > 0.0:
            return gamma, str(record.get("source") or "data/derived/exit_gamma.json")

    if sigma_p_hour is None or inventory_shares <= 0.0:
        return None, ""

    appetite = _risk_appetite_usd()
    if appetite is not None:
        gamma = risk_appetite_gamma_per_usd(
            risk_appetite_usd=appetite,
            sigma_p_hour=sigma_p_hour,
            inventory_shares=inventory_shares,
            tau_hours=tau_hours,
        )
        if gamma is not None:
            return gamma, "risk_appetite_usd_preference"
    return None, ""


def _sigma_p_hour(
    classification: str,
    *,
    market: dict[str, Any],
    mid: float,
    tau_hours: float,
    category: str,
    question: str,
    tags: tuple[str, ...],
) -> float | None:
    """Model-implied contract price standard deviation per hour.

    The bucket that classifies the payoff supplies the sigma: the digital's
    ``phi(d2)/sqrt(tau)`` for a diffusive underlying, the measured realised
    variance of the schedule bucket, and the first-passage jump variance for
    deadline/open-ended markets.  A missing measurement returns ``None``.
    """
    if classification == "diffusive":
        return binary.contract_sigma_hour(
            mid=mid,
            tau_hours=tau_hours,
            spot=_first_num(market, ("underlying_spot", "spot", "index_price")),
            strike=_first_num(market, ("underlying_strike", "strike", "threshold")),
            iv=_first_num(market, ("underlying_iv", "iv", "implied_volatility")),
        )
    if classification == "scheduled":
        schedule_category = _schedule_category(category, question, tags)
        variance = schedule.realized_var_per_hour(
            category=schedule_category, tau_hours=tau_hours
        )
    else:
        variance = deadline.jump_variance_per_hour(mid=mid, tau_hours=tau_hours)
    if variance is None or variance <= 0.0:
        return None
    sigma = math.sqrt(variance)
    return sigma if math.isfinite(sigma) and sigma > 0.0 else None


def build_inputs(
    candidate_or_slot: Any,
    now: float,
    *,
    engine: Any = None,
) -> MarketExitInputs:
    """Assemble one :class:`MarketExitInputs` from a candidate, slot or market."""
    market = _market_of(candidate_or_slot)
    engine = _engine_of(candidate_or_slot, engine)
    question = str(market.get("question") or "")
    condition_id = str(market.get("condition_id") or "")
    tags = _tags(market)
    category = _category(market, question)
    underlying_spot = _first_num(market, ("underlying_spot", "spot", "index_price"))
    underlying_strike = _first_num(market, ("underlying_strike", "strike", "threshold"))
    underlying_iv = _first_num(market, ("underlying_iv", "iv", "implied_volatility"))
    underlying_values = (underlying_spot, underlying_strike, underlying_iv)
    if all(value is not None and value > 0.0 for value in underlying_values):
        underlying_measured: bool | None = True
    elif any(value is not None for value in underlying_values):
        underlying_measured = False
    else:
        underlying_measured = None
    classification = classify_payoff(
        question=question, tags=tags, underlying_measured=underlying_measured
    )
    class_cutoff = _class_cutoff_hours(classification, category, question, tags)
    resolution_ts = _resolution_ts(market, question, now, condition_id)
    mid = _mid_of(market)
    tau_hours = (resolution_ts - float(now)) / _SECONDS_PER_HOUR

    held = _held_notional(engine, mid) if engine is not None else None
    (
        held_notional,
        held_gross_notional,
        held_total_shares,
        held_net_shares,
        inventory_leg_mid,
    ) = held if held is not None else (None, None, 0.0, 0.0, mid)
    planned = _planned_notional(candidate_or_slot, market, mid)
    if held_total_shares > 0.0:
        # A held book is priced at its *net directional* exposure: a balanced
        # YES/NO pair carries no resolution jump risk, only the residual does.
        position_notional = held_notional
    elif planned is not None:
        # While flat, the planned quote is the size that will be at risk.
        position_notional = planned
    else:
        position_notional = held_notional
    if position_notional is None:
        position_notional = _NAN
    # Rewards accrue on the capital that is actually quoting: the gross pair
    # notional while holding, else the planned quote.  This is deliberately
    # *not* the directional residual used for adverse loss.
    reward_notional = (
        held_gross_notional if held_total_shares > 0.0 and held_gross_notional is not None
        else position_notional
    )

    shares = _share_count(held_net_shares, position_notional, mid)
    time_to_flatten = _time_to_flatten_s(
        candidate_or_slot,
        market,
        shares,
        mid,
        held_shares=held_net_shares,
        rtt_s=_measured_clob_rtt_s(engine),
        taker_delay_s=_measured_taker_delay_s(engine),
    )

    # The variance term prices *held* inventory, not the planned quote: a flat
    # book contributes zero, so gamma/sigma are only required once shares are
    # actually held.
    inventory_shares = max(0.0, float(held_net_shares))
    # The sigma is the held leg's own price process: YES inventory is priced
    # off the YES mid, NO inventory off the NO mid (1 - YES mid).  The payout
    # is symmetric, so using the wrong leg would invert P away from the
    # inventory that actually carries the jump.
    sigma_p_hour = _sigma_p_hour(
        classification,
        market=market,
        mid=inventory_leg_mid if inventory_shares > 0.0 else mid,
        tau_hours=tau_hours,
        category=category,
        question=question,
        tags=tags,
    )
    gamma_per_usd, gamma_basis = _gamma_per_usd(
        market,
        tau_hours=tau_hours,
        sigma_p_hour=sigma_p_hour,
        inventory_shares=inventory_shares,
    )
    if inventory_shares > 0.0:
        key = f"{condition_id}:{gamma_basis}"
        if key not in _GAMMA_LOGGED:
            _GAMMA_LOGGED.add(key)
            if gamma_per_usd is not None:
                log.info(
                    f"[EXIT GATE] {condition_id[:12] or question[:12]} inventory variance: "
                    f"shares={inventory_shares:.2f} sigma_p_hour="
                    f"{sigma_p_hour if sigma_p_hour is not None else 'missing'} "
                    f"gamma={gamma_per_usd:.6g} 1/$ basis={gamma_basis or 'missing'}"
                )
            else:
                log.warning(
                    f"[EXIT GATE] {condition_id[:12] or question[:12]} holds "
                    f"{inventory_shares:.2f} shares but sigma_p_hour="
                    f"{sigma_p_hour if sigma_p_hour is not None else 'missing'} and "
                    f"gamma={gamma_per_usd if gamma_per_usd is not None else 'missing'}: "
                    "inventory variance unquantified, exiting conservatively"
                )

    spread_cents = _live_spread_cents(engine, market)
    spread_baseline = _num(_stored(candidate_or_slot, "_exit_spread_baseline_cents"))
    if spread_baseline is None and spread_cents is not None:
        _store(candidate_or_slot, "_exit_spread_baseline_cents", spread_cents)
        spread_baseline = spread_cents

    pool_share = _live_pool_share(engine)
    pool_baseline = _num(_stored(candidate_or_slot, "_exit_pool_share_baseline"))
    if pool_baseline is None and math.isfinite(mid) and reward_notional > 0.0:
        modelled, _payout = _modelled_share(market, reward_notional, mid)
        if modelled is not None:
            _store(candidate_or_slot, "_exit_pool_share_baseline", modelled)
            pool_baseline = modelled

    kyle_lambda, kyle_baseline = _live_kyle_lambda(engine, market, float(now))

    return MarketExitInputs(
        condition_id=condition_id,
        question=question,
        resolution_ts=resolution_ts,
        now_ts=float(now),
        mid=mid,
        hourly_lr_yield_usd=_hourly_lr_yield_usd(
            candidate_or_slot, market, engine, mid, reward_notional
        ),
        position_notional_usd=position_notional,
        time_to_flatten_s=time_to_flatten,
        tags=tags,
        category=category,
        class_cutoff_hours=(
            _num(market.get("class_cutoff_hours"))
            if market.get("class_cutoff_hours") is not None
            else class_cutoff
        ),
        underlying_spot=underlying_spot,
        underlying_strike=underlying_strike,
        underlying_iv=underlying_iv,
        underlying_measured=underlying_measured,
        kyle_lambda=kyle_lambda,
        kyle_lambda_baseline=kyle_baseline,
        spread_cents=spread_cents,
        spread_baseline_cents=spread_baseline,
        pool_share=pool_share,
        pool_share_baseline=pool_baseline,
        inventory_shares=inventory_shares,
        sigma_p_hour=sigma_p_hour,
        gamma_per_usd=gamma_per_usd,
    )


# ---------------------------------------------------------------------------
# calibration loaders (read once per process; artifacts are run-scoped)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _calibration_payload() -> dict[str, Any] | None:
    try:
        payload = json.loads(_CALIBRATION_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _read_micro_artifact(path: Path) -> dict[str, Any] | None:
    """Load the measured breaker artifact; ``None`` only when it is absent.

    An unreadable, non-JSON or schema-invalid artifact is an error: a run that
    looks calibrated when it is not must not silently disable the breakers.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValueError(f"exit microstructure artifact unreadable: {path}: {exc}") from exc
    try:
        payload = json.loads(raw)
    except ValueError as exc:
        raise ValueError(f"exit microstructure artifact is not valid JSON: {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"exit microstructure artifact is not an object: {path}")
    version = payload.get("schema_version")
    if version != _MICRO_SCHEMA_VERSION:
        raise ValueError(
            f"exit microstructure artifact schema_version={version!r}, "
            f"expected {_MICRO_SCHEMA_VERSION}: {path}"
        )
    if not isinstance(payload.get("thresholds"), dict) or not isinstance(
        payload.get("live_inputs"), dict
    ):
        raise ValueError(
            f"exit microstructure artifact lacks thresholds/live_inputs objects: {path}"
        )
    return payload


def _breaker_ratio(
    raw: dict[str, Any], provenance: dict[str, Any], field: str
) -> tuple[float | None, bool]:
    """``(ratio, is_p99)`` for one breaker, preferring the p99 spike cut.

    The breaker is a p99 spike cut (``BREAKER_RATIO_QUANTILE``).  Sources, in
    order: an explicit ``<field>_p99`` entry; the same ``<field>`` when its
    provenance says it was fitted at p99; the legacy p95 ``<field>`` (returned
    with ``is_p99=False`` so the caller can warn once and name the artifact).
    """
    ratio = _num(raw.get(f"{field}_p99"))
    if ratio is not None and ratio > 0.0:
        return ratio, True
    ratio = _num(raw.get(field))
    record = provenance.get(field)
    quantile = _num(record.get("quantile")) if isinstance(record, dict) else None
    if ratio is None or ratio <= 0.0:
        return ratio, False
    return ratio, quantile is not None and quantile >= BREAKER_RATIO_QUANTILE - 1e-9


def _micro_thresholds() -> MicrostructureThresholds | None:
    """Measured, live-available breaker ratios; reloaded when the file changes.

    Only breakers with a positive measured ratio *and* a live reading the
    production engine publishes are passed through.  The loaded set is logged
    once per artifact state; an absent artifact returns ``None`` (disabled),
    while a malformed one raises ``ValueError``.
    """
    global _MICRO_CACHE_KEY, _MICRO_CACHE_VALUE, _MICRO_LOGGED
    path = _MICRO_ARTIFACT_PATH
    try:
        stat = path.stat()
    except FileNotFoundError:
        key: tuple[str, int | None, int | None] = (str(path), None, None)
    except OSError as exc:
        raise ValueError(f"exit microstructure artifact unreadable: {path}: {exc}") from exc
    else:
        key = (str(path), stat.st_mtime_ns, stat.st_size)
    if _MICRO_CACHE_KEY == key:
        return _MICRO_CACHE_VALUE

    payload = _read_micro_artifact(path) if key[1] is not None else None
    active: list[str] = []
    disabled: list[str] = []
    legacy: list[str] = []
    if payload is None:
        thresholds = None
        disabled = [f"{field}: artifact absent" for field, _ in _MICRO_BREAKERS]
    else:
        raw = payload["thresholds"]
        live = payload["live_inputs"]
        provenance = payload.get("provenance")
        provenance = provenance if isinstance(provenance, dict) else {}
        values: dict[str, float | None] = {}
        for field, live_key in _MICRO_BREAKERS:
            ratio, is_p99 = _breaker_ratio(raw, provenance, field)
            if ratio is not None and not is_p99:
                legacy.append(field)
            available = live.get(live_key) is True
            if ratio is None or ratio <= 0.0:
                values[field] = None
                disabled.append(f"{field}: no measured ratio")
            elif not available:
                values[field] = None
                disabled.append(f"{field}: live input not published")
            else:
                values[field] = ratio
                active.append(field)
        thresholds = MicrostructureThresholds(**values)

    _MICRO_CACHE_KEY = key
    _MICRO_CACHE_VALUE = thresholds
    signature = (str(path), tuple(active), tuple(disabled), tuple(legacy))
    if signature != _MICRO_LOGGED:
        _MICRO_LOGGED = signature
        if legacy:
            log.warning(
                f"exit gate breaker artifact {path} carries {legacy} at p95 "
                f"(quantile {BREAKER_RATIO_QUANTILE:.2f} required): using the "
                "legacy p95 cut until the artifact is refit"
            )
        if active:
            log.info(
                f"exit gate microstructure breakers active={active} "
                f"disabled={disabled}"
            )
        else:
            log.log("NOTIFY", 
                "exit gate microstructure breakers disabled (no measured, "
                f"live-published breaker): {disabled}"
            )
    return thresholds


def _cutoff_value(raw: Any) -> float | None:
    if isinstance(raw, dict):
        for key in ("class_cutoff_hours", "cutoff_hours", "tau_base_hours", "cutoff"):
            value = _num(raw.get(key))
            if value is not None and value > 0.0:
                return value
        return None
    value = _num(raw)
    return value if value is not None and value > 0.0 else None


def _schedule_category(category: str, question: str, tags: tuple[str, ...]) -> str:
    text = f"{question} {' '.join(tags)}".lower()
    if any(word in text for word in ("earnings", "eps", "guidance", "revenue", "box office")):
        return "earnings"
    if any(
        word in text
        for word in ("fomc", "fed", "cpi", "inflation", "payroll", "gdp", "pce", "rate decision", "auction")
    ):
        return "macro"
    if any(word in text for word in ("election", "primary", "runoff", "referendum", "president", "senate", "vote")):
        return "politics"
    if any(
        word in text
        for word in ("nba", "nfl", "mlb", "nhl", "ufc", "game", "match", "playoff", "championship", "cup", "sports")
    ):
        return "sports"
    if any(word in text for word in ("btc", "bitcoin", "eth", "ethereum", "crypto", "solana")):
        return "crypto"
    known = {"earnings", "macro", "politics", "sports", "crypto", "other"}
    return category if category in known else "other"


@lru_cache(maxsize=1)
def _class_cutoffs() -> dict[str, float]:
    """Per-category measured cutoffs from the calibration artifact, if present."""
    payload = _calibration_payload()
    if payload is None:
        return {}
    out: dict[str, float] = {}
    block = (
        payload.get("category_cutoffs")
        or payload.get("class_cutoffs")
        or payload.get("cutoffs")
    )
    if isinstance(block, dict):
        for key, value in block.items():
            cutoff = _cutoff_value(value)
            if cutoff is not None and cutoff > 0.0:
                out[str(key)] = cutoff
    # The calibration writer groups the measured buckets under ``categories``;
    # ``cutoff_hours`` is the measured crossing (``None`` = insufficient data).
    categories = payload.get("categories")
    if isinstance(categories, dict):
        for key, value in categories.items():
            cutoff = _cutoff_value(value)
            if cutoff is not None and cutoff > 0.0:
                out[str(key)] = cutoff
    return out


def _class_cutoff_hours(
    classification: str,
    category: str,
    question: str,
    tags: tuple[str, ...],
) -> float | None:
    if classification != "scheduled":
        return None
    schedule_category = _schedule_category(category, question, tags)
    cutoffs = _class_cutoffs()
    for key in (schedule_category, category, "other"):
        value = cutoffs.get(key)
        if value is not None:
            return value
    # Forward-compatible with a loader that exposes a per-category helper.
    helper = getattr(schedule, "class_cutoff_hours", None)
    if callable(helper):
        try:
            return _num(helper(category=schedule_category))
        except TypeError:
            try:
                return _num(helper(schedule_category))
            except Exception:  # noqa: BLE001 - an unusable loader is missing data
                return None
        except Exception:  # noqa: BLE001
            return None
    return None


# ---------------------------------------------------------------------------
# components / overrides
# ---------------------------------------------------------------------------
def _deadline_component(inputs: MarketExitInputs) -> float | None:
    return deadline.expected_hourly_adverse_usd(
        mid=inputs.mid,
        tau_hours=inputs.tau_hours,
        position_notional_usd=inputs.position_notional_usd,
    )


def _binary_component(inputs: MarketExitInputs) -> float | None:
    return binary.expected_hourly_adverse_usd(
        mid=inputs.mid,
        tau_hours=inputs.tau_hours,
        spot=inputs.underlying_spot,
        strike=inputs.underlying_strike,
        iv=inputs.underlying_iv,
        position_notional_usd=inputs.position_notional_usd,
    )


def _schedule_component(inputs: MarketExitInputs) -> float | None:
    cutoff = inputs.class_cutoff_hours
    # The class cutoff is the far edge of the toxic pre-resolution window: it
    # gates the component to zero outside that window (the measured loss rate
    # there is not the market's current hazard).  Inside the window the rate
    # is priced at the live tau, so a market already deep in the steep part of
    # the curve exits earlier than the cutoff-edge price would.
    if cutoff is not None and math.isfinite(inputs.tau_hours) and inputs.tau_hours > cutoff:
        return 0.0
    return schedule.expected_hourly_adverse_usd(
        mid=inputs.mid,
        tau_hours=inputs.tau_hours,
        class_cutoff_hours=cutoff,
        position_notional_usd=inputs.position_notional_usd,
        category=_schedule_category(inputs.category, inputs.question, inputs.tags),
    )


# Static component/override tuples: the hot path allocates only the decision.
_DIFFUSIVE_COMPONENTS = (_binary_component,)
_SCHEDULED_COMPONENTS = (_schedule_component,)
_DEADLINE_COMPONENTS = (_deadline_component,)


def _components_for(classification: str) -> tuple[Any, ...]:
    if classification == "diffusive":
        return _DIFFUSIVE_COMPONENTS
    if classification == "scheduled":
        return _SCHEDULED_COMPONENTS
    # deadline and open-ended both use the first-passage hazard against the
    # deterministic resolution boundary; open-ended never has an invented date.
    return _DEADLINE_COMPONENTS


def _live_override(inputs: MarketExitInputs) -> str | None:
    return override_reason(
        kyle_lambda=inputs.kyle_lambda,
        kyle_baseline=inputs.kyle_lambda_baseline,
        spread_cents=inputs.spread_cents,
        spread_baseline_cents=inputs.spread_baseline_cents,
        pool_share=inputs.pool_share,
        pool_share_baseline=inputs.pool_share_baseline,
        thresholds=_micro_thresholds(),
    )


_OVERRIDES = (_live_override,)


def _lead_seconds(inputs: MarketExitInputs) -> float:
    flatten = inputs.time_to_flatten_s
    if flatten is not None and math.isfinite(float(flatten)) and float(flatten) >= 0.0:
        return float(flatten)
    tau_s = inputs.tau_hours * _SECONDS_PER_HOUR
    return tau_s if math.isfinite(tau_s) else _NAN


def gate_decision(
    inputs: MarketExitInputs,
    *,
    class_cutoff_hours: float | None = None,
) -> ExitDecision:
    """Classify the payoff, assemble its bucket + overrides, and decide."""
    classification = classify_payoff(
        question=inputs.question,
        tags=inputs.tags,
        underlying_measured=inputs.underlying_measured,
    )
    cutoff = class_cutoff_hours if class_cutoff_hours is not None else inputs.class_cutoff_hours
    if cutoff is None:
        cutoff = _class_cutoff_hours(
            classification, inputs.category, inputs.question, inputs.tags
        )
    if cutoff is not None and cutoff != inputs.class_cutoff_hours:
        inputs = replace(inputs, class_cutoff_hours=cutoff)

    # Overrides take precedence over every missing-input failure, exactly as
    # the kernel orders them.
    for override in _OVERRIDES:
        reason = override(inputs)
        if reason:
            return ExitDecision(
                True,
                "override:" + str(reason),
                _lead_seconds(inputs),
                {"tau_hours": inputs.tau_hours, "lead_seconds": _lead_seconds(inputs)},
            )

    hourly_yield = inputs.hourly_lr_yield_usd
    if not (math.isfinite(hourly_yield) and hourly_yield > 0.0):
        return ExitDecision(
            True,
            "missing_hourly_lr_yield",
            _lead_seconds(inputs),
            {
                "tau_hours": inputs.tau_hours,
                "lead_seconds": _lead_seconds(inputs),
                "hourly_lr_yield_usd": hourly_yield,
            },
        )

    return decide(
        inputs,
        components=_components_for(classification),
        overrides=(),
        flatten_buffer_s=0.0,
    )


def exit_reason(
    candidate_or_slot: Any,
    now: float,
    *,
    engine: Any = None,
) -> str | None:
    """Return the gate's exit reason, or ``None`` when the market may quote."""
    inputs = build_inputs(candidate_or_slot, now, engine=engine)
    decision = gate_decision(inputs)
    return decision.reason if decision.exit else None


__all__ = [
    "build_inputs",
    "exit_reason",
    "gate_decision",
]
