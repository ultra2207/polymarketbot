"""Deterministic payoff classification and the reward exit kernel.

The exit gate has three parts:

* :func:`classify_payoff` picks the payoff archetype from the market's wording
  and tags, with no model call and no I/O.
* Bucket models (``deadline``, ``binary``, ``schedule``) price the expected
  hourly adverse-selection loss for that archetype; each is passed in as a
  callable so the kernel never imports one bucket into another.
* :func:`decide` turns the losses into one exit verdict against the measured
  hourly liquidity-reward yield, adding the inventory-variance penalty
  ``0.5*gamma*sigma_p_hour^2*q^2`` when held inventory needs it, with live
  microstructure overrides taking precedence.

No language model is consulted: exit timing is the point where expected
marginal adverse-selection loss exceeds marginal reward yield.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Literal

from polymarketbot.strategy.reward.exit_model.inventory import (
    inventory_variance_usd_per_hour,
)
from polymarketbot.strategy.reward.exit_model.types import ExitDecision, MarketExitInputs

PayoffClass = Literal["diffusive", "deadline", "scheduled", "open_ended"]

# Underlying assets whose contract is a strike on a diffusive price.  Matched
# against the question and the tags; the strike phrase must also be present.
# The same assets (plus provider symbols) are registered with a measured feed
# in ``exit_model.underlying``; an asset only classifies diffusive when that
# feed can supply a spot/vol snapshot.
_UNDERLYING_RE = re.compile(
    r"\b(?:btc|bitcoin|eth|ethereum|sol|solana|xrp|doge|dogecoin|ada|cardano|"
    r"spy|spx|s&p\s*500|s&p|sp500|nasdaq(?:\s*100|-100)?|ndx|qqq|"
    r"dow(?:\s*jones)?|djia|dia|russell(?:\s*2000)?|rut|iwm|"
    r"aapl|apple|msft|microsoft|nvda|nvidia|tsla|tesla|amzn|amazon|googl|goog|"
    r"alphabet|meta|amd|intc|nflx|coin|mstr|jpm|wmt|xom|"
    r"gold|xau|silver|xag|wti|brent|copper|crude(?:\s*oil)?|oil|"
    r"natural gas|nat gas|platinum|palladium|corn|wheat|soybeans?|"
    r"eur/?usd|gbp/?usd|usd/?jpy|usd/?chf|aud/?usd|usd/?cad|nzd/?usd|usd/?cny|"
    r"dxy|dollar index|"
    r"nikkei|hsi|hang seng|ftse|dax)\b",
    re.IGNORECASE,
)

# "above/below/over/under/at least ... $N", "$N or above", or a priced
# threshold ("price ... $N").  Requires a numeric level so a bare directional
# word ("Will X beat Y") is not a strike.
_STRIKE_RE = re.compile(
    r"(?:\b(?:above|below|over|under|at least|at most|exceed(?:s|ing)?|"
    r"reach(?:es|ing)?|hit(?:s|ting)?|touch(?:es|ing)?|greater than|less than|"
    r"higher than|lower than|close[sd]? (?:above|below|at)|"
    r"trade[sd]? (?:above|below|at))\b[^?]{0,32}?(?:\$|usd\s*)?\d"
    r"|\$\s?\d[\d,.]*(?:[kmb]n?)?\s*or\s+(?:above|below|higher|lower|more|less)"
    r"|\b(?:price|strike|threshold)\b[^?]{0,32}?(?:\$|usd\s*)?\d)",
    re.IGNORECASE,
)

# First-passage wording: "by <date>", "before <date>", "no later than ...".
_DEADLINE_LEAD_RE = re.compile(
    r"\b(?:by|before|prior to|no later than|on or before|not later than|until)\b",
    re.IGNORECASE,
)

# A date-like token must follow the deadline word and start right after it,
# otherwise "by" is not a deadline ("decided by the delegates", "cut by 50bps
# in March" where "by" governs the amount, not the date).
_DATEISH_ANCHOR_RE = re.compile(
    r"\s*(?:the\s+)?(?:"
    r"end of (?:the )?(?:day|week|month|quarter|year)|"
    r"(?:end of (?:the )?)?(?:"
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?|"
    r"mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|"
    r"sat(?:urday)?|sun(?:day)?|today|tomorrow|tonight|eod|eow|eom|eoy|"
    r"midnight|noon|q[1-4]|next (?:day|week|month|quarter|year)|"
    r"\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan(?:uary)?|feb(?:ruary)?|"
    r"mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
    r"sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)|"
    r"\d{4}|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?"
    r"))\b",
    re.IGNORECASE,
)

# Scheduled discrete catalysts: a known announcement/jump time exists, so the
# bucket model uses an empirical toxicity term structure rather than a hazard.
_SCHEDULED_RE = re.compile(
    r"\b(?:earnings|eps|guidance|"
    r"fomc|fed(?:eral reserve)?(?: (?:decision|meeting|rate|cut|hike))?|"
    r"rate (?:decision|hike|cut)|cut (?:rates?|interest rates?)|"
    r"hike (?:rates?|interest rates?)|"
    r"cpi|inflation print|nonfarm|non-farm|payrolls?|unemployment|gdp|pce|"
    r"retail sales|jobless claims|treasury auction|bond auction|auction|"
    r"election|primary|runoff|referendum|"
    r"vs\.?|beat|defeat|head-to-head|game \d|match|series|"
    r"playoff|super bowl|world cup|championship|win the|"
    r"nba|nfl|mlb|nhl|ufc|f1|premier league|champions league|"
    r"sports?|macro|box[- ]office|opening weekend|weekend gross|"
    r"ipo|halving)\b",
    re.IGNORECASE,
)


# Economic data is not a tradable spot: a numeric threshold in these questions
# is the datum itself ("CPI above 3%"), so the market must stay on the
# scheduled/deadline path instead of being priced as a price-target digital.
_ECONOMIC_DATA_RE = re.compile(
    r"\b(?:cpi|consumer price(?: index)?|inflation (?:print|rate|reading)|"
    r"gdp|gross domestic product|payrolls?|non-?farm|unemployment|"
    r"jobless claims|pce|retail sales|producer price|ppi)\b",
    re.IGNORECASE,
)


def _has_deadline_phrase(text: str) -> bool:
    """True when a portal word is followed by a date-like token."""
    for match in _DEADLINE_LEAD_RE.finditer(text):
        if _DATEISH_ANCHOR_RE.match(text, match.end()):
            return True
    return False


def classify_payoff(
    *,
    question: str,
    tags: tuple[str, ...] = (),
    underlying_measured: bool | None = None,
) -> PayoffClass:
    """Classify the payoff archetype using deterministic wording rules.

    Precedence, in order (first match wins):

    1. ``diffusive`` - a price level on an underlying asset: an asset ticker or
       name (BTC, gold, SPY, EUR/USD, ...) plus a numeric strike phrase
       ("above $100k", "below 4,000", "$5 or higher", "price ... $80").  The
       contract is cash-or-nothing on a diffusive price, so bucket A prices it
       off the binary's contract volatility.
    2. ``deadline`` - first-passage wording: "by <date>", "before <date>",
       "prior to <date>", "no later than <date>", "until <date>", where the
       token after the portal word is a date/weekday/quarter/end-of-period.
       No arrival date is inferred beyond the stated deadline.
    3. ``scheduled`` - a discrete catalyst with a known announcement time:
       earnings/EPS/guidance, FOMC/rate decisions, CPI/payrolls/GDP/PCE/retail
       sales/auctions, elections/primaries/referenda, sports fixtures and
       league events, box office, IPOs/halvings.  Matched in the question or
       in the tags.  Bucket B uses the category's empirical toxicity term
       structure.
    4. ``open_ended`` - everything else: no strike, no deadline, no known
       catalyst date.  Bucket D uses live microstructure and volatility
       alone; neither this function nor the bucket model invents a date.

    ``underlying_measured`` is the strict switch for callers that have run the
    enrichment: ``True`` means a parsed underlying, a numeric strike and a
    public feed snapshot all exist, so the market is diffusive; ``False`` means
    at least one is missing, so wording alone can never claim diffusive and the
    market falls through to deadline/scheduled/open-ended.  ``None`` keeps the
    legacy wording-only rule for offline callers with no feed, with one hard
    guard: economic-data questions (CPI, GDP, payrolls, ...) are never
    diffusive because the datum is not a tradable spot.
    """
    text = str(question or "").lower()
    tag_text = " ".join(tags or ()).lower()
    if underlying_measured is True:
        return "diffusive"
    economic_data = _ECONOMIC_DATA_RE.search(text) is not None
    if (
        underlying_measured is None
        and not economic_data
        and (_UNDERLYING_RE.search(text) or _UNDERLYING_RE.search(tag_text))
        and _STRIKE_RE.search(text)
    ):
        return "diffusive"
    if _has_deadline_phrase(text):
        return "deadline"
    if (
        economic_data
        or _SCHEDULED_RE.search(text)
        or _SCHEDULED_RE.search(tag_text)
    ):
        return "scheduled"
    return "open_ended"


def decide(
    inputs: MarketExitInputs,
    *,
    components: Sequence[Callable[[MarketExitInputs], float | None]],
    overrides: Sequence[Callable[[MarketExitInputs], str | None]],
    safety_margin: float | None = None,
    flatten_buffer_s: float = 0.0,
) -> ExitDecision:
    """Return the exit verdict for one market evaluation.

    Order of operations, all deterministic and side-effect free:

    1. Any override returning a reason forces an exit.
    2. A missing/invalid ``time_to_flatten_s`` forces a conservative exit; the
       kernel never assumes inventory can be unwound faster than it knows.
    3. A resolution at or behind ``now_ts`` forces an exit.
    4. ``tau <= lead`` forces an exit: there is no time left to flatten before
       the payoff fixes.
    5. Otherwise ``adverse = max(non-None component losses)``.  No component
       producing a number is a missing required input (the caller passed no
       usable estimate for the classified bucket) and forces an exit.
    6. ``inventory_variance = 0.5 * gamma * sigma_p_hour^2 * inventory_shares^2``
       (USD/hour).  A flat inventory contributes zero without needing gamma or
       sigma.  When inventory is held and either coefficient is missing, the
       term is unquantifiable: the kernel exits conservatively with
       ``missing_inventory_variance_inputs`` rather than pricing it at zero.
    7. Exit when ``adverse + inventory_variance > hourly_lr_yield_usd *
       (safety_margin or 1.0)``.

    ``lead_seconds`` is the measured flatten time plus ``flatten_buffer_s``
    (a caller-measured latency/slippage buffer; zero means the caller folded
    it into ``time_to_flatten_s``).  ``components`` in the returned decision
    holds the per-component hourly losses, the adverse max, the variance term,
    the total and the threshold for observability.  ``loss_usd_per_hour`` is
    the total (adverse + variance) so existing callers keep reading the
    quantity the verdict compares; ``adverse_loss_usd_per_hour`` is the max
    alone.  The function reads no clock, does no I/O and allocates nothing
    beyond the returned decision and its diagnostics dict.
    """
    tau_hours = inputs.tau_hours
    tau_seconds = tau_hours * 3600.0
    flatten_s = inputs.time_to_flatten_s
    has_flatten = (
        flatten_s is not None
        and math.isfinite(float(flatten_s))
        and float(flatten_s) >= 0.0
    )
    if has_flatten:
        lead_seconds = float(flatten_s) + max(0.0, float(flatten_buffer_s))
    else:
        lead_seconds = tau_seconds

    diagnostics: dict[str, float] = {
        "tau_hours": tau_hours,
        "lead_seconds": lead_seconds,
        "hourly_lr_yield_usd": float(inputs.hourly_lr_yield_usd),
    }

    for override in overrides:
        reason = override(inputs)
        if reason:
            return ExitDecision(True, "override:" + str(reason), lead_seconds, diagnostics)

    if not has_flatten:
        return ExitDecision(True, "missing_time_to_flatten", lead_seconds, diagnostics)
    if not math.isfinite(tau_hours):
        return ExitDecision(True, "missing_resolution_time", lead_seconds, diagnostics)
    if tau_seconds <= 0.0:
        return ExitDecision(True, "past_resolution", lead_seconds, diagnostics)
    if tau_seconds <= lead_seconds:
        return ExitDecision(True, "time_to_flatten_exceeds_resolution", lead_seconds, diagnostics)

    if not components:
        return ExitDecision(True, "no_components", lead_seconds, diagnostics)

    loss: float | None = None
    for component in components:
        value = component(inputs)
        if value is None:
            continue
        number = float(value)
        if math.isnan(number):
            continue
        diagnostics[getattr(component, "__name__", "component")] = number
        if loss is None or number > loss:
            loss = number
    if loss is None:
        return ExitDecision(True, "missing_component_inputs", lead_seconds, diagnostics)

    shares = inputs.inventory_shares
    variance = inventory_variance_usd_per_hour(
        gamma_per_usd=inputs.gamma_per_usd,
        sigma_p_hour=inputs.sigma_p_hour,
        inventory_shares=shares,
    )
    if variance is None:
        diagnostics["inventory_shares"] = float(shares) if shares is not None else float("nan")
        if inputs.gamma_per_usd is not None:
            diagnostics["gamma_per_usd"] = float(inputs.gamma_per_usd)
        if inputs.sigma_p_hour is not None:
            diagnostics["sigma_p_hour"] = float(inputs.sigma_p_hour)
        # Held inventory whose variance coefficient or per-hour sigma was not
        # measured: the risk is real but unquantified, so the conservative
        # direction is to exit (drain the inventory), never to assume zero.
        return ExitDecision(
            True, "missing_inventory_variance_inputs", lead_seconds, diagnostics
        )

    total = loss + variance
    margin = float(safety_margin) if safety_margin else 1.0
    threshold = float(inputs.hourly_lr_yield_usd) * margin
    diagnostics["adverse_loss_usd_per_hour"] = loss
    diagnostics["inventory_variance_usd_per_hour"] = variance
    diagnostics["inventory_shares"] = float(shares) if shares is not None else float("nan")
    diagnostics["loss_usd_per_hour"] = total
    diagnostics["threshold_usd_per_hour"] = threshold
    exit_now = total > threshold
    return ExitDecision(
        exit_now,
        "adverse_loss_exceeds_yield" if exit_now else "below_breakeven",
        lead_seconds,
        diagnostics,
    )
