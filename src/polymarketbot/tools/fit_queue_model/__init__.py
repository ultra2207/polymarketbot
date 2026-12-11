"""Fit the FIFO queue model and measure the value of a queue position from tape.

The premise is that a FIFO queue has no free fill parameter: a resting order
sits behind whatever size was displayed at its price when it landed, every
later change to that level is observable, and every print at or through the
price is observable. Replaying
:class:`polymarketbot.risk.queue_position.QueuePositionTracker` over the L2
book and the public prints therefore *measures* fill probability and queue
value instead of assuming a pro-rata share.

The artifact written here is the exact input set of
:class:`polymarketbot.strategy.reward.queue.QueuePriorityValuationModel`, plus
the sample behind every field:

``trade_arrival_rate_shares_sec``
    Shares printed at the touch per second per active market, as an EWMA over
    60 s buckets. A print is "at the touch" when its price equals the last
    quoted best bid or best ask for that asset (the tape records the maker
    price a taker actually got).
``cancellation_rate_intensity``
    Size removed from a price level between consecutive full book snapshots
    that is not explained by prints in the same interval, per second per
    average share of displayed depth. This is the standard
    ``cancelled_shares / (depth x dt)`` intensity, measured from
    ``clob_events`` book diffs.
``kyle_lambda``
    Price impact per 1,000 shares of signed flow, fitted on one row per public
    print at +10 s and +60 s: event-study OLS, the same with per-market fixed
    effects, a Huber fit and a median fit, plus the depth-normalised level-1
    OFI of the same window as evidence. The artifact carries every
    specification with its interval; the value is 0 when none of the
    signed-size specifications identifies a positive impact.
``volatility_annualized``
    Realised variance of mid log returns per second, annualised over a 24/7
    calendar (``365.25 * 86_400`` seconds): ``sqrt(sum(r^2)/sum(dt) * YEAR)``.
    The estimator is zero-mean, which is the standard realised-variance
    convention over horizons this short.
``annual_capital_hurdle_rate``
    The opportunity cost of capital: the best net annualised yield of a
    rewarded pool in the measured universe, where the yield is the venue's own
    pool rate times the *measured* share at a minimum-lot quote on the cheaper
    leg, net of the measured adverse markout and fill rate. The minimum-lot
    notional is the venue's ``rewardsMinSize`` at the quoted price.

The second artifact, ``queue_value.json``, is the measured value of a queue
position: ``E[filled fraction] * (entry edge - adverse markout) + reward
accrual`` per share per second, replayed on a grid of quote prices and sizes.
A value near zero is a finding, not a failure: it says queue priority on this
tape is worth about nothing per unit time.

Usage::

    python -m polymarketbot.tools.fit_queue_model --hours 14 --budget-seconds 60
    python -m polymarketbot.tools.fit_queue_model --hours 14 --budget-seconds 600

Cost is dominated by parsing the book snapshots. The tool reads only the
columns each stage needs, logs rows in and out of every stage, and writes the
artifacts incrementally: a budget stop leaves a valid file with ``partial``
set and the stages that completed.
"""

from __future__ import annotations


from polymarketbot.tools.fit_queue_model.cli import _parse_args
from polymarketbot.tools.fit_queue_model.config import (
    BUCKET_SECONDS,
    CENSUS,
    DERIVED,
    FILL_HORIZON,
    KYLE_CACHE,
    KYLE_EDGE_STALE_S,
    KYLE_HORIZONS,
    KYLE_MIN_EVENTS,
    KYLE_WORKERS,
    MARKOUT,
    QUEUE_FIT,
    QUEUE_VALUE,
    ROOT,
    TAPE,
    YEAR_SECONDS,
)
from polymarketbot.tools.fit_queue_model.fields import (
    measure_cancellations,
    measure_touch_rate,
    measure_volatility,
)
from polymarketbot.tools.fit_queue_model.hurdle import measure_capital_hurdle
from polymarketbot.tools.fit_queue_model.kyle_events import collect_kyle_events
from polymarketbot.tools.fit_queue_model.kyle_evidence import summarize_kyle
from polymarketbot.tools.fit_queue_model.main import main
from polymarketbot.tools.fit_queue_model.numeric import (
    _as_book,
    _ewma,
    _iso,
    _levels,
    _quantiles,
    _with_own_order,
)
from polymarketbot.tools.fit_queue_model.tape import (
    _latest_partition,
    _mid_at,
    load_books,
    load_prints,
    load_universe,
    mid_series,
)
from polymarketbot.tools.fit_queue_model.value import replay_queue_value

__all__ = [
    "BUCKET_SECONDS",
    "CENSUS",
    "DERIVED",
    "FILL_HORIZON",
    "KYLE_CACHE",
    "KYLE_EDGE_STALE_S",
    "KYLE_HORIZONS",
    "KYLE_MIN_EVENTS",
    "KYLE_WORKERS",
    "MARKOUT",
    "QUEUE_FIT",
    "QUEUE_VALUE",
    "ROOT",
    "TAPE",
    "YEAR_SECONDS",
    "_as_book",
    "_ewma",
    "_iso",
    "_latest_partition",
    "_levels",
    "_mid_at",
    "_parse_args",
    "_quantiles",
    "_with_own_order",
    "collect_kyle_events",
    "load_books",
    "load_prints",
    "load_universe",
    "main",
    "measure_cancellations",
    "measure_capital_hurdle",
    "measure_touch_rate",
    "measure_volatility",
    "mid_series",
    "replay_queue_value",
    "summarize_kyle",
]
