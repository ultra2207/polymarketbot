"""Rolling live Kyle lambda measured from the engine's own book and trade tape.

The exit gate's ``kyle_lambda_spike`` breaker compares a market's current Kyle
lambda with that market's measured baseline lambda.
``fit_exit_microstructure.fit_kyle_live_ratio`` defines lambda as the
through-origin OLS slope of the mid move on signed flow, per market window::

    lambda = sum(flow * dmid) / sum(flow * flow)

This module measures the same slope online from the stream the engine already
consumes:

* one observation per 60 s bucket of a token: ``flow`` is the signed notional
  traded in the bucket (USD) and ``dmid`` is the token mid at the bucket's last
  observed book state minus the mid at its first;
* the regression window is 5 minutes (:data:`REGRESSION_SECONDS`), the shortest
  clock partition the tape supports: on the measured tape a 1-minute window
  holds a single 60 s bucket, so it cannot identify a slope, while the 5-minute
  window measured 486 window/baseline ratios over 76 markets (see
  ``fit_exit_microstructure``).  A window's lambda is that slope over its five
  buckets, and the fitter measures the same 300 s partition;
* the baseline is the mean of the market's completed window lambdas, including
  the current one -- the fitter's
  ``windows.groupby("asset")["lambda"].transform("mean")`` -- and, like the
  fitter, a market needs two completed windows before it has one;
* the live reading is the most recently completed window's lambda.

The 5-minute window is what lets a 10-minute paper run complete two windows and
activate the breaker; the previous clock-hour window needed two hours of tape.

Sign convention: the venue's public trade ``side`` is the taker/aggressor side
(``MarketTrade.side``), so a BUY print (aggressor lifting the offer) adds
``+price * size`` and a SELL print (aggressor hitting the bid) adds
``-price * size``.  A positive lambda is therefore a mid that rises with net
buying pressure.

The fitter's regressor is depth-normalised level-1 OFI, not notional.  Both are
signed flow against the same mid move, and the gate consumes only the ratio of
a window's lambda to that market's mean window lambda, which is invariant to
the flow unit as long as every window of the market uses the same unit.
Notional is used live because the trade stream carries the aggressor side
directly, while a depth normaliser needs a two-sided level-1 book at the start
of every bucket.

No threshold lives here.  A market with fewer than two completed windows has no
measured baseline, and :meth:`KyleLambdaTracker.reading` reports it missing
instead of comparing it with itself.
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

#: The fitter's dmid/flow horizon: one signed-flow observation per 60 s.
WINDOW_SECONDS = 60.0
#: The fitter's regression partition: 5 minutes, the shortest window the tape
#: supports with more than one 60 s observation per window (measured: 486
#: ratios over 76 markets; a 1-minute window holds a single bucket).
REGRESSION_SECONDS = 300.0
#: ``fit_exit_microstructure.fit_kyle_ratio`` requires two windows per market.
MIN_WINDOWS = 2
#: Minute-at-a-time buckets inside one regression window (5 min / 60 s).
_BUCKETS_PER_WINDOW = int(REGRESSION_SECONDS // WINDOW_SECONDS)


@dataclass(frozen=True)
class KyleLambdaReading:
    """One market's live window lambda and its measured baseline.

    ``value`` is the most recently completed regression window's slope and
    ``baseline`` its mean over the completed windows (``None`` until there are
    :data:`MIN_WINDOWS` of them).  ``windows`` is the completed-window count.
    """

    value: float | None
    baseline: float | None
    windows: int


def _finite(value: object) -> float | None:
    """``value`` as a finite float, or ``None`` when it is not one."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


class _TokenTape:
    """One token's in-progress 60 s bucket and regression-window aggregates."""

    __slots__ = (
        "bucket",
        "first_mid",
        "flow",
        "last_mid",
        "window",
        "windows",
        "xx",
        "xy",
    )

    def __init__(self) -> None:
        self.bucket: int | None = None
        self.window: int | None = None
        #: Signed notional (USD) of the in-progress bucket.
        self.flow: float = 0.0
        self.first_mid: float | None = None
        self.last_mid: float | None = None
        #: ``sum(flow * dmid)`` and ``sum(flow * flow)`` over the open window.
        self.xy: float = 0.0
        self.xx: float = 0.0
        #: Completed window lambdas, oldest first.
        self.windows: list[float] = []

    def advance(self, ts: float) -> None:
        """Move the clock to ``ts``, closing finished buckets and windows.

        Buckets skipped while the market was quiet carry no flow and no mid
        change, so they contribute nothing to the regression and are not
        iterated: only the bucket in progress needs closing.
        """
        bucket = int(ts // WINDOW_SECONDS)
        if self.bucket is None:
            self.bucket = bucket
            self.window = bucket // _BUCKETS_PER_WINDOW
            return
        if bucket <= self.bucket:
            return
        self._close_bucket()
        previous = self.window
        self.bucket = bucket
        self.window = bucket // _BUCKETS_PER_WINDOW
        if self.window != previous:
            self._close_window()

    def _close_bucket(self) -> None:
        flow = self.flow
        first = self.first_mid
        last = self.last_mid
        if flow != 0.0 and first is not None and last is not None:
            self.xy += flow * (last - first)
            self.xx += flow * flow
        self.flow = 0.0
        self.first_mid = None
        self.last_mid = None

    def _close_window(self) -> None:
        if self.xx > 0.0:
            self.windows.append(self.xy / self.xx)
        self.xy = 0.0
        self.xx = 0.0

    def reading(self, now: float | None) -> KyleLambdaReading:
        if now is not None:
            self.advance(now)
        value = self.windows[-1] if self.windows else None
        baseline = (
            math.fsum(self.windows) / len(self.windows)
            if len(self.windows) >= MIN_WINDOWS
            else None
        )
        return KyleLambdaReading(
            value=value, baseline=baseline, windows=len(self.windows)
        )


class KyleLambdaTracker:
    """Measure each token's rolling Kyle lambda from live books and prints.

    Book updates supply the mid path; public prints supply signed notional.
    A token is only read after the caller has fed its stream; no value is
    invented for a market that never traded or never published a book.
    """

    def __init__(self) -> None:
        self._tapes: dict[str, _TokenTape] = {}
        self._lock = threading.RLock()

    def reset(self) -> None:
        """Drop every token's tape (a market switch rebinds the engine)."""
        with self._lock:
            self._tapes.clear()

    def _tape(self, token_id: object) -> _TokenTape:
        key = str(token_id)
        tape = self._tapes.get(key)
        if tape is None:
            tape = _TokenTape()
            self._tapes[key] = tape
        return tape

    def on_book(
        self,
        token_id: object,
        best_bid: object,
        best_ask: object,
        ts: object,
    ) -> None:
        """Record the top-of-book mid observed at ``ts``.

        A one-sided, crossed, out-of-range or non-finite touch has no mid and
        is ignored rather than normalised into one.
        """
        bid = _finite(best_bid)
        ask = _finite(best_ask)
        timestamp = _finite(ts)
        if bid is None or ask is None or timestamp is None:
            return
        if not (0.0 < bid <= ask < 1.0):
            return
        mid = (bid + ask) / 2.0
        with self._lock:
            tape = self._tape(token_id)
            tape.advance(timestamp)
            if tape.first_mid is None:
                tape.first_mid = mid
            tape.last_mid = mid

    def on_trade(
        self,
        token_id: object,
        price: object,
        size: object,
        side: object,
        ts: object,
    ) -> None:
        """Record one public print's signed notional at ``ts``.

        ``side`` is the taker/aggressor side: ``BUY`` is positive flow, ``SELL``
        negative.  A print without a usable price, size, side or timestamp is
        dropped: an unsigned print cannot be fed to a signed-flow regression.
        """
        trade_price = _finite(price)
        trade_size = _finite(size)
        timestamp = _finite(ts)
        aggressor = str(side).strip().upper() if isinstance(side, str) else ""
        if (
            trade_price is None
            or trade_size is None
            or timestamp is None
            or trade_price <= 0.0
            or trade_size <= 0.0
            or aggressor not in ("BUY", "SELL")
        ):
            return
        signed = trade_price * trade_size
        if aggressor == "SELL":
            signed = -signed
        with self._lock:
            tape = self._tape(token_id)
            tape.advance(timestamp)
            tape.flow += signed

    def reading(
        self, token_id: object, now: float | None = None
    ) -> KyleLambdaReading | None:
        """The token's live reading, or ``None`` when its tape is empty.

        ``now`` (epoch seconds) closes every bucket and window that ended at or
        before it, so a quiet market still publishes the last completed window
        instead of waiting for the next print.
        """
        with self._lock:
            tape = self._tapes.get(str(token_id))
            if tape is None:
                return None
            return tape.reading(_finite(now) if now is not None else None)


__all__ = [
    "MIN_WINDOWS",
    "REGRESSION_SECONDS",
    "WINDOW_SECONDS",
    "KyleLambdaReading",
    "KyleLambdaTracker",
]
