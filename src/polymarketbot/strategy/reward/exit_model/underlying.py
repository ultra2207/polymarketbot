"""Underlying-asset parsing and realized-volatility measurement for bucket A.

The binary bucket model (:mod:`polymarketbot.strategy.reward.exit_model.binary`)
prices a cash-or-nothing digital from ``(spot, strike, iv, tau_hours)``.  The
market itself only publishes a question, tags and contract prices, so this
module supplies the missing physical inputs deterministically:

* :func:`parse_underlying_target` reads the underlying ticker, the strike and
  the direction from the question / tags (and, when present, explicit Gamma
  metadata).  It never guesses: an ambiguous number, an unknown underlying or
  a range with no single strike returns ``None``.
* :func:`hourly_log_returns`, :func:`realized_hourly_variance` and
  :func:`annualized_volatility` are the measured volatility estimator.
* :func:`snapshot_from_klines` turns public Binance 1h klines into a frozen
  :class:`UnderlyingSnapshot` (spot + annualized realized vol + provenance).
* :func:`snapshot_from_yahoo_chart` turns Yahoo Finance's public v8 chart
  response (1h bars) into the same snapshot shape for indices, single stocks,
  FX pairs and commodities.

Everything in this module is pure (no network, no clock, no file I/O).  The
cached fetches that feed the snapshot builders live with the enrichment wiring
in :mod:`polymarketbot.strategy.reward.scanner.candidates`.

Only underlyings with a real, public price series are registered.  Economic
data (CPI, GDP, payrolls) is not a tradable spot and is deliberately absent,
so a market on the datum cannot be parsed as a price target; the payoff
classifier keeps it scheduled/deadline instead of pricing a fabricated spot.

Volatility basis
----------------
Hourly close-to-close log returns over a measured trailing window
(:data:`DEFAULT_VOL_WINDOW_HOURS`, 7 days = 168 hourly returns).  Realized
hourly variance is the zero-mean second moment ``mean(r_i**2)`` (the standard
realized-variance estimator; one large move is not diluted by estimating a
drift).  It is annualized by the number of *hours* in a year:

    sigma_annual = sqrt(mean(r**2) * 8760)

which is the same dilution ``binary.py`` inverts with
``HOURS_PER_YEAR = 8760``.  Binance hourly closes (crypto) and Yahoo 1h closes
(indices/stocks/FX/commodities) are the measured inputs; an options surface
(e.g. Deribit) would be an implied rather than realized volatility and is not
wired here because no repository code already consumes a reliable public
implied-vol endpoint.  ``snapshot.source`` records the origin so a future
implied-vol feed can be substituted without changing the gate.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

HOURS_PER_YEAR: float = 365.0 * 24.0
"""Hours in a year; annualization factor for hourly variance."""

DEFAULT_VOL_WINDOW_HOURS: float = 168.0
"""Trailing window of hourly returns the realized vol is measured over (7d)."""

MIN_VOL_SAMPLES: int = 24
"""Fewest hourly returns accepted as a measurement (one day of 1h klines)."""

VOL_SOURCE_KLINES: str = "binance_1h_klines_realized"
"""Provenance tag for a realized-vol snapshot measured from Binance klines."""

VOL_SOURCE_YAHOO: str = "yahoo_v8_chart_1h_realized"
"""Provenance tag for a realized-vol snapshot measured from Yahoo Finance."""

YAHOO_CHART_INTERVAL: str = "1h"
"""Yahoo v8 chart bar interval used for every non-crypto feed."""

YAHOO_CHART_RANGE: str = "7d"
"""Yahoo v8 chart lookback range used for every non-crypto feed."""

# Crypto underlyings with a public Binance USDT spot pair.
_CRYPTO_ALIASES: dict[str, str] = {
    "btc": "BTC", "bitcoin": "BTC",
    "eth": "ETH", "ethereum": "ETH",
    "sol": "SOL", "solana": "SOL",
    "xrp": "XRP", "ripple": "XRP",
    "doge": "DOGE", "dogecoin": "DOGE",
    "bnb": "BNB", "binance coin": "BNB",
    "ada": "ADA", "cardano": "ADA",
    "ltc": "LTC", "litecoin": "LTC",
    "link": "LINK", "chainlink": "LINK",
    "avax": "AVAX", "avalanche": "AVAX",
    "dot": "DOT", "polkadot": "DOT",
    "trx": "TRX", "tron": "TRX",
}

# Non-crypto underlyings with a real public price series on Yahoo Finance.
# ``alias -> (canonical symbol, Yahoo symbol, asset class)``.  Covered
# categories: equity indices, single stocks, FX pairs and major commodities.
# Economic data (CPI/GDP/payrolls) has no spot and is absent on purpose.
_NON_CRYPTO_ASSETS: dict[str, tuple[str, str, str]] = {
    # --- equity indices -------------------------------------------------
    "s&p 500": ("SPX", "^GSPC", "index"),
    "s&p500": ("SPX", "^GSPC", "index"),
    "s&p": ("SPX", "^GSPC", "index"),
    "spx": ("SPX", "^GSPC", "index"),
    "sp500": ("SPX", "^GSPC", "index"),
    "spy": ("SPY", "SPY", "index"),
    "nasdaq 100": ("NDX", "^NDX", "index"),
    "nasdaq-100": ("NDX", "^NDX", "index"),
    "ndx": ("NDX", "^NDX", "index"),
    "nasdaq": ("IXIC", "^IXIC", "index"),
    "qqq": ("QQQ", "QQQ", "index"),
    "dow jones": ("DJI", "^DJI", "index"),
    "dow": ("DJI", "^DJI", "index"),
    "djia": ("DJI", "^DJI", "index"),
    "dia": ("DIA", "DIA", "index"),
    "russell 2000": ("RUT", "^RUT", "index"),
    "russell": ("RUT", "^RUT", "index"),
    "rut": ("RUT", "^RUT", "index"),
    "iwm": ("IWM", "IWM", "index"),
    "nikkei": ("N225", "^N225", "index"),
    "hsi": ("HSI", "^HSI", "index"),
    "hang seng": ("HSI", "^HSI", "index"),
    "ftse": ("FTSE", "^FTSE", "index"),
    "dax": ("DAX", "^GDAXI", "index"),
    # --- single stocks --------------------------------------------------
    "aapl": ("AAPL", "AAPL", "stock"),
    "apple": ("AAPL", "AAPL", "stock"),
    "msft": ("MSFT", "MSFT", "stock"),
    "microsoft": ("MSFT", "MSFT", "stock"),
    "nvda": ("NVDA", "NVDA", "stock"),
    "nvidia": ("NVDA", "NVDA", "stock"),
    "tsla": ("TSLA", "TSLA", "stock"),
    "tesla": ("TSLA", "TSLA", "stock"),
    "amzn": ("AMZN", "AMZN", "stock"),
    "amazon": ("AMZN", "AMZN", "stock"),
    "googl": ("GOOGL", "GOOGL", "stock"),
    "goog": ("GOOGL", "GOOGL", "stock"),
    "google": ("GOOGL", "GOOGL", "stock"),
    "alphabet": ("GOOGL", "GOOGL", "stock"),
    "meta": ("META", "META", "stock"),
    "amd": ("AMD", "AMD", "stock"),
    "intc": ("INTC", "INTC", "stock"),
    "nflx": ("NFLX", "NFLX", "stock"),
    "coin": ("COIN", "COIN", "stock"),
    "mstr": ("MSTR", "MSTR", "stock"),
    "jpm": ("JPM", "JPM", "stock"),
    "gs": ("GS", "GS", "stock"),
    "wmt": ("WMT", "WMT", "stock"),
    "xom": ("XOM", "XOM", "stock"),
    # --- FX pairs -------------------------------------------------------
    "eur/usd": ("EURUSD", "EURUSD=X", "fx"),
    "eurusd": ("EURUSD", "EURUSD=X", "fx"),
    "gbp/usd": ("GBPUSD", "GBPUSD=X", "fx"),
    "gbpusd": ("GBPUSD", "GBPUSD=X", "fx"),
    "usd/jpy": ("USDJPY", "JPY=X", "fx"),
    "usdjpy": ("USDJPY", "JPY=X", "fx"),
    "usd/chf": ("USDCHF", "CHF=X", "fx"),
    "usdchf": ("USDCHF", "CHF=X", "fx"),
    "aud/usd": ("AUDUSD", "AUDUSD=X", "fx"),
    "audusd": ("AUDUSD", "AUDUSD=X", "fx"),
    "usd/cad": ("USDCAD", "CAD=X", "fx"),
    "usdcad": ("USDCAD", "CAD=X", "fx"),
    "nzd/usd": ("NZDUSD", "NZDUSD=X", "fx"),
    "nzdusd": ("NZDUSD", "NZDUSD=X", "fx"),
    "usd/cny": ("USDCNY", "CNY=X", "fx"),
    "usdcny": ("USDCNY", "CNY=X", "fx"),
    "dxy": ("DXY", "DX-Y.NYB", "index"),
    "dollar index": ("DXY", "DX-Y.NYB", "index"),
    # --- commodities ----------------------------------------------------
    "gold": ("XAU", "GC=F", "commodity"),
    "xau": ("XAU", "GC=F", "commodity"),
    "silver": ("XAG", "SI=F", "commodity"),
    "xag": ("XAG", "SI=F", "commodity"),
    "wti": ("WTI", "CL=F", "commodity"),
    "crude oil": ("WTI", "CL=F", "commodity"),
    "crude": ("WTI", "CL=F", "commodity"),
    "oil": ("WTI", "CL=F", "commodity"),
    "brent": ("BRENT", "BZ=F", "commodity"),
    "copper": ("COPPER", "HG=F", "commodity"),
    "natural gas": ("NG", "NG=F", "commodity"),
    "nat gas": ("NG", "NG=F", "commodity"),
    "platinum": ("PLATINUM", "PL=F", "commodity"),
    "palladium": ("PALLADIUM", "PA=F", "commodity"),
    "corn": ("CORN", "ZC=F", "commodity"),
    "wheat": ("WHEAT", "ZW=F", "commodity"),
    "soybeans": ("SOYBEAN", "ZS=F", "commodity"),
    "soybean": ("SOYBEAN", "ZS=F", "commodity"),
}


@dataclass(frozen=True)
class _AssetSpec:
    """One tradable underlying and the public series that prices it."""

    symbol: str
    provider: Literal["binance", "yahoo"]
    feed_symbol: str
    asset_class: Literal["crypto", "index", "stock", "fx", "commodity"]


def _build_registry() -> dict[str, _AssetSpec]:
    registry: dict[str, _AssetSpec] = {}
    for alias, symbol in _CRYPTO_ALIASES.items():
        registry[alias] = _AssetSpec(
            symbol=symbol,
            provider="binance",
            feed_symbol=f"{symbol}USDT",
            asset_class="crypto",
        )
    for alias, (symbol, feed_symbol, asset_class) in _NON_CRYPTO_ASSETS.items():
        registry[alias] = _AssetSpec(
            symbol=symbol,
            provider="yahoo",
            feed_symbol=feed_symbol,
            asset_class=asset_class,  # type: ignore[arg-type]
        )
    return registry


_ALIAS_TO_ASSET: dict[str, _AssetSpec] = _build_registry()

# Lookup tables for Gamma metadata, which may state an alias, a canonical
# symbol ("AAPL", "SPX"), or the provider's own symbol ("^GSPC", "GC=F").
_NORMALIZED_ALIAS: dict[str, _AssetSpec] = {
    re.sub(r"[^a-z0-9&^=]", "", alias.lower()): spec
    for alias, spec in _ALIAS_TO_ASSET.items()
}
_SYMBOL_TO_ASSET: dict[str, _AssetSpec] = {
    spec.symbol.lower(): spec for spec in _ALIAS_TO_ASSET.values()
}
_FEED_SYMBOL_TO_ASSET: dict[str, _AssetSpec] = {
    spec.feed_symbol.lower(): spec for spec in _ALIAS_TO_ASSET.values()
}

_ALIAS_RE = re.compile(
    r"(?<![a-z0-9])("
    + "|".join(
        re.escape(alias)
        for alias in sorted(_ALIAS_TO_ASSET, key=len, reverse=True)
    )
    + r")(?![a-z0-9])",
    re.IGNORECASE,
)

_DIRECTION_RES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "above",
        re.compile(
            r"\b(?:above|over|higher than|greater than|at least|exceed(?:s|ing)?|"
            r"reach(?:es|ing)?|hit(?:s|ting)?|touch(?:es|ing)?|"
            r"or (?:above|higher|more|greater))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "below",
        re.compile(
            r"\b(?:below|under|lower than|less than|at most|"
            r"or (?:below|lower|less))\b",
            re.IGNORECASE,
        ),
    ),
)

# A number, optionally dollar-prefixed and optionally scaled by K/M/B.  The
# lookahead rejects trailing letters so "100kg"/"31st" never become strikes.
_NUMBER_RE = re.compile(
    r"(?P<dollar>\$)?\s*(?P<number>\d[\d,]*(?:\.\d+)?)\s*(?P<suffix>[kKmMbB])?(?![A-Za-z0-9])"
)

_SUFFIX_SCALE: dict[str, float] = {
    "k": 1e3,
    "m": 1e6,
    "b": 1e9,
}

_BETWEEN_RE = re.compile(
    r"\bbetween\s+"
    r"(?P<low>(?:\$\s*)?\d[\d,]*(?:\.\d+)?\s*[kKmMbB]?)"
    r"\s*(?:and|to|-|\u2013|\u2014)\s*"
    r"(?P<high>(?:\$\s*)?\d[\d,]*(?:\.\d+)?\s*[kKmMbB]?)"
    r"(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_DIRECTION_THEN_NUMBER_RE = re.compile(
    r"\b(?:above|below|over|under|higher than|lower than|greater than|less than|"
    r"at least|at most|exceed(?:s|ing)?|reach(?:es|ing)?|hit(?:s|ting)?|"
    r"touch(?:es|ing)?)\b[^?]{0,32}?"
    r"(?:\$\s*)?\d[\d,]*(?:\.\d+)?\s*[kKmMbB]?(?![A-Za-z0-9])",
    re.IGNORECASE,
)

_METADATA_SYMBOL_KEYS = (
    "underlying_symbol", "underlying", "asset_symbol", "asset", "symbol", "ticker"
)
_METADATA_STRIKE_KEYS = ("underlying_strike", "strike", "threshold", "strike_price")
_METADATA_DIRECTION_KEYS = ("underlying_direction", "direction", "side")


@dataclass(frozen=True)
class UnderlyingTarget:
    """The underlying price target a market question states.

    ``strike`` is set only for a clean single-strike digital (``above``/``below``).
    A ``between`` question is still a price-target digital but has no single
    strike; it carries ``strike_low``/``strike_high`` instead and
    :attr:`single_strike` is false, so callers that need one strike (the binary
    model) leave it unset rather than inventing the midpoint.

    ``feed_symbol`` and ``provider`` identify the public series the snapshot
    must come from: Binance USDT spot for crypto, Yahoo Finance for indices,
    stocks, FX and commodities.  A provider symbol is never guessed downstream;
    it is resolved here from the registry.
    """

    symbol: str
    feed_symbol: str
    provider: Literal["binance", "yahoo"]
    asset_class: Literal["crypto", "index", "stock", "fx", "commodity"]
    direction: Literal["above", "below", "between"]
    strike: float | None = None
    strike_low: float | None = None
    strike_high: float | None = None

    @property
    def single_strike(self) -> bool:
        return self.strike is not None

    @property
    def binance_symbol(self) -> str | None:
        """Backward-compatible view: the Binance pair for a crypto target."""
        return self.feed_symbol if self.provider == "binance" else None


@dataclass(frozen=True)
class UnderlyingSnapshot:
    """Measured spot and realized volatility for one underlying at one time."""

    feed_symbol: str
    spot: float
    annualized_volatility: float
    window_hours: float
    samples: int
    as_of_ts: float
    source: str = VOL_SOURCE_KLINES

    @property
    def binance_symbol(self) -> str | None:
        """Backward-compatible view: the Binance pair for a Binance snapshot."""
        return self.feed_symbol if self.source == VOL_SOURCE_KLINES else None


# ---------------------------------------------------------------------------
# pure parsing
# ---------------------------------------------------------------------------
def _tag_labels(tags: Any) -> tuple[str, ...]:
    if tags is None:
        return ()
    if isinstance(tags, str):
        return (tags,)
    labels: list[str] = []
    for item in tags:
        if isinstance(item, Mapping):
            label = item.get("label") or item.get("slug") or item.get("name")
        else:
            label = item
        if label:
            labels.append(str(label))
    return tuple(labels)


def _parse_number(text: str) -> float | None:
    match = _NUMBER_RE.search(text)
    if match is None:
        return None
    try:
        value = float(match.group("number").replace(",", ""))
    except ValueError:
        return None
    suffix = (match.group("suffix") or "").lower()
    if suffix:
        value *= _SUFFIX_SCALE[suffix]
    return value if math.isfinite(value) and value > 0.0 else None


def _specs_in(text: str) -> set[_AssetSpec]:
    return {_ALIAS_TO_ASSET[m.group(1).lower()] for m in _ALIAS_RE.finditer(text)}


def _direction_in(text: str) -> str | None:
    found = {name for name, pattern in _DIRECTION_RES if pattern.search(text)}
    if len(found) != 1:
        # None = no direction stated; two directions = "above or below" ambiguity.
        return None
    return found.pop()


def _single_strike_from_text(text: str) -> float | None:
    """The one strike the text states, or ``None`` when zero or several do.

    Candidate numbers are dollar-prefixed, K/M/B-scaled, or within the same
    short clause as a direction word.  Bare date/percentage numbers therefore
    never become a strike, and two different candidates mark the question
    ambiguous instead of picking one.
    """
    candidates: set[float] = set()
    for match in _NUMBER_RE.finditer(text):
        if not match.group("dollar") and not match.group("suffix"):
            continue
        value = _parse_number(match.group(0))
        if value is not None:
            candidates.add(value)
    if not candidates:
        for match in _DIRECTION_THEN_NUMBER_RE.finditer(text):
            value = _parse_number(match.group(0))
            if value is not None:
                candidates.add(value)
    if len(candidates) != 1:
        return None
    return candidates.pop()


def _range_from_text(text: str) -> tuple[float, float] | None:
    match = _BETWEEN_RE.search(text)
    if match is None:
        return None
    low = _parse_number(match.group("low"))
    high = _parse_number(match.group("high"))
    if low is None or high is None or low >= high:
        return None
    return low, high


def _lookup_asset(text: str) -> _AssetSpec | None:
    """Resolve one metadata token to its registered underlying, or ``None``."""
    key = text.strip().lower()
    if not key:
        return None
    spec = _ALIAS_TO_ASSET.get(key)
    if spec is not None:
        return spec
    normalized = re.sub(r"[^a-z0-9&^=]", "", key)
    if not normalized:
        return None
    spec = (
        _NORMALIZED_ALIAS.get(normalized)
        or _SYMBOL_TO_ASSET.get(normalized)
        or _FEED_SYMBOL_TO_ASSET.get(key)
        or _FEED_SYMBOL_TO_ASSET.get(normalized)
    )
    if spec is not None:
        return spec
    # Crypto metadata often carries the quote asset ("BTCUSDT", "BTC-USD").
    for suffix in ("usdt", "usd"):
        if normalized.endswith(suffix):
            base = normalized[: -len(suffix)]
            spec = _NORMALIZED_ALIAS.get(base) or _SYMBOL_TO_ASSET.get(base)
            if spec is not None:
                return spec
    return None


def _metadata_asset(metadata: Mapping[str, Any] | None) -> _AssetSpec | None:
    if not isinstance(metadata, Mapping):
        return None
    for key in _METADATA_SYMBOL_KEYS:
        raw = metadata.get(key)
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        spec = _lookup_asset(text)
        if spec is not None:
            return spec
        matches = _specs_in(text)
        return matches.pop() if len(matches) == 1 else None
    return None


def _metadata_number(
    metadata: Mapping[str, Any] | None, keys: Sequence[str]
) -> float | None:
    if not isinstance(metadata, Mapping):
        return None
    for key in keys:
        raw = metadata.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        if isinstance(raw, (int, float)):
            value = float(raw)
        else:
            value = _parse_number(str(raw))
        if value is not None and math.isfinite(value) and value > 0.0:
            return value
    return None


def _metadata_direction(metadata: Mapping[str, Any] | None) -> str | None:
    if not isinstance(metadata, Mapping):
        return None
    for key in _METADATA_DIRECTION_KEYS:
        raw = metadata.get(key)
        if raw is None:
            continue
        text = str(raw).strip().lower()
        if text in ("above", "over", "up", "higher"):
            return "above"
        if text in ("below", "under", "down", "lower"):
            return "below"
        if text == "between":
            return "between"
        return None
    return None


def parse_underlying_target(
    *,
    question: str = "",
    tags: Sequence[Any] | str = (),
    metadata: Mapping[str, Any] | None = None,
) -> UnderlyingTarget | None:
    """Parse a price-target digital from a market question and metadata.

    The underlying may be named in the question or in the tags (Gamma publishes
    tag labels).  The strike comes from an explicit metadata field when present,
    otherwise from the question.  Returns ``None`` for anything that is not a
    clean price target: no ticker, two different tickers, no strike, two
    different strikes, no direction, or an underlying with no registered public
    feed (for example an economic datum such as CPI or GDP).
    """
    text = str(question or "")
    metadata_asset = _metadata_asset(metadata)
    text_specs = _specs_in(text)
    if not text_specs:
        text_specs = _specs_in(" ".join(_tag_labels(tags)))
    if metadata_asset is not None:
        if len(text_specs) > 1:
            return None
        if text_specs and metadata_asset not in text_specs:
            return None
        spec = metadata_asset
    elif len(text_specs) == 1:
        spec = next(iter(text_specs))
    else:
        return None

    metadata_strike = _metadata_number(metadata, _METADATA_STRIKE_KEYS)
    metadata_direction = _metadata_direction(metadata)
    text_direction = _direction_in(text)

    if metadata_direction is not None and text_direction is not None:
        if metadata_direction != text_direction:
            return None
    direction = metadata_direction or text_direction

    if metadata_strike is not None:
        if direction in ("above", "below"):
            return UnderlyingTarget(
                symbol=spec.symbol,
                feed_symbol=spec.feed_symbol,
                provider=spec.provider,
                asset_class=spec.asset_class,
                direction=direction,
                strike=metadata_strike,
            )
        if direction == "between":
            return None
        return None

    bounds = _range_from_text(text)
    if bounds is not None:
        return UnderlyingTarget(
            symbol=spec.symbol,
            feed_symbol=spec.feed_symbol,
            provider=spec.provider,
            asset_class=spec.asset_class,
            direction="between",
            strike_low=bounds[0],
            strike_high=bounds[1],
        )

    strike = _single_strike_from_text(text)
    if strike is None or direction not in ("above", "below"):
        return None
    return UnderlyingTarget(
        symbol=spec.symbol,
        feed_symbol=spec.feed_symbol,
        provider=spec.provider,
        asset_class=spec.asset_class,
        direction=direction,
        strike=strike,
    )


# ---------------------------------------------------------------------------
# pure volatility measurement
# ---------------------------------------------------------------------------
def hourly_log_returns(closes: Sequence[float]) -> list[float]:
    """Close-to-close log returns; empty when any close is invalid."""
    returns: list[float] = []
    previous: float | None = None
    for raw in closes:
        close = float(raw)
        if not math.isfinite(close) or close <= 0.0:
            return []
        if previous is not None:
            returns.append(math.log(close / previous))
        previous = close
    return returns


def realized_hourly_variance(returns: Sequence[float]) -> float | None:
    """Zero-mean realized variance of hourly log returns (units: 1/hour)."""
    if len(returns) < 2:
        return None
    total = 0.0
    for value in returns:
        number = float(value)
        if not math.isfinite(number):
            return None
        total += number * number
    variance = total / len(returns)
    return variance if math.isfinite(variance) and variance > 0.0 else None


def annualized_volatility(returns: Sequence[float]) -> float | None:
    """``sqrt(hourly realized variance * 8760)``, or ``None`` if unmeasurable."""
    variance = realized_hourly_variance(returns)
    if variance is None:
        return None
    vol = math.sqrt(variance * HOURS_PER_YEAR)
    return vol if math.isfinite(vol) and vol > 0.0 else None


def snapshot_from_klines(
    feed_symbol: str,
    klines: Sequence[Sequence[Any]],
    *,
    now_ts: float,
    window_hours: float = DEFAULT_VOL_WINDOW_HOURS,
    source: str = VOL_SOURCE_KLINES,
) -> UnderlyingSnapshot | None:
    """Measure spot and annualized realized vol from Binance 1h klines.

    Binance rows are ``[open_time_ms, open, high, low, close, volume, close_time_ms, ...]``.
    Only candles known at ``now_ts`` are used; the volatility window keeps the
    most recent ``window_hours`` *closed* hourly returns, while spot is the last
    known close (which may be the forming candle, i.e. the live price).  Returns
    ``None`` when fewer than :data:`MIN_VOL_SAMPLES` returns exist or the price
    or variance is degenerate, so the caller leaves the market unenriched.
    """
    now_ms = float(now_ts) * 1000.0
    rows: list[tuple[float, float, float]] = []
    for row in klines:
        try:
            open_ms = float(row[0])
            close_ms = float(row[6])
            close = float(row[4])
        except (IndexError, TypeError, ValueError):
            continue
        if not (math.isfinite(open_ms) and math.isfinite(close_ms)):
            continue
        if not math.isfinite(close) or close <= 0.0:
            continue
        rows.append((open_ms, close_ms, close))
    if not rows:
        return None
    rows.sort(key=lambda item: item[0])
    known = [row for row in rows if row[0] <= now_ms]
    if not known:
        return None
    spot = known[-1][2]
    closed = [row for row in known if row[1] <= now_ms]
    if len(closed) < MIN_VOL_SAMPLES + 1:
        return None
    closes = [row[2] for row in closed][-(int(window_hours) + 1):]
    returns = hourly_log_returns(closes)
    if len(returns) < MIN_VOL_SAMPLES:
        return None
    vol = annualized_volatility(returns)
    if vol is None:
        return None
    return UnderlyingSnapshot(
        feed_symbol=feed_symbol,
        spot=spot,
        annualized_volatility=vol,
        window_hours=float(len(returns)),
        samples=len(returns),
        as_of_ts=known[-1][0] / 1000.0,
        source=source,
    )


def yahoo_chart_series(payload: Any) -> list[tuple[float, float]]:
    """Extract ``(bar_start_ts, close)`` rows from a Yahoo v8 chart payload.

    The endpoint returns ``chart.result[0].timestamp`` (UTC seconds) plus
    ``indicators.quote[0].close``; either may carry ``null`` holes for closed
    markets.  Invalid rows are dropped rather than filled, and a provider error
    payload yields no rows so the caller leaves the market unenriched.
    """
    if not isinstance(payload, Mapping):
        return []
    chart = payload.get("chart")
    if not isinstance(chart, Mapping) or chart.get("error"):
        return []
    results = chart.get("result")
    if not isinstance(results, Sequence) or isinstance(results, str) or not results:
        return []
    result = results[0]
    if not isinstance(result, Mapping):
        return []
    timestamps = result.get("timestamp")
    indicators = result.get("indicators")
    if not isinstance(indicators, Mapping):
        return []
    quotes = indicators.get("quote")
    if not isinstance(quotes, Sequence) or isinstance(quotes, str) or not quotes:
        return []
    quote = quotes[0]
    if not isinstance(quote, Mapping):
        return []
    closes = quote.get("close")
    if not isinstance(timestamps, Sequence) or not isinstance(closes, Sequence):
        return []
    rows: list[tuple[float, float]] = []
    for raw_ts, raw_close in zip(timestamps, closes):
        try:
            ts = float(raw_ts)
            close = float(raw_close)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(ts) and math.isfinite(close)) or close <= 0.0:
            continue
        rows.append((ts, close))
    return rows


def snapshot_from_yahoo_chart(
    feed_symbol: str,
    payload: Any,
    *,
    now_ts: float,
    window_hours: float = DEFAULT_VOL_WINDOW_HOURS,
    source: str = VOL_SOURCE_YAHOO,
) -> UnderlyingSnapshot | None:
    """Measure spot and annualized realized vol from a Yahoo 1h chart payload.

    Yahoo timestamps label the *start* of each hourly bar, so a bar is closed
    when ``start + 3600s <= now``.  Spot is the latest known close (which may be
    the forming bar, i.e. the live price) and volatility is the same zero-mean
    hourly realized variance annualized by ``sqrt(8760)`` used for crypto.
    Returns ``None`` when fewer than :data:`MIN_VOL_SAMPLES` closed returns
    exist, matching the Binance path, so a thin or failed feed never fabricates
    a snapshot.
    """
    rows = yahoo_chart_series(payload)
    if not rows:
        return None
    rows.sort(key=lambda item: item[0])
    now = float(now_ts)
    known = [row for row in rows if row[0] <= now]
    if not known:
        return None
    spot = known[-1][1]
    closed = [close for ts, close in known if ts + 3600.0 <= now]
    if len(closed) < MIN_VOL_SAMPLES + 1:
        return None
    closes = closed[-(int(window_hours) + 1):]
    returns = hourly_log_returns(closes)
    if len(returns) < MIN_VOL_SAMPLES:
        return None
    vol = annualized_volatility(returns)
    if vol is None:
        return None
    return UnderlyingSnapshot(
        feed_symbol=feed_symbol,
        spot=spot,
        annualized_volatility=vol,
        window_hours=float(len(returns)),
        samples=len(returns),
        as_of_ts=known[-1][0],
        source=source,
    )
