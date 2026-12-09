"""Public CLOB REST reads (book, midpoint, spread, reward pools)."""

from __future__ import annotations

import asyncio
from typing import Any

import requests

from polymarketbot.logs import get_logger
from polymarketbot.net import (
    FailureSummary,
    RetryPolicy,
    call_with_retries,
    default_read_retry_policy,
)

from .models import (
    OrderBookSnapshot,
    _parse_float,
    _parse_opt_float,
    build_book_snapshot,
)

logger = get_logger("trading.feed")

_READ_FAILURES = FailureSummary(logger)


class _RateLimited(Exception):
    """The venue answered 429; retried inside the same measured read budget."""

    def __init__(self, response: requests.Response) -> None:
        super().__init__("rate limited")
        self.response = response


class _RestMixin:
    """Synchronous REST calls with their async ``to_thread`` wrappers."""

    # -------------------------------------------------------------------------
    # REST API Queries
    # -------------------------------------------------------------------------
    def _ensure_session(self) -> requests.Session:
        if self._sync_session is None:
            from polymarketbot.net import configure_http_pool

            self._sync_session = configure_http_pool(requests.Session(), pool_size=64)
            self._sync_session.headers.update({
                "User-Agent": self.user_agent,
                "Accept": "application/json",
            })
        return self._sync_session

    def _read_retry_policy(self) -> RetryPolicy:
        """Retry policy for an idempotent read (overridable in tests)."""
        return default_read_retry_policy()

    def _rest_get(
        self,
        url: str,
        params: dict[str, Any] | None,
        *,
        label: str,
    ) -> requests.Response | None:
        """GET with bounded retries; ``None`` means the read did not complete.

        429 is retried like a transport failure because the venue is telling us
        to wait, not that the request was wrong. Exhaustion is counted into one
        rate-limited summary line rather than logged per attempt.
        """
        session = self._ensure_session()

        def attempt() -> requests.Response:
            response = session.get(url, params=params, timeout=self.request_timeout)
            if response.status_code == 429:
                raise _RateLimited(response)
            return response

        try:
            response, _retries = call_with_retries(
                attempt,
                policy=self._read_retry_policy(),
                retry_on=(requests.RequestException, _RateLimited),
                label=label,
            )
        except requests.RequestException as exc:
            _READ_FAILURES.record(label)
            logger.debug(f"{label} failed after retries: {exc}")
            return None
        except _RateLimited:
            _READ_FAILURES.record(f"{label} (429)")
            return None
        return response

    def get_book_sync(self, token_id: str, max_retries: int = 3) -> OrderBookSnapshot | None:
        """Fetch L2 order book snapshot for token_id synchronously via public REST."""
        url = f"{self.rest_url}/book"
        resp = self._rest_get(url, {"token_id": token_id}, label="GET /book")
        if resp is None:
            return None
        if resp.status_code != 200:
            logger.warning(f"Error fetching book for {token_id[:12]}: HTTP {resp.status_code}")
            return None
        try:
            data = resp.json()
            snapshot = build_book_snapshot(
                asset_id=token_id,
                raw_bids=data.get("bids", []),
                raw_asks=data.get("asks", []),
                tick_size=_parse_float(data.get("tick_size"), 0.01),
                book_hash=data.get("hash"),
                source="rest",
            )
        except (ValueError, KeyError, TypeError) as exc:
            logger.debug(f"REST get_book parse failed for {token_id[:12]}: {exc}")
            return None
        # REST snapshots are the reconnect base: deltas that follow
        # must apply to this book, not to a pre-outage one.
        self._reset_book(token_id, snapshot)
        return snapshot

    async def fetch_book(self, token_id: str) -> OrderBookSnapshot | None:
        """Fetch L2 order book snapshot for token_id asynchronously via public REST."""
        return await asyncio.to_thread(self.get_book_sync, token_id)

    def get_midpoint_sync(self, token_id: str, max_retries: int = 3) -> float | None:
        """Fetch midpoint price for token_id synchronously via public REST."""
        url = f"{self.rest_url}/midpoint"
        resp = self._rest_get(url, {"token_id": token_id}, label="GET /midpoint")
        if resp is None:
            return None
        if resp.status_code != 200:
            return None
        try:
            data = resp.json()
        except (ValueError, TypeError) as exc:
            logger.debug(f"REST get_midpoint parse failed: {exc}")
            return None
        val = data.get("mid") if isinstance(data, dict) else None
        if val is None and isinstance(data, dict):
            val = data.get("midpoint")
        # A body without a usable mid is "unknown": 0.0 is a valid extreme
        # price and would be indistinguishable from one.
        return _parse_opt_float(val)

    async def fetch_midpoint(self, token_id: str) -> float | None:
        """Fetch midpoint price for token_id asynchronously via public REST."""
        return await asyncio.to_thread(self.get_midpoint_sync, token_id)

    def get_spread_sync(self, token_id: str, max_retries: int = 3) -> float | None:
        """Fetch spread for token_id synchronously via public REST."""
        url = f"{self.rest_url}/spread"
        resp = self._rest_get(url, {"token_id": token_id}, label="GET /spread")
        if resp is None:
            return None
        if resp.status_code != 200:
            return None
        try:
            data = resp.json()
        except (ValueError, TypeError) as exc:
            logger.debug(f"REST get_spread parse failed: {exc}")
            return None
        # Missing and 0.0 stay distinguishable: a zero spread would read as a
        # locked market.
        return _parse_opt_float(data.get("spread") if isinstance(data, dict) else None)

    async def fetch_spread(self, token_id: str) -> float | None:
        """Fetch spread for token_id asynchronously via public REST."""
        return await asyncio.to_thread(self.get_spread_sync, token_id)

    def get_rewards_markets_sync(
        self,
        limit: int = 20,
        order_by: str = "rate_per_day",
        position: str = "DESC",
        max_retries: int = 3,
    ) -> list[dict[str, Any]]:
        """Fetch active reward market pools synchronously from CLOB REST endpoint."""
        url = f"{self.rest_url}/rewards/markets/multi"
        params = {
            "order_by": order_by,
            "position": position,
            "page_size": max(limit, 10),
        }
        resp = self._rest_get(url, params, label="GET /rewards/markets/multi")
        if resp is None or resp.status_code != 200:
            return []
        try:
            data = resp.json()
        except (ValueError, TypeError) as exc:
            logger.warning(f"REST get_rewards_markets parse failed: {exc}")
            return []
        if isinstance(data, dict):
            return (data.get("data", []) or [])[:limit]
        if isinstance(data, list):
            return data[:limit]
        return []

    async def fetch_rewards_markets(
        self,
        limit: int = 20,
        order_by: str = "rate_per_day",
        position: str = "DESC",
    ) -> list[dict[str, Any]]:
        """Fetch active reward market pools asynchronously from CLOB REST endpoint."""
        return await asyncio.to_thread(self.get_rewards_markets_sync, limit, order_by, position)
