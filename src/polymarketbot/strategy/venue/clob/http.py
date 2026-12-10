"""Thread-local HTTP sessions, authenticated requests and cursor pagination."""

from __future__ import annotations

import statistics
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import requests

from polymarketbot.logs import get_logger
from polymarketbot.net import (
    FailureSummary,
    LastKnownGood,
    RetryPolicy,
    call_with_retries,
    configure_http_pool,
    default_read_retry_policy,
    invalidate_host,
)
from polymarketbot.strategy.venue.clob.common import (
    END_CURSOR,
    USER_AGENT,
    ClobAPIError,
)

logger = get_logger("clob_client")

# The lifecycle polls GET /markets/{id} every 60 s (MARKET_STATUS_INTERVAL in
# live.runner_market). Three missed polls is the longest a last-known status
# may stand in for a fresh one; past that the read must fail loudly instead of
# trading a dead market. Kept as a literal because importing the runner here
# would close an import cycle (runner -> clob -> runner).
MARKET_STATUS_STALE_AFTER_S = 180.0

LAST_KNOWN_GOOD_AGE_KEY = "_last_known_good_age_s"
"""Age (seconds) stamped on a market payload served from the last-known-good cache."""

RTT_SAMPLES = 9
"""Samples in the rolling ``GET /time`` p50 (the paper venue's ``RttProbe`` default)."""

_READ_FAILURES = FailureSummary(logger)
_STATUS_FALLBACKS = FailureSummary(logger)
_STATUS_CACHE_LOCK = threading.Lock()


def _read_label(method: str, path: str) -> str:
    """Collapse per-condition-id paths so a summary counts one endpoint."""
    clean = path.split("?", 1)[0]
    if clean.startswith("/markets/"):
        return f"{method} /markets"
    return f"{method} {clean}"


class HttpMixin:
    """HTTP plumbing shared by every CLOB call."""


    def _get_session(self) -> requests.Session:
        """Return the calling thread's requests.Session (created lazily)."""
        session = getattr(self._session_local, "session", None)
        if session is None:
            session = configure_http_pool(requests.Session(), pool_size=64)
            session.headers.update({
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": USER_AGENT,
            })
            self._session_local.session = session
            with self._sessions_lock:
                self._sessions.append(session)
        return session

    def _reset_thread_session(self) -> None:
        """Close and drop the calling thread's cached session (evicting dead sockets)."""
        old = getattr(self._session_local, "session", None)
        if old is not None:
            self._session_local.session = None
            with self._sessions_lock:
                if old in self._sessions:
                    self._sessions.remove(old)
            close_fn = getattr(old, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:  # noqa: BLE001, S110 - best-effort socket teardown
                    pass

    @property
    def session(self) -> requests.Session:
        """This thread's HTTP session (kept for callers that pass it on)."""
        return self._get_session()

    def close(self) -> None:
        """Close every session and connection pool created by this client (best effort)."""
        with self._sessions_lock:
            sessions = list(self._sessions)
            self._sessions.clear()
        for session in sessions:
            try:
                session.close()
            except Exception:  # noqa: BLE001, S110 - best-effort teardown of pooled connections
                pass

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: str | None = None,
        auth: bool = True,
    ) -> Any:
        """Execute one CLOB REST call and return its parsed JSON body.

        Raises:
            ClobAPIError: on a non-2xx response, a transport error, or a body
                that is not valid JSON. The signature is computed over the bare
                path (query parameters are not signed), matching py-clob-client's
                ``create_level_2_headers`` (see ``py_clob_client/headers/headers.py``).
        """
        method = method.upper()
        if auth and not self.credentials.is_configured:
            raise ClobAPIError(
                f"{method} {path} requires L2 API credentials",
                status_code=401,
                path=path,
            )

        headers = self._get_auth_headers(method, path, body=body) if auth else {}
        kwargs: dict[str, Any] = {"headers": headers, "timeout": self.timeout}
        if params:
            kwargs["params"] = params
        if body is not None:
            kwargs["data"] = body

        url = f"{self.base_url}{path}"
        # Only idempotent GETs retry. POST /order and DELETE /order are writes:
        # a timeout after the venue accepted one must surface, not be replayed.
        policy = self._read_retry_policy() if method == "GET" else RetryPolicy()
        label = _read_label(method, path)
        cacheable = method == "GET" and path.startswith("/markets/")

        def attempt() -> requests.Response:
            session = self._get_session()
            if method == "GET":
                return session.get(url, **kwargs)
            if method == "POST":
                return session.post(url, **kwargs)
            if method == "DELETE":
                return session.delete(url, **kwargs)
            return session.request(method, url, **kwargs)

        def on_retry(_exc: BaseException, retry_index: int) -> None:
            # A dead pooled socket is the common timeout cause; drop it. Only a
            # second consecutive failure indicts the resolution, so re-probe DNS
            # then rather than on every blip.
            self._reset_thread_session()
            if retry_index >= 1:
                host = urlsplit(self.base_url).hostname
                if host:
                    invalidate_host(host)

        try:
            resp, _retries = call_with_retries(
                attempt,
                policy=policy,
                label=label,
                on_retry=on_retry,
            )
        except requests.RequestException as e:
            _READ_FAILURES.record(label)
            fallback = self._last_known_market_status(path, cacheable, label)
            if fallback is not None:
                return fallback
            raise ClobAPIError(
                f"{method} {path} transport error: {e}",
                status_code=0,
                path=path,
            ) from e

        text = getattr(resp, "text", "") or ""
        if not 200 <= resp.status_code < 300:
            if cacheable and resp.status_code >= 500:
                fallback = self._last_known_market_status(path, cacheable, label)
                if fallback is not None:
                    return fallback
            raise ClobAPIError(
                f"{method} {path} returned HTTP {resp.status_code}: {text[:300]}",
                status_code=resp.status_code,
                path=path,
                response_text=text,
            )
        try:
            payload = resp.json()
        except ValueError as e:
            raise ClobAPIError(
                f"{method} {path} returned an unparseable body: {text[:300]}",
                status_code=resp.status_code,
                path=path,
                response_text=text,
            ) from e
        if cacheable and isinstance(payload, dict):
            self._market_status_lkg().put(path, dict(payload))
        return payload

    def _read_retry_policy(self) -> RetryPolicy:
        """Retry policy for an idempotent read (overridable in tests)."""
        return default_read_retry_policy()

    def measure_clob_rtt_ms(self) -> float | None:
        """Measure one ``GET /time`` round trip and return the rolling p50 in ms.

        This is the live client's own latency measurement, the number every
        action that changes order state must pay before it can be treated as
        landed (``last_clob_rtt_ms``). It is deliberately a single attempt:
        a retried probe measures the retry, not the venue, and a probe that
        answers neither way leaves the round trip unmeasured — the caller then
        refuses the action instead of executing it at zero latency.

        The persisted ``data/derived/clob_rtt.json`` p50 is not a substitute:
        it is a different process's sample, written on a different network.

        Returns:
            The measured p50 in milliseconds, or ``None`` when the probe failed.
        """
        url = f"{self.base_url}/time"
        started = time.perf_counter()
        try:
            response = self._get_session().get(url, timeout=self.timeout)
        except requests.RequestException as e:
            logger.warning(f"GET /time round-trip measurement failed: {e}")
            return None
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        status = getattr(response, "status_code", 0)
        if status != 200:
            logger.warning(
                f"GET /time round-trip measurement failed: HTTP {status}"
            )
            return None
        samples = getattr(self, "_rtt_samples_ms", None)
        if samples is None:
            samples = []
            self._rtt_samples_ms = samples
        samples.append(elapsed_ms)
        del samples[:-RTT_SAMPLES]
        p50 = float(statistics.median(samples))
        self._last_clob_rtt_ms = p50
        logger.debug(
            f"Measured CLOB round trip: {elapsed_ms:.1f} ms "
            f"(p50 {p50:.1f} ms over {len(samples)} samples)"
        )
        return p50

    def _market_status_lkg(self) -> LastKnownGood:
        cache = getattr(self, "_status_lkg", None)
        if cache is None:
            with _STATUS_CACHE_LOCK:
                cache = getattr(self, "_status_lkg", None)
                if cache is None:
                    cache = LastKnownGood(max_age_s=MARKET_STATUS_STALE_AFTER_S)
                    self._status_lkg = cache
        return cache

    def _last_known_market_status(
        self, path: str, cacheable: bool, label: str
    ) -> dict[str, Any] | None:
        """A fresh-enough last-known market payload, stamped with its age.

        Returning a stale status silently would keep quoting a market that may
        have closed, so the age travels in the payload (telemetry reads
        ``LAST_KNOWN_GOOD_AGE_KEY``) and the fallback is summarized once per
        window. Past the staleness bound this returns ``None`` and the caller
        raises, which the lifecycle reports as an unknown status.
        """
        if not cacheable:
            return None
        cached = self._market_status_lkg().get(path)
        if cached is None:
            return None
        if cached.stale:
            logger.warning(
                f"GET {path}: last-known market status is {cached.age_s:.1f}s old, "
                f"past the {MARKET_STATUS_STALE_AFTER_S:.0f}s bound; refusing it"
            )
            return None
        if not isinstance(cached.value, dict):
            return None
        payload = dict(cached.value)
        payload[LAST_KNOWN_GOOD_AGE_KEY] = round(cached.age_s, 3)
        _STATUS_FALLBACKS.record(f"{label} last-known-good")
        return payload

    def _paginate(
        self,
        path: str,
        base_params: dict[str, Any] | None = None,
        *,
        max_pages: int = 20,
    ) -> list[dict[str, Any]]:
        """Follow ``next_cursor`` over a ``{limit, next_cursor, count, data}`` endpoint.

        Reference: ``GET /data/orders`` / ``GET /data/trades`` in
        https://docs.polymarket.com/api-reference/trade/get-user-orders and
        https://raw.githubusercontent.com/Polymarket/py-clob-client/main/py_clob_client/client.py
        (``get_orders`` / ``get_trades``; ``END_CURSOR = "LTE="``).

        Raises:
            ClobAPIError: on a failed call, an unexpected body, a repeated
                cursor, or a list that is still truncated at ``max_pages``.
        """
        pages = max(1, int(max_pages))
        results: list[dict[str, Any]] = []
        seen_cursors: set[str] = set()
        cursor = "MA=="
        for page in range(pages):
            params = dict(base_params or {})
            params["next_cursor"] = cursor
            payload = self._request("GET", path, params=params)
            if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
                raise ClobAPIError(
                    f"GET {path} returned an unexpected body "
                    f"(expected an object with a 'data' list)",
                    status_code=200,
                    path=path,
                )
            results.extend(item for item in payload["data"] if isinstance(item, dict))

            next_cursor = payload.get("next_cursor")
            next_cursor = "" if next_cursor is None else str(next_cursor)
            if not next_cursor or next_cursor == END_CURSOR:
                return results
            if next_cursor in seen_cursors:
                raise ClobAPIError(
                    f"GET {path} repeated pagination cursor {next_cursor!r}; "
                    f"refusing to return a partial order list",
                    status_code=200,
                    path=path,
                )
            seen_cursors.add(next_cursor)
            if page == pages - 1:
                # A truncated list is indistinguishable from "the missing
                # orders are gone" at every caller that reconciles against it,
                # so refuse instead of returning a partial view.
                raise ClobAPIError(
                    f"GET {path} stopped at max_pages={pages} with more pages available; "
                    f"refusing to return a truncated list",
                    status_code=200,
                    path=path,
                )
            cursor = next_cursor
        return results
