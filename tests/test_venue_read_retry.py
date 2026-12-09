"""Deterministic tests for bounded read retries, last-known-good status, and the RTT probe.

The transport is a fake session: no network, no clocks, no sleeps beyond the
tiny backoff the policy under test asks for.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import requests
from loguru import logger as loguru_logger

from polymarketbot.live.paper_venue import PaperClobClient, PaperVenueState
from polymarketbot.net import (
    FailureSummary,
    LastKnownGood,
    RetryPolicy,
    call_with_retries,
    measured_p50_s,
    measured_p95_s,
)
from polymarketbot.strategy.latency import RttProbe
from polymarketbot.strategy.venue.clob.common import ClobAPIError
from polymarketbot.strategy.venue.clob.http import (
    LAST_KNOWN_GOOD_AGE_KEY,
    HttpMixin,
)
from polymarketbot.strategy.venue.feed.rest import _RestMixin


class FakeResponse:
    def __init__(self, payload=None, status_code: int = 200, text: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text or json.dumps(payload or {})

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


class FakeSession:
    """Serves queued responses/exceptions in order and records every call."""

    def __init__(self, *items):
        self.items = list(items)
        self.calls: list[tuple[str, str, dict]] = []

    def _next(self):
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def get(self, url, **kwargs):
        self.calls.append(("GET", url, kwargs))
        return self._next()

    def post(self, url, **kwargs):
        self.calls.append(("POST", url, kwargs))
        return self._next()

    def delete(self, url, **kwargs):
        self.calls.append(("DELETE", url, kwargs))
        return self._next()


class _Capture:
    def __init__(self):
        self.info_messages: list[str] = []
        self.warning_messages: list[str] = []

    def info(self, message: str) -> None:
        self.info_messages.append(message)

    def warning(self, message: str) -> None:
        self.warning_messages.append(message)


class _StubClob(HttpMixin):
    """Minimal HttpMixin host so ``_request`` is tested without a live client."""

    base_url = "https://clob.test"
    timeout = 1.0

    def __init__(self, session: FakeSession, policy: RetryPolicy | None = None):
        self._fake = session
        self._policy = policy or RetryPolicy()
        self.credentials = SimpleNamespace(is_configured=True)

    def _get_session(self):
        return self._fake

    def _reset_thread_session(self) -> None:
        pass

    def _read_retry_policy(self) -> RetryPolicy:
        return self._policy


class _StubFeed(_RestMixin):
    """Minimal feed host so the REST reads run without a websocket stack."""

    rest_url = "https://clob.test"
    request_timeout = 1.0
    user_agent = "test-agent"

    def __init__(self, session: FakeSession, policy: RetryPolicy | None = None):
        self._sync_session = session
        self._policy = policy or RetryPolicy()

    def _read_retry_policy(self) -> RetryPolicy:
        return self._policy


def _fast_policy(max_retries: int = 2) -> RetryPolicy:
    return RetryPolicy(max_retries=max_retries, base_delay_s=0.001, total_budget_s=1.0)


# ---------------------------------------------------------------- retry primitive
def test_timeout_then_success_returns_value_with_retry_count_logged():
    calls: list[int] = []
    sleeps: list[float] = []

    def read():
        calls.append(1)
        if len(calls) < 3:
            raise requests.Timeout("read timed out")
        return {"closed": False}

    capture = _Capture()
    value, retries = call_with_retries(
        read,
        policy=_fast_policy(),
        label="GET /markets",
        log=capture,
        sleep=sleeps.append,
        rng=lambda _low, _high: 1.0,
    )

    assert value == {"closed": False}
    assert retries == 2
    assert len(calls) == 3
    assert len(sleeps) == 2
    assert any("2 retries" in message for message in capture.info_messages)


def test_exhausted_retries_raise_after_the_cap():
    calls: list[int] = []

    def read():
        calls.append(1)
        raise requests.Timeout("read timed out")

    with pytest.raises(requests.Timeout):
        call_with_retries(
            read,
            policy=_fast_policy(max_retries=2),
            log=_Capture(),
            sleep=lambda _s: None,
            rng=lambda _low, _high: 1.0,
        )
    assert len(calls) == 3  # one attempt + two retries


def test_disabled_policy_is_a_single_attempt():
    calls: list[int] = []

    def read():
        calls.append(1)
        raise requests.Timeout("no budget")

    with pytest.raises(requests.Timeout):
        call_with_retries(read, policy=RetryPolicy(), log=_Capture())
    assert len(calls) == 1


def test_failure_summary_counts_by_endpoint_and_flushes_once_per_window():
    now = [0.0]
    capture = _Capture()
    summary = FailureSummary(log=capture, window_s=60.0, clock=lambda: now[0])

    summary.record("GET /markets")
    summary.record("GET /markets")
    summary.record("GET /book")
    assert summary.counts["GET /markets"] == 2
    assert not capture.warning_messages

    now[0] = 61.0
    summary.flush()
    assert len(capture.warning_messages) == 1
    assert "GET /markets=2" in capture.warning_messages[0]
    assert "GET /book=1" in capture.warning_messages[0]
    assert not summary.counts

    summary.record("GET /markets")
    assert summary.counts["GET /markets"] == 1


# ---------------------------------------------------------------- clob http reads
def test_clob_get_retries_and_returns_the_value():
    session = FakeSession(
        requests.Timeout("read timed out"),
        FakeResponse({"closed": True, "accepting_orders": False}),
    )
    client = _StubClob(session, _fast_policy())

    payload = client._request("GET", "/markets/0xabc", auth=False)

    assert payload == {"closed": True, "accepting_orders": False}
    assert len(session.calls) == 2


def test_clob_get_exhaustion_returns_last_known_value_with_age():
    now = [100.0]
    client = _StubClob(
        FakeSession(FakeResponse({"closed": False, "accepting_orders": True})),
        _fast_policy(),
    )
    client._status_lkg = LastKnownGood(max_age_s=180.0, clock=lambda: now[0])
    first = client._request("GET", "/markets/0xabc", auth=False)
    assert first["accepting_orders"] is True

    now[0] += 30.0
    failing = FakeSession(
        requests.Timeout("read timed out"),
        requests.Timeout("read timed out"),
        requests.Timeout("read timed out"),
    )
    client._fake = failing
    payload = client._request("GET", "/markets/0xabc", auth=False)

    assert payload["closed"] is False
    assert payload[LAST_KNOWN_GOOD_AGE_KEY] == pytest.approx(30.0)
    assert len(failing.calls) == 3  # one attempt + two retries, then the cache


def test_clob_get_refuses_last_known_value_past_staleness_bound():
    now = [100.0]
    client = _StubClob(
        FakeSession(FakeResponse({"closed": False, "accepting_orders": True})),
        _fast_policy(),
    )
    client._status_lkg = LastKnownGood(max_age_s=180.0, clock=lambda: now[0])
    client._request("GET", "/markets/0xabc", auth=False)

    now[0] += 181.0
    client._fake = FakeSession(
        requests.Timeout("read timed out"),
        requests.Timeout("read timed out"),
        requests.Timeout("read timed out"),
    )
    with pytest.raises(ClobAPIError, match="transport error"):
        client._request("GET", "/markets/0xabc", auth=False)


def test_clob_write_is_never_retried():
    session = FakeSession(requests.Timeout("read timed out"))
    client = _StubClob(session, _fast_policy())

    with pytest.raises(ClobAPIError, match="transport error") as excinfo:
        client._request("POST", "/order", body="{}", auth=False)

    assert len(session.calls) == 1
    assert getattr(excinfo.value, "status_code", None) == 0


# ---------------------------------------------------------------- rest reads
def test_rest_midpoint_retries_transport_failure_then_parses():
    session = FakeSession(
        requests.Timeout("read timed out"),
        FakeResponse({"mid": "0.42"}),
    )
    feed = _StubFeed(session, _fast_policy())

    assert feed.get_midpoint_sync("token") == pytest.approx(0.42)
    assert len(session.calls) == 2


# ---------------------------------------------------------------- paper status read
def test_paper_status_retries_then_returns_body():
    state = PaperVenueState(initial_cash=1000.0)
    state.http_session = FakeSession(
        requests.Timeout("read timed out"),
        FakeResponse({"closed": True, "accepting_orders": False}),
    )
    client = PaperClobClient(state)
    client._read_retry_policy = lambda: _fast_policy()  # type: ignore[method-assign]

    body = client.get_market("0xabc")

    assert body is not None and body["closed"] is True
    assert len(state.http_session.calls) == 2


def test_paper_status_serves_last_known_body_with_age():
    now = [100.0]
    state = PaperVenueState(initial_cash=1000.0)
    state.http_session = FakeSession(FakeResponse({"closed": False, "accepting_orders": True}))
    client = PaperClobClient(state)
    client._read_retry_policy = lambda: _fast_policy()  # type: ignore[method-assign]
    client._status_lkg = LastKnownGood(max_age_s=180.0, clock=lambda: now[0])
    client.get_market("0xabc")

    now[0] += 45.0
    state.http_session = FakeSession(
        requests.Timeout("read timed out"),
        requests.Timeout("read timed out"),
        requests.Timeout("read timed out"),
    )
    body = client.get_market("0xabc")

    assert body is not None
    assert body["accepting_orders"] is True
    assert body[LAST_KNOWN_GOOD_AGE_KEY] == pytest.approx(45.0)
    assert len(state.http_session.calls) == 3


def test_paper_status_past_staleness_bound_raises():
    now = [100.0]
    state = PaperVenueState(initial_cash=1000.0)
    state.http_session = FakeSession(FakeResponse({"closed": False, "accepting_orders": True}))
    client = PaperClobClient(state)
    client._read_retry_policy = lambda: _fast_policy()  # type: ignore[method-assign]
    client._status_lkg = LastKnownGood(max_age_s=180.0, clock=lambda: now[0])
    client.get_market("0xabc")

    now[0] += 181.0
    state.http_session = FakeSession(
        requests.Timeout("read timed out"),
        requests.Timeout("read timed out"),
        requests.Timeout("read timed out"),
    )
    with pytest.raises(ClobAPIError):
        client.get_market("0xabc")


# ---------------------------------------------------------------- latency probe
def test_measured_latency_reads_the_probe_report_contract(tmp_path):
    report = tmp_path / "local_latency.json"
    report.write_text(
        json.dumps({"endpoints": {"clob_time": {"ttfb_p50_ms": 250.0, "ttfb_p95_ms": 500.0}}}),
        encoding="utf-8",
    )
    assert measured_p50_s(report) == pytest.approx(0.250)
    assert measured_p95_s(report) == pytest.approx(0.500)


def test_rtt_probe_seeds_from_nested_legacy_report(tmp_path):
    legacy = tmp_path / "local_latency.json"
    legacy.write_text(
        json.dumps({"endpoints": {"clob_time": {"ttfb_p50_ms": 300.0}}}),
        encoding="utf-8",
    )
    probe = RttProbe(
        "https://clob.test",
        FakeSession(),
        persisted=tmp_path / "absent.json",
        legacy=legacy,
    )
    assert probe.p50() == pytest.approx(0.300)


def test_rtt_probe_retries_dns_failure_then_measures(tmp_path):
    session = FakeSession(
        requests.ConnectionError("NameResolutionError"),
        requests.ConnectionError("NameResolutionError"),
        FakeResponse({"time": 1}),
    )
    probe = RttProbe(
        "https://clob.test",
        session,
        persisted=tmp_path / "clob_rtt.json",
        legacy=tmp_path / "absent.json",
    )
    probe._retry_policy = lambda: _fast_policy()  # type: ignore[method-assign]

    measured = probe.measure()

    assert measured is not None and measured > 0.0
    assert len(session.calls) == 3
    assert probe._outage is False


def test_rtt_probe_falls_back_to_persisted_p50_and_warns_once_per_outage(tmp_path):
    legacy = tmp_path / "local_latency.json"
    legacy.write_text(
        json.dumps({"endpoints": {"clob_time": {"ttfb_p50_ms": 250.0}}}),
        encoding="utf-8",
    )
    session = FakeSession(
        *(requests.ConnectionError("NameResolutionError") for _ in range(6))
    )
    probe = RttProbe(
        "https://clob.test",
        session,
        persisted=tmp_path / "absent.json",
        legacy=legacy,
    )
    probe._retry_policy = lambda: _fast_policy()  # type: ignore[method-assign]

    messages: list[tuple[str, str]] = []
    sink = loguru_logger.add(
        lambda message: messages.append(
            (message.record["level"].name, message.record["message"])
        ),
        level="DEBUG",
    )
    try:
        assert probe.measure() == pytest.approx(0.250)
        assert probe.measure() == pytest.approx(0.250)
    finally:
        loguru_logger.remove(sink)

    warnings = [
        text
        for level, text in messages
        if level == "WARNING" and "RTT probe unavailable" in text
    ]
    assert len(warnings) == 1
    assert probe._outage is True
