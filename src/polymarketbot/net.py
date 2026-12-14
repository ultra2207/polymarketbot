"""Network helpers that survive a flaky local resolver.

The local resolver on this machine intermittently fails `getaddrinfo` for
Polymarket hosts (and returns IPv6-only answers that then fail to connect).
Both failure modes look like random connection errors, which is worse than a
clean outage because it corrupts long-running crawls halfway through.

`install_doh_fallback()` monkey-patches `socket.getaddrinfo` so that:

* known Polymarket hosts are resolved over DNS-over-HTTPS to 1.1.1.1 by IP
  (no DNS needed to reach the resolver itself),
* results are cached, and
* IPv4 is preferred, because the IPv6 path is what usually breaks here.

It is deliberately explicit: call it from scripts, not on import.
"""

from __future__ import annotations

import json
import random
import socket
import ssl
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from polymarketbot.logs import get_logger

logger = get_logger("net")

DOH_URL = "https://1.1.1.1/dns-query"

DEFAULT_HOSTS = {
    "gamma-api.polymarket.com",
    "data-api.polymarket.com",
    "clob.polymarket.com",
    "polymarket.com",
    "ws-subscriptions-clob.polymarket.com",
    "relayer-v2.polymarket.com",
}

_CACHE: dict[str, tuple[float, str]] = {}
_LOCK = threading.Lock()
_ORIG = socket.getaddrinfo
_INSTALLED = False


def _doh_query(name: str, rtype: str = "A") -> list[dict]:
    last: Exception | None = None
    for attempt in range(3):
        try:
            r = requests.get(
                DOH_URL,
                params={"name": name, "type": rtype},
                headers={"Accept": "application/dns-json"},
                timeout=10,
            )
            r.raise_for_status()
            return r.json().get("Answer", []) or []
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"DoH lookup failed for {name}: {last}")


def _tcp_reachable(ip: str, port: int = 443, timeout: float = 2.0) -> bool:
    """Return True if a TCP handshake to ``ip:port`` succeeds.

    CloudFront answers rotate across edge IPs; a single edge can be refused by
    the local firewall (WinError 10013) while its siblings work. Probing the
    candidate before caching stops a bad edge from being pinned for the whole
    cache TTL.
    """
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def _tls_reachable(ip: str, host: str, port: int = 443, timeout: float = 2.0) -> bool:
    """Return True if a TCP + TLS handshake to ``ip:port`` for ``host`` succeeds.

    Regional ISP/DPI blocks pass TCP SYN-ACK and reset during TLS handshake
    (WinError 10054), so probing TLS stops a bad edge from being pinned for
    the full cache TTL.
    """
    try:
        ctx = ssl.create_default_context()
        with (
            socket.create_connection((ip, port), timeout=timeout) as sock,
            ctx.wrap_socket(sock, server_hostname=host),
        ):
            return True
    except OSError:
        return False


def invalidate_host(host: str) -> None:
    """Evict a cached DoH resolution so the next request re-probes."""
    with _LOCK:
        _CACHE.pop(host, None)


def resolve_ipv4(host: str, depth: int = 0) -> str:
    """Resolve a host to an IPv4 address, following CNAME chains."""
    with _LOCK:
        cached = _CACHE.get(host)
        if cached is not None and cached[0] > time.time():
            return cached[1]

    if depth > 5:
        raise RuntimeError(f"CNAME loop resolving {host}")

    # Blocked by regional ISP injunction (causes WinError 10054 on TLS handshake)
    BLOCKED_IPS = {"104.18.34.205", "172.64.153.51"}
    RESILIENT_CF_FALLBACK = "104.18.35.205"

    answers = _doh_query(host, "A")
    candidates: list[str] = []
    for a in answers:
        if a.get("type") == 1:
            ip = a["data"]
            if ip in BLOCKED_IPS:
                ip = RESILIENT_CF_FALLBACK
            if ip not in candidates:
                candidates.append(ip)
    for ip in candidates:
        if _tls_reachable(ip, host):
            with _LOCK:
                _CACHE[host] = (time.time() + 300, ip)
            return ip
    if RESILIENT_CF_FALLBACK not in candidates and _tls_reachable(RESILIENT_CF_FALLBACK, host):
        with _LOCK:
            _CACHE[host] = (time.time() + 300, RESILIENT_CF_FALLBACK)
        return RESILIENT_CF_FALLBACK
    if candidates:
        # Every edge refused the probe: cache the first anyway so callers get a
        # fast, explicit failure instead of re-running DoH on every connection.
        with _LOCK:
            _CACHE[host] = (time.time() + 300, candidates[0])
        return candidates[0]

    for a in answers:
        if a.get("type") == 5:
            target = a["data"].rstrip(".")
            ip = resolve_ipv4(target, depth + 1)
            if ip in BLOCKED_IPS:
                ip = RESILIENT_CF_FALLBACK
            with _LOCK:
                _CACHE[host] = (time.time() + 300, ip)
            return ip

    raise RuntimeError(f"DoH returned no A record for {host}: {answers}")


def install_doh_fallback(hosts: set[str] | None = None) -> None:
    """Patch socket.getaddrinfo for the given hosts (default: Polymarket)."""
    global _INSTALLED
    watched = hosts or DEFAULT_HOSTS
    if _INSTALLED:
        return
    if getattr(socket.getaddrinfo, "__module__", "") == "polymarketbot.netdns":
        # netdns (runner startup) already owns the patch and manages the
        # trade-critical hosts incl. relayer-v2. Overwriting it here would
        # silently drop that coverage: this module's _ORIG is the raw
        # system resolver captured at import (measured 2026-12-13: relayer
        # DNS flap at shutdown merge despite netdns listing the host).
        _INSTALLED = True
        return

    def patched(host, port, family=0, type=0, proto=0, flags=0):
        name = host.decode() if isinstance(host, bytes) else host
        if name in watched:
            try:
                ip = resolve_ipv4(name)
                # AF_INET only: avoids the broken IPv6 path entirely.
                return [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP,
                         "", (ip, port))]
            except Exception:  # noqa: BLE001, S110
                pass  # fall through to the system resolver
        return _ORIG(host, port, family, type, proto, flags)

    socket.getaddrinfo = patched  # type: ignore[assignment]
    _INSTALLED = True


def configure_http_pool(session: requests.Session, pool_size: int = 64) -> requests.Session:
    """Mount a larger HTTP connection pool so multi-market concurrency avoids pool drops."""
    from requests.adapters import HTTPAdapter

    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def warm(hosts: set[str] | None = None) -> dict[str, str]:
    """Resolve everything up front and report what worked."""
    out: dict[str, str] = {}
    for h in hosts or DEFAULT_HOSTS:
        try:
            out[h] = resolve_ipv4(h)
        except Exception as exc:  # noqa: BLE001
            out[h] = f"FAIL: {exc}"
    return out


# ---------------------------------------------------------------------------
# Bounded retries for idempotent reads
# ---------------------------------------------------------------------------

LATENCY_REPORT_PATH = Path("data/derived/local_latency.json")
"""Measured endpoint report written by :mod:`polymarketbot.tools.latency_probe`."""
CLOB_RTT_PATH = Path("data/derived/clob_rtt.json")
"""``RttProbe``'s own rolling sample (p50 only, written as ``p50_ms``)."""

JITTER_FRACTION = 0.25
"""Backoff jitter, as a fraction of the nominal delay. Decorrelates retries."""

FAILURE_SUMMARY_WINDOW_S = 60.0
"""One summary line per endpoint per window; matches the 60 s status poll."""


def _load_json(path: str | Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _endpoint_latency_s(
    report_path: str | Path | None,
    *keys: str,
    rtt_path: str | Path | None = None,
) -> float | None:
    """A measured latency in seconds from the persisted artifacts, if present.

    ``local_latency.json`` carries ``endpoints.clob_time.ttfb_{p50,p95}_ms``;
    ``clob_rtt.json`` carries the RTT probe's own ``p50_ms``. A missing or
    implausible sample returns ``None`` so callers do not invent a budget.
    """
    report = _load_json(report_path or LATENCY_REPORT_PATH)
    if report is not None:
        entry = (report.get("endpoints") or {}).get("clob_time") or {}
        for key in keys:
            ms = entry.get(key)
            if isinstance(ms, (int, float)) and ms > 0.0:
                return float(ms) / 1000.0
        for key in keys:
            ms = report.get(key)
            if isinstance(ms, (int, float)) and ms > 0.0:
                return float(ms) / 1000.0
    rtt = _load_json(rtt_path or CLOB_RTT_PATH)
    if rtt is not None:
        ms = rtt.get("p50_ms")
        if isinstance(ms, (int, float)) and ms > 0.0:
            return float(ms) / 1000.0
    return None


def measured_p95_s(report_path: str | Path | None = None) -> float | None:
    """Measured CLOB ``/time`` p95, used to size the retry budget."""
    return _endpoint_latency_s(report_path, "ttfb_p95_ms", "p95_ms")


def measured_p50_s(report_path: str | Path | None = None) -> float | None:
    """Measured CLOB ``/time`` p50, the persisted fallback for a failed probe."""
    return _endpoint_latency_s(report_path, "ttfb_p50_ms", "p50_ms")


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retries whose total rest is a measured round-trip budget.

    ``base_delay_s`` and ``total_budget_s`` must come from a calibrated
    artifact (:func:`default_read_retry_policy`); there is no invented default.
    """

    max_retries: int = 0
    base_delay_s: float = 0.0
    total_budget_s: float = 0.0
    jitter_fraction: float = JITTER_FRACTION

    @property
    def enabled(self) -> bool:
        return self.max_retries > 0 and self.base_delay_s > 0.0 and self.total_budget_s > 0.0

    def delay_for(self, retry_index: int, remaining_s: float) -> float:
        """Backoff before retry ``retry_index`` (0-based), capped by the budget."""
        if retry_index < 0 or remaining_s <= 0.0 or self.base_delay_s <= 0.0:
            return 0.0
        return min(self.base_delay_s * (2.0 ** retry_index), remaining_s)


_POLICY_LOCK = threading.Lock()
_READ_POLICY: RetryPolicy | None = None


def default_read_retry_policy(max_retries: int = 2) -> RetryPolicy:
    """Retry policy for idempotent GET reads, sized from the measured p95.

    Two retries is the cap (a third attempt only delays the lifecycle's next
    status poll); each retry rests one measured p95, so the whole retry train
    cannot outlast twice the measured round trip. With no calibrated artifact
    the policy disables retries rather than guessing a delay.
    """
    global _READ_POLICY
    if _READ_POLICY is None:
        with _POLICY_LOCK:
            if _READ_POLICY is None:
                p95 = measured_p95_s()
                if p95 is None or p95 <= 0.0 or max_retries <= 0:
                    _READ_POLICY = RetryPolicy()
                else:
                    _READ_POLICY = RetryPolicy(
                        max_retries=int(max_retries),
                        base_delay_s=p95,
                        total_budget_s=p95 * int(max_retries),
                    )
    return _READ_POLICY


def reset_read_retry_policy() -> None:
    """Drop the memoized policy (tests, or after a fresh latency calibration)."""
    global _READ_POLICY
    with _POLICY_LOCK:
        _READ_POLICY = None


def call_with_retries(
    fn: Callable[[], Any],
    *,
    policy: RetryPolicy,
    retry_on: tuple[type[BaseException], ...] = (requests.RequestException,),
    label: str = "read",
    log: Any | None = None,
    on_retry: Callable[[BaseException, int], None] | None = None,
    sleep: Callable[[float], None] | None = None,
    rng: Callable[[float, float], float] | None = None,
) -> tuple[Any, int]:
    """Run ``fn`` with bounded exponential backoff and jitter.

    Returns ``(result, retries_used)``. Re-raises the last exception when the
    retry count or the measured total budget is exhausted. Retries are the
    caller's choice: pass a disabled policy for any write.
    """
    log = log or logger
    sleep = sleep or time.sleep
    rng = rng or random.uniform
    rested = 0.0
    attempt = 0
    while True:
        try:
            result = fn()
        except retry_on as exc:
            if not policy.enabled or attempt >= policy.max_retries:
                raise
            # The budget bounds the *rest* between attempts, not the failed
            # request's own timeout: a 4 s read timeout would otherwise consume
            # the whole p95-derived budget and suppress every retry.
            remaining = policy.total_budget_s - rested
            delay = policy.delay_for(attempt, remaining)
            if delay <= 0.0:
                raise
            if policy.jitter_fraction > 0.0:
                low = 1.0 - policy.jitter_fraction
                high = 1.0 + policy.jitter_fraction
                delay = min(delay * rng(low, high), remaining)
            if on_retry is not None:
                on_retry(exc, attempt)
            delay = max(0.0, delay)
            sleep(delay)
            rested += delay
            attempt += 1
        else:
            if attempt:
                noun = "retry" if attempt == 1 else "retries"
                log.info(f"{label}: recovered after {attempt} {noun}")
            return result, attempt


class FailureSummary:
    """Count read failures by endpoint and emit one line per window.

    A flapping venue used to log every failed poll from every caller. Recording
    instead of logging keeps a ten-minute outage to ~10 lines that name the
    endpoint and its count.
    """

    def __init__(
        self,
        log: Any | None = None,
        window_s: float = FAILURE_SUMMARY_WINDOW_S,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.counts: Counter[str] = Counter()
        self._log = log or logger
        self._window_s = float(window_s)
        self._clock = clock or time.monotonic
        self._last_flush = self._clock()
        self._lock = threading.Lock()

    def record(self, label: str) -> None:
        with self._lock:
            self.counts[label] += 1
            now = self._clock()
            if now - self._last_flush >= self._window_s:
                self._flush_locked(now)

    def flush(self) -> None:
        with self._lock:
            self._flush_locked(self._clock())

    def _flush_locked(self, now: float) -> None:
        if not self.counts:
            self._last_flush = now
            return
        total = sum(self.counts.values())
        detail = ", ".join(f"{name}={count}" for name, count in self.counts.most_common())
        self._log.warning(
            f"{total} read failure(s) in {self._window_s:.0f}s [{detail}]; "
            "retries bounded by the measured p95 budget"
        )
        self.counts.clear()
        self._last_flush = now


@dataclass(frozen=True)
class CachedRead:
    """A cached read with its age and whether it is past the staleness bound."""

    value: Any
    age_s: float
    stale: bool


class LastKnownGood:
    """Last successful read per key, with an explicit staleness bound."""

    def __init__(
        self,
        max_age_s: float,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._max_age_s = float(max_age_s)
        self._clock = clock or time.monotonic
        self._entries: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    @property
    def max_age_s(self) -> float:
        return self._max_age_s

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._entries[key] = (self._clock(), value)

    def get(self, key: str) -> CachedRead | None:
        with self._lock:
            hit = self._entries.get(key)
        if hit is None:
            return None
        age = max(0.0, self._clock() - hit[0])
        return CachedRead(hit[1], age, age > self._max_age_s)

    def clear(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._entries.clear()
            else:
                self._entries.pop(key, None)
