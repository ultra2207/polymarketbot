"""Measured round trips for every action that moves cash or inventory.

The venue's ``GET /time`` is the measurement. An action that cannot be given a
measured round trip is refused, never executed at zero latency.
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from polymarketbot.logs import get_logger
from polymarketbot.net import (
    RetryPolicy,
    call_with_retries,
    default_read_retry_policy,
)

log = get_logger(__name__)


class _ProbeUnavailable(RuntimeError):
    """``GET /time`` answered a non-200; retried inside the measured budget."""


class RttProbe:
    """Rolling p50 of ``GET /time``; persisted so a restart is not zero-latency."""

    def __init__(
        self,
        base_url: str,
        session: requests.Session,
        persisted: str | Path = "data/derived/clob_rtt.json",
        legacy: str | Path = "data/derived/local_latency.json",
        samples: int = 9,
    ) -> None:
        self._url = base_url.rstrip("/") + "/time"
        self._session = session
        # The latency probe's own report lives in `local_latency.json`, and
        # `trading.ctf.load_persisted_rpc_rtt_s` reads it for the RPC round
        # trip. A CLOB p50 written into that file destroyed the report, which
        # is why no measured RPC RTT ever existed. The probe now keeps its
        # sample in its own file and only *reads* the legacy one.
        self._persisted = Path(persisted)
        self._legacy = Path(legacy)
        self._samples = max(1, int(samples))
        self._rtts: list[float] = []
        self._lock = threading.Lock()
        self._outage = False
        self._load()

    def _load(self) -> None:
        for path in (self._persisted, self._legacy):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            # The probe report nests the CLOB p50 under its endpoint; the
            # probe's own file stores it directly. Either is a measured sample.
            p50 = payload.get("p50_ms")
            if not isinstance(p50, (int, float)) or p50 <= 0:
                entry = (payload.get("endpoints") or {}).get("clob_time") or {}
                p50 = entry.get("ttfb_p50_ms")
            if isinstance(p50, (int, float)) and p50 > 0:
                self._rtts = [float(p50) / 1000.0]
                return

    def _retry_policy(self) -> RetryPolicy:
        """Retry DNS/connect failures inside the measured round-trip budget."""
        return default_read_retry_policy()

    def measure(self) -> float | None:
        def attempt() -> float:
            started = time.perf_counter()
            response = self._session.get(self._url, timeout=5.0)
            elapsed = time.perf_counter() - started
            if response.status_code != 200:
                raise _ProbeUnavailable(f"GET /time returned HTTP {response.status_code}")
            return elapsed

        try:
            elapsed, retries = call_with_retries(
                attempt,
                policy=self._retry_policy(),
                retry_on=(requests.RequestException, _ProbeUnavailable),
                label="GET /time",
                log=log,
            )
        except (requests.RequestException, _ProbeUnavailable) as exc:
            p50 = self.p50()
            # One WARNING per outage window: repeated probe failures (and every
            # retry inside one) stay at DEBUG until the probe recovers.
            with self._lock:
                first = not self._outage
                self._outage = True
            if p50 is not None:
                message = (
                    f"RTT probe unavailable ({exc}); falling back to the persisted "
                    f"p50 of {p50 * 1000.0:.1f} ms"
                )
            else:
                message = (
                    f"RTT probe unavailable ({exc}); no persisted p50 to fall back to"
                )
            if first:
                log.warning(message)
            else:
                log.debug(message)
            return p50
        with self._lock:
            recovered = self._outage
            self._outage = False
            self._rtts.append(elapsed)
            self._rtts = self._rtts[-self._samples:]
        self._persist()
        if recovered:
            log.info(
                f"RTT probe recovered; measured {elapsed * 1000.0:.1f} ms "
                f"after {retries} retries"
            )
        return self.p50()

    def p50(self) -> float | None:
        with self._lock:
            if not self._rtts:
                return None
            return float(statistics.median(self._rtts))

    def _persist(self) -> None:
        p50 = self.p50()
        if p50 is None:
            return
        try:
            self._persisted.parent.mkdir(parents=True, exist_ok=True)
            self._persisted.write_text(
                json.dumps({"p50_ms": round(p50 * 1000.0, 3), "ts": time.time()}),
                encoding="utf-8",
            )
        except OSError as exc:
            log.warning(f"Could not persist latency probe: {exc}")


@dataclass
class Action:
    kind: str
    strategy: str
    payload: dict[str, Any]
    submitted: float
    lands: float


class ActionBook:
    """Queue actions; they become executable only once the round trip has landed.

    A cancel is complete only when it lands. A fill is decided against the book
    that exists at landing time because the caller re-reads the book in
    ``due()`` rather than reusing the decision snapshot.
    """

    def __init__(
        self,
        rtt_source: Callable[[], float | None],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._rtt_source = rtt_source
        self._clock = clock
        self._lock = threading.Lock()
        self._pending: list[Action] = []
        self._landed: list[Action] = []

    def submit(
        self,
        kind: str,
        strategy: str,
        payload: dict[str, Any],
        rtt: float | None = None,
    ) -> Action | None:
        """Queue an action that lands once its own flight has elapsed.

        ``rtt`` overrides the CLOB round trip for actions that do not travel
        over the CLOB: a merge/split/redeem lands after the Polygon RPC round
        trip plus one block, and pricing that flight with the CLOB p50 credits
        par for a transaction that was never broadcast.
        """
        measured = self._rtt_source() if rtt is None else float(rtt)
        if measured is None or measured <= 0.0:
            log.warning(f"Refused {kind} for {strategy}: no measured round trip")
            return None
        now = self._clock()
        action = Action(kind, strategy, payload, now, now + measured)
        with self._lock:
            self._pending.append(action)
        return action

    def due(self, now: float | None = None) -> list[Action]:
        current = self._clock() if now is None else float(now)
        with self._lock:
            ready = [action for action in self._pending if action.lands <= current]
            if ready:
                self._pending = [action for action in self._pending if action.lands > current]
                self._landed.extend(ready)
                self._landed = self._landed[-500:]
        return ready

    def pending(self) -> list[Action]:
        with self._lock:
            return list(self._pending)

    def cancel(self, predicate: Callable[[Action], bool]) -> int:
        """Remove pending actions (e.g. a quote superseded before it landed)."""
        with self._lock:
            keep = [action for action in self._pending if not predicate(action)]
            removed = len(self._pending) - len(keep)
            self._pending = keep
        return removed
