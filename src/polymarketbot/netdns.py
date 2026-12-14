"""DNS-over-HTTPS fallback for venue hosts (router resolver is intermittently dead).

Measured 2026-12-13: Windows system DNS (router 192.168.1.1) flaps per-host
all day — ``getaddrinfo`` raises gaierror (11001/11004) for
clob/gamma/data-api/relayer while ``nslookup`` through the same resolver
sometimes succeeds. Every HTTPS call then fails as a connection error even
though the venue is reachable by IP. This module patches
``socket.getaddrinfo`` for the managed venue hosts only: the real resolver
is tried first, and only on ``gaierror`` does it fall back to a
DNS-over-HTTPS query (``https://1.1.1.1/dns-query``, reached by IP literal
so it needs no DNS itself), cached per host for the record TTL.

Install once at process startup (live/paper runner mains). Idempotent.
Non-managed hosts are passed through untouched.
"""

from __future__ import annotations

import socket
import threading
import time
from typing import Any

# Venue hosts whose resolution failures abort trading paths. Protocol
# constants of the venue deployment, not trading parameters.
MANAGED_HOSTS = frozenset(
    {
        "clob.polymarket.com",
        "gamma-api.polymarket.com",
        "data-api.polymarket.com",
        "relayer-v2.polymarket.com",
        "ws-subscriptions-clob.polymarket.com",
    }
)

_DOH_URL = "https://1.1.1.1/dns-query"
_real_getaddrinfo = socket.getaddrinfo
_cache: dict[str, tuple[float, list[str]]] = {}
_lock = threading.Lock()
_installed = False


def _doh_lookup(host: str) -> tuple[list[str], int]:
    """A+AAAA via 1.1.1.1; returns (ips in answer order, min TTL seconds)."""
    import requests

    ips: list[str] = []
    ttls: list[int] = []
    for qtype in ("A", "AAAA"):
        try:
            resp = requests.get(
                _DOH_URL,
                params={"name": host, "type": qtype},
                headers={"Accept": "application/dns-json"},
                timeout=5,
            )
            data = resp.json()
        except Exception:  # noqa: BLE001 - fallback of the fallback: give up
            continue
        for ans in data.get("Answer") or []:
            addr = ans.get("data")
            if addr and addr not in ips:
                ips.append(str(addr))
                try:
                    ttls.append(int(ans.get("TTL") or 60))
                except (TypeError, ValueError):
                    ttls.append(60)
    return ips, (min(ttls) if ttls else 60)


def _addrinfo_tuples(ips: list[str], port: int, family: int, socktype: int) -> list[tuple]:
    out: list[tuple] = []
    for ip in ips:
        if ":" in ip:
            if family not in (0, socket.AF_UNSPEC, socket.AF_INET6):
                continue
            out.append(
                (socket.AF_INET6, socktype, 6, "", (ip, port, 0, 0))
            )
        else:
            if family not in (0, socket.AF_UNSPEC, socket.AF_INET):
                continue
            out.append((socket.AF_INET, socktype, 6, "", (ip, port)))
    return out


def _patched_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):  # noqa: A002 - socket API names
    if not isinstance(host, str) or host not in MANAGED_HOSTS:
        return _real_getaddrinfo(host, port, family, type, proto, flags)
    now = time.monotonic()
    with _lock:
        hit = _cache.get(host)
    if hit is not None and hit[0] > now:
        ips = hit[1]
    else:
        try:
            return _real_getaddrinfo(host, port, family, type, proto, flags)
        except socket.gaierror:
            ips, ttl = _doh_lookup(host)
            if not ips:
                raise
            with _lock:
                _cache[host] = (now + max(ttl, 30), ips)
            from polymarketbot.logs import get_logger

            # INFO: the fallback worked; this is the designed path on this
            # machine's flapping router resolver, not a fault.
            get_logger("netdns").info(
                f"system DNS failed for {host}; resolved via 1.1.1.1 DoH -> {ips[:2]}"
            )
    try:
        port_no = int(port)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return _real_getaddrinfo(host, port, family, type, proto, flags)
    socktype = int(type) if type else socket.SOCK_STREAM
    results = _addrinfo_tuples(ips, port_no, int(family or 0), socktype)
    if not results:
        raise socket.gaierror(f"no address for {host} matching family {family}")
    return results


def install_doh_fallback() -> None:
    """Patch ``socket.getaddrinfo`` for managed venue hosts (idempotent)."""
    global _installed
    if _installed:
        return
    socket.getaddrinfo = _patched_getaddrinfo  # type: ignore[misc]
    _installed = True


__all__ = ["MANAGED_HOSTS", "install_doh_fallback"]
