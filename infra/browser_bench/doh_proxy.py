"""Lightweight localhost HTTP/CONNECT DoH proxy for Rust engines on broken-DNS ISPs."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import time
from typing import Any

import httpx

_DNS_CACHE: dict[str, tuple[str, float]] = {}
_DNS_TTL_S = 300.0


async def resolve_via_doh(host: str) -> str:
    """Resolve hostname via Google/Cloudflare DoH (or return IP literal directly)."""
    try:
        ipaddress.ip_address(host)
        return host
    except ValueError:
        pass
    now = time.monotonic()
    cached = _DNS_CACHE.get(host)
    if cached and (now - cached[1]) < _DNS_TTL_S:
        return cached[0]

    async with httpx.AsyncClient(timeout=4.0, verify=True) as client:
        for url in (
            f"https://8.8.8.8/resolve?name={host}&type=A",
            f"https://1.1.1.1/dns-query?name={host}&type=A",
        ):
            try:
                r = await client.get(url, headers={"Accept": "application/dns-json"})
                if r.status_code == 200:
                    answers = r.json().get("Answer") or []
                    for ans in answers:
                        if int(ans.get("type", 0)) == 1 and ans.get("data"):
                            ip = str(ans["data"])
                            _DNS_CACHE[host] = (ip, now)
                            return ip
            except Exception:
                continue
    return host


async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while chunk := await reader.read(65536):
            writer.write(chunk)
            await writer.drain()
    except Exception:
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


class LocalDohProxy:
    """Async HTTP/CONNECT forwarder resolving target hostnames via DoH."""

    def __init__(self, upstream_proxy: str | None = None) -> None:
        self.upstream_proxy = upstream_proxy
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def __aenter__(self) -> LocalDohProxy:
        self._server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self._server.sockets[0]
        self.port = int(sock.getsockname()[1])
        return self

    async def __aexit__(self, *args: Any) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
        except Exception:
            writer.close()
            return

        lines = raw_head.decode("latin-1", errors="replace").split("\r\n")
        first = lines[0].split()
        if len(first) < 2:
            writer.close()
            return
        method, target = first[0].upper(), first[1]

        if method == "CONNECT":
            host, _, port_str = target.rpartition(":")
            port = int(port_str or 443)
            ip = await resolve_via_doh(host)
            try:
                remote_r, remote_w = await asyncio.wait_for(asyncio.open_connection(ip, port), timeout=10.0)
            except Exception:
                writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
                await writer.drain()
                writer.close()
                return
            writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            await writer.drain()
            await asyncio.gather(_pipe(reader, remote_w), _pipe(remote_r, writer), return_exceptions=True)
            return

        # Plain HTTP request forwarding
        from urllib.parse import urlsplit

        parsed = urlsplit(target)
        host = parsed.hostname or ""
        port = parsed.port or 80
        ip = await resolve_via_doh(host)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        rebuilt_first = f"{method} {path} HTTP/1.1\r\n"
        filtered_headers = [
            ln for ln in lines[1:] if ln and not ln.lower().startswith("proxy-connection:")
        ]
        if not any(ln.lower().startswith("host:") for ln in filtered_headers):
            filtered_headers.insert(0, f"Host: {host}")
        req_bytes = (rebuilt_first + "\r\n".join(filtered_headers) + "\r\n\r\n").encode("latin-1")
        try:
            remote_r, remote_w = await asyncio.wait_for(asyncio.open_connection(ip, port), timeout=10.0)
            remote_w.write(req_bytes)
            await remote_w.drain()
            await asyncio.gather(_pipe(reader, remote_w), _pipe(remote_r, writer), return_exceptions=True)
        except Exception:
            writer.write(b"HTTP/1.1 502 Bad Gateway\r\n\r\n")
            await writer.drain()
            writer.close()
