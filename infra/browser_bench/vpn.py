"""Surfshark VPN inspection and proxy resolution for browser/crawler benchmarks."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class VpnStatus:
    service_running: bool
    vpn_adapter_up: bool
    adapter_names: list[str]
    proxy_url: str | None
    direct_or_vpn_ip: str | None
    ip_org: str | None
    ip_country: str | None
    note: str


def check_surfshark_windows() -> tuple[bool, list[str]]:
    """Query Windows Surfshark Service and active VPN network adapters."""
    ps_cmd = (
        "$svc = (Get-Service *surfshark* -ErrorAction SilentlyContinue | "
        "Where-Object {$_.Status -eq 'Running'} | Measure-Object).Count -gt 0; "
        "$ads = @(Get-NetAdapter -ErrorAction SilentlyContinue | "
        "Where-Object {$_.Status -eq 'Up' -and ($_.Name -match 'Surfshark|WireGuard|Tunnel' -or $_.InterfaceDescription -match 'Surfshark|WireGuard')} | "
        "ForEach-Object {$_.Name + ' (' + $_.InterfaceDescription + ')'}); "
        "@{svc=$svc; adapters=$ads} | ConvertTo-Json -Compress"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps_cmd],
            text=True,
            timeout=8,
        ).strip()
        data = json.loads(out) if out else {}
        svc = bool(data.get("svc", False))
        adapters = data.get("adapters") or []
        if isinstance(adapters, str):
            adapters = [adapters]
        return svc, list(adapters)
    except Exception:
        return False, []


def detect_egress_ip(proxy_url: str | None = None, timeout_s: float = 8.0) -> dict[str, Any]:
    """Measure active outbound IP/ASN either direct (host/Surfshark tunnel) or via proxy."""
    try:
        kwargs: dict[str, Any] = {"timeout": timeout_s, "follow_redirects": True}
        if proxy_url:
            kwargs["proxy"] = proxy_url
        with httpx.Client(**kwargs) as client:
            r = client.get("https://ipinfo.io/json")
            if r.status_code == 200:
                return dict(r.json())
            r2 = client.get("https://api.ipify.org?format=json")
            if r2.status_code == 200:
                return dict(r2.json())
    except Exception as exc:
        return {"error": str(exc)}
    return {}


def resolve_vpn_status(explicit_proxy: str | None = None) -> VpnStatus:
    """Inspect Surfshark Windows daemon/adapter plus optional Gluetun/SOCKS proxy."""
    svc_up, adapters = check_surfshark_windows()
    proxy_url = explicit_proxy or os.environ.get("SURFSHARK_PROXY_URL") or None
    if proxy_url is None:
        # Probe standard local Gluetun Surfshark container HTTP proxy if active
        try:
            with httpx.Client(proxy="http://127.0.0.1:8888", timeout=2.0) as c:
                if c.get("https://api.ipify.org").status_code == 200:
                    proxy_url = "http://127.0.0.1:8888"
        except Exception:
            pass

    egress = detect_egress_ip(proxy_url=proxy_url)
    ip = egress.get("ip")
    org = egress.get("org")
    country = egress.get("country")

    if proxy_url:
        note = f"Using proxy {proxy_url} (Surfshark/Gluetun HTTP egress)"
    elif adapters:
        note = "Host Surfshark tunnel interface UP; all native engines inherit VPN egress"
    elif svc_up:
        note = "Surfshark Service running (VPN tunnel currently disconnected on host; connect GUI or configure Gluetun WireGuard in .env)"
    else:
        note = "No active Surfshark tunnel or proxy detected"

    return VpnStatus(
        service_running=svc_up,
        vpn_adapter_up=bool(adapters),
        adapter_names=adapters,
        proxy_url=proxy_url,
        direct_or_vpn_ip=ip,
        ip_org=org,
        ip_country=country,
        note=note,
    )
