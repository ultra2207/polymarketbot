"""Unified 3-tier web-extraction & fallback harness across Tier 1 (crawlers),
Tier 2 (headless engines), and Tier 3 (anti-detect browsers) + Surfshark proxy routing.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import psutil

BENCH_ROOT = Path(__file__).resolve().parent
BIN_DIR = BENCH_ROOT / "bin"
MOLI_EXE = BIN_DIR / "moli" / "moli-v1.1.31-x86_64-pc-windows-msvc" / "moli.exe"
OBSCURA_EXE = BIN_DIR / "obscura" / "obscura.exe"
CAMOFOX_SERVER_CMD = BIN_DIR / "camofox" / "camofox-browser-2.5.0-windows-x64" / "camofox-browser.cmd"
CAMOFOX_CLI_CMD = BIN_DIR / "camofox" / "camofox-browser-2.5.0-windows-x64" / "camofox.cmd"

from doh_proxy import LocalDohProxy  # noqa: E402

_BLOCK_PATTERNS = re.compile(
    r"(?:just a moment\.\.\.|checking your browser|enable javascript and cookies|"
    r"attention required!\s*\|\s*cloudflare|ddos-guard|access denied|"
    r"you have been blocked|perimeterx|incapsula incident|cf-browser-verification|"
    r"datadome|captcha-delivery|requiring captcha|please enable js|disable any ad blocker)",
    re.IGNORECASE,
)


@dataclass
class FetchResult:
    engine: str
    tier: str
    url: str
    success: bool
    blocked: bool = False
    http_status: int | None = None
    latency_ms: float = 0.0
    peak_rss_mb: float = 0.0
    output_chars: int = 0
    signal_chars: int = 0
    markdown: str = ""
    error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def _clean_text_signal(text: str) -> int:
    """Count non-whitespace prose characters excluding markdown punctuation/URLs."""
    no_urls = re.sub(r"https?://\S+", "", text or "")
    words = re.findall(r"[A-Za-z0-9]{2,}", no_urls)
    return sum(len(w) for w in words)


def _looks_blocked(text: str, http_status: int | None = None) -> tuple[bool, str]:
    if http_status is not None and http_status in (401, 403, 429, 451, 503):
        return True, f"http_{http_status}"
    stripped = (text or "").strip()
    sig = _clean_text_signal(stripped)
    if len(stripped) < 120 or sig < 150:
        if _BLOCK_PATTERNS.search(stripped):
            return True, "waf_challenge_short"
        return True, f"low_signal_or_shell({len(stripped)} chars, {sig} sig)"
    if _BLOCK_PATTERNS.search(stripped[:2500]) and sig < 600:
        return True, "waf_challenge_page"
    return False, ""


def _proc_tree_rss_mb(pid: int) -> float:
    try:
        p = psutil.Process(pid)
        tot = p.memory_info().rss
        for c in p.children(recursive=True):
            try:
                tot += c.memory_info().rss
            except psutil.Error:
                pass
        return round(tot / (1024 * 1024), 1)
    except psutil.Error:
        return 0.0


def _html_to_md(html: str) -> str:
    try:
        from bs4 import BeautifulSoup
        from markdownify import markdownify as md_conv

        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        return md_conv(str(soup), heading_style="ATX").strip()
    except Exception:
        return re.sub(r"<[^>]+>", " ", html or "").strip()


async def _run_subprocess_measured(
    cmd: list[str],
    *,
    timeout_s: float = 35.0,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str, float, float]:
    """Run CLI subprocess draining pipes asynchronously while sampling peak RSS."""
    t0 = time.perf_counter()
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=merged_env,
    )
    peak_rss = 0.0
    done = asyncio.Event()

    async def _sample_rss() -> None:
        nonlocal peak_rss
        while not done.is_set():
            rss = _proc_tree_rss_mb(proc.pid)
            if rss > peak_rss:
                peak_rss = rss
            await asyncio.sleep(0.05)

    sampler = asyncio.create_task(_sample_rss())
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        rc = int(proc.returncode or 0)
        out = out_b.decode("utf-8", errors="replace")
        err = err_b.decode("utf-8", errors="replace")
    except TimeoutError:
        proc.kill()
        out_b, err_b = await proc.communicate()
        out = out_b.decode("utf-8", errors="replace")
        err = f"timeout>{timeout_s}s " + err_b.decode("utf-8", errors="replace")
        rc = -1
    finally:
        done.set()
        await sampler
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return rc, out, err, elapsed_ms, peak_rss


# ---------------------------------------------------------------------------
# Tier 1: LLM-Ready Crawlers
# ---------------------------------------------------------------------------


async def run_scrapling_fast(url: str, proxy_url: str | None = None, timeout_s: float = 25.0) -> FetchResult:
    t0 = time.perf_counter()
    try:
        from scrapling.fetchers import Fetcher

        kwargs: dict[str, Any] = {"timeout": timeout_s, "stealthy_headers": True}
        if proxy_url:
            kwargs["proxy"] = proxy_url
        page = await asyncio.to_thread(Fetcher.get, url, **kwargs)
        status = int(getattr(page, "status", 200) or 200)
        html = str(getattr(page, "html_content", "") or getattr(page, "body", "") or "")
        md = _html_to_md(html)
        blocked, breason = _looks_blocked(md, status)
        return FetchResult(
            engine="scrapling_fast",
            tier="tier1_crawler",
            url=url,
            success=not blocked,
            blocked=blocked,
            http_status=status,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_rss_mb=_proc_tree_rss_mb(os.getpid()),
            output_chars=len(md),
            signal_chars=_clean_text_signal(md),
            markdown=md,
            error=breason,
        )
    except Exception as exc:
        return FetchResult(
            engine="scrapling_fast",
            tier="tier1_crawler",
            url=url,
            success=False,
            blocked=True,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error=str(exc),
        )


async def run_scrapling_stealth(url: str, proxy_url: str | None = None, timeout_s: float = 35.0) -> FetchResult:
    t0 = time.perf_counter()
    try:
        from scrapling.fetchers import StealthyFetcher

        kwargs: dict[str, Any] = {"headless": True, "timeout": int(timeout_s * 1000)}
        if proxy_url:
            kwargs["proxy"] = proxy_url
        page = await asyncio.to_thread(StealthyFetcher.fetch, url, **kwargs)
        status = int(getattr(page, "status", 200) or 200)
        html = str(getattr(page, "html_content", "") or getattr(page, "body", "") or "")
        md = _html_to_md(html)
        blocked, breason = _looks_blocked(md, status)
        return FetchResult(
            engine="scrapling_stealth",
            tier="tier3_antidetect",
            url=url,
            success=not blocked,
            blocked=blocked,
            http_status=status,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_rss_mb=_proc_tree_rss_mb(os.getpid()),
            output_chars=len(md),
            signal_chars=_clean_text_signal(md),
            markdown=md,
            error=breason,
        )
    except Exception as exc:
        return FetchResult(
            engine="scrapling_stealth",
            tier="tier3_antidetect",
            url=url,
            success=False,
            blocked=True,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error=str(exc),
        )


async def run_crawl4ai_py(url: str, proxy_url: str | None = None, timeout_s: float = 35.0) -> FetchResult:
    t0 = time.perf_counter()
    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
        from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

        bcfg_kw: dict[str, Any] = {"headless": True, "verbose": False}
        if proxy_url:
            bcfg_kw["proxy"] = proxy_url
        bcfg = BrowserConfig(**bcfg_kw)
        rcfg = CrawlerRunConfig(
            markdown_generator=DefaultMarkdownGenerator(),
            page_timeout=int(timeout_s * 1000),
            verbose=False,
        )
        async with AsyncWebCrawler(config=bcfg) as crawler:
            res = await asyncio.wait_for(crawler.arun(url=url, config=rcfg), timeout=timeout_s + 5.0)
        status = getattr(res, "status_code", None)
        md_obj = getattr(res, "markdown", None)
        md = str(getattr(md_obj, "raw_markdown", md_obj) or "")
        blocked, breason = _looks_blocked(md, status)
        ok = bool(getattr(res, "success", False)) and not blocked
        return FetchResult(
            engine="crawl4ai_py",
            tier="tier1_crawler",
            url=url,
            success=ok,
            blocked=blocked,
            http_status=status,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_rss_mb=_proc_tree_rss_mb(os.getpid()),
            output_chars=len(md),
            signal_chars=_clean_text_signal(md),
            markdown=md,
            error=breason or str(getattr(res, "error_message", "") or ""),
        )
    except Exception as exc:
        return FetchResult(
            engine="crawl4ai_py",
            tier="tier1_crawler",
            url=url,
            success=False,
            blocked=True,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error=str(exc),
        )


async def run_jina_reader_http(url: str, proxy_url: str | None = None, timeout_s: float = 25.0) -> FetchResult:
    t0 = time.perf_counter()
    try:
        kw: dict[str, Any] = {"timeout": timeout_s, "follow_redirects": True}
        if proxy_url:
            kw["proxy"] = proxy_url
        async with httpx.AsyncClient(**kw) as client:
            r = await client.get(f"https://r.jina.ai/{url}", headers={"Accept": "text/markdown"})
        md = r.text or ""
        blocked, breason = _looks_blocked(md, r.status_code)
        return FetchResult(
            engine="jina_reader_http",
            tier="tier1_crawler",
            url=url,
            success=r.status_code == 200 and not blocked,
            blocked=blocked,
            http_status=r.status_code,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            output_chars=len(md),
            signal_chars=_clean_text_signal(md),
            markdown=md,
            error=breason,
        )
    except Exception as exc:
        return FetchResult(
            engine="jina_reader_http",
            tier="tier1_crawler",
            url=url,
            success=False,
            blocked=True,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error=str(exc),
        )


# ---------------------------------------------------------------------------
# Tier 2: Purpose-Built Headless Engines
# ---------------------------------------------------------------------------


async def run_moli(url: str, proxy_url: str | None = None, timeout_s: float = 30.0) -> FetchResult:
    if not MOLI_EXE.exists():
        return FetchResult(engine="moli", tier="tier2_headless", url=url, success=False, error="moli.exe missing")
    async with (LocalDohProxy() if proxy_url is None else _noop_ctx(proxy_url)) as p_ctx:
        eff_proxy = p_ctx.url if hasattr(p_ctx, "url") else proxy_url
        cmd = [
            str(MOLI_EXE),
            "fetch",
            "-d",
            "markdown",
            "--strip-mode",
            "full",
            "--wait",
            "load",
            "-t",
            str(int(timeout_s * 1000)),
        ]
        if eff_proxy:
            cmd.extend(["--http-proxy", eff_proxy])
        cmd.append(url)
        rc, out, err, elapsed_ms, peak_rss = await _run_subprocess_measured(cmd, timeout_s=timeout_s + 5.0)
    md = out.strip()
    blocked, breason = _looks_blocked(md, None)
    ok = (rc == 0) and not blocked
    return FetchResult(
        engine="moli",
        tier="tier2_headless",
        url=url,
        success=ok,
        blocked=blocked,
        latency_ms=elapsed_ms,
        peak_rss_mb=peak_rss,
        output_chars=len(md),
        signal_chars=_clean_text_signal(md),
        markdown=md,
        error=(err.strip()[:240] if rc != 0 and err.strip() else breason),
    )


class _noop_ctx:
    def __init__(self, val: str | None) -> None:
        self.val = val

    async def __aenter__(self) -> _noop_ctx:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None


async def run_obscura(
    url: str, *, stealth: bool = False, proxy_url: str | None = None, timeout_s: float = 30.0
) -> FetchResult:
    name = "obscura_stealth" if stealth else "obscura"
    if not OBSCURA_EXE.exists():
        return FetchResult(engine=name, tier="tier2_headless", url=url, success=False, error="obscura.exe missing")
    async with (LocalDohProxy() if proxy_url is None else _noop_ctx(proxy_url)) as p_ctx:
        eff_proxy = p_ctx.url if hasattr(p_ctx, "url") else proxy_url
        cmd = [str(OBSCURA_EXE)]
        if stealth:
            cmd.append("--stealth")
        if eff_proxy:
            cmd.extend(["--proxy", eff_proxy])
        cmd.extend(["fetch", "--dump", "markdown", "--timeout", str(int(timeout_s)), "-q", url])
        rc, out, err, elapsed_ms, peak_rss = await _run_subprocess_measured(cmd, timeout_s=timeout_s + 5.0)
    md = out.strip()
    blocked, breason = _looks_blocked(md, None)
    ok = (rc == 0) and not blocked
    return FetchResult(
        engine=name,
        tier="tier2_headless",
        url=url,
        success=ok,
        blocked=blocked,
        latency_ms=elapsed_ms,
        peak_rss_mb=peak_rss,
        output_chars=len(md),
        signal_chars=_clean_text_signal(md),
        markdown=md,
        error=(err.strip()[:240] if rc != 0 and err.strip() else breason),
    )


async def run_lightpanda_wsl(url: str, proxy_url: str | None = None, timeout_s: float = 30.0) -> FetchResult:
    cmd = [
        "wsl",
        "-d",
        "Ubuntu",
        "--",
        "/home/sivasai/.local/bin/lightpanda",
    ]
    # Expand ~ robustly via bash -lc so any Linux username works
    proxy_flag = f"--http-proxy '{proxy_url}'" if proxy_url else ""
    safe_url = url.replace("'", "'\"'\"'")
    bash_cmd = (
        f"~/.local/bin/lightpanda fetch --dump markdown --strip-mode clutter "
        f"--wait-until networkalmostidle --wait-ms 5000 --json {proxy_flag} '{safe_url}'"
    )
    cmd = ["wsl", "-d", "Ubuntu", "--", "bash", "-lc", bash_cmd]
    rc, out, err, elapsed_ms, peak_rss = await _run_subprocess_measured(cmd, timeout_s=timeout_s + 5.0)
    md = ""
    http_status = None
    parse_err = ""
    if out.strip():
        try:
            obj = json.loads(out.strip().splitlines()[-1])
            md = str(obj.get("content") or obj.get("markdown") or obj.get("dump") or "")
            http_status = obj.get("status")
            if obj.get("error"):
                parse_err = str(obj["error"])
        except Exception:
            md = out.strip()
    blocked, breason = _looks_blocked(md, http_status)
    ok = (rc == 0) and not parse_err and not blocked
    return FetchResult(
        engine="lightpanda_wsl",
        tier="tier2_headless",
        url=url,
        success=ok,
        blocked=blocked,
        http_status=http_status,
        latency_ms=elapsed_ms,
        peak_rss_mb=peak_rss,
        output_chars=len(md),
        signal_chars=_clean_text_signal(md),
        markdown=md,
        error=parse_err or breason or (err.strip()[:240] if rc != 0 else ""),
    )


# ---------------------------------------------------------------------------
# Tier 3: Anti-Detect Browsers
# ---------------------------------------------------------------------------


async def run_patchright(url: str, proxy_url: str | None = None, timeout_s: float = 35.0) -> FetchResult:
    t0 = time.perf_counter()
    try:
        from patchright.async_api import async_playwright

        launch_kw: dict[str, Any] = {"headless": True}
        if proxy_url:
            launch_kw["proxy"] = {"server": proxy_url}
        async with async_playwright() as p:
            browser = await p.chromium.launch(**launch_kw)
            try:
                page = await browser.new_page()
                resp = await page.goto(url, wait_until="domcontentloaded", timeout=int(timeout_s * 1000))
                await asyncio.sleep(1.5)
                html = await page.content()
                status = resp.status if resp else None
            finally:
                rss = _proc_tree_rss_mb(os.getpid())
                await browser.close()
        md = _html_to_md(html)
        blocked, breason = _looks_blocked(md, status)
        return FetchResult(
            engine="patchright",
            tier="tier3_antidetect",
            url=url,
            success=not blocked,
            blocked=blocked,
            http_status=status,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_rss_mb=rss,
            output_chars=len(md),
            signal_chars=_clean_text_signal(md),
            markdown=md,
            error=breason,
        )
    except Exception as exc:
        return FetchResult(
            engine="patchright",
            tier="tier3_antidetect",
            url=url,
            success=False,
            blocked=True,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error=str(exc),
        )


async def run_camoufox(url: str, proxy_url: str | None = None, timeout_s: float = 40.0) -> FetchResult:
    """Run Tier-3 Camoufox via portable camofox-browser REST server (bundled playwright-core 1.58.1)."""
    t0 = time.perf_counter()
    if not CAMOFOX_SERVER_CMD.exists():
        return FetchResult(engine="camoufox", tier="tier3_antidetect", url=url, success=False, error="camofox-browser.cmd missing")
    env = os.environ.copy()
    env["CAMOFOX_PORT"] = "3300"
    if proxy_url:
        env["HTTPS_PROXY"] = proxy_url
        env["HTTP_PROXY"] = proxy_url
    proc = subprocess.Popen(
        ["cmd", "/c", str(CAMOFOX_SERVER_CMD)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    peak_rss = 0.0
    try:
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            ready = False
            for _ in range(40):
                try:
                    h = await client.get("http://127.0.0.1:3300/health", timeout=1.0)
                    if h.status_code == 200:
                        ready = True
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.25)
            if not ready:
                return FetchResult(
                    engine="camoufox",
                    tier="tier3_antidetect",
                    url=url,
                    success=False,
                    blocked=True,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    error="camofox-browser server failed to start",
                )
            create = await client.post(
                "http://127.0.0.1:3300/tabs",
                json={"userId": "bench", "sessionKey": "bench", "url": url},
            )
            tab_id = create.json().get("tabId") or create.json().get("id")
            await asyncio.sleep(2.5)
            snap = await client.get(f"http://127.0.0.1:3300/tabs/{tab_id}/snapshot?userId=bench")
            data = snap.json() if snap.status_code == 200 else {}
            md = str(data.get("snapshot") or data.get("text") or data.get("content") or "")
            if _clean_text_signal(md) < 500:
                await asyncio.sleep(2.5)
                snap = await client.get(f"http://127.0.0.1:3300/tabs/{tab_id}/snapshot?userId=bench")
                data = snap.json() if snap.status_code == 200 else {}
                md = str(data.get("snapshot") or data.get("text") or data.get("content") or "")
            peak_rss = _proc_tree_rss_mb(proc.pid)
            if tab_id:
                try:
                    await client.delete(f"http://127.0.0.1:3300/tabs/{tab_id}?userId=bench", timeout=2.0)
                except Exception:
                    pass
        blocked, breason = _looks_blocked(md, snap.status_code if snap else None)
        return FetchResult(
            engine="camoufox",
            tier="tier3_antidetect",
            url=url,
            success=not blocked,
            blocked=blocked,
            http_status=snap.status_code,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_rss_mb=peak_rss,
            output_chars=len(md),
            signal_chars=_clean_text_signal(md),
            markdown=md,
            error=breason,
        )
    except Exception as exc:
        return FetchResult(
            engine="camoufox",
            tier="tier3_antidetect",
            url=url,
            success=False,
            blocked=True,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_rss_mb=peak_rss or _proc_tree_rss_mb(proc.pid),
            error=str(exc),
        )
    finally:
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


async def run_nodriver(url: str, proxy_url: str | None = None, timeout_s: float = 35.0) -> FetchResult:
    t0 = time.perf_counter()
    browser = None
    try:
        import nodriver as uc

        args = [f"--proxy-server={proxy_url}"] if proxy_url else None
        browser = await asyncio.wait_for(uc.start(headless=True, browser_args=args), timeout=20.0)
        page = await asyncio.wait_for(browser.get(url), timeout=timeout_s)
        await asyncio.sleep(2.0)
        html = await asyncio.wait_for(page.get_content(), timeout=15.0)
        rss = _proc_tree_rss_mb(os.getpid())
        md = _html_to_md(str(html or ""))
        blocked, breason = _looks_blocked(md, None)
        return FetchResult(
            engine="nodriver",
            tier="tier3_antidetect",
            url=url,
            success=not blocked,
            blocked=blocked,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            peak_rss_mb=rss,
            output_chars=len(md),
            signal_chars=_clean_text_signal(md),
            markdown=md,
            error=breason,
        )
    except Exception as exc:
        return FetchResult(
            engine="nodriver",
            tier="tier3_antidetect",
            url=url,
            success=False,
            blocked=True,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error=str(exc),
        )
    finally:
        if browser is not None:
            try:
                browser.stop()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 3-Tier Adaptive Waterfall Orchestrator
# ---------------------------------------------------------------------------


async def fetch_with_waterfall(
    url: str,
    *,
    proxy_url: str | None = None,
    tier_order: list[str] | None = None,
) -> tuple[FetchResult, list[FetchResult]]:
    """Run Tier 1 -> Tier 2 -> Tier 3 fallback waterfall until clean prose succeeds."""
    runners = {
        "scrapling_fast": lambda: run_scrapling_fast(url, proxy_url=proxy_url),
        "crawl4ai_py": lambda: run_crawl4ai_py(url, proxy_url=proxy_url),
        "moli": lambda: run_moli(url, proxy_url=proxy_url),
        "lightpanda_wsl": lambda: run_lightpanda_wsl(url, proxy_url=proxy_url),
        "obscura_stealth": lambda: run_obscura(url, stealth=True, proxy_url=proxy_url),
        "patchright": lambda: run_patchright(url, proxy_url=proxy_url),
        "camoufox": lambda: run_camoufox(url, proxy_url=proxy_url),
        "nodriver": lambda: run_nodriver(url, proxy_url=proxy_url),
    }
    order = tier_order or [
        "scrapling_fast",
        "crawl4ai_py",
        "moli",
        "obscura_stealth",
        "camoufox",
        "patchright",
    ]
    attempts: list[FetchResult] = []
    for name in order:
        fn = runners[name]
        res = await fn()
        attempts.append(res)
        if res.success:
            return res, attempts
        if res.http_status in (404, 410):
            return res, attempts
    return attempts[-1], attempts
