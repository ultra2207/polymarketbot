"""Benchmark all Tier 1 crawlers, Tier 2 headless engines, Tier 3 anti-detect browsers,
and the adaptive 3-tier waterfall across real Polymarket catalyst targets.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engines as E  # noqa: E402
from vpn import resolve_vpn_status  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"

BENCH_TARGETS = [
    {
        "name": "fed_fomc_calendar",
        "kind": "static_gov_schedule",
        "url": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
        "must_contain": ["FOMC", "December"],
    },
    {
        "name": "boe_mpc_dates",
        "kind": "dynamic_central_bank",
        "url": "https://www.bankofengland.co.uk/monetary-policy/upcoming-mpc-dates",
        "must_contain": ["Monetary Policy Committee"],
    },
    {
        "name": "polymarket_market_spa",
        "kind": "js_heavy_spa",
        "url": "https://polymarket.com/event/fed-decision-in-december",
        "must_contain": ["Fed", "Polymarket"],
    },
    {
        "name": "reuters_waf_test",
        "kind": "hard_waf_target",
        "url": "https://www.reuters.com/world/",
        "must_contain": ["Reuters"],
    },
]


async def main() -> None:
    console = Console()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    vpn = resolve_vpn_status()
    console.print(
        f"[bold cyan]Surfshark/Network:[/bold cyan] svc={vpn.service_running} "
        f"adapter_up={vpn.vpn_adapter_up} proxy={vpn.proxy_url} "
        f"egress={vpn.direct_or_vpn_ip} ({vpn.ip_org}, {vpn.ip_country}) — {vpn.note}"
    )

    engine_matrix = [
        ("scrapling_fast", lambda u: E.run_scrapling_fast(u, proxy_url=vpn.proxy_url)),
        ("crawl4ai_py", lambda u: E.run_crawl4ai_py(u, proxy_url=vpn.proxy_url)),
        ("jina_reader_http", lambda u: E.run_jina_reader_http(u, proxy_url=vpn.proxy_url)),
        ("moli", lambda u: E.run_moli(u, proxy_url=vpn.proxy_url)),
        ("lightpanda_wsl", lambda u: E.run_lightpanda_wsl(u, proxy_url=vpn.proxy_url)),
        ("obscura", lambda u: E.run_obscura(u, stealth=False, proxy_url=vpn.proxy_url)),
        ("obscura_stealth", lambda u: E.run_obscura(u, stealth=True, proxy_url=vpn.proxy_url)),
        ("patchright", lambda u: E.run_patchright(u, proxy_url=vpn.proxy_url)),
        ("camoufox", lambda u: E.run_camoufox(u, proxy_url=vpn.proxy_url)),
        ("scrapling_stealth", lambda u: E.run_scrapling_stealth(u, proxy_url=vpn.proxy_url)),
        ("nodriver", lambda u: E.run_nodriver(u, proxy_url=vpn.proxy_url)),
    ]

    all_rows: list[dict] = []
    wf_rows: list[dict] = []
    for target in BENCH_TARGETS:
        console.print(f"\n[bold yellow]=== Target: {target['name']} ({target['kind']}) ===[/bold yellow]")
        tbl = Table(show_header=True, header_style="bold magenta")
        tbl.add_column("Tier")
        tbl.add_column("Engine")
        tbl.add_column("OK")
        tbl.add_column("Match")
        tbl.add_column("Latency")
        tbl.add_column("RSS MB")
        tbl.add_column("Chars (Signal)")
        tbl.add_column("Error / Status")

        for eng_name, runner in engine_matrix:
            res = await runner(target["url"])
            matched = any(k.lower() in res.markdown.lower() for k in target["must_contain"])
            row = asdict(res)
            row["target"] = target["name"]
            row["target_kind"] = target["kind"]
            row["keyword_matched"] = matched
            # Keep compact snippet for review without huge disk bloat
            row["markdown_preview"] = res.markdown[:500]
            row.pop("markdown", None)
            all_rows.append(row)

            ok_str = "[green]YES[/green]" if (res.success and matched) else ("[yellow]NO_KW[/yellow]" if res.success else "[red]FAIL[/red]")
            tbl.add_row(
                res.tier,
                eng_name,
                ok_str,
                "yes" if matched else "no",
                f"{res.latency_ms:.0f} ms",
                f"{res.peak_rss_mb:.0f}",
                f"{res.output_chars} ({res.signal_chars})",
                f"status={res.http_status} {res.error}"[:48],
            )
        console.print(tbl)

        # Also test full adaptive 3-tier waterfall end-to-end
        t0 = time.perf_counter()
        best, attempts = await E.fetch_with_waterfall(target["url"], proxy_url=vpn.proxy_url)
        wf_ms = (time.perf_counter() - t0) * 1000.0
        console.print(
            f"[bold green]3-Tier Waterfall[/bold green]: landed on [cyan]{best.engine}[/cyan] ({best.tier}) "
            f"in {wf_ms:.0f} ms across {len(attempts)} step(s): {[a.engine + ('✓' if a.success else '✗') for a in attempts]}"
        )
        wf_rows.append(
            {
                "target": target["name"],
                "landed_engine": best.engine,
                "landed_tier": best.tier,
                "success": best.success,
                "waterfall_ms": round(wf_ms, 1),
                "output_chars": best.output_chars,
                "signal_chars": best.signal_chars,
                "attempts": [
                    {
                        "engine": a.engine,
                        "success": a.success,
                        "latency_ms": round(a.latency_ms, 1),
                        "error": a.error,
                    }
                    for a in attempts
                ],
            }
        )

    out_path = RESULTS_DIR / "infra_benchmark.json"
    out_path.write_text(
        json.dumps({"ts": time.time(), "vpn": asdict(vpn), "results": all_rows, "waterfall": wf_rows}, indent=2),
        encoding="utf-8",
    )
    console.print(f"\n[bold]Saved infra benchmark JSON to {out_path}[/bold]")


if __name__ == "__main__":
    asyncio.run(main())
