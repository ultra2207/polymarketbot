"""Audit one paper-trader window from its journal and logs.

Usage:
    uv run python -m polymarketbot.tools.paper_run_audit \
        --db data/paper_engine.db --log data/logs/app.log \
        --start "2026-12-09 04:40:27" --end "2026-12-09 04:54:00" [--capital 3000]

Prints a compact gate report and exits 1 when a hard issue is present:
ERROR/CRITICAL lines, a circuit breaker, refused pair completions, an equity
identity breach, or unpaired inventory left at shutdown.
"""

from __future__ import annotations

import argparse
import gzip
import re
import sqlite3
import sys
from collections import Counter
from itertools import pairwise
from dataclasses import dataclass, field
from pathlib import Path

from polymarketbot.logs import get_logger
from polymarketbot.strategy.sizing import DEFAULT_MAX_BUDGET_PCT

log = get_logger(__name__)

# Telemetry publishes three 2-dp fields; their rounding can sum to ~$0.06.
IDENTITY_TOLERANCE = 0.10

TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
LEVEL = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \w+ \| (\w+)\s*\| ([^|]+)\|")


@dataclass
class Report:
    issues: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)

    def fact(self, msg: str) -> None:
        self.facts.append(msg)

    def issue(self, msg: str) -> None:
        self.issues.append(msg)


def _snapshots(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return list(conn.execute("select * from portfolio_snapshots order by id"))


def _positions(conn: sqlite3.Connection) -> dict[str, sqlite3.Row]:
    latest: dict[str, sqlite3.Row] = {}
    for row in conn.execute("select * from positions order by rowid"):
        latest[str(row["condition_id"])] = row
    return latest


def audit_db(db: Path, capital: float, rep: Report, documented_shutdown: set[str] | None = None) -> None:
    if not db.exists():
        rep.issue(f"missing DB {db}")
        return
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    snaps = _snapshots(conn)
    if not snaps:
        rep.issue("no portfolio snapshots")
        return
    eq = [float(r["equity"]) for r in snaps]
    last = snaps[-1]
    rep.fact(
        f"snapshots={len(snaps)} equity first={eq[0]:.2f} min={min(eq):.2f} "
        f"max={max(eq):.2f} last={eq[-1]:.2f}"
    )
    rep.fact(
        f"cash={float(last['cash']):.2f} market_value={float(last['market_value']):.2f} "
        f"realized={float(last['realized_pnl']):.4f} "
        f"unrealized={float(last['unrealized_pnl']):.4f} "
        f"total_pnl={float(last['total_pnl']):.4f}"
    )

    # Ledger identity must hold for every snapshot: equity =
    # capital + external capital + realized + unrealized. Fees are already
    # netted into ``realized_pnl`` by the fill and merge paths, so no separate
    # fee term belongs in the identity.
    #
    # The capital term is required, not cosmetic: a settled reward payout (or a
    # deposit) credits the wallet without touching the position ledger, so the
    # run of 2026-12-10 04:29-05:33 held $43.14 of paid rewards and an equity
    # $43.14 above capital + realized + unrealized. A pre-fix database has no
    # ``external_flows_usd`` column, so the identity falls back to the old form
    # and says so instead of hiding the term.
    has_flows = "external_flows_usd" in snaps[0].keys()  # noqa: SIM118
    if not has_flows:
        rep.fact(
            "portfolio_snapshots has no external_flows_usd column (pre-fix "
            "recording); the equity identity cannot separate reward/deposit "
            "capital from trading PnL"
        )
    identity = 0.0
    identity_at = None
    for row in snaps:
        expected = capital + float(row["realized_pnl"]) + float(row["unrealized_pnl"])
        if has_flows:
            expected += float(row["external_flows_usd"] or 0.0)
        delta = abs(float(row["equity"]) - expected)
        if delta > identity:
            identity, identity_at = delta, row["id"]

    fills = list(conn.execute("select * from fills order by id"))
    maker = sum(1 for r in fills if int(r["is_maker"] or 0))
    fees = sum(float(r["fee_usd"] or 0.0) for r in fills)
    rebates = sum(float(r["maker_rebate_usd"] or 0.0) for r in fills)
    rep.fact(
        f"fills={len(fills)} maker={maker} taker={len(fills) - maker} "
        f"fees=${fees:.4f} rebates=${rebates:.4f}"
    )

    snapshot_fees = (
        # sqlite3.Row membership tests values, not keys, so keys() is required.
        float(last["fees_paid"] or 0.0)
        if "fees_paid" in last.keys()  # noqa: SIM118
        else None
    )
    if snapshot_fees is None:
        rep.fact(
            "portfolio_snapshots has no fees_paid column (pre-fix recording); "
            f"fees actually paid per fills = ${fees:.4f}"
        )
    else:
        rep.fact(
            f"fees paid (snapshot)=${snapshot_fees:.4f} (taker ${fees:.4f})"
        )
        if abs(snapshot_fees - fees) > 0.01:
            rep.issue(
                f"snapshot fees_paid ${snapshot_fees:.4f} != fills ${fees:.4f}"
            )

    rep.fact(f"max equity-identity delta=${identity:.4f} (snapshot {identity_at})")
    if identity > IDENTITY_TOLERANCE:
        # A pre-fix recording booked fees into cash only, so its gross
        # realized series is short by exactly the fees paid. Name that case
        # instead of only reporting the leak.
        if fees > 0.0 and abs(identity - fees) <= IDENTITY_TOLERANCE:
            rep.issue(
                f"equity identity breach ${identity:.4f} at snapshot {identity_at}: "
                f"gross realized excludes ${fees:.4f} of taker fees "
                "(pre-fix recording of the reported run)"
            )
        else:
            rep.issue(
                f"equity identity breach ${identity:.4f} at snapshot {identity_at}; "
                "reservation ledger is leaking into equity"
            )

    # Every equity step must be explained by realized/unrealized changes or by
    # booked capital (a settled reward payout, a deposit). Without the capital
    # term a paid reward day reads as an unexplained jump.
    unexplained = 0.0
    unexplained_at = None
    for prev, cur in pairwise(snaps):
        d_eq = float(cur["equity"]) - float(prev["equity"])
        d_expl = (float(cur["realized_pnl"]) - float(prev["realized_pnl"])) + (
            float(cur["unrealized_pnl"]) - float(prev["unrealized_pnl"])
        )
        if has_flows:
            d_expl += float(cur["external_flows_usd"] or 0.0) - float(
                prev["external_flows_usd"] or 0.0
            )
        resid = abs(d_eq - d_expl)
        if resid > unexplained:
            unexplained, unexplained_at = resid, cur["id"]
    rep.fact(f"max unexplained equity step=${unexplained:.4f} (snapshot {unexplained_at})")
    if unexplained > IDENTITY_TOLERANCE:
        rep.issue(
            f"unexplained equity step ${unexplained:.4f} > ${IDENTITY_TOLERANCE:.2f} at snapshot {unexplained_at}"
        )

    utilisation = max((capital - float(r["cash"])) / capital for r in snaps) if capital else 0.0
    rep.fact(
        f"max capital utilisation={utilisation:.2%} "
        f"(sizing cap {DEFAULT_MAX_BUDGET_PCT:.0%})"
    )
    if capital >= 10000.0 and utilisation > DEFAULT_MAX_BUDGET_PCT + 0.01:
        rep.issue(
            f"capital utilisation {utilisation:.2%} exceeds the "
            f"{DEFAULT_MAX_BUDGET_PCT:.0%} sizing cap"
        )

    deskew = list(conn.execute("select pathway, urgency, savings_cents from deskew_events"))
    for row in deskew:
        rep.fact(
            f"deskew {row['pathway']} {row['urgency']} savings={float(row['savings_cents']):.3f}c"
        )
    if any(float(r["savings_cents"]) < 0 for r in deskew):
        rep.issue("deskew executed with negative savings vs its alternative")

    latest = _positions(conn)
    unpaired = 0.0
    for cid, row in latest.items():
        y = float(row["shares_yes"] or 0.0)
        n = float(row["shares_no"] or 0.0)
        unmatched = abs(y - n)
        if unmatched > 0:
            mark = float(row["avg_cost_yes"] if y > n else row["avg_cost_no"]) or 0.0
            unpaired += unmatched * mark
    rep.fact(f"unpaired inventory at shutdown=${unpaired:.2f}")
    documented = documented_shutdown or set()
    if unpaired > 2.0:
        # The venue's share lot is 2 dp; a remainder below one lot is rounding dust.
        residual_cids = [
            cid for cid, row in latest.items()
            if abs(float(row["shares_yes"] or 0.0) - float(row["shares_no"] or 0.0)) >= 0.01
        ]
        undocumented = [cid for cid in residual_cids if cid[:12] not in documented]
        if undocumented:
            unpaired_basis = 0.0
            holdings_basis = 0.0
            for cid in undocumented:
                row = latest[cid]
                y = abs(float(row["shares_yes"] or 0.0))
                n = abs(float(row["shares_no"] or 0.0))
                cost_y = float(row["avg_cost_yes"] or 0.0)
                cost_n = float(row["avg_cost_no"] or 0.0)
                holdings_basis += y * cost_y + n * cost_n
                unpaired_basis += abs(y - n) * (cost_y if y > n else cost_n)
            ids = ", ".join(cid[:12] for cid in undocumented[:5])
            rep.issue(
                f"{len(undocumented)} market(s) left unpaired at shutdown with no documented "
                f"refusal (unpaired cost ${unpaired_basis:.2f}; all holdings cost "
                f"${holdings_basis:.2f}): {ids}"
            )
        else:
            rep.fact(
                "unpaired residual is documented by shutdown flatten exit refusals; "
                "holding was cost-justified"
            )


def _log_files(path: Path) -> list[Path]:
    """The live log plus every rotation loguru left beside it.

    A 200-market run rotates ``app.log`` mid-window (10 MB contract); reading
    only the live file silently drops the first part of the window.
    """
    files = [path]
    parent = path.parent
    if parent.exists():
        files.extend(sorted(parent.glob(path.stem + ".*.log.gz")))
        files.extend(
            p for p in sorted(parent.glob(path.stem + ".*.log")) if p != path
        )
    return files


def _iter_log_lines(path: Path):
    for candidate in _log_files(path):
        opener = gzip.open if candidate.suffix == ".gz" else open
        with opener(candidate, "rt", encoding="utf-8", errors="replace") as fh:
            yield from fh


_FLATTEN_REASON = re.compile(r"\[SHUTDOWN\] Flatten (0x[0-9a-fA-F]+): (.+)$")
_SUMMARY_CID = re.compile(r"(0x[0-9a-fA-F]{8,}).*?held because:")
# A residual is only explained by a reason that names the venue book it hit, or
# a venue/chain confirmation the run failed to obtain. Anything the engine did
# to itself ("flatten deadline reached", "no measured flight") leaves the
# position unexplained on purpose: those are defects, not market facts.
_VENUE_BOUND = re.compile(
    r"\bbid\b|\bask\b|\bdepth\b|\bspread\b|displayed book"
    r"|filled nothing at \$"
    r"|absorbed [0-9.]+ of [0-9.]+ displayed"
    r"|read failed|read returned"
    r"|merge not confirmed|not confirmed cancelled"
)


def _shutdown_exit_refusals(path: Path, start: str, end: str) -> set[str]:
    """12-char market prefixes whose shutdown flatten left a documented residual.

    A reason documents the residual only when it carries venue evidence: the
    refusal names the book (depth, displayed spread with bid/ask, min order) or
    reports that a submitted exit absorbed nothing / only part of the displayed
    size, or that the venue/chain did not confirm a merge or a cancel. The
    engine's own bounds (flatten deadline, missing latency measurement) never
    document anything - run 2026-12-09 11:16:02's "exit not submitted: flatten
    deadline reached during read/plan" was exactly such a defect.
    """
    documented: set[str] = set()
    if not path.exists():
        return documented
    in_summary = False
    summary_cid: str | None = None
    for line in _iter_log_lines(path):
        if not in_summary and "SHUTDOWN SUMMARY" in line:
            in_summary = True
            summary_cid = None
            continue
        if in_summary and TS.match(line):
            in_summary = False
            summary_cid = None
            continue
        if in_summary:
            header = _SUMMARY_CID.search(line)
            if header:
                summary_cid = header.group(1)[:12]
            if summary_cid and _VENUE_BOUND.search(line):
                documented.add(summary_cid)
            continue
        m = TS.match(line)
        if not m or not (start <= m.group(1) <= end):
            continue
        hit = _FLATTEN_REASON.search(line)
        if hit and _VENUE_BOUND.search(hit.group(2)):
            documented.add(hit.group(1)[:12])
    return documented


def audit_log(path: Path, start: str, end: str, rep: Report, *, require_min_size: bool = False) -> None:
    if not path.exists():
        rep.issue(f"missing log {path}")
        return
    severity: Counter[str] = Counter()
    shapes: Counter[str] = Counter()
    min_size_states: Counter[tuple[str, str, str]] = Counter()
    modules: Counter[str] = Counter()
    lines = 0
    for line in _iter_log_lines(path):
        m = TS.match(line)
        if not m or not (start <= m.group(1) <= end):
            continue
        lines += 1
        lm = LEVEL.match(line)
        if not lm:
            continue
        level, module = lm.group(1), lm.group(2).strip()
        severity[level] += 1
        modules[module] += 1
        if "[REWARDS MIN SIZE]" in line:
            hit = re.search(r"for (0x[0-9a-fA-F]+);", line)
            floor = re.search(r"CLOB floor ([\d.]+)", line)
            price = re.search(r"combined price ([0-9.]+)", line)
            if hit:
                min_size_states[(hit.group(1)[:12], floor.group(1) if floor else "?", price.group(1) if price else "?")] += 1
        if level in ("ERROR", "CRITICAL", "WARNING"):
            msg = line.split("|")[-1].strip()
            shape = re.sub(r"\d+(?:\.\d+)?", "#", msg)[:140]
            shapes[f"{level} {module} {shape}"] += 1
    rep.fact(f"log lines={lines} severity={dict(severity)}")
    rep.fact("top modules: " + ", ".join(f"{k}={v}" for k, v in modules.most_common(8)))

    critical = [s for s in shapes if s.startswith(("ERROR", "CRITICAL"))]
    for shape in critical:
        rep.issue(f"{shapes[shape]} × {shape}")
    total_crit = sum(shapes[s] for s in critical)

    min_size = sum(
        v
        for k, v in shapes.items()
        if "[REWARDS MIN SIZE]" in k
        or "below rewards_min_size" in k
        or "below min_order_usd" in k
    )
    markets = {state[0] for state in min_size_states}
    rep.fact(
        f"min-size suppressions/refusals={min_size} "
        f"({len(markets)} market(s); max {max(min_size_states.values(), default=0)}/state)"
    )
    if require_min_size:
        churn = {state: n for state, n in min_size_states.items() if n > 1}
        for (cid, floor, price), n in sorted(churn.items(), key=lambda kv: -kv[1]):
            rep.issue(
                f"min-size suppression repeated {n}× at the identical state for {cid} "
                f"(floor {floor}, pair {price}): the latch is not holding"
            )
    cash_refusals = sum(v for k, v in shapes.items() if "exceeds free cash" in k)
    if cash_refusals:
        rep.issue(f"{cash_refusals} × de-skew refused for cash")
    if any("FLIGHT" in k.upper() and "block" not in k for k in shapes):
        rep.fact("flight log lacks a block-interval component (check after the fix)")
    if total_crit == 0:
        rep.fact("no ERROR/CRITICAL lines")

    for shape, count in shapes.most_common(25):
        rep.fact(f"  {count:5d} {shape}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Audit one paper-trader window")
    p.add_argument("--db", default="data/paper_engine.db")
    p.add_argument("--log", default="data/logs/app.log")
    p.add_argument("--start", required=True, help="window start, IST 'YYYY-MM-DD HH:MM:SS'")
    p.add_argument("--end", required=True, help="window end, IST")
    p.add_argument("--capital", type=float, default=3000.0)
    args = p.parse_args(argv)

    rep = Report()
    documented = _shutdown_exit_refusals(Path(args.log), args.start, args.end)
    audit_db(Path(args.db), args.capital, rep, documented)
    audit_log(
        Path(args.log),
        args.start,
        args.end,
        rep,
        require_min_size=args.capital >= 10000.0,
    )

    for msg in rep.facts:
        log.info(msg)
    if rep.issues:
        log.error(f"GATE FAILED: {len(rep.issues)} issue(s)")
        for msg in rep.issues:
            log.error(f"  - {msg}")
        return 1
    log.info("GATE PASSED: no hard issues in this window")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
