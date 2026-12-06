# Audit cycle 10 — post-audit restart window

Window `2026-11-13 17:06:39 → 17:37:01 IST` = `11:36:39 → 12:07:01 UTC`,
canonical command, `--fresh --db data/paper_engine.db`. This is the first window
after the post-fix auditor's three code fixes (retryable refused maker fills,
in-flight `deskew_taker` reservation, honest deskew cash reserve).

| Item | Result |
|---|---|
| Starting / ending equity | `$3,000.00 → $3,003.11` |
| Cash / positions | `$2,957.69` / `$45.42` |
| Maker fills | 3: `17:09:09` 20 @ 0.34; `17:20:00` 20 @ 0.122; `17:34:15` 50 @ 0.762 |
| Maker rebates | `$0.04488`, `$0.02678`, `$0.09068` |
| De-skew takers / merges | 1 / 0 |
| Final resting | 112 quotes, `$2,706.68` reserved |
| Errors | none (`ERROR`/`CRITICAL` scan empty) |

Equity bridge: three maker buys cost `$47.34`; one taker sold `15.15` shares at
`$0.33` for `$4.86551` net of `$0.13399` fee; rebates `+$0.16234`; residual lots
mark to `$45.42` (`4.85 @ 0.34`, `20 @ 0.19`, `50 @ 0.7995`). The mark gain and
rebates turn the realized spread loss into `+$3.11` equity.

The single taker closed 15.15 of the 20-share 3737 leg at a loss (`0.34 → 0.33`);
4.85 shares remain, which is below the de-skew active threshold. No merge was
available (no complementary lot).

Post-fix auditor changes exercised by this window:

- Maker fills still book only after ledger acceptance (`reward_runner.py`).
- `reserved_cash` now counts `deskew_taker`; `reserved=$2,706.68` against
  `cash=$2,957.69` leaves real headroom.
- `--fresh` starts a new ledger from capital while the append-only journal keeps
  earlier rows; this window was queried by `ts >= 17:06:39 IST`.

Tests before this window: `123 passed` across `test_paper_risk.py`,
`test_paper_engine.py`, `test_paper_deskew.py`, `test_deskew.py`,
`test_paper_pillars.py`, `test_paper_core.py`; changed modules compile.

Next audit should use only this window. The 3 fills are full-order fills; confirm
their queue boundary from the condition tape and verify the `$3.11` mark-to-mid
is not a stale-book artifact.
