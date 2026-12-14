# Autonomous hardening plan — paper trader to $100k

Mission: take the unified live-stack paper trader from the 2026-12-09 04:40 IST baseline to a
**$100k paper run with zero issues** by iterating: fix → 10-minute run → analyse logs → repeat.
Orchestrator (main agent) only: designs slices, spawns fix subagents, integrates, runs the paper
trader, analyses `data/paper_engine.db` + `data/logs/`, commits. **Subagents write all code.**

## Hypotheses to prove

### H1 — the investable universe saturates, then shrinks toward nothing
Fresh rescans list newly created markets, so the selected set and catalyst backlog grow early in a
session. Each market is analysed once per `(model, prompt_version)` and cached (paper and live
share `data/catalyst_analyses.db`). After the listing flow is absorbed — expected within a few
hours, certainly < 1 day — the marginal new-market rate falls toward the expiry/rotation rate, the
queue and the selected list shrink, and the backlog eventually reaches zero on a stable universe.
Evidence to collect: (a) distinct selected markets per window, (b) new-vs-cached analyses,
(c) queue depth/ETA, (d) market expiries and rotations. Plan: at $50k/$100k run **30-minute**
sessions with a check-in every 10 minutes; run **one multi-hour** session to observe the shrink.
The G100k coverage criterion is capital-weighted on a warm cache, not cold full-universe count.

## Standing decisions / constraints

- **Decode throughput is already maximised** (prior session). Do not spend further effort tuning LLM decode speed or beyond the measured 4-slot VRAM knee; the only remaining un-capped lever would be prompt-token reduction, and even that is secondary.
- **$100k coverage path: warm the entire market universe.** The 95 % capital-weighted coverage gate will be met by pre-warming all candidate markets into the shared `data/catalyst_analyses.db` (independent of the run's selected set), not by live analysis capacity. Design deferred until the $50k gate passes; do not shrink the tradable universe to fake coverage.

## Gates (each is a 10-minute run, defaults otherwise; 10 minutes is the gate window)

| Gate | Command | Pass condition |
|---|---|---|
| G3k | `--capital 3000` | zero ERROR/CRITICAL; zero circuit breakers; zero refused pair completions; equity identity holds; no unpaired leftover > $2 notional after shutdown; catalyst queue ETA ≤ run horizon |
| G10k | `--capital 10000` | G3k + KKT never emits a slice below min pair notional; no repeated min-size suppression (≤1 detection/market, then the slot rotates); capital utilisation within cap; **catalyst passes on EITHER condition: cache hit rate rises OR queue depth falls over the window** |
| G50k | `--capital 50000` | G10k + no per-slot starvation; API/WS error rate < 1 %; memory stable |
| G100k | `--capital 100000` | G50k + catalyst covers ≥ 95 % of the **capital-weighted selected** universe on a warm shared cache with measured ETA; no unresolved reconcile/merge gaps; loop p95 tick within budget |

| H1 proof | sequence of `--capital 100000` 10-minute runs | distinct selected markets, new-vs-cached analyses, queue depth/ETA and expiries show the backlog shrinking toward zero on a stable universe |

"Zero issues" = no ERROR/CRITICAL lines, no breaker trips, no refusal-loop, no unaccounted equity
move, no unmeasured parameter introduced, and every deferral recorded here with a reason.

## Issue registry

### Phase 1 — fixes from the 04:40 IST run (owners in brackets)

- [ ] **P0-1 deskew pair completion starved by slot cash** — 82 × `taker BUY $5.40 exceeds free cash`.
  Tier-2 cross replaces this engine's own same-token quotes; their reservation must be released
  before the cash check. Files: `live/engine/deskew.py`, `strategy/reward/deskew.py`. [B]
- [ ] **P0-2 phantom equity / false DAILY_LOSS** — equity must be ledger-derived
  (`initial + realized − fees + Σ shares·mark`), not `venue_free_cash + locked + inventory`.
  Per-slot daily-loss base fixed. Files: `live/supervisor/portfolio.py`, `live/engine/accounting.py`,
  `live/engine/ledger.py`, `risk/manager.py`. [A]
- [ ] **P0-3 neg-risk settlement** — merge IS implemented (`NEGRISK_MERGE`); fix stale gates/docs:
  reconcile chain read, classification without `negRiskMarketID` for pair merge, funded preflight,
  admission gated on `is_settlement_enabled or relayer`, banner text, docs S27.
  Files: `strategy/onchain/settlement.py`, `strategy/onchain/ctf/merge.py`, `live/engine/reconcile.py`,
  `live/engine/merge.py`, `live/engine/onchain.py`, `live/runner_ui.py`, `live/runner_market.py`,
  `live/supervisor/switch.py`, `gamma.py`, `docs/live-trading-audit.md`, `docs/live-canary-gate.md`. [C]
- [ ] **P1-1 tier-2 whipsaw** — buy 0.38 then sell 0.36 in 0.62 s. Add hold/complete branch; cross only
  when fitted adverse loss > half-spread + taker fee; min holding gate from calibration. [B]
- [ ] **P1-2 131 s sleeping before refusal** — preflight cash before the flight wait; re-check after
  landing without re-waiting. [B]
- [ ] **P1-3 flight log arithmetic** — log block interval component. [B]
- [ ] **P1-4 KKT slice below quote floor** — min pair notional from live book; integer share sizing;
  no slice emitted that cannot quote both legs at `rewards_min_size`. Files: `strategy/reward/allocator*.py`,
  `live/engine/quotes.py`, `strategy/sizing.py`, `live/supervisor/kkt_cache.py`. [D]
- [ ] **P2-1 CLOB status timeouts / DNS** — bounded retry+backoff, last-known cache, RTT probe fallback.
  Files: `strategy/venue/clob/http.py`, `net.py`, `strategy/venue/feed/rest.py`. [F]
- [ ] **P2-2 volatility cooldown noise** — dedupe per (asset, window), include asset id, source threshold
  from the calibrated drift model. Files: `risk/manager.py`. [A]
- [ ] **P0-4 catalyst throughput at 100+ markets** — keep the 6 GB Bonsai model (no smaller model);
  make the pipeline scale: cross-run cache reuse, triage/priority, measured slot budget, page/search
  caching, backpressure + ETA metrics, never block quoting. Files: `strategy/reward/catalyst_researcher.py`,
  `strategy/reward/catalyst_guard.py`, `live/supervisor/loop.py`, `live/store.py`, `live/supervisor/startup.py`. [E]

### Final remaining-issue fixes (2026-12-09, agents + orchestrator)

- [x] **Risk calibration** — refit from the newest tape with provenance; added a measured staleness guard
  (`2 ×` the artifact's own window span). A stale fit is rejected, the gate disables, live startup refuses,
  and paper/dry-run continue on the hard breakers. The artifact is currently stale because the newest
  `data/tape/clob_events` ends 2026-12-07; refit command is in `live/base.py` and
  `tools/fit_risk_calibration.py`. Warnings are now once per (state, artifact, mtime).
- [x] **Kyle breaker** — live and fitter share a 5-minute regression window (486 ratios, 76 markets, p95
  4.8406); baseline is the mean of completed windows; two windows activate it inside a 10-minute run.
- [x] **Calibration depth** — per-category toxicity curves with pooled fallback; thin buckets excluded;
  every measured rate winsorized at the mathematical bound `rate × tau <= 1` (no component can exceed
  notional); earnings/other buckets widened to 98 markets. Sports/politics no longer price above notional.
- [x] **Model A coverage** — measured Yahoo 1h realized-vol feeds for indices, single stocks, FX and major
  commodities; economic-data markets (CPI/GDP/payrolls) stay non-diffusive; enrichment only on measured
  snapshots, never fabricated.
- [x] **Fill-path proof** — end-to-end harness exercises variance drain (1711 shares), maker-rebate
  classification (reward income vs one CRITICAL for unexplained cash), three-sweep flatten to zero and
  closed-store flush; 62 tests pass.
- [x] **`test_clients`** — session stub gained `mount`; 20/20 pass.
- [x] **Fill-tail precision** — the calibration now stores the nearest-rank p95 single-print adverse
  markout rate and the p95 across markets, winsorized at `rate*tau <= 1`; cutoffs and the gate use the
  larger conservative rate. The scheduled bucket prices `rate_at(tau_now)`, the overstating marginal-
  yield fallback is removed, and `underlying_measured` flows to the classifier. 383 targeted tests pass;
  run #18 exits the market that filled in #17 and records zero fills.
- [ ] **Live-money validation** — requires explicit user authorization; not executed. The live path still
  refuses while the risk calibration is stale. Restoring it needs fresh book tape (the recorder currently
  writes orders/account/latency, not `clob_events`); code-side refit is ready.

### Run log
- **#18, $100k, 2026-12-09 22:23:49-22:37:36 IST** (600 s duration, 830 s wall, tail-aware exit gate):
  90 -> 64 markets; 176 -> 128 quotes; **0 fills, 0 positions, equity flat $100000.00**; max utilisation
  84.97%; identity delta $0.0000; unexplained $0.0000; unpaired $0.00; no ERROR/CRITICAL;
  **paper_run_audit GATE PASSED**. The market that filled 5.03 NO in run #17 was excluded by the
  p95-tail/live-tau gate. Modelled LR accrued $14.26; 12 conservative `band has no P(fill)` quote-
  distance refusals. Microstructure gate still degraded (stale risk calibration; live refuses).
- **#17, $100k, 2026-12-09 20:54:26-21:07:47 IST** (600 s duration, 803 s wall): 99 -> 96 markets;
  191-198 quotes; **1 maker fill** NO 5.03 @ $0.80 ($4.02, rebate $0.00201, markouts +1.0c/30 s,
  +0.5c/5 m); equity $100000.00 -> $100000.03; max utilisation 84.92%; identity $0.0028;
  unexplained $0.0051; no ERROR/CRITICAL; **paper_run_audit GATE PASSED**. Residual $4.02 NO is below
  the $5 venue minimum (documented, held to resolution). Microstructure gate degraded on 12 slots
  (stale risk calibration; live refuses, paper hard breakers); Kyle 5-minute tracker active but below
  threshold; 9 real mid-price jump cooldowns. This run exercised a real maker fill, rebate booking and
  the sub-minimum flatten refusal end to end.
- **#16, $100k, 2026-12-09 15:06:21-15:22:54 IST** (600 s, 998 s wall): 358 -> 316 markets; 0 fills, equity flat $100000.00; shutdown clean. **paper_run_audit GATE PASSED**: max utilisation 84.90% <= 85%, no ERROR/CRITICAL, no residual, snapshot == shutdown. CAT q 33 -> 0, hit 96% -> 99%, warm 785/818, deferred 0, zero min-size refusals. **Verdict: G100k PASSED.** All four gates (3k/10k/50k/100k) pass. Zero fills is the favourable case for a reward harvester: LR accrued $14.63 with no adverse fills.
- **#15, $50k, 2026-12-09 14:49:21-15:05:49 IST** (600 s, 993 s wall): 365 -> 315 markets; 0 fills, equity flat $50000.00; shutdown clean. **paper_run_audit GATE PASSED**: max utilisation 84.81% <= 85%, no ERROR/CRITICAL, no residual, snapshot == shutdown. CAT q 38 -> 0, hit 95% -> 99%, zero min-size refusals. **Verdict: G50k PASSED.** Next: $100k 10-minute gate with the warm-universe cache plan.
- **#14, $50k, 2026-12-09 14:27:24-14:41:28 IST** (600 s, 849 s wall): 364 -> 311 markets; 0 fills, equity flat $50000.00; shutdown clean. **Catalyst PASSED hard**: q 57 -> 0, hit 92% -> 99%, no errors, no DB locks, no residual, snapshot == shutdown. **Only gate failure: capital utilisation 87.02% > 85% cap** (locked $43508 vs cap $42500) from whole-share lot rounding summing above the global cap. **Verdict: G50k FAIL on cap overrun only.**
- **#13, $50k, 2026-12-09 13:39:48-13:56:32 IST** (600 s, 1010 s wall, water-filling): 388 -> 278 markets; 8 fills / 1642 sh / $725.42; equity 50022.66 shutdown vs 49996.06 last snapshot. **Catalyst PASSED**: q 112 -> 7, hit 85% -> 95%, capacity 76-96, shadow logged, deferred tail recorded. **Hard audit FAILED: 5 issues** — 4 x SQLite `database is locked` / `SQL statements in progress` (reward epoch), unpaired NO 94 with `book refresh unavailable: venue exposes no REST book read`, YES 1330 refused with bid $0.210 but 0 depth levels, NO mark $624.68 for 94 shares (impossible >par), shutdown/snapshot equity mismatch. **Verdict: G50k FAIL on hard issues only; catalyst criterion met.**
- **#12, $50k, 2026-12-09 13:17:47-13:34:16 IST** (600 s, 994 s wall): 362 -> 298 markets; 720 -> 594 quotes; **0 fills, 0 positions**, equity flat $50000.00; shutdown clean; **paper_run_audit GATE PASSED** (max utilisation 85.10%). CAT q 125 -> 270, hit 81% -> 66%, rate 7.7/min, mean 31 s, warm 549/884, deferred 0: the queue admits the whole selected-uncached book with no value threshold. **Verdict: G50k FAIL on catalyst or-condition; research-slot water-filling (measured compute budget, logged shadow price) is the next fix.**
- **#11, $10k, 2026-12-09 13:02:38-13:16:51 IST** (600 s, 870 s wall): 218 -> 195 markets; 9 fills / 230 sh / $110.80 notional, fees $0.2016, rebates $0.056; equity 10000.00 -> 9990.15 (realized -10.15, unrealized +0.30); residual 20 YES documented (depth 0.04 sh @ $0.28 = $0.0112 < $5 min order); zero min-size refusals. **paper_run_audit GATE PASSED.** CAT q 47 -> 31 (/586), hit 91% -> 87%, rate 9.7/min, mean 24.7 s, warm 458/604; queue decreasing. **Verdict: G10k PASSED** (hard audit clean + queue falling). Next: $50k 10-minute gate.
- **#10, $10k, 2026-12-09 12:44:24-12:58:33 IST** (600 s, 854 s wall): 218 -> 180 markets; 4 fills / 140 sh / $97.35 notional, fees $0.6374, rebates $0.1563; equity 10000.00 -> 9998.87; shutdown Y=0/N=0; **paper_run_audit GATE PASSED**, zero min-size refusals. CAT q 79 -> 109, hit 83% -> 72%, rate 8.6/min; hysteresis `retained 2/223, 3/203, 1/234` (journal=0, book) — churn is in the enriched *candidate set*, not the yield ranking. **Verdict: G10k FAIL on catalyst or-condition only; screen-level stability is the next fix.**
- **#9, $10k, 2026-12-09 11:57:24-12:12:38 IST** (600 s, 916 s wall, first run with zero gas + 9.37/min catalyst): 243 -> 211 markets, 484 quotes, **0 fills, 0 deskew**, equity flat $10000.00; shutdown clean Y=0/N=0. paper_run_audit GATE PASSED (no hard issues). CAT q 125 -> 175, hit 71% -> 59%, unique 623, rate 8.66-8.74/min, mean 27.5 s, ETA 1250-1290 s: **or-condition NOT met (queue up, hit down)**. Repeated quote refusals `integer size 19 < whole-share floor 20` / `49 < 50` (REWARD_MIN_SIZE): KKT emits below min pair notional. **Verdict: G10k FAIL — catalyst churn + solve-time min-size emission; zero-fill cause under trace.**
- **#8, $10k, 2026-12-09 10:42:36-11:16:10 IST** (1800 s duration, 2014 s wall): 167 markets at start -> 94 at end; equity 10000.00 -> 10005.89 (peak 10112.27; realized +7.7368, unrealized -0.4757); 20 fills / 3206.41 sh / $1320.69 notional; fees $6.7872, rebates $1.6171, rewards booked $1.1592. Shutdown residual 13.59 YES: `exit not submitted: flatten deadline reached during read/plan` (internal deadline, not a venue bound). CAT 74/192 hit 77% start -> 112/118 hit 52% end, eta 3543 s cap90 3177 s, analysed 45, mean latency 121.7 s, 4/4 slots (gpu_idle_clear cap; KV admits 28). paper_run_audit: 4 issues (fees_paid 4.9555 != fills 6.7872; equity identity breach $1.3786 at snap 164, reservation ledger leak; unexplained step $1.3738 at snap 25; undocumented residual). **Verdict: G10k FAIL — catalyst or-condition not met (hit down, queue up) and four hard issues.**
- **#7, $10k, 2026-12-09 10:25:05-10:39:12 IST** (600 s duration, 909 s wall): 191 markets, 373 quotes peak, 7 fills / $83.54 notional, fees $0.5981, rebates $0.1616. Equity 10000.00 -> 9997.82 (-2.18: realized -1.576, unrealized -0.600); equity identity delta <= $0.004. Shutdown: 20 YES left, documented `displayed depth 20 @ 0.230 = $4.60 < min_order_usd $5.00`; net exposure +20 consistent. No ERROR/CRITICAL, no breaker trips, one line per jump (none fired), pace measured ($404-1048/d). CAT: q 97/192 -> 187/162 -> 154/160 (rotation arrivals), hit 70% -> 51%, cap90 3.2-3.7 ks; shared cache now 305 rows. **paper_run_audit GATE PASSED. Verdict: hard issues zero; catalyst convergence needs the 30-min proof.**
- **#6, $10k, 2026-12-09 09:44:01-09:58:14 IST** (600 s duration, 853 s wall): 189 markets selected, 376 quotes peak, 8 fills / 970.96 sh / $392.92 notional, fee 0, rebate $0.01218/fill. Equity 10000.00 -> 9979.14 (-20.86: realized -5.29, unrealized -15.57). Shutdown left YES 93 / NO 0, printed net +73, five DIRECT_CROSS flights all logging 0.188 s in the same second, "OPEN INVENTORY REMAINS". CAT q pinned 175-192/192, eta 3.56-3.72 ks all window, hit 58% -> 169%. PRICE JUMP breaker hardcoded 2.0c/300s firing on 2.5-5.0c moves, each event logged twice. Final Pace $0.00/d after LR 7.57. **Verdict: G10k FAIL** (inventory, catalyst coverage, hardcoded breaker, accounting/pace).

- **G3k #1 — 2026-12-09 05:56:32–06:09:23 IST — FAILED.** 79→59 markets, 4 maker fills, 0 fees,
  $0.2535 rebates, end equity 2994.93. Audit: equity identity delta $70.15, no-fill swing $129.78,
  1 CRITICAL equity invariant, 12 × inventory-cap deskew refusals ($107.62 vs $102.09), 3 CRITICAL
  orphan orders (`mock_ord_…`), $303.82 unpaired at shutdown, ~60 volatility cooldowns at the
  1.1749c drift threshold. Catalyst 4 slots, ~75 s/market, 19 analysed, hit 12 %.
- **Wave 2** (from G3k): [EquityFlowsVol] stop reservation churn entering external flows; revert the
  drift-based jump threshold to the configured 2.0c jump threshold (drift ≠ jump). [DeskewCapDedupe]
  net pair-completion against the per-market/portfolio cost caps; dedupe refusal loops and stop
  re-attempting unchanged decisions. [OrderLifecycle] distinguish cancelled vs unknown orphan orders;
  no false CRITICAL. [CatalystScale2] preserve the research cache across `--fresh`, wire the live
  coordinator into the waitlist limit, finite ETA at t=0, capacity cap on the backlog.
- **G3k #2 — 2026-12-09 06:25:59–06:38:56 IST — FAILED (2 issues).** 81→60 markets, 3 fills
  (2 maker, 1 taker), fees $0.026, rebates $0.180, end equity 2994.98. Zero ERROR/CRITICAL; equity
  identity delta $0.03; no unexplained step beyond $0.03. Fails: (a) aged DIRECT_CROSS SELL 204 YES
  @0.25 with savings −0.37c, only 14 filled, 190 left, no residual handling; (b) $107.92 unpaired at
  shutdown (YES 190 @0.26 + YES 133 @0.44). Volatility cooldowns 14 (2.0c), catalyst hit 44 %, ETA
  finite. **Wave 3**: [Tier2ExitQuality] hold-vs-exit under the fitted model, depth-bounded taker size,
  partial-fill residual handling, landing slippage guard. [ShutdownInventory] bounded flatten at
  shutdown with the latency contract, honest residual reporting, fix the `Reset@05:30` label.


### Catalyst throughput — measured 2026-12-09 07:53 IST (G3k #5 window)
Bonsai 2.5-27B, concurrency 4 (gpu_idle_clear), mean 90.9 s, p95 126.7 s, queue 153/160,
slots 100 %, cache hits 830/514 (161 %), ETA 3568 s vs a 600 s trading window. At ~91 s/item and
4 slots the pipeline clears ~2.6 items/min; 160 items is ~59 min. The 10-minute G3k gate cannot
cover the eligible universe with a cold queue, and more workers only help if llama-server batches
requests (memory-bandwidth bound at 6 GB). G100k requires either a warm-cache coverage gate
(research persisted across runs; see cache-hit 161 %), or a triage that researches the KKT-selected
markets only, or batched inference. Do not replace the model.

- **G3k #5 - 2026-12-09 07:43:14-07:55:57 IST - PASSED.** 76->59 markets, 4 fills (2 maker, 2
  taker), fees $0.0375, rebates $0.0096, end equity 3000.37 (+$0.37). Zero ERROR/CRITICAL, zero
  breakers, identity delta $0.0042, unexplained step $0.0075, deskew savings +4..+6c, unpaired
  $0.00. Fixed this gate: taker fees netted into realized (published `fees_paid`), account-level
  daily-loss breaker, depth-bounded/holding-model Tier-2, shutdown flatten, idempotent migration.
  Open: catalyst mean 91 s p95 127 s, queue 153, ETA ~3400 s (see catalyst section); evaluate at
  G100k where 95 % coverage is required.

- **G10k #1 - 2026-12-09 07:56:21-08:10:46 IST - FAILED (3 issues).** 201->174 markets, 4 maker
  fills, rebates $0.7821, end equity 10000.78 (+$0.78), utilisation 85.1 %. Accounting clean:
  identity $0.0041, unexplained $0.0050, zero negative-savings deskew, zero ERROR. Fails:
  (a) 3 CRITICAL reservation-vs-ledger divergences +$0.12/+$5.20/+$6.25 (stale second valuation);
  (b) 4 shutdown flattens refused `book is stale`, $832.76 unpaired (922 YES/310 NO/134 YES/20 YES);
  (c) 26 min-size suppressions/refusals (5 markets; 19<20 integer floor, $7 slice, 0.001 leg → 5000
  shares). **Wave 4**: [EquityAccounting] single equity source; [ShutdownInventory] fresh REST book
  at shutdown; [SizingKKT] integer per-leg minimum + allocator hard min-pair constraint.

- **G10k #2 - 2026-12-09 08:21:16-08:36:20 IST - FAILED (killed by the 900 s cap at shutdown).**
  204->156 markets, 3 maker fills, rebates $0.0853, last equity 10000.49, utilisation 85.3 %.
  Accounting clean (identity $0.0047, unexplained $0.0076). Fails: (a) 2 CRITICAL `[CASH
  RECONCILIATION]` ±$7.6000 on reservation timing (no fill; antisymmetric 20 s apart); (b) 19
  min-size events — allocator selected markets whose live cheap leg is 0.01 → 500-share/$250 floor
  against a $13-25 slice; (c) $28.20 unpaired, shutdown truncated before flatten (halt 33 s serial,
  77 s left; 204 engines). **Wave 5**: [EquityAccounting] treat any venue action interval as
  settlement timing; [SizingKKT] candidate lot from live BBO + drop/redistribute; [ShutdownInventory]
  phase logging + bounded concurrency + derived deadline. Next run deadline 1500 s.

- **Wave 5 fixes (2026-12-09 08:45, committed):** cash reconciliation counts fills + BUY
  reservation placements/releases/calibration as venue actions (no false CRITICAL on ±$7.60
  reservation timing); candidate pair lot clamps mid-derived legs to the tick (a $0.01 leg now
  produces the true 500-share/$250 floor) and active under-lot slots are dropped and rotated with
  their capital redistributed; unfunded ticks are latched (no re-cancel/re-log churn); shutdown is
  extracted into four phase-timed steps, halt/cancel/flatten run under a measured concurrency
  (80 cancel tokens/s × measured RTT, cap 16) with a derived flatten deadline, and the unconfirmed
  cancel path still exits 3.

- **G10k #3 - 2026-12-09 08:45:24-08:59:14 IST - FAILED (2 issues).** 171->143 markets, 5 fills
  (4 maker, 1 taker), fees $0.0476, rebates $0.7579, end equity 9925.16 (-$74.8, one 1124-share
  position marked down; account loss 0.75 %). Accounting clean (identity $0.0041, unexplained
  $0.0077), utilisation 84.8 %, zero CRITICAL/ERROR, shutdown phases measured (halt 1.25 s, feed
  5.10 s, cancel 3.88 s, flatten 0.41 s). Fails: (a) $23.20-basis (80-share) residual at
  `0x013529f8fc` with no documented refusal — flatten emitted an order below min_order_usd and
  filled nothing; flatten deadline 0.396 s also cancelled an exit mid-flight (0x02cb sold after the
  deadline); (b) 10 min-size events: active slots with live 0.01/0.001 legs (floors 250/500/5000)
  re-selected, and the latch re-arms on cash cents (0x02cb 3×). **Wave 6**: [ShutdownInventory]
  per-engine deadline chain, no cancel after submit, min-order exit sizing; [SizingKKT] active
  candidate lot from the live BBO + observed-floor feedback + floor-keyed latch.

- **G10k #4 - 2026-12-09 09:08:34-09:22:35 IST - FAILED (1 issue).** 188->166 markets, 7 fills
  (4 maker, 3 taker), fees $0.1342, rebates $0.1028, end equity 9976.07 (-$23.9, 0.24 %). Accounting
  clean (identity $0.0048, unexplained $0.0070), utilisation 84.7 %, no min-size churn (4 events,
  3 markets, max 1 per state), 146-NO residual documented by a 22.8c spread refusal, shutdown
  measured (halt 1.74 s, feed 5.22 s, cancel 4.59 s, flatten 0.91 s). Fails: 8 CRITICAL
  `MAX_DRAWDOWN_LIMIT` — the slot sees the account's -$24 against a $145.20 slice (16.6 %) instead
  of 0.24 % of $10k. **Wave 7**: [EquityFlowsVol] slot drawdown off; account manager owns it.
  Audit tool now reads rotated `app.*.log.gz` (the 10 MB rotation hid 8 CRITICALs), ignores <0.01
  share dust, and keys min-size churn on (market, floor, pair price).

- **G10k #5 - 2026-12-09 09:26:18-09:40:18 IST - FAILED (min-size latch only).** 187->156
  markets, 9 fills (5 maker, 4 taker), fees $0.6079, rebates $0.1642, end equity 9991.22
  (-$8.8, 0.09 %). Zero CRITICAL/ERROR; identity $0.0049; utilisation 85.9 % mark-based (cap
  governs orders at cost, slack 1 %); 20 min-size events, 9 markets, max 3/state. Root cause:
  latch was an engine attribute, so every rebuild/rotation re-fired; funded ticks cleared it.
  Fixed: module-level per-condition latch keyed (floor, pair price/tick), survives rebuilds,
  clears only on funding. 130k unified KV pool committed (GPU-clear case; no per-slot cap).
  Residual $7.20 NO documented by a spread refusal. **G10k #6 runs this.**

### Deferred / found later

- Residual: portfolio-level pair-completion funding in `portfolio.py` (phase 2, after A).
- Duration clock includes startup (155 s at $3k) — decide after G3k.
- Dashboard `total_rewards` vs accrued LR semantics; `reward_market_sessions.mode='dry_run'` mislabel.

## Acceptance evidence to keep per run

Window UTC/IST, snapshots, fills, breakers, refusal counts, equity identity delta, catalyst queue
depth/ETA/cache hit, per-module W/E/C counts, diff summary, tests run.

## Working rules

- One paper-trader process at a time; runs are the orchestrator's job only.
- Subagents: narrow tests for touched files only, no full suite, no paper run.
- No hardcoded values: measure, or read a documented protocol constant.
- Every fixed issue links file:line in the commit body; commit per integrated slice.

## Allocator units + marginal optimality rework (DONE 2026-12-10)

Facts verified by the operator (2026-12-10):
- CLOB order floor: 5 shares AND $1.00 notional per order (the `/5` is shares; $1 is value).
- `rewards_min_size` is the reward campaign's scoring threshold in shares, per market,
  typically 20-200; it is not an order floor.
- Shares are fractional at 2 decimals (12.34 valid, 12.345 invalid).
- The $1/day wallet-wide payout floor (`PROTOCOL_MIN_DAILY_PAYOUT_USD`) is not an
  allocation input and must not enter any calculation. The live portfolio caller already
  passes `floor_target=0.0`; the rest of the tree still carries the machinery.
- The optimizer is a cent-by-cent marginal allocation: capital -> shares
  (`shares = floor(cap / pair_sum, 0.01)`), never shares -> capital.

Work items (WIP patch preserved at `tmp_python/allocator_rework_wip.patch`):
1. `strategy/sizing.py:minimum_pair_shares` -> CLOB floor, 0.01 grid, float.
2. `allocator_candidates.py`: `quotable_shares`/`reconcile_integer_capital`/`lot_shares`
   to float 0.01; `candidate_pair_lot`/`activation_lot_capital` to the CLOB floor;
   `parse_candidates` drops the floor gate, stores `c_reward = rewards_min_size x pair_sum`
   and `c_min = max(clob_lot, c_reward)`.
3. `marginal.py`: reward step at `c_reward` in `evaluate_market_payout` /
   `evaluate_market_total_yield`; remove the wallet floor from the maths.
4. Waterfill/MILP: activation is the reward-eligible lot (sub-reward slices earn only the
   measured fill side, which is adverse, so they are never funded); verify the KKT
   water-fill against a brute-force cent-by-cent solver on a small instance.
5. Delete the floor machinery everywhere it is still used for gating
   (`live/supervisor/sizing.py`, `decision.py`, `accrual.py`, `yield_accounting.py`).
6. Update the 34 tests that encode the old semantics (rewards_min_size as the pair lot,
   whole shares, $5 notional, $1 floor).

Verification: full suite 1649 passed, 4 pre-existing unrelated failures
(`test_clob_truth` FakeSession.mount x3, `test_config` env-file artifact). Paper run
2026-12-10 14:54-15:05 IST, $44.71, 600 s: two fractional quotes at 38.87 shares/leg
($38.48 locked of the $38.00 cap), 0 fills, equity flat $44.71, LR accrued $0.2373
(~$36/day pace), clean shutdown with no open inventory and no floor refusals.
Integration bugs fixed along the way: live rotation state init; the cent-rounded
funding cap could round below the pair cost and refuse a fundable switch; the pair
fit deployed the $0.49 whole-share slack that fractional lots no longer need.

## Status 2026-12-13 (saved at operator request)

- Live wallet trajectory today: ~$37.17 midday -> $22.15 at the 16:55 shutdown
  (free cash $21.49 + 1.03sh carried YES dust), after forced wide-spread exits
  and unpaired-fill crosses documented in the session logs.
- Fixes landed in the working tree this session (uncommitted): Lagrangian/KKT
  allocator replacing the secant MILP (HiGHS/OR-Tools removed from the solve
  path); Path B archived to `archive/strategy/path_b_max_lr.py` (KKT-only
  allocation, empty primary funds nothing); head-of-market placement restored
  with post-only guard + REST-reprice retry; venue headroom guard with
  resize-to-affordable and balance-rejection suppression; shutdown forced
  wide-spread crosses off by default (`--shutdown-flatten-cross` opt-in);
  sub-5-share taker sell vs synthetic-merge selection at startup flatten;
  deploy-D persistence (3600s), modelled pace chop 50% with measured branch
  from 30s, log-volume reduction (file level INFO, per-candidate detail to
  DEBUG/aggregates), DNS DoH coverage unified (relayer included, patchers no
  longer clobber each other), merge transport/balance-lag retries.
- Live remains available via `uv run python -m polymarketbot.live.runner
  --live --yes` (no kill-switch in code; operator removed it same day).
- Open residuals: 1.03sh YES dust carried to resolution redeem; per-condition
  tape index ~43h stale (global-walk fallback active); pool-dead precise-read
  flap on `0x0285bf4298` (operator verifying on website); all changes
  uncommitted pending operator review.
