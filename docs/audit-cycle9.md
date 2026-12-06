# Audit cycle 9 — RewardHarvester zero-fill window takeover

Window: `2026-11-13 15:11:00 → 15:41:20 IST`, DB `data/paper_engine.db`,
`--fresh`, $3,000 capital. The assigned auditor stalled at 12m34s and was
killed; this cycle was finished by the orchestrator.

## Measured window

| Item | Evidence |
|---|---|
| Fills | 0; cash $3,000.00, positions $0.00 in all 300 snapshots |
| Resting quotes | 93 at the end; 22 landed 10s after the first plan |
| Price-jump trips | 3,719 trips across 2,005 tokens (324 distinct seconds) |
| Rule refusals | 4,031 `reward quote refused/suppressed` warnings |
| Landing discards | 51, all `Market in volatility cooldown` |
| Prior fill window | 14:05–14:35 had the same jump regime (3,350 trips, 1,878 tokens) and 3 fills |

The auditor's premise that the first plan "only attempted landing at 15:12:05
(42s)" is false: `engine.log` shows `resting=22` at 15:11:33, ten seconds after
the 15:11:23 plan. The 15:12:05 discards belong to the next plan, submitted at
15:11:45/55 and landed after cooldowns began. `ActionBook` uses a monotonic
clock and `lands = submitted + measured RTT`; no 42s flight exists.

## Root cause of the churn (fixed)

In `src/polymarketbot/paper/pillars/reward_runner.py`, the placement loop
validated only the **planner's replacement**. When the gate refused that
replacement (over-allocated size, or a clamped size below the venue minimum),
the code cancelled the **already-resting** quote anyway:

```python
if not allowed:
    if current is not None and not gone:
        current.cancel_at = now          # cancels a valid resting order
        engine.actions.submit("reward_cancel", ...)
```

The same cancellation existed in the `shares < quote.min_size` branch. The next
tick re-planned, the quote re-landed, and its FIFO position was reset again.
The 4,031 warnings are that cycle: the window kept cancelling orders it had
already approved, so no quote accumulated the queue time needed to fill.

## Fix

`run_reward` now asks the same `paper_risk.quote_denial` gate about the
**current** quote before cancelling it. A refused/suppressed replacement keeps
the existing order when its own price and size still pass the gate; only a gate
that also refuses the current order cancels it. This preserves the existing
order's queue priority and stops the reject/cancel/requote loop.

Regression test: `tests/test_paper_risk.py::test_a_refused_replacement_keeps_the_valid_resting_quote`.
It reserves $98 of a $100 bankroll, plans a $0.48 × 500-share replacement that
the gate clamps below the venue minimum, and asserts the valid $0.10 × 5-share
resting quote is not cancelled. Before the fix that quote received
`cancel_at`; after it remains resting.

Targeted result: `38 passed` for `test_paper_risk.py`, `test_paper_engine.py`,
`test_paper_sizing.py`; changed modules compile.

Bounded 60s smoke (`--fresh --db data/paper_smoke.db`): the engine started,
landed the first plan, and reserved capital settled at `$2,817.45` of `$3,000`
by the final ticks. No runtime exception from the new gate; the window was too
short to expect a fill.

## Restart window (post-fix)

Window `2026-11-13 16:11:23 → 16:41:34 IST` = `10:41:23 → 11:11:34 UTC`,
canonical command, `--fresh --db data/paper_engine.db`.

| Item | Result |
|---|---|
| Starting / ending equity | `$3,000.00 → $2,990.81` (cash `$2,879.44`, positions `$111.37`) |
| Maker fills | 4 (`16:22:11`, `16:28:56`, `16:35:11`, `16:40:52`) |
| De-skew takers / CTF merges | 9 / 1 |
| Final resting | 94 quotes, `$1,825.63` reserved |
| Errors | no Python exceptions; repeated `/books` connection resets and lagging per-condition tape indexes |

The four maker fills are the first in the 30-minute window and close the
zero-fill regression. Equity is below start by `$9.19` on mark-to-mid, taker
fees and the `$0.0019` merge gas, not on an unfinalised position.

## Residual, not changed

- The 2,005-token jump regime is measured market movement on the same shared
  `RiskConfig` thresholds, not a paper-specific state bug: the earlier
  14:05–14:35 window had 3,350 trips and still filled 3 times. Changing the
  threshold to manufacture fills would be a strategy change, not a bug fix.
- Per-condition tape indexes lag (some by hours); the global tape walk
  supplements them. That is a measured data limitation, not a zero-fill proof.
- `_book_window` can return duplicate token ids when the rewarded slice wraps;
  `BookFeed.books` de-duplicates the request, so this costs no network calls.

## Post-fix auditor

Auditor `PostFixRewardAudit` (11m) audited only the restart window. Equity
bridge is exact: cash movement `-$120.559`, residual-lot basis `+$111.253`,
realized `-$9.306`, mark-to-mid `+$0.116`, total `-$9.190`. Realized split:
8198 sales `-$4.812`, 5158 round trip `-$0.388`, synthetic merge `-$5.799`,
maker rebates `+$1.693`.

Fixed:

1. **Refused maker fill was dropped.** `reward_runner.py` advanced
   `booked_fill`/`accumulated` before `ledger.buy`; a cash refusal consumed the
   queue shares permanently. Counters now advance only after the ledger accepts,
   so the next pass retries the same consumption. Test:
   `test_a_ledger_refused_maker_fill_is_retried_not_dropped`.
2. **In-flight `deskew_taker` BUY was unreserved.** `paper/risk.py` tested only
   `action.kind == "taker"`, while deskew submits `"deskew_taker"`; two
   conditions could spend the same cash. Both names now reserve.
   Test: `test_in_flight_deskew_taker_buy_reserves_free_cash`.
3. **Deskew sized against a dishonest reserve.** The optimizer used
   `engine._reserved`, which excludes cancelling quotes; it now uses
   `paper_risk.reserved_cash`, which counts cancelling and pending orders like
   `taker_refusal`.
4. **`--fresh` semantics documented.** It starts a new ledger from `--capital`;
   the journal is append-only, so window readers must filter by `ts`/rowid.

Verified non-bugs: four rebate credits, no double credit; 9 taker submissions
vs 8 landings (one 8198 cross refused with no bid at the 0.13 limit); 126.54
residual shares is a real open lot below the optimizer's active threshold; merge
route was a deliberate flattening loss under toxic flow; 94 resting with
`$1,825.63` reserved is not over-committed.

Integrated tests: `123 passed` for `test_paper_risk.py`,
`test_paper_engine.py`, `test_paper_deskew.py`, `test_deskew.py`,
`test_paper_pillars.py`, `test_paper_core.py`; changed modules compile.
