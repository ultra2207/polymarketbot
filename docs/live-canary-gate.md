# Live canary gate — 2026-11-13

Audited by three independent agents plus a live dry-run. This is the gate for a
**mechanics canary of RewardHarvester**, the surviving strategy. The crypto
reward pool measured in `docs/binance-findings.md` is ~$50/day. Dependencies are
intentionally unpinned and auto-update; this gate does not freeze them.

## Fixed in this pass

| Finding | Fix | Evidence |
|---|---|---|
| Paper booked the same venue trade twice (global tape + `?condition=` tape) | `paper/engine.py:_unique_prints`, one row per token/timestamp/price/size/side before fills, micro and deskew | regression `test_the_same_trade_from_both_tape_reads_books_one_fill` |
| Crypto up/down legs are `Up`/`Down`, resolver only knew YES/NO | `live/runner_market.py` maps UP→YES, DOWN→NO; swapped token overrides refused | `test_live_runner_gating.py` |
| Live fees priced as zero because CLOB does not publish the curve | live startup pulls Gamma `feeSchedule/feeType/feesEnabled`; refuses a fee-declaring market without a schedule | fee tests `rate=.07/exp=1/rebate=.2` |
| Neg-risk live runs admitted only the relayer path | neg-risk pair merges route to `NegRiskAdapter.mergePositions` (`0xb10c5c17`) for an EOA or the relayer's CTF collateral adapter; market selection and switching accept either settlement path | `tests/test_settlement_routing.py` |
| `POLY_SECRET` documented but ignored | corrected docs and accepts `POLY_SECRET` as an alias | `strategy/venue/clob/auth.py` |
| API key prefix persisted / config dumps revealed suffixes | SHA-256 identifier; `to_dict` defaults to full masking | `recorder.py`, `config.py` |
| Engine could quote before startup preflight | `trading_enabled=False` at construction; enabled only after WS seed | `live/engine/trading.py`, dry-run shows `HALTED → ENABLED` |
| Run artifacts world-readable | `UMask=0077` in deploy unit | `deploy/polymarketbot.service` |

Verification: `218 passed` across live gating, fees, clients, quote lifecycle,
session recorder, config, paper engine/risk. Changed modules compile.

## Dry-run result

`--dry-run --duration 60 --spread-offset 0.5 --initial-cash 100`:

- Preflight ran and correctly reported credentials unconfigured.
- Auto-selected a **neg-risk** reward market, simulated two-sided quotes,
  cancelled both at shutdown, exit 0. That market is admissible in a live run:
  its pair merges route to `NegRiskAdapter.mergePositions(questionId,amount)`
  (`0xb10c5c17`) from an EOA, subject to the $1 merge gate below.
- This proves the mechanics, not the crypto path: dry-run intentionally does not
  query Gamma and prices fees at zero. The crypto fee path is covered by unit
  tests against a real Gamma row.

## GO / NO-GO

| Gate | Status |
|---|---|
| Code compiles, targeted tests | **GO** |
| Fail-closed preflight / live gate / shutdown cancel | **GO** |
| Crypto Up/Down resolution + fee curve + tick/min-size | **GO** (unit-tested; no live credential used) |
| Strategy | **RewardHarvester** — the surviving strategy; this canary exercises its live mechanics |
| Credentials | **BLOCKED** — `.env` has no API key/secret/passphrase/signing key/relayer/wallet |
| Funding | **BLOCKED** — no pUSD collateral or allowances visible to this host |
| Market id | **BLOCKED** — crypto canary needs `--condition-id` + both token ids; auto-select is a rewards-market chooser |
| Oracle status | **Residual** — CLOB payload cannot distinguish resolved-but-not-closed crypto markets |
| Neg-risk pair merge | **BLOCKED** — a $1 neg-risk pair merge with `status == 1` and a matching collateral `Transfer` has not been run on a funded wallet |

## Neg-risk settlement gate ($1 pair merge)

A neg-risk market is admissible in a live run without the relayer when the EOA
settlement path is live. Before quoting one with real size:

1. Position holder sets `CTF.setApprovalForAll(NEGRISK_ADAPTER, true)` (gas only).
2. Hold exactly $1 of YES+NO on one neg-risk question.
3. `settlement.verify_route(SettlementRoute.NEGRISK_MERGE, condition_id, holder,
   chain, meta=...)` must return `True`; it checks the adapter approval and the
   CTF `balanceOf` of both CLOB outcome tokens.
4. Merge one complete set and require receipt `status == 1`.
5. Confirm the collateral `Transfer` in the receipt with
   `settlement.decode_erc20_transfer_total(receipt, collateral, recipient)`; a
   zero match fails the gate.

Only after steps 1–5 pass may the quoting canary below run on a neg-risk market.
On a non-neg-risk market the same receipt check applies to the plain CTF merge.

## Canary command once the three blockers clear

Use a crypto up/down market, 5 shares/leg, explicit market id. A neg-risk market
is allowed only after the $1 pair-merge gate above has passed:

```bash
uv run python -m polymarketbot.live.runner \
  --live --yes \
  --condition-id <crypto-condition-id> \
  --token-yes <up-token-id> --token-no <down-token-id> \
  --quote-size 5 \
  --max-budget 25 \
  --spread-offset 0.5 \
  --duration 900 \
  --db-path data/real_money_trading.db \
  --ledger-path data/real_money_ledger.json
```

Watch: preflight must be `READY`; WebSocket must enable trading; both legs must
place; shutdown must confirm cancels with exit 0. If preflight refuses, do not
override it. Do not use `--budget-pct 1.0` for the first canary.
