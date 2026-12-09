# Pre-deposit checklist

Run in order. Nothing here places an order until step 4.

| # | Action | How you know it passed |
|---|---|---|
| 1 | Create a Polymarket account wallet and its CLOB API creds. Set `POLY_API_KEY`, `POLY_API_SECRET`, `POLY_PASSPHRASE`, `PRIVATE_KEY` (the signer key; aliases: `POLYMARKET_SECRET`, `POLY_PRIVATE_KEY`), `POLYMARKET_WALLET_ADDRESS`, `POLY_SIGNATURE_TYPE=3`, and the Relayer API key (`POLYMARKET_RELAYER_API_KEY`, `POLYMARKET_RELAYER_API_KEY_ADDRESS`) | — |
| 2 | **Fund nothing yet.** Run `--live --yes` on the unfunded wallet | It must abort at preflight with a summary naming missing credentials / $0 pUSD / UNAPPROVED allowances. It refuses **before** quoting and does not downgrade to dry-run. Do this *before* depositing — once funded the same command trades. |
| 3 | Deposit **USDT from the exchange into Polymarket**; Polymarket swaps it to pUSD in the account wallet. No separate Polygon wallet or POL is needed; the relayer submits approvals/settlement gaslessly | Re-run step 2; `PreflightReport.summary()` all green (POL is reported as sponsored, not required) |
| 3b | Run the 30-minute paper trading run on the same tree | `uv run python -m polymarketbot.paper.main --capital 3000 --duration 1800 --interval 10 --fresh --db data/paper_engine.db` returns; the dashboard quoted both legs and the fill tape recorded activity |
| 4 | Run the canary, 1 hour, on an explicitly chosen rewards market | Command below |

```bash
uv run python -m polymarketbot.live.runner --live --yes \
  --condition-id <non-neg-risk-condition-id> \
  --token-yes <yes-token-id> --token-no <no-token-id> \
  --min-size 20 --quote-size 20 --daily-reward 0 \
  --max-budget 40 --duration 3600 --record-live-data
```

## The order-size rule (equal shares, not equal dollars)

There are **two separate minimums**:

- **Venue:** `orderMinSize` is a **$5 USDC notional per order** (each leg is its own
  order). A 5-share quote is sub-minimum on any leg priced below $1.00.
- **Rewards campaign:** `rewards_min_size` is a **share count per side** (20 shares on
  ~72% of markets, 50/200 on others). `--min-size` is this campaign count, not the $5
  notional. The old `--min-size 5` command was below the campaign minimum and earned
  `$0` rewards.

The runner sizes both legs at one share count — the count that clears the campaign
minimum and the notional on the cheap leg:

```
q = max(rewards_min_size, ceil(orderMinSize / (cheap_leg_price - one tick)))
pair cost = q * (p_yes + p_no)          # <= q, since a binary pair is <= $1
```

Both legs quote at `q`. **Never size by equal dollars.** At 0.80/0.20, $5 on each
side is 6.25 YES + 25 NO: an 18.75-share directional residual, and the YES side is
below the 20-share campaign minimum. Equal shares at `q=25` is 25 YES ($20) + 25 NO
($5) = a $25 matched pair; the expensive leg carries more dollars because it owns the
same number of shares, and the pair redeems at $25. The venue's $5 floor is already
met on the cheap leg by construction.

If one matched pair costs more than the sizing cap (`--max-budget`, or
`--budget-pct` of the wallet), startup **aborts** with the exact dollar amount needed
instead of quoting one leg against a different share count. At `q=20` on a
0.50/0.50 market the pair is about $20, so `--max-budget 40` leaves headroom for a
reprice and the 5% cash reserve.

## Crypto up/down canary (5m / 15m markets)

Measured from the real Gamma rows cached under
`data/derived/crypto_updown_study/slug_cache/` (e.g. `btc-updown-15m-1794337200.json`):

- **Legs are labelled `Up` / `Down`, not YES / NO.** The runner maps `Up` onto its
  YES leg and `Down` onto its NO leg from the venue's own label, so
  `--condition-id` alone resolves; a `--token-yes` naming the Down token is refused
  (`does not match the CLOB YES token`). The label is only the leg name — the quote is
  still one bid on each leg at one share count.
- **The fee curve is real:** `feeSchedule {rate 0.07, exponent 1, takerOnly true,
  rebateRate 0.2}`, `feeType crypto_fees_v2`, `feesEnabled true`. It is published by
  Gamma only — the CLOB rewards payload and `GET /markets/{id}` carry `fee_rate_bps`
  but not the curve. A live run reads it from Gamma at startup and refuses (exit 1)
  when Gamma cannot supply it, rather than booking an invented zero. Startup logs
  `Fee schedule: rate=0.07 ... source=gamma`.
- **$5 USDC venue minimum, 0.01 tick** (`orderMinSize`, `orderPriceMinTickSize`).
- **50 shares per leg** (`rewardsMinSize 50`, `rewardsMaxSpread 4.5c`). At 0.50/0.50
  one matched pair is ~$50, so `--max-budget` must be at least that plus reprice
  headroom.
- **Expiry is minutes away.** A 15m market closes while the canary runs: the 60 s
  market-lifecycle check halts quoting and cancels every quote, then redeems once the
  oracle resolves. Size `--duration` to the market (e.g. `--duration 900`), not 3600.
- **`--spread-offset` is required, not optional.** A 5m/15m market is created minutes
  before it trades, so it has no recorded tape regime; `measure_spread_inputs`
  (`live/supervisor/sizing.py`) then refuses and startup aborts (exit 1) rather than
  quote at an invented distance. Pass the last measured solve (0.5c at the touch).
- **No campaign pool is published** for these markets (`rewardsMinSize`/`rewardsMaxSpread`
  are published, a daily rate is not): the canary earns maker rebates and measures
  mechanics, not yield.

```bash
uv run python -m polymarketbot.live.runner --live --yes \
  --condition-id <crypto-5m-or-15m-condition-id> \
  --spread-offset 0.5 --max-budget 60 --quote-size 50 \
  --duration 900 --record-live-data
```

`--min-size` / `--max-spread` / `--daily-reward` are read from the payload (or Gamma
when the payload omits them); pass them explicitly only to override.

## What step 2 checks

`RealMoneyTradingEngine.preflight_check()` (`live/engine/preflight.py`) reports, in one
summary: CLOB credential presence, optional Polygon RPC reachability, CLOB free
collateral (pUSD), sponsored settlement gas, and CTF exchange allowance state.
`run_startup_check` (`live/supervisor/startup.py`) returns exit code 1 when
`ready_for_live` is false and never downgrades to dry-run. For a Deposit Wallet,
RPC/POL are diagnostics only; settlement is submitted through the relayer.

## Capture during the canary

1. `cancel_rtt_ms` p50/p95 from the tape's `latency` table.
2. Cancels that lost the race to a fill (`quote_cancelled` after a fill on the same order id).
3. `micro_risk_decision` rows in the tape's `risk_events` table: `action`, `queue_ahead`,
   `queue_ahead_at_entry`, `ofi_10_events` vs `ofi_threshold`, `drift_cents` vs
   `drift_threshold_cents`, `queue_cost_usd` vs `pull_cost_usd`, `measured`.
4. Preflight values at start: USDC, POL, allowances.

Query:

```python
import glob, pandas as pd
rows = pd.concat(pd.read_parquet(p) for p in glob.glob("data/live_tape/*/risk_events/*.parquet"))
rows[rows.kind == "micro_risk_decision"].sort_values("recv_ts_ns")
```

## Limits to carry into the run

- **The paper trader is dual-sided.** `python -m polymarketbot.paper.main` rests one
  bid on each outcome leg at the same share count, prices the pair's venue `Q_min`
  once, and replays tape fills on both legs. The service default runs it.

- **Startup refuses live without a current fitted microstructure calibration.** If
  `data/derived/risk_calibration.json` is absent, or its measured window is older
  than twice its own span, the engine reports
  `micro_gate_active=False` and the runner aborts (exit 1) rather than trading with
  the toxic-flow/queue veto silently off. See `docs/real-money-blockers-2026-11-12.md` (B2).

- **Below 20 shares earns $0 rewards.** The campaign minimum is 20 shares; the canary
  buys mechanics (place, rest, cancel, fill, detect), not income. A `$40` income attempt
  must quote **at least 20 shares per leg** (the 2026-11-12 scan found one non-neg-risk
  market affordable at 38 shares/leg with a modelled payout clearing `$1/day`; see the
  addendum in `docs/minimum-live-capital.md`). The robust measured bankroll for the
  median head pool is still `$358`.
- **Neg-risk markets need the relayer path.** A Deposit Wallet (`POLY_SIGNATURE_TYPE=3`)
  settles neg-risk pairs through `NegRiskCtfCollateralAdapter`; the direct EOA path
  still has no NegRiskAdapter route. Keep the canary simple and use a standard market.
- **Auto-select at a small cap may find nothing.** At a $10–$20 cap the screen can reject
  all 250 head pools (capital, mid, expiry) and fall back to a pool-less market. Choose
  the market explicitly for the canary.
- **The fee schedule is read at startup.** `startup.py` loads the market's own
  `FeeSchedule` (`source=` in the log) and passes it to the engine; a market with no
  fees logs `source=zero`.
- **The spread offset must be measured or stated.** A market with no qualifying prints
  in the 24 h tape window has no measured optimum; pass `--spread-offset` explicitly
  (the last measured solve was 0.50c at the touch).
- **Reported `realized_pnl` is indicative.** Cash is reconciled from the venue every
  15 s; accumulated PnL is not exact. Use the venue balance for the money answer.

## Already verified in code (no action needed)

- Targeted paper/reward suite **87 tests passed** after the dual-sided paper
  change; `ruff check` is clean on the touched files. The full suite has **not**
  been rerun after this change — run it before depositing.
- Notional sizing rule covered by `tests/test_notional_quote_sizing.py`; exercised in a
  live-path dry-run: configured 5 shares were raised to the notional-clearing count and
  the previously rejected leg was accepted.
- Unified risk engine wired end to end, including the feed wiring and the placement-gate
  veto (`tests/test_risk_micro_gate.py`).
- Pooled calibration artifacts: every partial's sufficient statistics reconcile
  (`unreconciled: {}`), loaders build the risk gate, queue model, deskew and reserve.
- Clock offset vs CLOB `/time`: −0.159 s mean, 0.592 s max; RTT p50 ~191 ms.
