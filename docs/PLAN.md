# PLAN — the three per-market statistics that decide whether to quote

Status as of 2026-12-11. Applies to every market in the reward census
(`data/derived/reward_market_measurements.json`, 5,985 rows today).

A market is quotable only if all three statistics exist for **that market**.
A pooled number is not a substitute; it is recorded as pooled and the market
carries that label in telemetry.

## 1. Closing date (resolution boundary)

`resolve_market_end(question, gamma_row)` returns `EndEstimate(ts, source,
confidence)`.

- Question date wins when usable; a venue date later than the question is the
  outer bound and is not used.
- Nomination/primary questions resolve before the venue's padded date. The
  measured class lag (`data/derived/resolution_lag.json`) is subtracted when the
  cohort has at least 20 resolved markets; otherwise the estimate is marked
  `gamma_end_date_unanchored` and the exit gate treats time-to-resolution as
  missing, so the market is refused rather than priced on an overstated τ.
- No estimate is ever fabricated. Missing means refused.

Current coverage (recomputed 2026-12-11): 5,985 markets, 0 with no date, 5,893
usable, 92 refused as unanchored, 13 past-dated rows to drop.

## 2. Exit cutoff — when the market becomes too volatile to hold

The exit kernel (Avellaneda–Stoikov / Glosten–Milgrom structure) compares, per
market:

- liquidity-reward yield per hour `R_LR`,
- adverse-selection cost at the current time-to-close,
- inventory-variance risk,

and exits at the stopping time where marginal adverse-selection loss crosses
marginal reward yield. Three payoff models:

| model | markets | inputs | status |
|---|---|---|---|
| A — diffusive underlying | crypto digitals | spot, strike, realized/implied vol, τ | mechanism done, crypto only |
| B — scheduled catalyst | earnings, macro, sports, politics | measured per-category variance/toxicity curve by `(τ bucket, P)` | calibration thin: 65 markets, 1 h bucket n≈0–1 |
| C — deadline/first-passage | "by date T" | price `P`, τ, implied hazard `λ = −ln(1−P)/τ` | done; needs the boundary from §1 |

Requirement: §2 must be fitted **for every reward market**, not a 65-market
sample. That means one row per market with its category, its measured
pre-event toxicity buckets, and the price scaling `4·P·(1−P)`. Markets whose
category has no measured cohort are refused, never given a category constant.

## 3. Fill probability and deskew cost at the current (quiet) period

Two separate measurements, multiplied into one expected 24 h non-volatile loss.

### 3a. Fill probability

- Source: **recorded real-time tape** (`data/tape/clob_events` and
  `clob_trades`), not an API request. The artifact is
  `data/derived/ctf_quote_fill_horizon.json`: 40 cells keyed by
  `(horizon, tick, required flow in shares)`, measured from 683,094 tape
  placements over 4 recorded hour partitions (the tape now holds 7: 2026-12-06
  20–23, 2026-12-07 04–05, 2026-12-09 18). Per-cell fills: 141–11,924; every
  cell's 95% CI is narrower than its estimate.
- Per market: `p_fill` at the cell matching its tick, its `rewards_min_size`
  (the flow our bid must be met with), and the quote's resting horizon.
- Sufficiency: coverage is 5,982/5,985 markets at the 225 s cell, and the
  sampling error is tight (141–11,924 fills per cell; CI narrower than the
  estimate). The limit is **regime coverage, not sample size**: 4 recorded hours
  across three days is one market regime, so the probability is not proven
  stable through news, weekends or volatility shifts. It is adequate for a
  tens-of-dollars probe; hundreds per market requires continuous multi-week
  recording and a per-market refit.

### What a 95% 24 h fill estimate requires (all 6,000 markets)

The 24 h fill count is a random variable. For a Poisson-like fill process at
rate `f` fills/day, observing `F` fills over `d` days gives a 95% half-width
`1.96/sqrt(F)` on the count:

| target half-width | fills observed | days at f=0.4/day | f=1/day | f=5/day |
|---|---:|---:|---:|---:|
| ±50% | 16 | 38 | 15 | 3 |
| ±30% | 43 | 107 | 43 | 9 |
| ±20% | 96 | 240 | 96 | 19 |
| ±10% | 385 | 960 | 385 | 77 |

The measured rate at the 5-share floor is ~0.4 fills/day, so a per-market ±20%
claim needs ~240 days of that market's tape. Fills cluster (one event produces
many), so the effective sample is smaller. **Per-market counting cannot deliver
the claim; a pooled intensity model is required**, with per-market covariates
and random effects, producing a prediction interval per market.

Backfill result (2026-12-11), 5,973 markets: **2.31 M trade prints** stored,
median observed span **26.7 days** (p10 1.5, p90 195.8, max 510.5); markets with
≥7 d: 4,398, ≥14 d: 3,685, ≥30 d: 2,844, ≥60 d: 2,199, ≥90 d: 1,521. Prices are
stored at 300 s for the requested 7-day window (median 2,014 points/token);
62 markets had no print in the window.

The venue's `/v2/trades` ignores the requested `start`/`end` and returns deeper
history; the stored metadata records the observed span, and every estimator
slices by timestamp. That is why per-market trade-based intensity is feasible
for thousands of markets now, while book-dependent fill modelling is not (book
depth only starts with the continuous recorder).

Required data layers, per market:

| layer | determines | granularity | backfillable |
|---|---|---|---|
| trade prints, both tokens | arrival intensity, print-size distribution, side | every print, ≥14–30 days | yes — Data API `/v2/trades` |
| price series, both tokens | regime, variance, toxicity windows | 300 s, ≥14–30 days | yes — `/v2/prices-history` |
| book: best bid/ask, touch depth, in-band depth | whether a print fills us; queue position; competing score | every book change, continuous | **no — live only** |
| our order lifecycle | validates P(fill \| print) and queue assumptions | per order/fill | paper L3 replay or live |

Shares, not just counts, need the fill-size variance:
`Var(shares) = E[N]Var(S) + E[S]^2 Var(N)`. YES and NO are anti-correlated; the
joint (paired) behaviour must be modelled, not two independent counts.

Consequence for the 6,000: trades and prices are backfilled for the whole
census; book depth covers only what the venue lets one recorder subscribe to.
Measured ceiling on one host/IP: **30 shards × 200 tokens = 6,000 tokens
(3,000 markets) is stable** (30/30 connected, ~30k book events/min, 0 dropped);
40 shards × 200 (8,000 tokens) and 60 shards × 200 (12,000 tokens) are rejected
with WS close 1008 "invalid subscription payload", as is 30 × 250. The full
census needs 12,000 tokens, so it requires a second recorder process on another
IP/host whose tape is merged, or those markets stay trades/prices-only and
model-extrapolated, labelled as such.
 `tools/backfill_history.py` pulls the trade/price
layers per market, resumable, one durable file per market.

### 3b. Deskew cost — every pathway, per market

After a one-sided fill the inventory can be restored to neutral by several
different actions. All of them are priced, per market, in cents per share:

| pathway | what it is | cost per share |
|---|---|---|
| `maker_pair` | rest a limit bid on the opposite leg and/or a limit ask on the held leg; wait for the pair | measured adverse drift over the holding horizon + half-spread paid on the completing leg − maker rebate |
| `taker_pair` | sell the held leg at its bid and/or buy the opposite leg at its ask, immediately | `(mid_held − bid_held) + (ask_opp − mid_opp) + fee_bps/1e4·notional` |
| `merge` | both legs held at equal size, merge the complete set | measured gas per merge ÷ merge shares (≈ $0.0014 / batch) |
| `hold_to_resolution` | no completion; carry the leg to settlement | measured markout to resolution, bounded by `P` and τ |

The **mix** is not assumed. `w[i][p]` is the measured fraction of filled-quote
events in market `i` that were resolved by pathway `p`, from the deskew replay
over the tape. When a market has fewer than the minimum matched round trips, the
row is labelled pooled and carries the measured cohort's mixture; it is never
given a hand-set percentage.

### 3c. The 24 h expected non-volatile loss (the number compared to rewards)

For market `i`:

```
N_i = p_fill_i(225 s) · (86 400 / 225) · Q_i          # expected fills in 24 h
s_i = min(quote_size_i, mean_print_size_i)            # shares per fill
L_i = Σ_{p ∈ P} w[i][p] · c[i][p]                     # expected deskew loss / share
P   = { maker_pair, taker_pair, merge, hold_to_resolution }

E[nonvol_loss_24h]_i = N_i · s_i · L_i                # USD / day
E[lr_24h]_i          = daily_pool_i · share_i         # USD / day
```

`Q_i` is the measured queue-position fill multiplier. `share_i` is the venue's
quadratic-score share on our in-band depth. The market is kept only when
`E[lr_24h]_i > E[nonvol_loss_24h]_i`; the portfolio optimizer then allocates on
marginal net yield across all markets, not on this binary gate.

No term in §3 is allowed to fall back to a constant. A missing pathway cost or a
missing mix refuses the market and logs which term was missing.

## Pooled fill-intensity model (built 2026-12-11)

`strategy/reward/intensity_model.py` + `tools/fit_intensity_model.py`, artifact
`data/derived/market_fill_intensity.json` (one row per census market).

Target: a **fillable print** is a print of size ≥ `max(5, rewards_min_size)`,
on the side that would hit a touch quote (SELL at or below the day's median
price for a bid, BUY at or above it for an ask). This is the queue-free upper
bound for a quote resting at the touch all day; the measured queue multiplier
refines it later.

Model: empirical-Bayes negative binomial.

    lambda_i ~ Gamma(alpha, alpha/mu_i)
    F_i | lambda_i ~ Poisson(lambda_i * d_i)
    log(mu_i) = x_i . beta,   x = print rate, mean size, tick, days-left,
                              4P(1-P), price vol, category dummies

Fitted by marginal NB likelihood (alpha = 3.36); the posterior is
`Gamma(alpha + F_i, alpha/mu_i + d_i)`. Daily burstiness exceeds the fitted
shape (Pearson phi = 5.18: many zero days, event spikes), so the 95 % interval
is the **measured pooled one-day ratio** `F_day/mu` (q025 = 0, q975 = 7.17),
applied to the posterior mean. Per side, the measured bid/ask share of fillable
prints splits the total.

Validation (2026-12-11, 5,973 markets, 202,737 market-days):

| test | n | 95 % coverage | mean predicted | mean observed |
|---|---:|---:|---:|---:|
| prior only, held-out markets, total over exposure | 1,126 | 1.000 | 89.8 | 85.3 |
| temporal, last day held out | 664 | **0.953** | 1.70 | 1.49 |
| temporal, 30 % tail aggregate (22 d median) | 664 | 0.586 | — | — |

The 24 h interval is calibrated; a multi-day aggregate is **not** (bursts
cluster beyond a one-day ratio), so the artifact's claim is one day only.
Median model rate 1.01 fillable prints/day (median 49 shares/day); the
fill-table reference (queue-adjusted, required flow) is 0.30 prints/day, so the
model sits at 3.4× its median - the expected gap between a queue-free upper
bound and a queue-aware probability, not a contradiction.

## 24 h fill loss from the print tape (built 2026-12-11)

`tools/markout_from_prints.py` replays the 30-day print backfill (2,311,911
prints, 5,973 files): a bid rests at the day's median print price; a SELL print
at or below it with size >= max(5, rewards_min_size) fills (queue-free upper
bound); the position is marked at the first print at/after the holding horizon;
loss per share is quote - mark. Horizon cells 1-24 h are merged additively into
`ctf_maker_markout.json` (`basis = "print_replay"`), so the sizing can price any
hold the live book tape cannot measure.

Measured (2026-12-11): 207,298 fills; per-fill mean loss 1.7-2.6 c/share and
CVaR95 75.5-91.3 c/share at 1-24 h (the tail is bids on outcomes that go to 0).
Per-market artifact `market_fill_loss_24h.json`: 4,611 markets with fills/day,
expected loss/day and its p10/p50/p90 across days.

Validation is honest and limited: last-day holdout MAE $0.57/market-day; the
0-3x interval covers only 31 % because a market's daily fill count is bursty
(p50 ratio 0.0 - most days have no fills). The pooled per-fill cell is the input
the sizing uses; the per-market daily loss needs a compound (zero-inflated)
interval before it can be quoted as a 95 % daily bound.

## No static artifacts power live trading

Standing rule, recorded in AGENTS.md: every file the live trader reads is a
measurement with a freshness budget, refreshed continuously by
`polymarketbot.tools.measurement_daemon` (one bounded subprocess at a time, one
CPU). A loader that finds its artifact older than the budget treats it as
absent and the market is refused.

| artifact | consumer | refresh | max age |
|---|---|---|---:|
| `market_fill_intensity.json` | pricer fill cap | 30 min | 2 h |
| `deskew_pathways.json` | de-skew loss `L` | 1 h | 2 h |
| `ctf_quote_fill_horizon.json` | `p_fill` | 6 h (merge) | 7 d |
| `ctf_maker_markout.json` | inventory variance | 6 h (book + print replay) | 7 d |
| `exit_calibration.json` | volatility cutoff | daily census | 7 d |
| `risk_calibration.json` | quote gate | 6 h (refresh tool) | 12 h |

The fill-table/markout merge job backs up both JSON artifacts before rewriting
them; if a run measures no cells (sparse tape) the daemon restores the backup
and marks the job failed instead of shipping an empty table. The 7-day budget
reflects that the tape can be too sparse to re-measure quickly.

## Deliverables

- `data/derived/per_market_deskew_cost.json`: per-market `c[i][p]`, `w[i][p]`,
  `N_i`, `s_i`, `E[nonvol_loss_24h]`, `E[lr_24h]`, and a `basis` field stating
  measured vs pooled.
- `data/derived/exit_calibration.json`: refitted for the full reward universe,
  per category with `n`, per τ bucket.
- The scanner reads both artifacts; a market with an incomplete row is refused
  with the missing term named in the log.

## Codebase rules (cleanup program)

- No Python file above 1,000 lines; target under 600. A file that exceeds it is
  split by capability, not by convenience.
- One capability per module: pricing, measurement, persistence, and I/O do not
  share a file.
- Import and reuse instead of copying a block; a duplicated formula is a bug.
- Behaviour is preserved during a split: the public entry point (`python -m ...`
  or the imported symbol) keeps its name; the split is verified by import
  compilation and the file's own smoke path, not by the full test suite.
- Order: leaf tools first, then packages, then the live runtime modules listed
  in `11-12-2026_todo.md`.
