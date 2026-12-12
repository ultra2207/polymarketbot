# Capital curve ladder (measured)

Reference table for the allocator's capital allocation over the measured reward
universe (`data/derived/reward_market_measurements.json`). Each row solves
the former allocator solve at that budget over the full parsed candidate set.

- `net/day` = summed expected total yield of the funded slices (reward minus
  expected fill loss).
- `ROI/month` and `ROI/year` are on **allocated** capital, not the budget.
- The $1M row idles $769k: the sum of every viable activation lot is $231k,
  and past the first lot the marginal reward (tending to 0) is below the fill
  loss, so no second lot is positive-EV.

| budget | funded | allocated | net/day | net/month | net/year | ROI/month | ROI/year |
|---|---|---|---|---|---|---|---|
| $40 | 2 | $39.82 | $78.60 | $2,358 | $28,296 | 5,895% | 70,741% |
| $100 | 5 | $99.25 | $201.19 | $6,036 | $72,428 | 6,036% | 72,428% |
| $445 | 20 | $427.10 | $519.35 | $15,580 | $186,966 | 3,501% | 42,015% |
| $488 | 23 | $486.51 | $568.11 | $17,043 | $204,521 | 3,493% | 41,910% |
| $1,000 | 48 | $998.46 | $867.94 | $26,038 | $312,460 | 2,604% | 31,246% |
| $1,500 | 67 | $1,481.23 | $1,129.07 | $33,872 | $406,467 | 2,258% | 27,098% |
| $2,000 | 89 | $1,997.15 | $1,325.66 | $39,770 | $477,239 | 1,988% | 23,862% |
| $2,500 | 107 | $2,498.78 | $1,526.91 | $45,807 | $549,689 | 1,832% | 21,988% |
| $3,000 | 129 | $2,994.58 | $1,713.32 | $51,399 | $616,794 | 1,713% | 20,560% |
| $4,000 | 177 | $3,985.43 | $2,138.89 | $64,167 | $770,000 | 1,604% | 19,250% |
| $5,000 | 219 | $4,986.75 | $2,482.45 | $74,474 | $893,683 | 1,489% | 17,874% |
| $7,500 | 304 | $7,491.77 | $2,951.25 | $88,538 | $1,062,452 | 1,181% | 14,166% |
| $10,000 | 404 | $10,000.01 | $3,372.99 | $101,190 | $1,214,275 | 1,012% | 12,143% |
| $12,500 | 488 | $12,500.02 | $3,635.28 | $109,058 | $1,308,700 | 872% | 10,470% |
| $15,000 | 571 | $14,998.65 | $3,917.15 | $117,515 | $1,410,175 | 783% | 9,401% |
| $20,000 | 765 | $19,999.57 | $4,359.78 | $130,793 | $1,569,521 | 654% | 7,848% |
| $25,000 | 960 | $25,000.02 | $4,675.26 | $140,258 | $1,683,093 | 561% | 6,732% |
| $30,000 | 1,112 | $30,000.04 | $4,939.57 | $148,187 | $1,778,246 | 494% | 5,927% |
| $35,000 | 1,272 | $35,000.06 | $5,153.22 | $154,597 | $1,855,158 | 442% | 5,300% |
| $40,000 | 1,436 | $40,000.11 | $5,362.27 | $160,868 | $1,930,418 | 402% | 4,826% |
| $50,000 | 1,757 | $50,000.16 | $5,643.06 | $169,292 | $2,031,501 | 339% | 4,063% |
| $100,000 | 3,303 | $100,000.16 | $6,612.48 | $198,374 | $2,380,492 | 198% | 2,380% |
| $1,000,000 | 5,602 | $231,018.76 | $7,467.59 | $224,028 | $2,688,331 | 22.4% | 269% |

## Steady-state scan policy

`dynamic_scan_size(capital)` reads this curve and returns
`ceil(funded * 1.1 + 100)` — the funded count at the current capital plus an
11% churn margin and a 100-market discovery buffer. `dynamic_scan_interval`
scales the re-scan cadence in 60 s steps with the scan size so the pass
completes inside its own interval.
