# Plan: pricing, hedging and risk of SPX options

Written on 17 December 2026. The twelve monthly files of 2017 are available locally for the initial audit.

## 1. Research question

Does a stochastic volatility model (Heston) reduce out-of-sample pricing and hedging error compared with Black-Scholes, once transaction costs are paid?

A well-supported "no" is a valid result. Known work points that way for hedging (Bakshi, Cao and Chen, 1997); to be reread before starting.

## 2. What has been checked

| Item | Status |
|---|---|
| MSVC 19.44, Windows SDK, CMake 4.4.4, Ninja 1.13.2 | Installed |
| Python 3.12, uv, DuckDB command line, Docker, Git | Installed |
| MiKTeX (LaTeX report) | Installed |
| SPX on OptionsDX, 2010 to 2023, monthly CSV files | Confirmed |
| Price of the daily frequency | $0 shown for every year from 2015 to 2023 |
| Bid, ask, implied volatility, Greeks, volume | Announced by the vendor |
| Open interest | Not listed in the field dictionary |
| SPX / SPXW distinction, AM / PM settlement | No root or settlement field in the files; third-Friday expiries, where both can exist, are excluded by the screen |
| Exact time of the daily snapshot | Not documented by the vendor; 16:00 on every session in the files (checked at ingestion) |
| Right to publish results | The terms, FAQ and disclaimer say nothing about it |

## 3. Method choices

### Data
- Period used: 2015 to 2023.
- Liquidity filter: volume and bid/ask spread, since open interest is missing.
- Forward price implied by put-call parity: avoids estimating dividends. Discount rate: public US Treasury rates.
- Implied volatilities recomputed by us; the vendor's serve only as a check.
- Arbitrage checks: price bounds, monotonicity and convexity in strike, total variance increasing in maturity.

### AM / PM settlement
Positions are closed at market prices a few days before expiry, so the result never depends on the settlement price. Third-Friday expiries, where SPX and SPXW may coexist, are flagged; ambiguous duplicates are excluded and counted.

### Models compared
1. Black-Scholes with one volatility per day.
2. Black-Scholes with an SVI surface, with a delta convention written in advance (sticky strike).
3. Heston, calibrated with a semi-analytical formula (characteristic function), not by Monte Carlo.

For Heston, two deltas are tested: the plain delta and the minimum-variance delta, which accounts for the correlation between the index and volatility. Without it, the comparison would be unfair.

### Out-of-sample pricing
The SVI surface fits almost perfectly on the same day: that fit proves nothing. Models are calibrated on day t, then used to price at t+1 and t+5 with the new index level and the old parameters.

### Hedging
- Main instrument: a synthetic forward on the index, with a cost in basis points.
- Sensitivity analysis: several cost levels and rebalancing frequencies. SPY as a complement, only if a suitable price source exists.
- Options are bought at the ask and sold at the bid.

### Risk
- Simple portfolios fixed in advance: for example a hedged short put and a hedged short straddle.
- 95% and 99% VaR, 97.5% Expected Shortfall, by filtered historical simulation and then Monte Carlo.
- Joint shocks to the index and the volatility surface.
- Delta-gamma-vega approximation compared with full revaluation.
- Kupiec and Christoffersen tests; a dedicated test for Expected Shortfall.
- Limitation to state: over four years (about 1,000 days), a 99% VaR yields only about ten expected exceedances. The test has little power.

### Time split

| Period | Use |
|---|---|
| 2015 to 2018 | Development |
| 2019 | Choice of settings, then a written and committed freeze |
| 2020 to 2023 | Test, read only once, reported by year (Covid 2020, rate rises 2022) |

Before opening 2020–2023, freeze the pricing, hedging and risk rules, including scenarios, windows and metrics. Daily calibration continues during the test, using only the data known at each date. Any change made after reading the test is flagged as exploratory.

### Uncertainty
Hedges overlap in time: differences between models are reported with block-bootstrap intervals, not with a simple t-test.

## 4. Steps and exit criteria

| # | Step | Done when |
|---|---|---|
| 0 | Audit of one year of data | Written decision: continue, adapt or change source |
| 1 | DuckDB / Parquet pipeline, cleaning, arbitrage | Number of rows excluded by each rule published |
| 2 | Black-Scholes, Greeks, implied volatility | Gaps with QuantLib below a fixed tolerance |
| 3 | SVI then Heston | Stable calibration on 2015-2018, failures counted |
| 4 | C++20 Monte Carlo (QE scheme), bound to Python with pybind11 | Agreement with the semi-analytical price within Monte Carlo error, speed measured |
| 5 | Hedging backtest | Hedging and risk engines validated on development, then freeze and a single joint run on 2020–2023 |
| 6 | VaR, Expected Shortfall, stress tests | Analysis of the forecasts recorded in step 5, with their limitations |
| 7 | Research report, validation report, Streamlit demo | Every figure reproducible by one command |

Minimum version presentable on a CV: steps 0 to 5. Steps 6 and 7 complete the risk positioning.

## 5. Out of scope

React, neural networks, LLMs, American or exotic options, delta-gamma hedging, live trading.

Steps 8–10, added after this plan, lifted two of these exclusions: exotic options (step 8, then their Greeks in step 9) and a neural network used only as a pricing surrogate for rough Bergomi (step 10). Their scope is in [EXOTICS-PLAN](EXOTICS-PLAN.md), [GREEKS-PLAN](GREEKS-PLAN.md) and [ROUGH-PLAN](ROUGH-PLAN.md).

## 6. Risks

| Risk | Response |
|---|---|
| Data unusable or paid | Step 0 before any code; another source or index to study |
| Unclear publication rights | Ask the vendor; no raw data on GitHub; private repository meanwhile |
| Unstable Heston calibration | Bounds, several starting points, failures published |
| Project too broad | Stop cleanly at step 5 |
| Interview questions | After each step, Marc reproduces the key derivations unaided |

## 7. Next decisions

1. Decide whether the quality of 2017 justifies extending the collection. Keep the detailed audit results locally.
2. Clarify with the vendor the right to publish aggregated results before making the repository public.
