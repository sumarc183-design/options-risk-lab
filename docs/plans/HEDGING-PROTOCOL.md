# Step 5 protocol: hedging backtest

Written and validated on 26 December 2026; frozen on 28 December 2026 with the risk protocol and the code (see the last section). It completes the "Hedging" section of the [plan](PLAN.md). Once validated and committed, this text applies unchanged to 2019 and then to 2020–2023. Any departure decided after reading those years will be flagged as exploratory.

## 1. Question and main hypothesis

Question: does a Heston-based delta reduce the hedging error of short SPX options compared with the Black-Scholes delta computed with the smile volatility, once costs are paid?

Main hypothesis, fixed in advance to avoid picking the best result among many trials:

> On the short straddle, the minimum-variance Heston delta (M4) gives a lower root-mean-square hedging error, net of costs, than the smile Black-Scholes delta (M2).

The other comparisons are secondary and presented as such.

## 2. Data used

- Screened chains from `data/processed/YYYY/chains.parquet` to choose contracts and calibrate the models.
- Raw quotes of the held contract to value it every day, whether or not it passes the screens that day. Otherwise only the easy days would be kept, which would create a selection bias.
- Full session calendar. Early closes and the 5 December 2018 closure give no rebalancing: the result carries over to the next session.
- Risk-free rate: the US Treasury daily curve (*Daily Treasury Par Yield Curve Rates*), downloaded with `python -m options_lab.rates 2015 2016 2017 2018 2019`. A work of the US federal government, hence in the public domain. Tenors of one year or less are kept: 1, 2, 3, 4 and 6 months and 1 year, depending on the year.
  - Linear interpolation in calendar days to each option's maturity; the rate is held flat outside the quoted tenors.
  - Bill rates are bond-equivalent yields: discount D = 1 / (1 + y × τ). The continuous rate derived from it also accrues interest on cash.
  - A day without a curve (bond market closed, stock market open) uses the last known curve, at most 5 days earlier.
- 4 pm snapshot: the index closes at 4 pm, but SPX options trade until 4:15 pm. This small timing gap is a limitation to state, not to correct.

## 3. Positions

Each session of the period, three short positions of one contract are opened:

| Position | Contract |
|---|---|
| Short put | Put whose strike is closest to 0.95 × F |
| Short straddle | Call and put at the strike closest to F |
| Short call | Call whose strike is closest to 1.03 × F |

- **F** is the expiry's forward, implied by put-call parity in the existing pipeline, on the entry day.
- **Expiry**: the one closest to 30 calendar days, between 25 and 35 days. Without an expiry in that range, no position is opened that day, and the case is counted.
- **Entry**: the contract must pass the pipeline screens on the entry day.
- **Strike**: the one closest to the target; on a tie, the lower one. If no strike lies within 0.5% of the target, the position is not opened, and the case is counted.
- **End of period**: a position is opened only if its planned exit and the 3 waiting sessions of section 4 fall within the period studied. Development therefore never reads 2019, nor 2019 the test period.
- **Exit**: at the first session with at most 7 calendar days left. No position reaches expiry, so AM/PM settlement never matters.
- A position lasts about 16 sessions. Positions opened on neighbouring days overlap, which the statistical method accounts for (section 7).

## 4. Hedging

- **Instrument**: a synthetic forward contract on the index, with the same expiry as the option. Its gain over one session is Δ × (F(t+1) − F(t)), with no dividend to estimate. It approximates index futures, for lack of futures data.
- **Daily forward** (`options_lab/forwards.py`): the held slice does not always pass the screens, and the pipeline's parity then has no forward. Each session, F = K + (C − P) / D is computed on raw quotes, with D taken from the Treasury curve. F is the median over the 6 strikes closest to the index whose call and put both have a positive bid, an ask at least equal to the bid and a spread of at most 20% of mid. At least 3 strikes are required, otherwise the computation stops. Near the money C − P is small: an error on D barely moves F.
- **Rebalancing**: every session, at the 4 pm snapshot. As a sensitivity: every 5 sessions.
- **Forward cost**: 1 basis point of the notional traded, |change in Δ| × F. As sensitivities: 0 and 5 basis points.
- **Option cost**: sold at the bid at entry, bought back at the ask at exit. A mid-price run is also published, to separate model error from the spread cost.
- **Unquoted option**: if the contract has no valid bid or ask on a day, its value is computed with that day's SVI surface and the day is flagged. At exit, a valid quote is awaited for at most 3 sessions. Without one, the position is closed at the model value plus half the relative entry spread, and flagged. All these cases are counted and published.

## 5. Models compared

Each model is calibrated on day t with day t's data only.

| Code | Delta used |
|---|---|
| M0 | No hedge (reference) |
| M1 | Black-Scholes with one volatility per day: at-the-money implied volatility interpolated to 30 days |
| M2 | Black-Scholes with the SVI smile volatility at the option's strike, sticky strike: the practitioners' reference |
| M3 | Heston, price derivative with respect to F, variance held constant |
| M4 | Minimum-variance Heston: M3 + (ρ ξ / F) × ∂C/∂v |

M4 accounts for the fact that variance moves when the index moves: under Heston, the correlation ρ and the volatility of variance ξ give this extra term.

**M1 and M2 volatilities** (`options_lab/deltas.py`): they come from the day's SVI smiles. If the held slice did not pass the screens, its total variance is interpolated linearly in maturity between the two neighbouring smiles, at the same log-moneyness; outside the day's maturities, the nearest smile's volatility is kept. A session without a screened chain gives no delta: the hedge is not rebalanced that day. These cases are counted.

**Daily Heston calibration**: the existing calibrator starts from the previous day's parameters and from the two fixed starting points. If the optimisation fails, misses the integration check or exceeds 15 basis points of error (close to the 2015–2018 99th percentile, 14 basis points), the parameters of the last valid calibration are kept and the day is flagged. Failures and fallbacks are published by year.

A calibration that hits a bound is still used: the bounds are part of the model (mean-reversion speed at most 12, volatility of variance at most 1.5), and it is the best fit possible within those limits. These days are counted and published. Rule changed on 27 December 2026, before any hedging result: on 2015–2018, 42% of days hit a bound, and the previous rule would have run Heston with stale parameters nearly one day in two. The bounds are not widened: Heston would reach for even more extreme dynamics.

## 6. Measures

Per position, from entry day to exit day:
- **Hedging error**: result of the short option and its hedge, in basis points of F at entry.
- **Main measure**: root-mean-square of this error, net of costs.
- **Secondary measures**: mean, 5% and 1% quantiles, 97.5% Expected Shortfall, total cost and volume traded.
- Each measure is given net of costs and at mid.

The daily series of result, delta, gamma and vega of each position are recorded. Step 6 uses them for VaR and Expected Shortfall.

**Out-of-sample pricing**, measured at the same time: with day t's parameters and the index of days t+1 and t+5, each model's pricing error is computed on the screened contracts, in basis points of F.

## 7. Statistics

- Paired comparisons on the same positions: M4 against M2 (main hypothesis), then M3 against M2 and M1 against M2.
- 95% confidence intervals by block bootstrap over entry sessions, 10,000 draws. The block length (20 sessions) covers a position's life.
- Results given for each year and for the whole period.
- A difference is called significant only if its interval excludes zero. The decision on the main hypothesis depends only on M4 against M2 on the straddle, net of costs.

## 8. Use of the periods

| Period | Use |
|---|---|
| 2015–2018 | Engine development, tests and numerical settings: Heston failure threshold, number of integration points |
| 2019 | Full run of the protocol with frozen settings; bug fixes only, each one logged |
| Freeze | Commit of this protocol and the code, with its fingerprint; the 2020–2023 data are opened only afterwards |
| 2020–2023 | A single run, results by year |

The positions, costs, models and measures above do not change between 2015 and 2023. Only the numerical settings of the 2015–2018 row may move before the freeze.

**Fixes made on 2019** (bugs only, no setting changed):
1. 28 December 2026 — vendor date error. From 4 to 16 April 2019, every expiry after Good Friday (19 April) is dated one day early, except the third-Friday monthlies. The same contract therefore changed label during a position, and 109 held date-expiry pairs had lost their quotes. Evidence: prices are regular in the corrected dates, and each corrected date exists outside the window. Fixed in `ingest.py` (`EXPIRY_SHIFTS`): 31,719 rows redated; 7,989 duplicates that landed on a third-Friday monthly are removed, those expiries being excluded from the study anyway. The years 2015–2018 are not affected.

## 9. Engine tests, before any real data

1. **Constant volatility**: if the index follows Black-Scholes, daily M1 hedging must bring the error close to zero, and the error must fall with more frequent rebalancing.
2. **Heston world**: on paths simulated by the C++ engine with known parameters, M4 must do at least as well as M3, within Monte Carlo error. Otherwise the delta computation is wrong.
3. **Accounting**: with no cost and no hedge, the result must equal the change in the option price.
4. **Calendar**: an early close or a closure must neither lose nor double a day of result.

## 10. Limitations to state

- The synthetic forward replaces real futures. The forward cost is an assumption, tested as a sensitivity.
- The Treasury rate is below the rate implied by SPX option parity (median gap of 81 basis points on 2015–2018). The effect on the forward is minimal; on interest on cash, it stays small over a month.
- One snapshot per day: the engine does not see intraday moves.
- A single position size: the market impact of large positions is not studied.
- The result may be a "no": this is what several known studies show, such as Bakshi, Cao and Chen (1997).

## 11. Choices validated on 26 December 2026

1. The three positions: put at 0.95, straddle, call at 1.03, over about 30 days.
2. The forward cost: 1 basis point, with 0 and 5 as sensitivities.
3. The main hypothesis: M4 against M2 on the straddle, net of costs.
4. Exit at 7 calendar days before expiry.


## Joint freeze of 28 December 2026

This protocol, the [risk protocol](RISK-PROTOCOL.md) and the code are frozen together on 28 December 2026, after the runs on 2015–2018 and 2019 and before any 2020–2023 data are downloaded. The fingerprints are in [FREEZE.json](FREEZE.json): SHA-256 of every module, SQL rule and C++ source, and of both protocols, with line endings normalised. The freeze commit carries the git tag `freeze-2026-12-28`.

The code enforces it: the test years 2020–2023 open only while every frozen file matches its fingerprint (`options_lab/freeze.py`, checked by `period()` in `ingest.py`). New files, such as reports or the demo, may be added; changing a frozen file closes the test period.

If a bug is found during the test run, the fix is logged here with its date, a new freeze is written, and every result affected by the fix is reported both before and after it and flagged as exploratory. Nothing else may change.

**Fixes made during the test run**:
1. 28 December 2026 — vendor holiday snapshots. The 2022 files contain end-of-day snapshots dated on the nine exchange holidays of that year (17 January, 21 February, 15 April, 30 May, 20 June, 4 July, 5 September, 24 November, 26 December), with the index at about the previous close; 2020, 2021 and 2023 have none. Ingestion stopped on them, as designed. They are now counted in the manifest (`excluded_holiday_snapshots`) and dropped like the 2018 closure; any other unexpected date still stops ingestion. Found while staging 2022, before any hedging, valuation or risk result of 2020–2023 was computed: only the staging, cleaning and pilot fits of 2020, 2021 and 2023 had run. New freeze written the same day, git tag `freeze-2026-12-28-r1`. Years 2015–2019 are not affected.
