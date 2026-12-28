# Step 6 protocol: VaR, Expected Shortfall and stress tests

Written and validated on 28 December 2026; frozen on 28 December 2026 with the hedging protocol and the code (see the last section). It completes the "Risk" section of the [plan](PLAN.md) and builds on the [hedging protocol](HEDGING-PROTOCOL.md). Like that protocol, it must be validated, run on 2015–2019, then frozen before the 2020–2023 data are opened.

## 1. Question

Do one-day risk forecasts for a hedged short-option book have the coverage they claim, and does full revaluation do better than a delta-gamma-vega approximation?

The answer is judged by standard backtests (section 7), not by how small the risk figures are.

## 2. Portfolios

Two books, fixed in advance, built from the step 5 positions:

| Book | Content each session |
|---|---|
| Hedged short put book | Every short put position open that session (about 16), each hedged with its M2 delta |
| Hedged short straddle book | Every short straddle position open that session (about 16), each hedged with its M2 delta |

- M2 (Black-Scholes with the smile volatility, sticky strike) is the practitioners' reference of step 5. The same books hedged with M4 are reported as a secondary result.
- The book's realised P&L from session t to t+1 is the sum of its positions' daily results from step 5 (main setting: net prices, 1 bp hedge cost, daily rebalancing), in index points. It is reported in basis points of the forward at t.
- A position that enters at t+1 is not part of the forecast made at t; one that exits at t+1 is.

## 3. Forecast

- At each session t, after the 4 pm snapshot, with data up to t only: the distribution of the book's P&L from t to t+1.
- Measures: VaR at 95% and 99%, Expected Shortfall at 97.5%, all as positive losses.
- Sessions without a screened chain give no forecast; they are counted. The realised P&L over such a gap is not scored.

## 4. Risk factors and revaluation

Two daily risk factors, observed on the data themselves:
1. **Index**: log change of the forward of the held expiry, approximated by the log change of the spot index.
2. **Volatility level**: change of the 30-day at-the-money implied volatility (the M1 volatility of step 5).

A scenario (x, y) moves every forward by the factor e^x and shifts every SVI smile of day t in parallel by y volatility points, at fixed strike. Each position is then revalued:
- **Full revaluation**: Black-Scholes price at the shifted smile volatility of its strike, with one calendar day less to expiry, minus the change in value of its forward hedge, Δ × (e^x − 1) × F.
- **Delta-gamma-vega approximation**: (Δ_M2 − Δ_hedge) ΔF + ½ Γ (ΔF)² + vega × y + theta × 1 day. The first term is zero for the M2 book and not for the M4 book. Γ, vega and theta are the M2 Greeks of day t.

The gap between the two is reported scenario by scenario; it measures the approximation error, not the model risk.

## 5. Scenario generation

Two methods, compared:
- **Filtered historical simulation (FHS)**: each factor is standardised by a GARCH(1,1) volatility estimated on a rolling window of the last 500 sessions; the 500 standardised pairs, rescaled by tomorrow's forecast volatility, give 500 joint scenarios. The pairing keeps the observed dependence between index and volatility.
- **Monte Carlo**: 10,000 draws from a bivariate Student-t with 5 degrees of freedom, scaled by an EWMA covariance (λ = 0.94) of the two factors.

VaR is the empirical quantile of the scenario losses, ES the mean of the losses beyond the 97.5% quantile.

Warm-up: the first 250 sessions of each run only feed the history; forecasts start once 250 sessions are available, and use at most the last 500. The development run therefore forecasts from early 2016. Each later period uses the sessions before it as history; this reads no future data.

## 6. Stress tests

Reported, not tested:
- **Historical**: the worst observed joint moves of the period, replayed on the book of each session (for example August 2015, February 2018, December 2018; in the test period, March 2020 and 2022).
- **Hypothetical**: index −5%, −10% and +5%, combined with volatility +5, +10 and −3 points.

## 7. Backtests

On each book, each method and each revaluation:
- **Kupiec** proportion-of-failures test for VaR 95% and 99%.
- **Christoffersen** independence test and conditional coverage test.
- **Acerbi–Székely Z2** test for ES 97.5%, with its p-value simulated from each day's forecast distribution.
- Exceedance counts and their dates are published.
- A test rejects at the 5% level. Results are given for each year and for the whole period.

## 8. Use of the periods

The same as in the hedging protocol: 2015–2018 for development and numerical settings, 2019 as a full run with frozen settings and bug fixes only, then a joint freeze of both protocols and the code, then a single run on 2020–2023.

## 9. Limitations to state

- About 1,000 sessions per four years: a 99% VaR expects about ten exceedances. The tests have little power, and a non-rejection is weak evidence.
- Two factors only: changes in the smile's skew and term structure are not shocked. The full-revaluation error therefore includes this missing factor.
- The P&L includes transaction costs at entry and exit, which no market factor explains.
- Overlapping positions make the book's P&L autocorrelated; the Christoffersen test is designed to detect clustering of exceedances, not overlap itself.

## 10. Choices validated on 28 December 2026

1. The two books: hedged short put and hedged short straddle, with the M2 hedge (M4 as a secondary result).
2. One-day horizon, VaR 95% and 99%, ES 97.5%.
3. Two factors: index and 30-day at-the-money volatility, with a parallel shift of the smile.
4. FHS with GARCH(1,1) on 500 sessions, and Monte Carlo with a Student-t (5 degrees of freedom) and an EWMA covariance.
5. Kupiec, Christoffersen and Acerbi–Székely Z2 tests at the 5% level.

## 11. Addition of 28 December 2026, before any run on 2019

A P&L attribution diagnostic in the spirit of the FRTB test is added after the first development run. For each book and hedge, the realised daily P&L is compared with the P&L that the two factors explain under full revaluation, using the factors observed that day: Spearman rank correlation, Kolmogorov–Smirnov distance, Pearson correlation, the RMSE of the unexplained part and both standard deviations. It is reported as a diagnostic only, with no pass or fail rule and no change to the forecasts or the backtests.


## Joint freeze of 28 December 2026

This protocol, the [risk protocol](RISK-PROTOCOL.md) and the code are frozen together on 28 December 2026, after the runs on 2015–2018 and 2019 and before any 2020–2023 data are downloaded. The fingerprints are in [FREEZE.json](FREEZE.json): SHA-256 of every module, SQL rule and C++ source, and of both protocols, with line endings normalised. The freeze commit carries the git tag `freeze-2026-12-28`.

The code enforces it: the test years 2020–2023 open only while every frozen file matches its fingerprint (`options_lab/freeze.py`, checked by `period()` in `ingest.py`). New files, such as reports or the demo, may be added; changing a frozen file closes the test period.

If a bug is found during the test run, the fix is logged here with its date, a new freeze is written, and every result affected by the fix is reported both before and after it and flagged as exploratory. Nothing else may change.

Fixes made during the test run are logged in the [hedging protocol](HEDGING-PROTOCOL.md#joint-freeze-of-28-december-2026); they apply to both.
