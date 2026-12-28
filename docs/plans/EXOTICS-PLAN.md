# Step 8 plan: local volatility, local-stochastic volatility and exotic model risk

Written and validated on 28 December 2026. It extends the [plan](PLAN.md) after the frozen study. The [hedging](HEDGING-PROTOCOL.md) and [risk](RISK-PROTOCOL.md) protocols and their modules are not changed: this step adds new modules only.

## 1. Questions

1. **Model risk on exotics.** Several models can reprice the same SPX vanilla surface. By how much do they disagree on path-dependent products, and which features of the product drive the gap?
2. **Smile dynamics, tested on data.** Models that agree on today's smile disagree on how it moves with the index. Which model predicts the observed co-movement of the at-the-money volatility and the index, as measured by the skew stickiness ratio (SSR)?

The first question is answered by pricing, with numerical checks; it uses no future data. The second is an empirical test, with its own rules (section 6).

## 2. Surfaces

- A second screen for this step only: the frozen rules of `screen.sql` with wider bounds, 7 to 400 calendar days and |log(K/F)| ≤ 0.30, so that one-year products sit inside the data. The frozen screen and its outputs are not touched; counts by rule are published as in step 1.
- One SSVI surface (Gatheral–Jacquier), calibrated jointly across expiries, on fixed snapshot dates: the first session of each month in 2015–2019, plus named stress dates (24 August 2015, 5 February 2018, 16 March 2020, 13 June 2022). SSVI is arbitrage-free by construction within its parameter bounds, so the local volatility below exists.

## 3. Models

| Model | Calibration to the vanilla surface |
|---|---|
| Black–Scholes | One volatility, at the money for the product's maturity (reference only) |
| Local volatility (Dupire) | Exact: closed-form Dupire formula from the SSVI total variance w(k, t) and its analytic derivatives |
| Heston | Least squares on the surface, existing calibrator and Fourier pricer |
| Local-stochastic volatility | Heston-type variance times a leverage function L(t, S), calibrated by the particle method of Guyon and Henry-Labordère so that it reprices the vanilla surface |

The LSV model is run with its vol-of-vol scaled by a mixing factor in {0, 0.25, 0.5, 0.75, 1}: 0 is pure local volatility, 1 is the full stochastic part. The spread of exotic prices along this line is the standard desk measure of smile-dynamics model risk.

## 4. Numerical engines and their checks

- **Monte Carlo in C++20** (new source in `cpp/lsv/`, separate build; the frozen `cpp/qe.cpp` stays as is): log-Euler for the index, QE for the variance, Brownian-bridge correction for continuous barriers, antithetic variates, fixed seeds.
- **PDE in Python**: Crank–Nicolson with Rannacher start on a non-uniform grid in log-spot, for vanillas and barriers under local volatility.
- **Checks, written as tests:** local volatility with a flat surface gives Black–Scholes; LSV with L ≡ 1 gives the Heston Fourier price; local volatility reprices the SSVI vanillas by Monte Carlo and by PDE within stated tolerances; the particle calibration reprices the surface after calibration; Monte Carlo and PDE agree on barriers. Convergence in time steps, paths and grid size is measured and published, with run times.

## 5. Products

All on SPX, priced on every snapshot date, in percent of spot:

| Product | Why it is in the set |
|---|---|
| Down-and-in put, barrier 80%, 1 year | Sensitive to the forward skew |
| Up-and-out call, barrier 120%, 6 months | Sensitive to vol-of-vol through the barrier |
| Double no-touch 85%–115%, 3 months | Pure path dependence, no vanilla payoff |
| Forward-start at-the-money call, starts in 3 months, 3-month option | Prices the forward smile, where local and stochastic volatility differ most |
| Autocallable, 1 year, quarterly observations, coupon and 70% capital barrier | The most traded structured product on equity indices |

Reported for each product and date: the price under each model, the LSV prices along the mixing line, and the spread between the extreme models, also relative to the vanilla prices that all models match.

## 6. Smile dynamics: the empirical test

- **Measure.** SSR = (change of the 30-day at-the-money volatility per unit log-return of the index) divided by the 30-day at-the-money skew (∂σ/∂ log K). Sticky strike gives 1; local volatility gives about 2 for short maturities; stochastic volatility models give values set by their correlation and vol-of-vol.
- **Realised SSR**: regression on daily data, with a block-bootstrap interval (20-session blocks), by year.
- **Model SSR**: from each calibrated model on the snapshot dates, by bumping the spot and recomputing the model smile.
- **Decision rule, fixed now:** a model passes if its median SSR lies within the 95% interval of the realised SSR over 2015–2019.
- **Periods.** 2015–2018 for development and 2019 for validation, as before. 2020–2023 was opened for the hedging and risk study; it is reported separately for this question and labelled "period already read for another question". No setting may change after that reading.

## 7. Outputs

A report section and a demo tab ("Exotics and model risk"): price tables by model, the mixing-line chart, the SSR results, the convergence and timing tables. Every figure is reproduced by one command.

## 8. Tasks, one commit each

1. Wide screen and SSVI snapshot surfaces.
2. Dupire local volatility from SSVI, with its checks.
3. Crank–Nicolson PDE solver, with its checks.
4. C++ Monte Carlo for local and local-stochastic volatility, and the particle calibration.
5. Exotic pricing across models and the mixing line.
6. Skew stickiness ratio, realised and implied.
7. Report section and demo tab.

## 9. Limitations to state

- No market prices of exotics are available: the study measures disagreement between models, not which price is right. The SSR test is the empirical anchor.
- End-of-day data only; the wide screen keeps the quality rules of step 1 but its long maturities have fewer quotes.
- The SSVI surface is smooth but coarser than slice-by-slice SVI; local volatility inherits its errors in the wings.

## 10. Choices validated on 28 December 2026

1. The wide screen bounds: 7–400 days, |log(K/F)| ≤ 0.30.
2. The five products of section 5.
3. The LSV mixing line {0, 0.25, 0.5, 0.75, 1}.
4. The SSR test and its decision rule (section 6), with 2020–2023 labelled as already read.
