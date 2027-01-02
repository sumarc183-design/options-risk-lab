# Options Risk Lab: SPX derivatives pricing, hedging and model risk

A quantitative study of SPX index options on nine years of end-of-day option chains (2015–2023). The pricing engines are written and benchmarked here: Black–Scholes, SVI and arbitrage-free SSVI surfaces, Heston by Fourier inversion, Monte Carlo in C++, local volatility by PDE, local-stochastic volatility calibrated by the particle method, and rough Bergomi. They are then used on market quotes to answer three questions, under a protocol frozen before any test data were downloaded:

- Does a stochastic volatility delta hedge short options better than the smile-adjusted Black–Scholes delta, after trading costs?
- Do one-day VaR and Expected Shortfall of the hedged books have the coverage they claim?
- How much do models that fit the same vanilla surface disagree on exotic prices, Greeks and smile dynamics, and does rough volatility close the gap?

| Area | What was built | Report |
| --- | --- | --- |
| Volatility surfaces | Raw SVI per expiry, joint SSVI under the Gatheral–Jacquier no-arbitrage conditions, calendar correction by weighted isotonic regression | [Research report](docs/REPORT.md) |
| Stochastic volatility | Heston Fourier pricer checked against QuantLib to 1e-7, vega-weighted calibration, quadratic-exponential Monte Carlo in C++ | [Research report](docs/REPORT.md) |
| Hedging | Four deltas (at-the-money and smile Black–Scholes, Heston dV/dF and minimum variance) on matched positions after costs, block bootstrap | [Research report](docs/REPORT.md) |
| Market risk | VaR and ES by filtered historical simulation, full revaluation against Greek approximations, Kupiec, Christoffersen and Acerbi–Szekely backtests, stress tests | [Research report](docs/REPORT.md) |
| Local and local-stochastic volatility | Dupire local volatility on SSVI, Crank–Nicolson PDE, particle-calibrated LSV in C++, five exotics, skew stickiness ratio | [Exotics report](docs/EXOTICS-REPORT.md) |
| Monte Carlo Greeks | Smooth pathwise, likelihood ratio and vibrato estimators, hand-written adjoint in C++, SSVI vega buckets, Greeks model risk | [Greeks report](docs/GREEKS-REPORT.md) |
| Rough volatility | Rough Bergomi by the hybrid scheme in C++, neural calibration on 64,000 simulated surfaces, Hurst exponent three ways | [Rough volatility report](docs/ROUGH-REPORT.md) |
| Model validation | Review of every component: implementation against independent references, calibration stability, outcome analysis, twelve findings with a severity and a condition of use | [Validation report](docs/VALIDATION-REPORT.md) |

## Results

**Hedging, valuation and risk (test period 2020–2023, frozen protocol, run once).**
- Hedging: the Heston minimum-variance delta lowers the P&L RMSE of short straddles against the smile-adjusted Black–Scholes delta by 14.6 bp, but the 95% block-bootstrap interval [−29.6, +5.5] includes zero, as in development and validation: the main hypothesis is not confirmed.
- Valuation: the SVI smile frozen at fixed strike prices the next day's options with an RMSE of 7.1 bp of the forward, against 13.5 bp for daily-calibrated Heston.
- Risk: one-day VaR by filtered historical simulation has correct coverage on 2015–2019 but is too conservative on 2020–2023; an exploratory decomposition traces most of it to the parallel smile shift used in revaluation.

**Exotics and model risk (step 8, 60 monthly snapshots 2015–2019).**
- Models that reprice the same vanilla surface within a few bp disagree on exotics: median spread 27 bp of spot on a 1-year down-and-in put, 27 bp on a forward-start call, 1.2 points a year on the fair coupon of a 1-year autocall.
- Realised skew stickiness ratio 1.45 [1.35, 1.58]; under the rule fixed in advance no model passes (Heston 2.05, local volatility 2.34, LSV 2.44–2.92).

**Monte Carlo Greeks and adjoint differentiation (step 9).**
- One adjoint sweep gives the derivative in all 22,000–89,000 leverage nodes for 1.25 times the cost of a price; the likelihood-ratio delta needs over 200 times the work of pathwise for the same accuracy.
- Exotic prices differ by 0.4–11% across Heston and the LSV line, but the deltas differ by 53–127% along the LSV line alone (60–140% with Heston; median, 60 monthly snapshots): the hedge carries far more model risk than the price.

**Rough volatility (step 10, 2015–2019 snapshots).**
- Rough Bergomi, calibrated in about 2 seconds through a network whose error (0.24 vol point) is close to the Monte Carlo noise of its labels (0.23), fits the SPX surface with a median RMSE of 0.43 vol point against 0.78 for Heston, and 0.40 against 1.22 up to 4 weeks.
- Its skew stickiness ratio, 1.24, still fails the step 8 rule [1.35, 1.58], but it is the first model near it: the diffusive models give 2.05–2.92. Hurst exponent: 0.31 from the time series, 0.03 from the skew, 0.083 calibrated.

Negative results are reported as they came out; the plans in [docs/plans](docs/plans/) log every change made after a result was seen.

**Model validation in brief.** The engines match their independent references (QuantLib, closed forms, a second numerical method each); the weaknesses are in calibration and specification. Heston sits at a parameter bound on 42–64% of sessions, with its speed and level of mean reversion not identified separately; its dV/dF delta is not fit for hedging; the two-factor VaR is too conservative on 2020–2023; no model passes the smile-dynamics test. Details and conditions of use in the [validation report](docs/VALIDATION-REPORT.md).

## Study design

| Period | Role |
| --- | --- |
| 2017 | Pilot audit of daily option chains before expanding the dataset |
| 2015–2018 | Development: engines, tests and numerical settings |
| 2019 | Validation: select settings and freeze the evaluation protocol |
| 2020–2023 | One final evaluation with annual breakdowns |

Pricing errors are measured one and five trading days ahead. The hedging study tracks net P&L, rebalancing costs and tail losses on matched positions. The C++ Monte Carlo checks the semi-analytical prices. The risk study compares full revaluation with Greek-based approximations and backtests the VaR and Expected Shortfall forecasts. Steps 8–10 use the monthly snapshots of 2015–2019 and four stress dates, two of them in 2020–2022.

The [hedging](docs/plans/HEDGING-PROTOCOL.md) and [risk](docs/plans/RISK-PROTOCOL.md) protocols and the code were frozen together on 28 December 2026, after the 2015–2019 runs and before any 2020–2023 data were downloaded. Their SHA-256 fingerprints are in [FREEZE.json](docs/plans/FREEZE.json) (git tag `freeze-2026-12-28`, then `freeze-2026-12-28-r1` after one logged data fix), and the code refuses the test years if any frozen file has changed. Any change informed by test results is labelled exploratory.

## Demo

`uv sync`, then `uv run --frozen streamlit run app/streamlit_app.py`. Tabs: overview, hedging by model, period, year and setting; out-of-sample valuation; VaR forecasts against realised losses with backtests and stress tests; daily Heston parameters; exotic prices across models and the skew stickiness ratio; Greeks of the exotics by model, SSVI vega buckets and the estimator benchmark; rough Bergomi fits against Heston by date and maturity, the SSR test, the three estimates of H and rough exotic prices; a Black–Scholes and Heston pricer with the implied smile. The demo reads only `app/bundle.json` (aggregate results and model outputs, no vendor quotes), rebuilt from the frozen runs by `uv run --frozen python -m app.export`.

## Repository layout

- `options_lab/`: data pipeline (`ingest`, `clean`, `screen.sql`, `forwards`, `rates`), surfaces (`svi`, `ssvi`, `projection`, `surfaces`), models (`black_scholes`, `heston`, `localvol`, `pde`, `lsv`, `rough`, `rough_net`), hedging and risk (`deltas`, `positions`, `hedging`, `risk`, `var_models`, `backtest`), exotics and Greeks (`exotics`, `greeks`, `greeks_risk`, `ssr`), report generators (`report`, `exotics_report`, `greeks_report`, `rough_report`) and the freeze check (`freeze`).
- `cpp/`: native engines built as Python extensions: Heston QE-M (`qe.cpp`), LSV (`lsv/`), Greeks and adjoint (`greeks/`), rough Bergomi (`rough/`).
- `tests/`: unit tests and benchmarks against QuantLib, closed forms and cross-method agreement.
- `docs/`: the four research reports, the validation report, their figures, and the plans and protocols.
- `app/`: the Streamlit demo.

## Data and reproducibility

The source is [OptionsDX SPX daily option chains](https://www.optionsdx.com/product/spx-option-chain/). Vendor files, derived datasets and internal audit outputs stay local; only aggregate results are published. The first audit checks trading dates, duplicate contracts, quote consistency and static arbitrage bounds. It also examines whether settlement conventions can be distinguished reliably.

See the [research plan](docs/plans/PLAN.md) for modelling choices, limitations and milestones, the [hedging protocol](docs/plans/HEDGING-PROTOCOL.md) for step 5, the [risk protocol](docs/plans/RISK-PROTOCOL.md) for step 6, and the [exotics](docs/plans/EXOTICS-PLAN.md), [Greeks](docs/plans/GREEKS-PLAN.md) and [rough volatility](docs/plans/ROUGH-PLAN.md) plans for steps 8–10.

## Run locally

Use Python 3.12 and uv from the repository root. Tests generate their own inputs.

```sh
uv sync --locked
uv run --frozen pytest -q
uv run --frozen python -m options_lab.ingest 2017
uv run --frozen python -m options_lab.clean 2017
```

Supply twelve monthly files under `data/raw/spx_eod_YYYY/spx_eod_YYYYMM.txt`. The loader accepts 2015–2023, and the test years 2020–2023 only while the freeze check passes. It checks filenames, column consistency, quote dates, session membership and daily spot consistency. Missing sessions remain visible in the manifest. Each file and the typed Parquet output have a SHA-256 digest in `data/staging/YYYY/manifest.json`.

The reference calendar uses QuantLib's NYSE sessions as a proxy for US market days. Early closes follow the exchange schedules for [2015–2016](https://ir.theice.com/press/news-details/2014/NYSE-Group-2016-Holiday-Calendar-and-Early-Closings/default.aspx), [2017](https://ir.theice.com/press/news-details/2016/NYSE-Group-Announces-2017-Holiday-and-Early-Closings-Calendar/default.aspx) and [2018](https://ir.theice.com/press/news-details/2017/NYSE-Group-Announces-2018-2019-and-2020-Holiday-and-Early-Closings-Calendar/default.aspx).

Rows on the [Cboe closure of December 5, 2018](https://cdn.cboe.com/resources/schedule_update/2018/Cboe-to-Observe-National-Day-of-Mourning-on-Wednesday-December-5-2018.pdf) are counted in `excluded_closures` and omitted from staged quotes. Raw files stay intact. Vendor snapshots dated on the nine 2022 exchange holidays are counted in `excluded_holiday_snapshots` and omitted the same way. Other unexpected dates stop ingestion for investigation.

## What survives screening?

The pilot keeps matched calls and puts with 7–90 calendar days remaining, strikes within 10% of spot, positive uncrossed quotes and relative spreads up to 20%. Duplicate keys, shortened sessions and third-Friday expiries are excluded. Missing volume remains unknown. These settings were kept for the hedging study and frozen with it (see the [hedging protocol](docs/plans/HEDGING-PROTOCOL.md)).

The [SQL rules](options_lab/screen.sql) check vertical spreads and butterflies at bid and ask, including unequal strike gaps. Put-call parity requires one line `A − D × strike` to fit every call-minus-put interval within each expiry, with discount factor D between zero and one. This assumes non-negative rates. A flagged expiry is discarded. Each surviving day needs at least three expiries with ten paired strikes each.

The output in `data/processed/YYYY/` contains:

- `chains.parquet` — selected quotes for calibration.
- `slices.parquet` — diagnostics by date and expiry for slices with paired quotes.
- `quality.json` — input and output checksums, one primary decision per row, overlapping flags per eligible slice and daily counts.

These are necessary consistency checks. Calendar arbitrage needs a fitted forward-adjusted surface. The hedging study therefore runs on the full trading calendar and values unquoted options with that day's SVI surface, as set in the [hedging protocol](docs/plans/HEDGING-PROTOCOL.md).

## European option benchmark

```python
from options_lab.black_scholes import European

option = European("call", spot=100, strike=105, maturity=0.25, rate=0.04, dividend=0.02)
result = option.value(volatility=0.18)
print(result.price, result.delta, option.implied_volatility(result.price))
```

Rates and yield are continuously compounded. Volatility uses annual decimals. Theta measures one year of calendar time. Multiply vega and rho by 0.01 for a one percentage point change. Pricing accepts zero volatility as a limiting case. Greeks require positive volatility and time. The IV solver returns zero at the discounted intrinsic value and rejects quotes outside the pricing bounds.

The [synthetic benchmark](tests/test_black_scholes.py) compares 72 cases with QuantLib for both option types, three strikes, three tenors, two rates and two volatilities. Absolute tolerances are 1e-9 for prices and Greeks, and 1e-8 for implied volatility. Finite differences and put-call parity provide separate checks.

## In-sample volatility diagnostic

After screening, run `uv run --frozen python -m options_lab.pilot 2017`. The output under `data/pilot/2017/` is a diagnostic of the inversion on observed quotes. The hedging and valuation studies discount with an independent US Treasury bill curve instead (`options_lab.rates`); the forward is still implied by parity.

For each date and expiry, regress call minus put midpoints on strike. Project the negative slope onto the feasible discount interval, then constrain the median estimate of the prepaid forward to the intersection of quote intervals. The pilot takes the out-of-the-money side at the resulting forward and inverts its midpoint using ACT/365. The vendor IV is used only for comparison.

Wide spreads can make the inferred discount factor imprecise. The summary records how often the regression needed projection and the median interval width. Since the same quotes inform the forward and the fitted volatilities, this exercise cannot establish out-of-sample accuracy.

## Smile diagnostics

Run `uv run --frozen python -m options_lab.svi_pilot 2017` after the parity pilot. Each date and expiry has a separate raw SVI fit to total variance, with log-forward moneyness `k = log(K/F)`.

The solver first tries 78 combinations of center and width. For each combination, least squares estimates the three remaining linear coefficients. The two best admissible candidates seed nonlinear refinement, with fixed initial values as a fallback. The objective minimizes squared total variance errors. A positive variance floor and bounds on the wing slopes restrict the shape. The pilot also restricts the center to ±0.12 and width to [0.0001, 0.12]. These development bounds reflect the narrow strike range. Extrapolation beyond that range is untested.

The local `svi.json` includes failed optimizations, IV errors and two diagnostics based on [Gatheral and Jacquier](https://arxiv.org/abs/1204.0646). A negative density factor flags a butterfly violation. A decrease in total variance at the same k across adjacent expiries flags a calendar violation. Both checks use 201 points within observed support and a tolerance of 1e-8. Independent fits can cross. A clean grid alone gives no global guarantee.

## Joint SSVI benchmark

[The joint model](options_lab/ssvi.py) fits a single surface per session with an increasing term structure of at-the-money total variance θ. It interpolates θ linearly between observed expiries and rejects extrapolation. Each expiry contributes its mean squared IV error, regardless of strike count.

The shape function is φ(θ) = η θ^(−γ) (1 + θ)^(γ−1). We constrain 0 < γ ≤ 1/2, η ≤ 1.4 and |ρ| ≤ 0.995. Then θφ is increasing, its derivative is at most φ, and θφ² ≤ η². Together these satisfy the sufficient conditions in [Gatheral and Jacquier, section 4](https://arxiv.org/abs/1204.0646) on the fitted maturity range. Those conditions concern the model surface, not the consistency of the observed quotes or the inferred carry.

Run `uv run --frozen python -m options_lab.ssvi_pilot 2016 2017 2018` after the independent fits. Each local `ssvi.json` reports solver failures, parameter bounds, grid violations and IV errors. Baseline hashes and date/expiry keys are checked before comparison. Matched metrics use only expiry slices or consecutive pairs evaluated by both models. All-slice counts include expiries missed by the independent fits. These are in-sample diagnostics.

## Targeted calendar correction

After both pilots, run `uv run --frozen python -m options_lab.projection 2016 2017 2018`. The output is stored separately in each year's `projected.json`.

The [projection](options_lab/projection.py) changes only the constant term of each raw SVI smile. For consecutive tenors, the minimum long-minus-short total variance on 1,001 common strike coordinates defines an inequality on the difference of the two shifts. Adding the cumulative minimum gaps turns these inequalities into a monotone sequence problem. Weighted isotonic regression minimizes the sum of squared shifts in annualized variance, with weights 1/T² on total variance shifts.

Verification uses 2,001 points for density and calendar checks with a tolerance of 1e-8. Missing raw fits, invalid adjusted parameters or failed verification trigger a documented fallback to joint SSVI for the entire session. A failed fallback stops the run. The grid checks apply only on observed intervals and shared support between adjacent expiries. Crossings outside that support or between grid points remain possible. This is a development comparison, with no change to the original fits.

## Heston pricing

The [Fourier pricer](options_lab/heston.py) integrates the difference between the Heston and Black characteristic functions on the shifted contour. The Black control uses the expected integrated variance. A tangent transformation maps 768 Gauss–Legendre nodes onto positive frequencies. With zero volatility of variance the price reduces to the deterministic integrated-variance result.

```python
from options_lab.heston import Heston

model = Heston(v0=0.04, kappa=1.8, theta=0.04, xi=0.25, rho=-0.65)
calls = model.prices(forward=100, strikes=[90, 100, 110], t=0.25, discount=0.99)
```

The [benchmark](tests/test_heston.py) compares 72 synthetic prices with QuantLib's analytic Heston engine to an absolute tolerance of 1e-7. It includes a negative Feller margin, positive and negative correlations, and expiries from seven days to one year. Quadrature accuracy needs separate checks for parameters outside the benchmark.

## Heston calibration pilot

Run `uv run --frozen python -m options_lab.heston_fit 2016 2017 2018` on the existing parity pilots. Each month's first retained session contributes the shortest, middle and longest eligible maturities. Each maturity uses five to nine strikes ranked within |log(K/F)| ≤ 0.06.

The [calibrator](options_lab/heston_fit.py) converts puts to calls by parity and normalizes prices by the discounted forward. Two bounded starts compete on squared residuals divided by Black vega with a floor of 0.02, with equal weighting across expiries. The reported RMSE is unweighted and expressed in basis points of the discounted forward.

The first fit uses 384 integration nodes. If repricing changes a normalized premium by at least 1e-6, both starts are rerun with 768 and, if needed, 1,536 nodes. Each local `heston.json` retains integration checks, optimization failures, parameter bounds and the Feller margin. This small, in-sample exercise tests numerical feasibility. It cannot establish pricing or hedging performance on future dates.

## Native Heston Monte Carlo

The optional [C++20 module](cpp/qe.cpp) uses the quadratic-exponential scheme with martingale correction (QE-M). See [Andersen's simulation method](https://doi.org/10.21314/JCF.2008.189). Build from the project root with CMake 3.20 or newer and a C++20 compiler. The Release build installs only the extension into the checkout. Rebuild after changing the C++ source or switching Python environments.

```sh
uv sync --locked
uv run --frozen python -m options_lab.build_native
uv run --frozen pytest -q
```

```python
from options_lab.heston import Heston
from options_lab.monte_carlo import simulate

model = Heston(v0=0.03, kappa=1.2, theta=0.06, xi=0.65, rho=-0.8)
estimate = simulate(model, 100, [95, 100, 105], 0.25, 0.99, paths=32768, steps=96, seed=1729)
print(estimate.prices, estimate.errors, estimate.mean_ratio)
```

Variance transitions match conditional CIR moments, using a quadratic Gaussian draw for ψ ≤ 1.5 and a mixture of zero and an exponential draw above that threshold. Each step normalizes the conditional forward by its exponential moment. The independent stock shock is integrated analytically given the variance path. The out-of-the-money side is sampled and put-call parity supplies the other side. Zero volatility of variance uses the exact integrated variance.

The native engine shares paths across strikes. Its standard errors measure sampling noise per contract and exclude discretization bias and calibration uncertainty. The same seed reproduces a run on the same toolchain. Standard library Gaussian generators can differ across platforms. Native tests skip when the extension has not been built.

## Reproduce the Monte Carlo comparison

Build the extension, then run `uv run --frozen python -m options_lab.mc_benchmark 2016 2017 2018 --workers 4` after the monthly calibrations. The command checks input hashes, dates, maturities and contract counts. It prices the same normalized calls used by the calibration and uses that fit's highest integration order as a reference. This comparison measures numerical pricing error conditional on fixed parameters. It cannot establish agreement with future market prices.

The default grids have 16 and 64 steps, each with 32,768 paths per expiry and distinct deterministic seeds. The timer includes simulation and payoff statistics after warm-up. It excludes data loading, Fourier pricing and follow-up diagnostics. Throughput counts each path once per expiry, even when it prices several strikes.

Local `data/pilot/YYYY/mc.json` files retain per-strike errors, standard errors, forward diagnostics and timings. The 95% intervals use 1.96 sampling standard errors. Strikes sharing paths are correlated. For each strike exceeding four standard errors on the coarsest grid, the benchmark runs 20 additional replications per grid and one finer grid with twice as many steps. That follow-up is exploratory because it selects strikes with large initial errors.

## Compare development years

After running the four steps for each selected year, run
`uv run --frozen python -m options_lab.coverage 2016 2017 2018`.
The command checks file hashes, calibration keys, row counts, session dates and screening-rule consistency. It prints a JSON report. Save it under `local/` to keep the results private.

The report compares retention on days with absolute spot moves of at least 1% against other days. Each move requires two successive scheduled sessions with observed spot prices in the same year. Retention refers to the current day's calibration sample, regardless of whether the preceding day passed the filters. This diagnostic can reveal selection bias. It does not measure hedging performance. The hedging backtest tracks open positions on the full calendar, including days that failed screening.
