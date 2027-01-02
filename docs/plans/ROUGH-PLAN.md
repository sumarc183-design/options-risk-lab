# Step 10 plan: rough volatility — rough Bergomi, neural calibration and the empirical tests

Written and validated on 29 December 2026. It extends the [step 8 plan](EXOTICS-PLAN.md) and the [step 9 plan](GREEKS-PLAN.md), and reuses their SSVI surfaces, products and skew stickiness ratio (SSR) test. The frozen hedging and risk study is not changed: this step adds new modules only.

## 1. Questions

1. **Roughness.** Is SPX volatility rough? Three estimates of the Hurst exponent H that do not share a method: (a) from the time series of the 30-day ATM implied volatility, (b) from the term structure of the ATM skew, which rough volatility predicts to decay as T^(H − 1/2), and (c) from the calibration of a rough model to the whole surface.
2. **Fit.** Does a rough model with three parameters plus the forward variance curve reprice the SPX surface, short end included, better than Heston, which needs a fast mean reversion and a vol-of-vol at its bound to mimic the short-dated skew?
3. **Neural calibration.** Rough models have no closed-form price, and Monte Carlo is too slow inside a calibration loop. Can a neural network trained on simulated prices calibrate the model in a fraction of a second, with an error below the Monte Carlo noise of a check at the calibrated point?
4. **Smile dynamics.** Step 8 found that no calibrated diffusive model reproduces the realised SSR (1.45, 95% interval [1.35, 1.58] over 2015–2019): Heston 2.05, local volatility 2.34, LSV 2.44–2.92. Rough volatility predicts a short-maturity SSR near H + 3/2. Does the calibrated rough model pass the same rule, fixed before the reading?

The empirical anchors are the vanilla surface (question 2) and the realised SSR (question 4). Exotic prices under the rough model are added beside the step 8 spreads, as disagreement, not accuracy.

## 2. Model

Rough Bergomi (Bayer, Friz and Gatheral, 2016):

- v_t = ξ₀(t) · exp(η √(2H) ∫₀ᵗ (t − s)^(H − 1/2) dW_s − η² t^(2H) / 2), with H in (0, 1/2), vol-of-vol η and spot–vol correlation ρ.
- **Forward variance curve ξ₀(t).** Not a free input: it comes from each SSVI snapshot, as the derivative in T of the variance-swap total variance (log-contract integral over the SSVI smile, Carr–Madan), piecewise constant between the SSVI tenors. The model then has three parameters: H, η, ρ.
- **Simulation.** The hybrid scheme of Bennedsen, Lunde and Pakkanen (2017), κ = 1, in C++ (a new module, `cpp/rough/`, its own build). The Volterra convolution is computed by FFT for each path. Antithetic pairs and seeds are per pair, as in step 9.
- **Checks, written as tests.** E[v_t] = ξ₀(t). The variance of the Volterra process is t^(2H). The discounted spot is a martingale. The scheme converges to a fine-grid Riemann-sum reference. The short-maturity ATM skew matches its asymptotic formula (Fukasawa; Bayer, Friz, Gulisashvili, Horvath and Stemper) in its T^(H − 1/2) slope and level. As H → 1/2 and with flat ξ₀, it matches the one-factor lognormal model.

## 3. Neural calibration

- **Approach.** The grid-based method of Horvath, Muguruza and Tomas (2021). A feed-forward network maps (H, η, ρ, ξ₀ on the SSVI tenors) to the implied volatilities on a fixed grid of maturities (1 week to 1 year) and moneyness. Calibration is then a Levenberg–Marquardt fit of the network output to the SSVI implied volatilities of a snapshot, with the network's own Jacobian.
- **Training set.** Parameters drawn by Latin hypercube over a box that covers the snapshots: H in [0.02, 0.5], η in [0.5, 4], ρ in [−1, −0.1], and ξ₀ as the SSVI forward variance of a random snapshot, scaled and tilted. Each set is priced by the C++ simulator (vanillas on the grid, control variate), and its Monte Carlo error is kept. The size (tens of thousands of sets) is fixed by a pilot of the cost. Budget: about 8 hours on 16 workers. Held-out test set: 10%.
- **Network.** A small MLP (4 hidden layers of a few hundred units, ELU activations), trained in PyTorch on the CPU, with inputs and outputs standardized. Training and test errors are reported in implied-vol points, against the Monte Carlo noise of the labels.
- **Validation.** At the calibrated point of every snapshot, the simulator reprices the grid with many paths. The gap between network and simulator is reported date by date. On three dates (2017-06-01, 2018-02-05, 2020-03-16), a direct calibration by Monte Carlo (common random numbers, slow) checks that the network does not miss the optimum. Calibration time is reported: network against Monte Carlo.

## 4. Empirical tests

- **Fit.** On the 64 snapshots: implied-vol RMSE of rough Bergomi against the SSVI surface, short end (up to 1 month) and whole grid, set beside Heston (the step 8 fits, priced by Fourier on the same grid). SSVI itself is the target, so its own fit to the quotes is quoted for scale (step 8).
- **Roughness.**
  (a) Realised: the structure function m(q, Δ) = E|log σ_(t+Δ) − log σ_t|^q of the daily 30-day ATM implied volatility of step 8 (2015–2019), with log m linear in log Δ of slope qH (Gatheral, Jaisson and Rosenbaum, 2018). Implied volatility is a smoothed average of spot volatility, which biases H upward (Livieri, Mouti, Pallavicini and Rosenbaum, 2018); this is stated, not corrected. 95% interval by moving blocks.
  (b) From the skew: H = 1/2 − γ, with γ the SSVI power-law exponent of each snapshot. SSVI bounds γ at 1/2, so H is bounded at 0; the share of snapshots at the bound is reported.
  (c) Calibrated H on the 64 snapshots.
- **SSR (decision rule fixed before the reading).** The rough model passes if its median SSR over the 60 monthly 2015–2019 snapshots lies inside the 95% interval of the realised SSR over 2015–2019 (step 8 rule and data, unchanged). The model SSR is the one-day regression slope of the change of the 30-day ATM volatility on the log return, divided by the 30-day ATM skew. Paths are simulated one day ahead. After that day the forward variance curve is known on each path, ξ_1(u) = E[v_u | F_1], and the network prices the new 30-day ATM volatility from it: the network makes this nested computation possible. A Monte Carlo check of the slope on three dates.
- **Exotics.** The five step 8 exotics under the calibrated rough Bergomi on the 60 monthly snapshots, set beside the step 8 spread (Heston and the LSV line): does the model that reproduces the short-end skew lie inside or outside that range?

## 5. Tasks, one commit each

1. The rough Bergomi simulator (hybrid scheme, C++), with its tests.
2. The forward variance curve from each SSVI snapshot (variance swaps), with its tests.
3. The training set: the pilot of the cost, then the generation run.
4. The network and its training, with the test error against the Monte Carlo noise.
5. The calibration of the 64 snapshots: network, Monte Carlo check at the calibrated point, direct Monte Carlo calibration on three dates, fit against Heston.
6. The three estimates of H, the SSR under the decision rule, and the exotic prices.
7. The report and the demo tab.

## 6. Limitations to state

- The surface target is SSVI, not the raw quotes: rough Bergomi is fitted to a smoothed surface whose power-law exponent is bounded.
- The realised H uses end-of-day implied volatility, not high-frequency realised variance; it is biased upward.
- The network is only as accurate as its Monte Carlo labels and only valid inside its training box. Points at the edge of the box are flagged.
- Rough Bergomi has a fixed spot–vol correlation and a lognormal vol-of-vol: it is known to fit the short-end skew better than the long end.
- The 2020–2023 period was read for the hedging study; as in step 8, its realised SSR is reported apart.

## 7. Choices validated on 29 December 2026

1. **Model.** Rough Bergomi with ξ₀ from the SSVI variance swaps and three parameters (H, η, ρ), simulated by the hybrid scheme in C++. Rough Heston (fractional Riccati, Fourier pricing) is the alternative; it is not chosen because neural calibration and the SSR test are the point here, and they are model-agnostic.
2. **Neural calibration.** The grid-based MLP of Horvath, Muguruza and Tomas, trained in PyTorch on the CPU. PyTorch is added as an optional dependency group (`rough`), not a core dependency. Training-set budget: about 8 hours of computation, checked against Monte Carlo at every calibrated point.
3. **Roughness.** Three estimates of H (realised, from the skew exponent, calibrated), with their known biases stated.
4. **Empirical test.** The step 8 SSR rule, fixed before the reading. The rough exotic prices are set beside the step 8 spread.

## 8. Changes made during the work

- **Convolution (task 1).** The Volterra sum is computed directly, O(n²) per path, not by FFT: for the 50–250 steps used here it is faster. 100,000 paths of 252 steps take about 6 seconds on one core.
- **One grid per maturity (task 1 finding).** At small maturities, a uniform daily grid understates the ATM skew. With H = 0.1, ρ = −0.7, η = 1.5 and flat forward variance, the 5-day skew from daily steps is 0.71 times the asymptotic formula, against 0.88 at four steps a day and 0.92 at sixteen. With η = 0.5 the ratio tends to 1 (0.98 at 80 steps), so the formula and the scheme agree. Under a flat forward variance the model is self-similar, and the scheme error depends on the number of steps, not on the maturity. Each maturity is therefore simulated on its own uniform grid with a fixed number of steps (100 by default), with the same seed across maturities.
- **Vanillas by conditional Monte Carlo (task 1).** Given the path of the variance driver, log S_T is Gaussian (Romano–Touzi), so each path contributes a Black price. This estimator is unbiased against the raw Euler payoff and less noisy (test). It is also smooth in the parameters, which suits training labels.
- **Tests (task 1).** E[v_t] = ξ₀(t) for a rising curve. e^X is a martingale. The variance of Y is t^(2H). The covariance of Y at two dates matches the exact covariance of the discrete scheme, which is within 5% of the continuous model at 40 steps. H = 1/2 gives a Brownian motion with independent increments; H = 0.1 gives negatively correlated increments. The short-dated skew matches the asymptotic level and its T^(H − 1/2) slope. With no vol-of-vol and ρ = 0 the model is Black–Scholes.
- **Forward variance (task 2).** `varswap.py` integrates the log contract over each SSVI smile at each tenor. The integrand is written in log form, and the range is doubled until the out-of-the-money price is negligible, because the SSVI wings are linear and decay slowly. An independent route agrees to 1e-6: Fukasawa's formula, the total variance averaged under the Gaussian density of −d₂. On every one of the 64 snapshots the variance-swap total variance increases with maturity, lies above the ATM total variance (median ratio 1.47, range 1.12–1.85), and gives a positive forward variance. On 2017-06-01 the first segment gives a forward volatility of 9–11% (ATM 7–8%), close to the VIX level of that period, about 10. On 2020-03-16 it gives 99% at 2 weeks, falling to 37% at 10 months. Output: data/rough/forward_variance.json (72 seconds).
- **Network grid (task 3).** Eight maturities (1, 2, 4, 8, 13, 26, 39 and 52 weeks). On each, nine standardized log-moneyness points k = z √w_VS(T), with z from −3 to 1.5, so the grid follows the volatility level of each sample. The input forward variance is piecewise constant on the eight segments ending at those maturities. A snapshot's curve is averaged onto them, which keeps its variance swaps exact at every grid maturity.
- **Random streams (task 3).** Seeding a Mersenne Twister through `seed_seq` for every pair and every maturity cost about 1 second per 100,000 paths, more than the simulation at 25 steps. Each pair now has its own xoshiro256++ stream seeded by splitmix64, with Gaussian draws by the polar method. The convolution uses four accumulators with a fixed order. One maturity of 100,000 paths now takes 0.17 s at 25 steps and 0.75 s at 100 (1.16 s and 1.75 s before).
- **Pilot (task 3 finding).** Three corners of the box were run on a quiet curve (2017-06-01) and a stress curve (2020-03-16), at 25 to 400 steps per maturity. The median gap to 400 steps at 100 steps, in implied-volatility points:

  | Corner | Quiet | Stress |
  |---|---|---|
  | H = 0.03, η = 3.5, ρ = −0.95 | 0.37 | 2.5 |
  | H = 0.1, η = 1.9, ρ = −0.8 | 0.02 | 0.72 |
  | H = 0.45, η = 1, ρ = −0.4 | 0.02 | 0.18 |

  The Monte Carlo error of a label at 100,000 paths is 0.003–0.1 points at the median, and 0.2–1.3 points at z = −3. Convergence in the number of steps is slow when H is small, as expected for a weak error that degrades with the roughness. The network therefore learns the model discretized at 100 steps per maturity, and every calibration is checked against the simulator at that same setting; the discretization gap of the roughest stress corner is a stated limitation. Training set: 64,000 parameter sets at 100,000 paths and 100 steps (6.4 s each, about 7 hours on 16 workers).
- **Training set size (task 3).** Another process on the machine used about six of its cores during the generation, so a label took 9.0 s at the median instead of 6.4 s, and a chunk of 1,000 sets took 12 to 27 minutes instead of 7. At that pace the 64 planned chunks would have taken about 20 hours. The generation was stopped after 30 chunks: 30,000 parameter sets, 75 core-hours, 19 hours of wall time. The 64,000 inputs were drawn as one Latin hypercube, whose rows come in random order, so the first 30,000 are a uniform sample of the box: each tenth of the range of H, η and ρ holds 9.6% to 10.3% of them. Of the 2.16 million labels, 20 are missing (the price is outside the no-arbitrage bounds) and are masked in the loss. The median Monte Carlo error of a label is 0.29 volatility points at z = −3, 0.09 at z = −2, and 0.01 to 0.05 elsewhere. Output: data/rough/train.npz.
- **Network accuracy (task 4 finding).** Trained on 24,000 sets, with 3,000 for validation and 3,000 held out for the test; early stopping after 250 epochs, 4.3 minutes on 10 CPU threads. On the test sets, the error is 0.23 implied-volatility points (RMSE over the 72 grid points), against 0.21 for the Monte Carlo noise of the labels themselves. By standardized moneyness, the median over maturities is:

  | z | −3 | −2 | −1.5 | −1 | −0.5 | 0 | 0.5 | 1 | 1.5 |
  |---|---|---|---|---|---|---|---|---|---|
  | Test RMSE | 0.55 | 0.23 | 0.16 | 0.11 | 0.09 | 0.07 | 0.09 | 0.14 | 0.15 |
  | Label noise | 0.56 | 0.17 | 0.10 | 0.06 | 0.04 | 0.03 | 0.03 | 0.03 | 0.04 |

  In the deep put wing the error is the label noise: the network cannot do better than its targets there. Elsewhere it adds 0.07 to 0.15 points of its own (the square root of RMSE² − noise²), most in the wings. The largest error at any point is 0.66. This is below the error of a Heston fit on the same grid: 0.50 points on 2017-06-01, and 0.80 at the short maturities. The network is therefore precise enough to compare the two models. Each calibration is still checked against the simulator (task 5). Output: data/rough/net.pt.
- **Calibration (task 5 finding).** Rough Bergomi was fitted by least squares through the network to the SSVI implied volatilities of the 72 grid points, on the 60 monthly snapshots of 2015–2019 and the four stress dates. A fit takes 11 seconds. Each fit was then repriced by the simulator at 400,000 paths. Medians over the 60 monthly dates, quartiles in brackets:

  | | Rough Bergomi (simulator) | Heston (step 8) |
  |---|---|---|
  | RMSE, all 72 points | 0.43 [0.36, 0.52] | 0.78 [0.62, 0.98] |
  | RMSE, maturities up to 4 weeks | 0.40 [0.31, 0.55] | 1.22 [0.90, 1.55] |

  With one parameter fewer than Heston, rough Bergomi fits better on 51 of the 60 dates, and three times better at the short end, where the power-law skew matters. The fitted parameters are stable: H 0.083 [0.074, 0.093], η 2.17 [1.91, 2.33]. On every date the network and the simulator agree to 0.14 points at most (RMSE), close to the Monte Carlo error of the repricing (0.11). On the three check dates, calibration run directly on the simulator lands on the same parameters: H 0.074 against 0.076 on 2017-06-01, 0.190 against 0.192 on 2018-02-05, 0.293 against 0.278 on 2020-03-16. It takes 5 to 7 minutes per date, against 11 seconds through the network. On the stress dates the fit degrades (2.3 points on 2018-02-05, 5.2 on 2020-03-16) but stays well ahead of Heston (7.5 and 20.2). Here H rises to 0.19–0.28. A limitation: ρ sits at its bound of −0.99 on 41 of the 60 dates. With a single constant correlation the model cannot produce the full observed skew. The network's own 30-day skew is 0.90 of the SSVI skew at the median. This is the known shortfall of the three-parameter rough Bergomi on SPX; the usual remedy is a skew-dependent or two-factor extension, outside the scope of this step. Output: data/rough/calibration.json and one file per date in data/rough/calibration/.
- **Three estimates of H (task 6 finding).** The three estimates disagree, and the disagreement is informative.
  - **From the time series.** Fitted by the structure function of the log 30-day ATM implied volatility (moments 0.5 to 3, lags 1 to 50 sessions, block bootstrap), realised H is 0.31 [0.24, 0.36] over 1,151 sessions of 2015–2019. Over 2020–2023 it is 0.35 [0.24, 0.39], a period already read for another question. Both are well below 1/2, but above the 0.1 that Gatheral, Jaisson and Rosenbaum found on realised variance. Implied volatility is a smoothed average of future variance, which raises the measured H (Livieri et al. 2018), so this gap is expected.
  - **From the skew term structure.** Taken as H = 1/2 − γ, with γ fitted on the SSVI ATM skew term structure, H is 0.03 at the median (IQR 0 to 0.06), with 21 of the 60 dates at the bound of 0, mostly in the low-volatility years 2017–2018. Over one week to one year the SSVI skew decays faster than any power law with H above zero would allow.
  - **From the full calibration.** At 0.083 [0.074, 0.093], the calibrated H lies between the other two, because the calibration trades the skew decay against the curvature and the level.
  - **Reading.** All three point to rough volatility, H well below 1/2. They do not pin down one value, and the H of the pricing measure is not the H of the time series.
- **Rough SSR (task 6 finding).** Applying the step 8 rule on the 60 monthly dates, the median model SSR of the calibrated rough Bergomi is **1.23** (IQR 1.14–1.29). The rule requires it to lie in the realised 2015–2019 interval [1.35, 1.58], so **rough Bergomi fails the pre-specified rule**. It is nevertheless far closer than every step 8 model, all between 2.05 (Heston) and 2.92 (LSV with full stochastic volatility), and local volatility at 2.34. Measured against the network's own 30-day skew instead of the SSVI skew, the SSR is 1.38, inside the interval. This variant was not the pre-specified rule and does not change the verdict. The 10% gap between the two skews is the same skew shortfall as the ρ bound in task 5. On the three check dates, the simulator repriced the new 30-day ATM volatility on 40 paths; it agrees with the network to 0.05–0.18 volatility points, and the two regression slopes differ by 1–3%. Output: data/rough/ssr.json.
- **Rough exotics (task 6 finding).** The five step 8 products were priced under the calibrated rough Bergomi (200,000 paths, daily steps, Brownian-bridge barrier correction). Medians over the 60 monthly dates, relative to local volatility, with the step 8 spread across local volatility, the four LSV mixes and Heston:

  | Product | Rough vs LV | Rough vs Heston | Step 8 spread | With rough Bergomi |
  |---|---|---|---|---|
  | Down-and-in put | +0.7% | −3.5% | 5.3% | 5.7% |
  | Up-and-out call | +1.6% | +1.2% | 2.6% | 2.9% |
  | Double no-touch | +0.6% | +0.5% | 0.4% | 0.8% |
  | Forward-start | −10.5% | −2.0% | 8.9% | 10.5% |
  | Autocall coupon | −11.3% | +0.8% | 11.0% | 11.8% |

  Rough Bergomi falls inside the step 8 range on 35 to 39 of the 60 dates for the down-and-in put, the up-and-out call and the autocall coupon. It falls outside the range on 44 dates for the double no-touch, though only just: the range there is narrow (0.4%). It also falls outside on 51 dates for the forward-start. On the products that depend on the forward skew (the forward-start and the autocall), it sits about 10% below local volatility, close to Heston: like any stochastic volatility model, it keeps the forward skew that local volatility flattens. The model risk measured in step 8 is therefore not an artefact of the Markovian models; adding a rough model widens it slightly. One caveat: unlike local volatility and LSV, rough Bergomi does not reprice the vanillas exactly (0.43 points RMSE), so part of each gap is a vanilla gap. Output: data/rough/exotics.json.
- **Full training set (after task 7).** The generation was resumed and finished the 64 planned chunks (the last 34 took 11 hours): 64,000 parameter sets, 4.6 million labels, 53 of them missing and masked, 9.3 s per set at the median. The network, the calibration, the SSR and the exotics were rerun on it; the results on 30,000 sets are kept in data/rough/v30k/ for comparison. The network (51,200 training, 6,400 validation and 6,400 test sets; early stopping after 164 epochs, 5.4 minutes on 8 CPU threads) has a test error of 0.24 points against 0.23 of label noise (0.23 against 0.21 before); its own error, outside the deep put wing, is 0.06–0.13 points instead of 0.07–0.15. A fit takes about 2 seconds. The conclusions do not change: rough Bergomi RMSE 0.43 [0.36, 0.53] against 0.78 for Heston, a win on 51 of 60 dates; H 0.083 [0.074, 0.093], η 2.16; ρ at −0.99 on 34 of the 60 dates (41 before); median SSR 1.24 (IQR 1.15–1.30), still outside [1.35, 1.58], and 1.39 against the model's own skew; forward-start call and autocall coupon 10.6% and 11.3% below local volatility. The reports and the demo use the full set.
