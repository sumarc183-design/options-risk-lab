# Step 9 plan: Monte Carlo Greeks of exotics — pathwise, likelihood ratio, vibrato and adjoint (AAD)

Written and validated on 28 December 2026. It extends the [step 8 plan](EXOTICS-PLAN.md) and reuses its surfaces, models and products. The frozen hedging and risk study is not changed: this step adds new modules only, and the step 8 engine keeps its outputs (new options are off by default).

## 1. Questions

1. **Estimators.** For the step 8 exotics, which Monte Carlo estimator of delta, gamma and vega gives the smallest error for a given computing time: bump-and-revalue, pathwise, likelihood ratio, or vibrato? Where does each one fail? Pathwise needs a payoff that is smooth along the path; barriers, the double no-touch and the autocall trigger are not.
2. **Adjoint differentiation.** Can one backward pass give the sensitivity of an exotic price to every input of the model, including the whole local volatility grid and through it the SSVI parameters, at a fixed multiple of the cost of one price, independent of the number of inputs?
3. **Greeks model risk.** Step 8 showed that models agreeing on vanillas disagree on exotic prices. Do they also disagree on the hedge ratios (delta and the vega by maturity bucket) of the same exotics, and by how much?

There are no exotic market prices, so there is no empirical test here. Accuracy is measured against references: the PDE where it applies, and otherwise very long runs.

## 2. Estimators

| Estimator | Idea | Needs |
|---|---|---|
| Bump-and-revalue | Central finite difference, common random numbers | Nothing; cost grows with the number of inputs |
| Pathwise | Differentiate the simulated payoff along each path | A payoff that is Lipschitz along the path |
| Likelihood ratio | Differentiate the density, not the payoff: weight the payoff by a score | The density of a simulation step (Gaussian under Euler) |
| Vibrato (Giles) | Pathwise up to the step before a discontinuity, likelihood ratio on the last step | Both of the above |
| Adjoint (AAD) | The pathwise or vibrato estimator, computed by a reverse sweep over each path | The same as the estimator; the cost no longer grows with the number of inputs |

Making the payoffs smooth enough for pathwise and adjoint methods:
- **Continuous barriers and the double no-touch.** The step 8 engine draws a uniform against the Brownian-bridge crossing probability. The new estimator replaces that draw by its conditional expectation: each path carries its survival weight, the product of (1 − p) over the steps. The price is unbiased and the same in expectation, the payoff becomes smooth in the path, and it is checked against the current engine.
- **Autocall trigger and the 70% capital barrier.** These are digital at the observation dates, so vibrato applies there: likelihood ratio on the step that ends at each observation, pathwise elsewhere.
- **Vanilla calls and the forward start.** Pathwise applies directly. A vanilla call is the analytic and PDE check.

Second order: gamma uses likelihood ratio on the first step combined with pathwise (LR–pathwise), and bump of the adjoint delta as a cross-check.

## 3. Adjoint implementation

- **What.** A hand-written adjoint of the C++ Monte Carlo kernel (`cpp/greeks/`, a separate build). Each path is simulated forward with its states stored, then swept backward, accumulating the adjoints of the inputs. The inputs are the spot, the local volatility grid (every step × node value) and the Heston parameters. Writing the adjoint by hand, without an operator-overloading tape, shows the method itself and keeps memory per path small.
- **Models.** Local volatility, and LSV with the leverage frozen at its calibrated value: the usual desk shortcut. For LSV, Greeks that include the re-calibration of the leverage are obtained by bump-and-revalue of the whole calibration (common random numbers) and compared with the frozen-leverage Greeks. The gap between the two is itself a result.
- **Chain to the market.** The sensitivity to the local volatility grid is mapped to the SSVI parameters (θ by tenor, ρ, η, γ) through the analytic derivatives of the closed-form Dupire map in `localvol.py`, and then to vega by maturity bucket.
- **Checks, written as tests.** The adjoint equals the pathwise (forward-mode) derivative to rounding error on every input. The adjoint equals bump-and-revalue with common random numbers within Monte Carlo noise. Delta and gamma of vanillas match Black–Scholes on a flat surface and the PDE under local volatility. Barrier and double no-touch Greeks match the PDE under local volatility. The vega buckets sum to the parallel vega.

## 4. Benchmark

- **Dates.** Three snapshots: one quiet (2017-06-01) and two stress (2018-02-05, 2020-03-16).
- **References.** The PDE Greeks under local volatility (vanilla, down-and-in put, up-and-out call, double no-touch). For the forward start and the autocall, bump-and-revalue with 20 million paths.
- **Measures, by product, Greek and estimator.** Bias against the reference, standard error, and efficiency (variance × CPU time; lower is better). For the adjoint: run time divided by the time of one price, and its growth with the number of inputs, from 1 to the full grid, against bump-and-revalue.

## 5. Greeks model risk

On the 60 monthly snapshots of 2015–2019, for each of the five exotics:
- **Delta and gamma** under local volatility, LSV at mixes 0.5 and 1 (frozen leverage), Heston, and Black–Scholes as a reference.
- **Vega by SSVI maturity bucket** under local volatility and LSV.
- **Spread** of each Greek across models, set beside the spread of the price from step 8.

## 6. Tasks, one commit each

1. The smooth estimator in the engine (conditional barrier survival, vibrato at the autocall dates), with the check that prices are unchanged in expectation.
2. Bump-and-revalue, likelihood-ratio and pathwise Greeks, and the PDE reference Greeks.
3. The hand-written adjoint of the local volatility and frozen-leverage LSV kernel, with its tests.
4. The chain to the SSVI parameters and the vega buckets.
5. The estimator benchmark: bias, error, efficiency and adjoint cost.
6. Greeks model risk on the 60 snapshots.
7. Report section and demo tab.

## 7. Limitations to state

- The adjoint differentiates the discretized model at a fixed time grid: Euler bias carries over to the Greeks, and is measured against the PDE.
- The LSV Greeks keep the leverage frozen; full re-calibration Greeks come from bump-and-revalue only.
- References for the forward start and the autocall are themselves Monte Carlo.
- Hedge ratios are compared between models, not tested on market P&L, since there are no exotic market prices.

## 8. Choices validated on 28 December 2026

1. The estimators of section 2, with conditional survival for barriers and vibrato for the autocall.
2. A hand-written adjoint in C++, for local volatility and frozen-leverage LSV; full re-calibration Greeks by bump only.
3. The benchmark of section 4: three dates, with the PDE and 20-million-path references.
4. Greeks model risk on the 60 monthly snapshots, with the vega bucketed by SSVI maturity.

## 9. Changes made during the work

- **Kernel (task 1).** The smooth estimator lives in a new per-path kernel (`cpp/greeks/`, one product per run), not in the step 8 engine. Conditioning the autocall paths on "not called" changes their distribution, so they cannot be shared with the other products; one product per run is also the natural unit for one adjoint sweep. The step 8 engine is unchanged.
- **Autocall smoothing (task 1).** Vibrato as validated, a likelihood ratio on the last step, needs inner samples of that step. At the intermediate observation dates the path continues after the step, so each inner sample would need its own continuation path. The smooth estimator therefore uses the standard conditional form of the same idea: one-step survival (Glasserman–Staum) at the intermediate dates, and the last step integrated in closed form at maturity. Vibrato is kept as a Greek estimator on the raw payoff, at the final observation, in task 2.
- **Check.** On 2017-06-01, mix 0.5, with common random numbers, the smooth finite-difference delta converges as the bump shrinks from 1e-3 to 1e-5: −0.459, −0.464, −0.463 on the down-and-in put, and 0.430, 0.427, 0.427 on the autocall principal. The raw delta degenerates: −0.450, −0.455, −0.334, and 0.406, 0.285, 0.491.
- **Gamma (task 2).** The mixed likelihood-ratio–pathwise gamma needs the derivative of the pathwise delta at a fixed end point of the first step. With barriers, the survival weight depends on the start point directly, which requires second-order tangents. Gamma is therefore estimated by the central difference of the pathwise delta with common random numbers (step 0.5% of spot), and by the first-step likelihood ratio. Bump-and-revalue of the price is kept as a check.
- **Likelihood ratio (task 2 finding).** On a 1-year call (2017-06-01, local volatility), the first-step likelihood-ratio delta has a standard error about 50 times that of the pathwise delta. Its variance is therefore about 2,500 times larger. The score of a one-day first step scales as 1/(σ√dt). The likelihood-ratio vega, a score summed over all steps, is unbiased but noisy (standard error about 35 times that of the pathwise vega).
- **Scale dependence of the delta on SSVI surfaces (task 2 finding).** On 2017-06-01 the local-volatility delta of a 1-year ATM call depends on the bump: by PDE 0.310 at ±2%, 0.287 at ±1% and 0.261 at ±0.2%, levelling off at 0.2605 at the PDE's resolution; by Monte Carlo with common random numbers 0.307, 0.280 and 0.240, tending to its pathwise value 0.231. The two agree at large bumps and part below about 0.5%. The PDE grid has converged, and refining the first Monte Carlo steps geometrically does not close the gap. The cause is the same as for the SSR in step 8: the power-law skew makes the local skew singular as t → 0 (−9.5 at half a day on that date), so the value has structure on the scale of the short-dated standard deviation. On a regular surface (SSVI with γ = 0) the Monte Carlo and PDE deltas and vegas agree within noise (tests). Consequence for task 5: the accuracy against the PDE is measured on regular surfaces, and on the SSVI snapshots against the model's own long-run small-bump derivative, with the scale dependence reported. The vega agrees with the PDE on every surface.
- **Adjoint scope (task 3).** The adjoint is written for the smooth estimator, including the autocall's one-step survival and its closed-form last step; vibrato stays a forward-mode check (task 2). In the local volatility case (ξ = 0) the variance follows its deterministic mean and has no ξ or ρ input, so those two gradients are zero there. The leverage gradient is reported on the kernel's own (step × node) grid; the chain to the SSVI parameters is task 4.
- **Adjoint checks (task 3 finding).** On the same paths the adjoint spot and leverage-scale derivatives equal the forward-mode (dual-number) pathwise values to about 1e-16 on all six products, with and without stochastic volatility. The identity Σ L_ij ∂V/∂L_ij = ∂V/∂λ holds to rounding error, and single-node bumps agree to four digits or better. The derivatives in v0, θ and ξ under LSV differ from bumps of 1e-4 to 1e-6 by up to 3% (1-year call: 0.598 against 0.584 to 0.615 for v0), and agree to six digits at bumps of 1e-8 to 1e-10. With full truncation the variance passes through √max(V, 0), whose curvature near zero makes moderate bumps non-linear. Those bump tests therefore use a step of 1e-8. One adjoint sweep, which gives 22,000 to 44,000 leverage-node derivatives plus seven scalar ones, takes 1.1 to 1.3 times the time of one price, Python set-up included (100,000 paths; precise ratios in task 5).
- **Chain to the SSVI surface (task 4).** The leverage is L = σ_loc / √E[V | X]. With E[V | X] held at its calibrated value, ∂V/∂σ_loc(i, j) = ∂V/∂L(i, j) · L(i, j) / σ_loc(i, j). Under local volatility this is the full derivative; under LSV it is the frozen-leverage one, and re-calibration effects come from bumps only, as planned. The derivatives of σ_loc in θ_k (by tenor), ρ, η and γ come from a complex step through the closed-form Dupire map, rather than hand-coded analytic derivatives. The complex step is exact to rounding, and checked against finite differences of `localvol.py`. Since θ(t) is linear in the θ_k, its weights come from unit node vectors. The kernel projects the adjoint onto each parameter path by path, so every SSVI sensitivity has its own standard error. The vega bucket of tenor k is the derivative in the ATM implied vol σ_k = √(θ_k / T_k), with the other σ_k, ρ, η and γ held fixed. The parallel vega moves every σ_k together and equals the sum of the buckets.
- **SSVI chain checks (task 4 finding).** Bumps of each θ_k, ρ, η, γ and of the parallel shift, with E[V | X] held and common random numbers, agree with the chain to 1e-3 or better under local volatility and LSV. On θ_0, the first tenor next to the singular short end, steps of 1e-6 still differ by 0.2%; they converge to the adjoint at 1e-8 to 1e-9. On a flat surface the parallel vega of a call is the Black–Scholes vega. On a regular surface (γ = 0) it matches the PDE parallel vega for a call and a double no-touch.
- **Benchmark design (task 5).** The kernel takes a mask (`parts`) so that the pathwise, likelihood-ratio and vibrato estimators run and are timed alone; the values do not change (test). Section 4 asked for 20-million-path references for the forward start and the autocall only. Because of the scale dependence (task 2 finding), every case gets one: bump-and-revalue of the smooth estimator with common random numbers, 4 independent batches of 5 million paths, steps 1e-4 for delta and vega and 1e-3 for dxx. The PDE (steps 2e-3 and 5e-4 in the spot) is reported next to it under local volatility, for the call, the down-and-in put, the up-and-out call and the double no-touch. Cases: 3 dates × 6 contracts (the autocall as its principal and coupon legs) × local volatility and LSV at mix 0.5, 42 in all. Each estimator runs on 8 seeds of 100,000 paths. The adjoint cost is timed on 4 workers, best of 3. Run time: 229 minutes on 16 workers. Output data/greeks/benchmark.json; `python -m options_lab.greeks_bench --summary` gives the figures below.
- **Benchmark results (task 5 finding).** Efficiency is variance × CPU time, relative to pathwise for delta and vega and to the smooth bump for dxx (median over the 42 cases; above 1 is worse).
  - *Bias.* Of 612 estimator-Greek comparisons, 14 have |bias| above 3 standard errors. Seven are the autocall gamma (smooth bump and pathwise gamma, which share their paths). It is heavy-tailed at 100,000 paths, so 8 seeds understate its error. Four are one 2020 forward-start delta, shared by every delta estimator on the same seeds; that reference error comes from 4 batches only. One is a smooth-bump delta of the down-and-in put at step 1e-3, as the scale dependence predicts. The last two are a raw-bump gamma and a likelihood-ratio vega, single cases. No estimator shows a systematic bias.
  - *Delta and vega.* The adjoint gives the pathwise values in 1.09 times the time. The smooth bump costs 3.7 (delta) and 4.1 (vega) times the pathwise efficiency, the raw bump 4.4 and 55. Likelihood ratio: 216 (delta) and 814 (vega), occasionally better on one case (minimum 0.1). Vibrato on the autocall legs: 2.3 and 2.7 times pathwise; the one-step survival weight already makes pathwise valid there.
  - *Gamma.* The pathwise gamma (difference of pathwise deltas) is 2.7 times as efficient as the smooth bump (median 0.37). The likelihood-ratio gamma is 115 times worse, and the raw bump is 5 times worse at the median and up to 15,000 times worse on the barriers.
  - *Adjoint cost.* One sweep with the full leverage-grid gradient (22,000 to 89,000 inputs) costs 1.25 prices (1.11 to 1.41); bumping those inputs would cost 2k + 1 prices. Each projection adds a little: 1.32 with one, 1.72 with 8, 6.3 with 64. The full SSVI chain (vega buckets and ρ, η, γ, Python included) costs 2.1 prices.
  - *Against the PDE.* The vegas agree within 2% for the call and the barriers, while the double no-touch differs by 3 to 11%. The deltas agree on 2020-03-16 but part on 2017-06-01 and 2018-02-05 (call 0.233 against 0.261 and 0.230 against 0.250; double no-touch 4.76 against 4.24 and 5.37 against 4.89), as the scale dependence predicts. The PDE gamma itself changes by a factor of up to 3.5 between steps 2e-3 and 5e-4, so on SSVI surfaces it is not a reference.
