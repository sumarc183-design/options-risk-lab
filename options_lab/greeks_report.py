"""Write the step 9 report (docs/GREEKS-REPORT.md) and its figure.

Reads data/greeks/{benchmark,model_risk}.json and data/exotics/prices.json. The benchmark is over
its 42 cases; the model-risk statistics are over the 60 monthly snapshots of 2015-2019, the four
stress dates shown apart (as in the step 8 report).
Run: `uv run --frozen python -m options_lab.greeks_report`.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import greeks_bench  # noqa: E402
from .greeks_risk import LINE  # noqa: E402
from .ingest import ROOT  # noqa: E402
from .report import BLUE, INK, MUTED, ORANGE, style, table  # noqa: E402
from .surfaces import STRESS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "GREEKS-REPORT.md"
FIGURES = REPO / "docs" / "figures"
PRODUCTS = ("dip", "uoc", "dnt", "fs", "ac")
MODELS = ("lv", "lsv_0.50", "lsv_1.00", "heston", "black_scholes")
NAMES = {"lv": "Local vol", "lsv_0.50": "LSV 0.5", "lsv_1.00": "LSV 1", "heston": "Heston",
         "black_scholes": "Black–Scholes"}  # fmt: skip
PRODUCT_NAMES = {
    "dip": "Down-and-in put 100/80, 1y",
    "uoc": "Up-and-out call 100/120, 6m",
    "dnt": "Double no-touch 85–115%, 3m",
    "fs": "Forward-start ATM call 3m→6m",
    "ac": "Autocall note 1y",
    "call": "Vanilla call ATM, 1y",
}
STEP8_KEY = {"ac": "ac_coupon"}
ESTIMATORS = {"pathwise": "Pathwise (dual numbers)", "adjoint": "Adjoint (same values)",
              "bump_smooth": "Bump, smooth estimator", "bump_raw": "Bump, raw estimator",
              "likelihood_ratio": "Likelihood ratio", "vibrato": "Vibrato (autocall)",
              "pathwise_gamma": "Pathwise gamma"}  # fmt: skip
STRESS_DATES = {d.isoformat() for d in STRESS}


def load(name: str, root: Path = ROOT) -> dict:
    return json.loads((root / name).read_text(encoding="utf-8"))


def split(cases: list[dict]) -> tuple[list[dict], list[dict]]:
    monthly = [c for c in cases if c["date"] not in STRESS_DATES]
    return monthly, [c for c in cases if c["date"] in STRESS_DATES]


def g(case: dict, model: str, greek: str) -> float:
    return case["models"][model][greek][0]


def line_spread(case: dict, greek: str) -> float:
    """(max - min) over local vol, LSV 0.5 and LSV 1, relative to |local vol|."""
    v = [g(case, k, greek) for k in LINE]
    return (max(v) - min(v)) / abs(v[0])


def pc(x: float, digits: int = 0) -> str:
    return f"{100 * x:.{digits}f}%"


def by_product(cases: list[dict], product: str) -> list[dict]:
    return [c for c in cases if c["product"] == product]


# ------------------------------------------------------------------------ tables


def efficiency_table(bench: dict) -> str:
    s = greeks_bench.summary(bench)["estimators"]
    rows = []
    for key, name in ESTIMATORS.items():
        cells, flags, tests = [name], 0, 0
        for greek in ("delta", "vega", "dxx"):
            r = s.get(f"{key}/{greek}")
            cells.append(f"{r['relative_efficiency'][0]:.3g}" if r else "—")
            if r:
                flags, tests = flags + r["z_above_3"], tests + r["cases"]
        cells.append(f"{flags} / {tests}")
        rows.append(cells)
    return table(["Estimator", "Delta", "Vega", "Gamma (dxx)", "Bias above 3 s.e."], rows, "lrrrr")


def cost_table(bench: dict) -> str:
    s = greeks_bench.summary(bench)
    rows = [[f"Adjoint, full leverage grid + {k} projection{'s' if k != '1' else ''}",
             f"{v[0]:.2f}", f"{v[1]:.2f}–{v[2]:.2f}"]
            for k, v in s["adjoint_over_price"].items()]  # fmt: skip
    v = s["ssvi_greeks_over_price"]
    rows.append(["SSVI chain (vega buckets, ρ, η, γ; Python included)", f"{v[0]:.2f}",
                 f"{v[1]:.2f}–{v[2]:.2f}"])  # fmt: skip
    return table(["Run", "Time / one price, median", "Range"], rows, "lrr")


def pde_table(bench: dict) -> str:
    rows = []
    for c in bench["cases"]:
        if not c["pde"]:
            continue
        r, fine = c["reference"], c["pde"]["step_5e-4"]
        rows.append([c["date"], PRODUCT_NAMES[c["product"]],
                     f"{r['delta'][0]:.3f} ± {r['delta'][1]:.4f}", f"{fine['delta']:.3f}",
                     f"{r['vega'][0]:.4f}", f"{fine['vega']:.4f}"])  # fmt: skip
    return table(["Date", "Product", "Delta, Monte Carlo", "Delta, PDE", "Vega, Monte Carlo",
                  "Vega, PDE"], rows, "llrrrr")  # fmt: skip


def spread_table(monthly: list[dict], step8: dict) -> str:
    rows = []
    for p in PRODUCTS:
        cs, k8 = by_product(monthly, p), STEP8_KEY.get(p, p)
        price = [step8[c["date"]]["spread"][k8]["all"]
                 / abs(step8[c["date"]]["models"]["lsv_0.00"][k8][0]) for c in cs]  # fmt: skip
        med = [np.median(x) for x in (
            price, [line_spread(c, "delta") for c in cs],
            [c["spread"]["delta"]["relative"] for c in cs],
            [line_spread(c, "dxx_1pct") for c in cs],
            [line_spread(c, "vega_parallel") for c in cs],
            [c["spread"]["vega_buckets"]["relative_to_parallel"] for c in cs])]  # fmt: skip
        rows.append([PRODUCT_NAMES[p], pc(med[0], 1), *[pc(x) for x in med[1:]]])
    return table(["Product", "Price (step 8)", "Delta", "Delta, with Heston", "Gamma, 1% move",
                  "Parallel vega", "Vega buckets"], rows, "lrrrrrr")  # fmt: skip


def delta_table(monthly: list[dict]) -> str:
    rows = []
    for p in PRODUCTS:
        cs = by_product(monthly, p)
        rows.append(
            [PRODUCT_NAMES[p]]
            + [f"{np.median([g(c, m, 'delta') for c in cs]):.3f}" for m in MODELS]  # fmt: skip
            + [f"{np.median([g(c, 'lv', 'delta_1pct') for c in cs]):.3f}"]
        )
    return table(["Product", *[NAMES[m] for m in MODELS], "Local vol, 1% move"], rows,
                 "l" + "r" * (len(MODELS) + 1))  # fmt: skip


def vega_table(monthly: list[dict]) -> str:
    rows = []
    for p in PRODUCTS:
        cs = by_product(monthly, p)
        rows.append([PRODUCT_NAMES[p]] + [f"{np.median([g(c, m, 'vega_parallel') for c in cs]):.3f}"
                                          for m in LINE])  # fmt: skip
    return table(["Product", *[NAMES[m] for m in LINE]], rows, "lrrr")


def bucket_table(cases: list[dict], day: str, product: str) -> str:
    c = next(x for x in cases if x["date"] == day and x["product"] == product)
    rows = [[f"{t:.2f}"] + [f"{c['models'][m]['vega_buckets'][i][0]:.3f}" for m in LINE]
            for i, t in enumerate(c["tenors"])]  # fmt: skip
    return table(["SSVI tenor (years)", *[NAMES[m] for m in LINE]], rows, "rrrr")


def stress_table(stress: list[dict]) -> str:
    rows = []
    for day in sorted({c["date"] for c in stress}):
        cells = [day]
        for p in PRODUCTS:
            c = next(x for x in stress if x["date"] == day and x["product"] == p)
            cells.append(f"{g(c, 'lv', 'delta'):.2f} → {g(c, 'lsv_1.00', 'delta'):.2f}"
                         f" ({g(c, 'heston', 'delta'):.2f})")  # fmt: skip
        rows.append(cells)
    return table(["Date", *[PRODUCT_NAMES[p] for p in PRODUCTS]], rows, "l" + "r" * 5)


def heston_bias(cases: list[dict], step8: dict) -> dict:
    """Median Euler (this kernel) / QE (step 8) - 1 of the Heston price, per product."""
    return {p: float(np.median([g(c, "heston", "value") / step8[c["date"]]["models"]["heston"][p][0]
                                - 1 for c in by_product(cases, p)]))
            for p in PRODUCTS if p != "ac"}  # fmt: skip


# ------------------------------------------------------------------------ figure


def figure_deltas(monthly: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6))
    x = np.arange(len(MODELS))
    for ax, p in zip(axes, PRODUCTS, strict=True):
        d = np.array([[g(c, m, "delta") for m in MODELS] for c in by_product(monthly, p)])
        q1, med, q3 = np.quantile(d, [0.25, 0.5, 0.75], axis=0)
        fitted = slice(0, 4)
        ax.vlines(x[fitted], q1[fitted], q3[fitted], color=BLUE, lw=6, alpha=0.25)
        ax.plot(x[fitted], med[fitted], color=BLUE, lw=2, marker="o", ms=5)
        ax.vlines(x[4], q1[4], q3[4], color=ORANGE, lw=6, alpha=0.25)
        ax.plot(x[4], med[4], "D", color=ORANGE, ms=7, mec="white", mew=1.5)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(x, ["LV", "LSV .5", "LSV 1", "Heston", "BS"], fontsize=8)
        ax.set_title(PRODUCT_NAMES[p], color=INK, loc="left", fontsize=9)
        style(ax, grid="y")
    axes[0].set_ylabel("delta, dV/dlog S\n(fraction of spot)", color=MUTED, fontsize=9)
    fig.suptitle("Delta of the same contract under models that reprice the same vanillas: median"
                 " and interquartile range over 60 monthly snapshots, 2015–2019 (Black–Scholes"
                 " apart)", color=INK, fontsize=10, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------ report


def build(root: Path = ROOT) -> str:
    bench = load("greeks/benchmark.json", root)
    risk = load("greeks/model_risk.json", root)
    step8 = {d["date"]: d for d in load("exotics/prices.json", root)["dates"]}
    monthly, stress = split(risk["cases"])
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_deltas(monthly, FIGURES / "greeks-deltas.png")
    s = greeks_bench.summary(bench)
    e = s["estimators"]

    def med_line(p, greek):
        return np.median([line_spread(c, greek) for c in by_product(monthly, p)])

    def med_price(p):
        k8 = STEP8_KEY.get(p, p)
        return np.median([step8[c["date"]]["spread"][k8]["all"]
                          / abs(step8[c["date"]]["models"]["lsv_0.00"][k8][0])
                          for c in by_product(monthly, p)])  # fmt: skip

    lines = {p: med_line(p, "delta") for p in PRODUCTS}
    prices = {p: med_price(p) for p in PRODUCTS}
    above = sum(c["spread"]["delta"]["spread"] > 3 * c["spread"]["delta"]["max_error"]
                for c in risk["cases"])  # fmt: skip
    bias = heston_bias(risk["cases"], step8)
    dnt = by_product(monthly, "dnt")
    return TEXT.format(
        cases=len(bench["cases"]), wall=bench["wall_seconds"] / 60,
        risk_wall=risk["wall_seconds"] / 60, dates=len({c["date"] for c in risk["cases"]}),
        monthly=len({c["date"] for c in monthly}),
        adj0=s["adjoint_over_price"]["0"][0], adj64=s["adjoint_over_price"]["64"][0],
        chain=s["ssvi_greeks_over_price"][0],
        lr_delta=e["likelihood_ratio/delta"]["relative_efficiency"][0],
        lr_vega=e["likelihood_ratio/vega"]["relative_efficiency"][0],
        pw_gamma=1 / e["pathwise_gamma/dxx"]["relative_efficiency"][0],
        bump_delta=e["bump_smooth/delta"]["relative_efficiency"][0],
        price_lo=100 * min(prices.values()), price_hi=100 * max(prices.values()),
        line_lo=100 * min(lines.values()), line_hi=100 * max(lines.values()),
        above=above, total=len(risk["cases"]),
        dnt_lv=np.median([g(c, "lv", "delta") for c in dnt]),
        dnt_1=np.median([g(c, "lsv_1.00", "delta") for c in dnt]),
        dnt_h=np.median([g(c, "heston", "delta") for c in dnt]),
        fs_lv=np.median([g(c, "lv", "delta") for c in by_product(monthly, "fs")]),
        fs_half=np.median([g(c, "lsv_0.50", "delta") for c in by_product(monthly, "fs")]),
        bias_lo=100 * min(bias.values()), bias_hi=100 * max(bias.values()),
        efficiency=efficiency_table(bench), cost=cost_table(bench), pde=pde_table(bench),
        spread=spread_table(monthly, step8), deltas=delta_table(monthly),
        vegas=vega_table(monthly), buckets=bucket_table(risk["cases"], "2017-06-01", "dnt"),
        stress=stress_table(stress),
    )  # fmt: skip


TEXT = """# Monte Carlo Greeks, adjoint differentiation and Greeks model risk — step 9 report

*Generated by `options_lab/greeks_report.py` from the step 9 outputs. Plan and every change
made during the work: [GREEKS-PLAN.md](plans/GREEKS-PLAN.md) (section 9). This step adds new
modules only; the frozen hedging and risk study ([REPORT.md](REPORT.md)) and the step 8 results
([EXOTICS-REPORT.md](EXOTICS-REPORT.md)) are not changed.*

## Summary

Step 8 showed that models which reprice the same SPX vanilla surface disagree on exotic prices.
This step computes their Greeks: how to obtain them accurately and cheaply by Monte Carlo, and
how far the models disagree on the hedge.

- **Estimators.** A smooth estimator (conditional barrier survival, one-step survival for the
  autocall) makes the discounted payoff Lipschitz, so pathwise derivatives exist for every
  contract. On {cases} benchmark cases the likelihood ratio needs {lr_delta:.0f} times the
  work of pathwise for the same delta accuracy, and {lr_vega:.0f} times for vega; bump-and-revalue
  of the smooth estimator {bump_delta:.1f} times. A gamma from differences of pathwise deltas is
  {pw_gamma:.1f} times as efficient as a second difference of prices.
- **Adjoint.** A hand-written reverse-mode sweep in C++ gives the derivative with respect to
  every node of the leverage grid (22,000 to 89,000 inputs) and the seven scalar inputs for
  {adj0:.2f} times the cost of one price (median). Chained through the Dupire map to the SSVI
  parameters it gives vega by maturity bucket for {chain:.1f} prices. Bump-and-revalue of k inputs
  costs 2k + 1 prices.
- **Greeks model risk.** On {monthly} monthly snapshots the price spread between local
  volatility, the LSV line and Heston is {price_lo:.1f}% to {price_hi:.0f}% of the price (step 8);
  the delta spread along the LSV line alone is {line_lo:.0f}% to {line_hi:.0f}% of the delta. Models that agree on the price
  hedge differently, on every date: the delta spread exceeds three Monte Carlo errors in
  {above} of {total} cases. Moving from local to stochastic volatility shrinks |delta| on
  the down-and-in put, the double no-touch and the autocall, and raises it on the up-and-out
  call. The 3-month double no-touch has a median delta of {dnt_lv:.2f} under local volatility,
  {dnt_1:.2f} under LSV 1 and {dnt_h:.2f} under Heston. The forward-start call, homogeneous in
  spot, has no delta under Heston; it has one under local volatility ({fs_lv:.2f}) that
  shrinks along the LSV line ({fs_half:.2f} at 0.5): a sticky-strike artefact of the local
  volatility component.

No market prices of exotics are available: the spreads measure disagreement between models,
not which hedge is right.

## 1. Estimators and conventions

All Greeks are of the discretized model on the step 8 time grid (daily steps, full-truncation
Euler, leverage calibrated by the particle method and then frozen), in fractions of spot:
delta = ∂V/∂x₀ with x₀ the log-spot move and the local volatility fixed in absolute strike,
gamma = ∂²V/∂x₀², vega = ∂V/∂λ for a parallel scale λ of the leverage.

- **Smooth estimator.** Barriers are monitored by the Brownian-bridge survival probability of
  each step; the autocall draws its next step conditionally on not being called
  (Glasserman–Staum one-step survival, z = Φ⁻¹(u · P(stay))), with its last step in closed form.
  The payoff of every path is then Lipschitz in the inputs.
- **Pathwise** by forward-mode dual numbers (two tangents, x₀ and λ). **Likelihood ratio** on the
  raw estimator: score of the first step for delta, sum of the step scores for vega.
  **Vibrato** for the autocall. **Bump-and-revalue** of the smooth and of the raw estimator
  with common random numbers.
- **Adjoint.** A per-path tape and a hand-written backward sweep: value, x₀, λ, the five Heston
  inputs and the full leverage grid, plus any number of projections of the grid gradient.
  It equals the dual numbers to 1e-16 on every product, and satisfies Σ L ∂V/∂L = ∂V/∂λ.
- **SSVI vega buckets.** With L = σ_loc / √E[V | X] and E[V | X] held,
  ∂V/∂σ_loc = ∂V/∂L · L / σ_loc. The Jacobian of σ_loc in the SSVI parameters (θ by tenor,
  ρ, η, γ) comes from a complex step through the closed-form Dupire map. Bucket k is the
  derivative in the ATM volatility σ_k = √(θ_k / T_k); the buckets sum to the parallel vega.
  Checked against bumps of the surface (4–5 digits), Black–Scholes on a flat surface and the
  PDE on a regular one.

## 2. Benchmark

Three snapshots (2017-06-01 quiet; 2018-02-05 and 2020-03-16 stress) × six contracts × local
volatility and LSV 0.5: {cases} cases. Each estimator runs on 8 seeds of 100,000 paths; the
reference is bump-and-revalue of the smooth estimator on 20 million paths (4 batches), steps
1e-4 for delta and vega and 1e-3 for gamma. Run time {wall:.0f} minutes on 16 workers.

Efficiency = variance × CPU time, relative to pathwise for delta and vega and to the smooth
bump for gamma (median over cases; above 1 is worse):

{efficiency}

The adjoint gives the pathwise values; its cost is the time of the sweep. Of the 14 bias tests
above three standard errors, 7 are the autocall gamma, heavy-tailed at 100,000 paths, and 4 are
one 2020 forward-start delta shared by the pathwise, adjoint and both bump estimators on the
same seeds (a reference error from only 4 batches); the other 3 are isolated. No estimator
shows a systematic bias.

Cost of the adjoint, timed on 4 workers, best of three:

{cost}

**Against the PDE (local volatility).** The vegas agree within 2%, except the double no-touch
(3–11%); the deltas agree on 2020-03-16 and part on the two other dates:

{pde}

On SSVI surfaces the power-law skew makes the local skew singular as t → 0, so the value has
structure on the scale of the short-dated standard deviation and the delta depends on the size
of the move (GREEKS-PLAN, section 9). On a regular surface (γ = 0) Monte Carlo and PDE agree
within noise (tests). The PDE gamma on SSVI surfaces changes by a factor of up to 3.5 with the
grid step and is not a reference.

## 3. Greeks model risk

{dates} snapshots ({monthly} monthly 2015–2019 plus four stress dates), the five step 8 exotics,
local volatility, LSV 0.5 and 1, Heston and Black–Scholes (local volatility on a flat surface at
the ATM volatility of the maturity), all on the same 200,000 draws. The autocall is one note for
every model: principal plus the quarterly coupon fixed at the local-volatility fair coupon of
step 8. Run time {risk_wall:.0f} minutes on 16 workers.

Median over the monthly snapshots of the spread (max − min) relative to the local-volatility
value. Price: step 8, Heston and the five LSV mixes (autocall: fair coupon). Greeks: local
volatility, LSV 0.5 and LSV 1, and for delta also with Heston:

{spread}

![Deltas by model](figures/greeks-deltas.png)

Median delta by model:

{deltas}

Median parallel vega (derivative in the ATM volatilities, all tenors together):

{vegas}

Vega buckets of the 3-month double no-touch on 2017-06-01:

{buckets}

The parallel vegas disagree less than the deltas, but the buckets disagree more than their sum:
LSV moves part of the double no-touch vega onto the shorter tenors, with the opposite sign.

Stress dates, delta under local volatility → LSV 1 (Heston):

{stress}

## 4. Limitations

- Greeks of the discretized model: Euler bias carries over. For pure Heston (ξ above 1 on many
  dates, Feller condition violated) the daily Euler kernel differs from the step 8 QE prices by
  {bias_lo:+.0f}% to {bias_hi:+.0f}% (median by product); the spreads are therefore also given
  without Heston.
- Under LSV the Greeks hold the calibrated leverage fixed (and E[V | X] for the buckets): they
  are not the derivatives of a recalibrated model.
- Delta and gamma on SSVI surfaces depend on the size of the move; small-move and 1% Greeks are
  both reported.
- Gamma estimates of the autocall are heavy-tailed at 100,000 paths.
- No exotic market prices: model disagreement, not accuracy.

## 5. Reproduce

```
uv run --frozen python -m options_lab.build_greeks
uv run --frozen python -m options_lab.greeks_bench          (then --summary)
uv run --frozen python -m options_lab.greeks_risk           (then --summary)
uv run --frozen python -m options_lab.greeks_report
```
"""


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(REPO)}")
