"""Write the step 10 report (docs/ROUGH-REPORT.md) and its figures.

Reads data/rough/{net_report,calibration,roughness,ssr,exotics}.json, data/rough/train.npz and
the step 8 outputs data/exotics/{prices,ssr}.json. Statistics are over the 60 monthly snapshots
of 2015-2019; the four stress dates are shown apart, as in the step 8 and step 9 reports.
Run: `uv run --frozen python -m options_lab.rough_report`.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .ingest import ROOT  # noqa: E402
from .report import BLUE, GRID, INK, MUTED, ORANGE, style, table  # noqa: E402
from .rough_train import MATURITIES, Z  # noqa: E402
from .surfaces import STRESS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "ROUGH-REPORT.md"
FIGURES = REPO / "docs" / "figures"
STRESS_DATES = {d.isoformat() for d in STRESS}
SHORT = 3  # the first three maturities: 1, 2 and 4 weeks
PRODUCTS = ("dip", "uoc", "dnt", "fs", "ac_coupon")
PRODUCT_NAMES = {"dip": "Down-and-in put 100/80, 1y", "uoc": "Up-and-out call 100/120, 6m",
                 "dnt": "Double no-touch 85–115%, 3m", "fs": "Forward-start ATM call 3m→6m",
                 "ac_coupon": "Autocall 1y, fair coupon"}  # fmt: skip
STEP8_MODELS = ("lsv_0.00", "lsv_0.25", "lsv_0.50", "lsv_0.75", "lsv_1.00", "heston")
SSR_NAMES = {"lv_pde": "Local volatility", "heston": "Heston", "lsv_0.25": "LSV 0.25",
             "lsv_0.50": "LSV 0.5", "lsv_0.75": "LSV 0.75", "lsv_1.00": "LSV 1"}  # fmt: skip
EXAMPLE = "2017-06-01"


def load(name: str, root: Path = ROOT) -> dict:
    return json.loads((root / name).read_text(encoding="utf-8"))


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    return ([r for r in rows if r["date"] not in STRESS_DATES],
            [r for r in rows if r["date"] in STRESS_DATES])  # fmt: skip


def quartiles(values) -> tuple[float, float, float]:
    q1, med, q3 = np.quantile(np.asarray(values, float), [0.25, 0.5, 0.75])
    return float(q1), float(med), float(q3)


def fmt_q(values, scale: float = 1.0, digits: int = 2) -> str:
    q1, med, q3 = (scale * v for v in quartiles(values))
    return f"{med:.{digits}f} [{q1:.{digits}f}, {q3:.{digits}f}]"


# ------------------------------------------------------------------------ tables


def network_table(net: dict) -> str:
    test = net["test"]
    r = 100 * np.array(test["rmse_by_point"]).reshape(len(MATURITIES), len(Z))
    n = 100 * np.array(test["noise_by_point"]).reshape(len(MATURITIES), len(Z))
    excess = np.sqrt(np.maximum(r**2 - n**2, 0))
    rows = [["Test RMSE"] + [f"{v:.2f}" for v in np.median(r, 0)],
            ["Label noise"] + [f"{v:.2f}" for v in np.median(n, 0)],
            ["Network's own error"] + [f"{v:.2f}" for v in np.median(excess, 0)]]  # fmt: skip
    return table(["z"] + [f"{z:g}" for z in Z], rows)


def fit_table(monthly: list[dict]) -> str:
    rows = [
        ["Rough Bergomi, repriced by the simulator",
         fmt_q([c["rough_rmse"]["simulator"] for c in monthly], 100),
         fmt_q([c["rough_rmse"]["simulator_short"] for c in monthly], 100)],
        ["Rough Bergomi, network",
         fmt_q([c["rough_rmse"]["network"] for c in monthly], 100), "–"],
        ["Heston (step 8 parameters)",
         fmt_q([c["heston_rmse"]["all"] for c in monthly], 100),
         fmt_q([c["heston_rmse"]["short"] for c in monthly], 100)],
    ]  # fmt: skip
    return table(["Model", "All 72 points", "Up to 4 weeks"], rows, "lrr")


def params_table(monthly: list[dict], stress: list[dict]) -> str:
    p = np.array([c["network"]["params"] for c in monthly])
    rows = [["60 monthly dates (median [IQR])", fmt_q(p[:, 0], digits=3), fmt_q(p[:, 1]),
             fmt_q(p[:, 2]), "", ""]]  # fmt: skip
    for c in stress:
        h, eta, rho = c["network"]["params"]
        rows.append([c["date"], f"{h:.3f}", f"{eta:.2f}", f"{rho:.2f}",
                     f"{100 * c['rough_rmse']['simulator']:.2f}",
                     f"{100 * c['heston_rmse']['all']:.2f}"])  # fmt: skip
    return table(["Date", "H", "η", "ρ", "RMSE rough", "RMSE Heston"], rows, "lrrrrr")


def direct_table(cases: list[dict]) -> str:
    rows = []
    for c in cases:
        if "direct" not in c:
            continue
        n, d = c["network"], c["direct"]
        rows.append([c["date"], ", ".join(f"{v:.3f}" for v in n["params"]),
                     ", ".join(f"{v:.3f}" for v in d["params"]), f"{n['seconds']:.0f} s",
                     f"{d['seconds'] / 60:.1f} min"])  # fmt: skip
    return table(["Date", "Network (H, η, ρ)", "Direct Monte Carlo (H, η, ρ)", "Network time",
                  "Monte Carlo time"], rows, "lllrr")  # fmt: skip


def roughness_table(rough: dict, monthly: list[dict]) -> str:
    r, s = rough["realised"], rough["skew"]
    h = [c["network"]["params"][0] for c in monthly]
    rows = [
        ["Realised: structure function of log 30-day ATM vol, 2015–2019",
         f"{r['2015-2019']['H']:.2f}", "[{:.2f}, {:.2f}] (95%, blocks)".format(*r["2015-2019"]["ci95"])],
        ["Realised, 2020–2023 (period already read)", f"{r['2020-2023']['H']:.2f}",
         "[{:.2f}, {:.2f}] (95%, blocks)".format(*r["2020-2023"]["ci95"])],
        ["Skew term structure, H = 1/2 − γ (SSVI)", f"{s['median_H']:.2f}",
         "[{:.2f}, {:.2f}] (IQR); {} of {} at 0".format(*s["iqr"], s["at_bound"], s["dates"])],
        ["Calibration of rough Bergomi", f"{np.median(h):.3f}",
         "[{:.3f}, {:.3f}] (IQR)".format(*np.quantile(h, [0.25, 0.75]))],
    ]  # fmt: skip
    return table(["Estimate", "H", "Range"], rows, "lrl")


def ssr_table(ssr: dict, step8: dict) -> str:
    d = ssr["decision"]
    lo, hi = d["interval"]
    rows = [["Rough Bergomi", f"{d['median_ssr']:.2f}", "{:.2f}–{:.2f}".format(*d["iqr"]),
             "yes" if d["passes"] else "no"]]  # fmt: skip
    for k, name in SSR_NAMES.items():
        m = step8["decision"][k]
        rows.append([name, f"{m['median_ssr']:.2f}", "{:.2f}–{:.2f}".format(*m["iqr"]),
                     "yes" if m["passes"] else "no"])  # fmt: skip
    head = f"Passes [{lo:.2f}, {hi:.2f}]"
    return table(["Model", "Median SSR", "IQR", head], rows, "lrrl")


def exotic_rows(rough: dict, step8: dict, monthly_dates: list[str]) -> list[dict]:
    out = []
    for p in PRODUCTS:
        rel_lv, rel_h, inside, before, after = [], [], 0, [], []
        for d in monthly_dates:
            m = {k: step8[d]["models"][k][p][0] for k in STEP8_MODELS}
            r, lv = rough[d]["prices"][p][0], m["lsv_0.00"]
            lo, hi = min(m.values()), max(m.values())
            rel_lv.append(r / lv - 1)
            rel_h.append(r / m["heston"] - 1)
            inside += lo <= r <= hi
            before.append((hi - lo) / abs(lv))
            after.append((max(hi, r) - min(lo, r)) / abs(lv))
        out.append({"product": p, "vs_lv": float(np.median(rel_lv)),
                    "vs_heston": float(np.median(rel_h)), "inside": inside,
                    "dates": len(monthly_dates), "spread": float(np.median(before)),
                    "spread_with_rough": float(np.median(after))})  # fmt: skip
    return out


def exotics_table(rows: list[dict]) -> str:
    return table(
        ["Product", "Rough vs LV", "Rough vs Heston", "Inside step 8 range", "Step 8 spread",
         "With rough"],
        [[PRODUCT_NAMES[r["product"]], f"{100 * r['vs_lv']:+.1f}%",
          f"{100 * r['vs_heston']:+.1f}%", f"{r['inside']} of {r['dates']}",
          f"{100 * r['spread']:.1f}%", f"{100 * r['spread_with_rough']:.1f}%"] for r in rows],
        "lrrrrr",
    )  # fmt: skip


# ----------------------------------------------------------------------- figures


def figure_fit(cases: list[dict], path: Path, day: str = EXAMPLE) -> None:
    monthly, _ = split(cases)
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    x = np.arange(len(monthly))
    for key, label, color in (("simulator", "Rough Bergomi", BLUE), ("heston", "Heston", ORANGE)):
        y = [100 * (c["rough_rmse"]["simulator_short"] if key == "simulator"
                    else c["heston_rmse"]["short"]) for c in monthly]  # fmt: skip
        a.plot(x, y, color=color, lw=2, marker="o", ms=3)
        a.annotate(label, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                   color=INK, fontsize=9, va="center")  # fmt: skip
    years = [i for i, c in enumerate(monthly) if c["date"][5:7] == "01"]
    a.set_xticks(years, [monthly[i]["date"][:4] for i in years])
    a.set_ylabel("implied-vol RMSE, maturities ≤ 4 weeks\n(vol points)", color=MUTED, fontsize=9)
    a.set_xlim(-1, len(monthly) + 9)
    a.set_ylim(bottom=0)
    a.set_title("Fit to the short end of the SSVI surface, 60 monthly snapshots", color=INK,
                loc="left", fontsize=10)  # fmt: skip
    style(a, grid="y")
    c = {c["date"]: c for c in cases}[day]
    t = 100 * np.array(c["target"])[0]
    rb = 100 * np.array(c["simulator_iv"])[0]
    he = 100 * np.array(c["heston_iv"])[0]
    b.plot(Z, t, color=MUTED, lw=2, ls="--")
    b.plot(Z, rb, color=BLUE, lw=2, marker="o", ms=4)
    b.plot(Z, he, color=ORANGE, lw=2, marker="o", ms=4)
    for y, label in ((t, "SSVI target"), (rb, "Rough Bergomi"), (he, "Heston")):
        b.annotate(label, (Z[0], y[0]), xytext=(4, 4), textcoords="offset points", color=INK,
                   fontsize=9)  # fmt: skip
    b.set_xlabel("standardized log-moneyness z = k / √w(T)", color=MUTED, fontsize=9)
    b.set_ylabel("implied vol (%)", color=MUTED, fontsize=9)
    b.set_title(f"1-week smile on {day}", color=INK, loc="left", fontsize=10)
    style(b, grid="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_ssr(ssr: dict, step8: dict, path: Path) -> None:
    lo, hi = ssr["decision"]["interval"]
    rows = [("Rough Bergomi", ssr["decision"]["median_ssr"], ssr["decision"]["iqr"], BLUE)]
    rows += [(name, step8["decision"][k]["median_ssr"], step8["decision"][k]["iqr"], ORANGE)
             for k, name in SSR_NAMES.items()]  # fmt: skip
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.axvspan(lo, hi, color=GRID, alpha=0.8, lw=0)
    ax.annotate("realised 2015–2019, 95% interval", ((lo + hi) / 2, len(rows) - 0.4),
                ha="center", color=MUTED, fontsize=8)  # fmt: skip
    for i, (_name, med, iqr, color) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.hlines(y, *iqr, color=color, lw=6, alpha=0.3)
        ax.plot(med, y, "o", color=color, ms=8, mec="white", mew=1.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1])
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("skew stickiness ratio (median and IQR over 60 monthly snapshots)",
                  color=MUTED, fontsize=9)  # fmt: skip
    ax.set_title("Model SSR against the realised SSR (step 8 rule)", color=INK, loc="left",
                 fontsize=10)  # fmt: skip
    style(ax, grid="x")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------ report


def build(root: Path = ROOT) -> str:
    net = load("rough/net_report.json", root)
    cal = load("rough/calibration.json", root)["dates"]
    rough = load("rough/roughness.json", root)
    ssr = load("rough/ssr.json", root)
    ex = {d["date"]: d for d in load("rough/exotics.json", root)["dates"]}
    step8_prices = {d["date"]: d for d in load("exotics/prices.json", root)["dates"]}
    step8_ssr = load("exotics/ssr.json", root)
    train = np.load(root / "rough" / "train.npz")
    monthly, stress = split(cal)
    dates = [c["date"] for c in monthly]
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_fit(cal, FIGURES / "rough-fit.png")
    figure_ssr(ssr, step8_ssr, FIGURES / "rough-ssr.png")
    ex_rows = exotic_rows(ex, step8_prices, dates)
    by = {r["product"]: r for r in ex_rows}
    p = np.array([c["network"]["params"] for c in monthly])
    net_skew = [m["network_skew"] / m["ssvi_skew"] for m in split(ssr["models"])[0]]
    checks = [m["check"] for m in ssr["models"] if "check" in m]
    slope_gap = [abs(c["beta_network"] / c["beta_simulator"] - 1) for c in checks]
    return TEXT.format(
        sets=len(train["x"]), missing=int(np.isnan(train["iv"]).sum()),
        labels=train["iv"].size, label_seconds=float(np.median(train["seconds"])),
        epochs=net["epochs"], train_min=net["seconds"] / 60, n_train=net["sizes"][0],
        n_val=net["sizes"][1], n_test=net["sizes"][2],
        test=100 * net["test"]["rmse"], noise=100 * net["test"]["label_noise"],
        rb=100 * np.median([c["rough_rmse"]["simulator"] for c in monthly]),
        rb_short=100 * np.median([c["rough_rmse"]["simulator_short"] for c in monthly]),
        he=100 * np.median([c["heston_rmse"]["all"] for c in monthly]),
        he_short=100 * np.median([c["heston_rmse"]["short"] for c in monthly]),
        better=sum(c["rough_rmse"]["simulator"] < c["heston_rmse"]["all"] for c in monthly),
        monthly=len(monthly),
        net_sim=100 * max(c["network_vs_simulator"]["rmse"] for c in monthly),
        mc_err=100 * np.median([c["network_vs_simulator"]["mc_error"] for c in monthly]),
        fit_s=np.median([c["network"]["seconds"] for c in cal]),
        h_med=np.median(p[:, 0]), eta_med=np.median(p[:, 1]),
        rho_bound=int((p[:, 2] < -0.985).sum()), net_skew=np.median(net_skew),
        h_real=rough["realised"]["2015-2019"]["H"], h_skew=rough["skew"]["median_H"],
        ssr_rb=ssr["decision"]["median_ssr"], ssr_net=ssr["decision"]["median_ssr_network_skew"],
        ssr_lo=ssr["decision"]["interval"][0], ssr_hi=ssr["decision"]["interval"][1],
        ssr_asym=np.median(p[:, 0]) + 1.5,
        gap_rb=ssr["decision"]["interval"][0] - ssr["decision"]["median_ssr"],
        gap_lo=min(step8_ssr["decision"][k]["median_ssr"] for k in SSR_NAMES)
        - ssr["decision"]["interval"][1],
        gap_hi=max(step8_ssr["decision"][k]["median_ssr"] for k in SSR_NAMES)
        - ssr["decision"]["interval"][1],
        slope_lo=100 * min(slope_gap), slope_hi=100 * max(slope_gap),
        atm_lo=100 * min(c["rmse_vs_network"] for c in checks),
        atm_hi=100 * max(c["rmse_vs_network"] for c in checks),
        fs_lv=-100 * by["fs"]["vs_lv"], ac_lv=-100 * by["ac_coupon"]["vs_lv"],
        fs_out=by["fs"]["dates"] - by["fs"]["inside"],
        ssvi_rmse=0.33,
        network=network_table(net), fit=fit_table(monthly), params=params_table(monthly, stress),
        direct=direct_table(cal), roughness=roughness_table(rough, monthly),
        ssr_table=ssr_table(ssr, step8_ssr), exotics=exotics_table(ex_rows),
    )  # fmt: skip


TEXT = """# Rough volatility: rough Bergomi, neural calibration and the empirical tests — step 10 report

*Generated by `options_lab/rough_report.py` from the step 10 outputs. Plan and every change
made during the work: [ROUGH-PLAN.md](plans/ROUGH-PLAN.md) (section 8). This step adds new
modules only; the frozen study ([REPORT.md](REPORT.md)), step 8
([EXOTICS-REPORT.md](EXOTICS-REPORT.md)) and step 9 ([GREEKS-REPORT.md](GREEKS-REPORT.md)) are
not changed.*

## Summary

Step 8 found that no calibrated diffusive model (local volatility, LSV, Heston) reproduces how
the SPX smile moves with the spot. This step tests rough volatility: rough Bergomi, simulated
by the hybrid scheme in C++, calibrated to every SSVI surface through a neural network trained
on simulated prices.

- **Neural calibration.** A network trained on {sets:,} simulated parameter sets prices the
  72-point grid (1 week to 1 year) with a test error of {test:.2f} implied-vol points, against
  {noise:.2f} for the Monte Carlo noise of its own labels. A calibration takes {fit_s:.0f}
  seconds, against 1–2 minutes directly on the simulator, and lands on nearly the same parameters (H within 0.006 on three check dates).
- **Fit.** Rough Bergomi has three parameters on top of the forward variance curve read from
  the surface. Repriced by the simulator, it fits the SSVI surface with a median RMSE of
  {rb:.2f} vol points, against {he:.2f} for Heston; up to 4 weeks, {rb_short:.2f} against
  {he_short:.2f}. It wins on {better} of {monthly} monthly dates. The calibrated H is
  {h_med:.3f}.
- **Roughness.** Three estimates of H that share no method: {h_real:.2f} from the time series
  of ATM implied volatility, {h_skew:.2f} from the skew term structure and {h_med:.3f} from the
  calibration. All are far below 1/2, the Brownian value; they do not agree on one number.
- **Smile dynamics.** Under the step 8 rule, fixed before the reading, rough Bergomi **fails**:
  its median skew stickiness ratio is {ssr_rb:.2f}, outside the realised interval
  [{ssr_lo:.2f}, {ssr_hi:.2f}]. It is nevertheless the first model close to it: every step 8
  model lies between 2.05 and 2.92.
- **Exotics.** The forward-start call and the autocall coupon are {fs_lv:.0f}% and {ac_lv:.0f}%
  below local volatility, close to Heston. Adding the rough model widens the step 8
  model-risk range slightly.

No market prices of exotics are available: exotic prices measure disagreement between models,
not which one is right.

## 1. Model and method

- **Rough Bergomi** (Bayer, Friz and Gatheral, 2016):
  v_t = ξ₀(t) exp(η √(2H) ∫₀ᵗ (t − s)^(H − 1/2) dW_s − η² t^(2H) / 2), spot–vol correlation ρ.
  The forward variance curve ξ₀ is not a free input: it is the derivative in maturity of the
  variance-swap total variance of each SSVI surface (log-contract integral, checked against
  Fukasawa's formula to 1e-6).
- **Simulation.** Hybrid scheme of Bennedsen, Lunde and Pakkanen (κ = 1) in C++, with an exact
  compensator so that E[v_t] = ξ₀(t) on the grid. Each maturity has its own grid of 100 steps,
  because the scheme error depends on the number of steps, not on the maturity (the model is
  self-similar). Vanillas by conditional Monte Carlo (Romano–Touzi), antithetic pairs, one
  xoshiro256++ stream per pair.
- **Network.** The grid approach of Horvath, Muguruza and Tomas (2021): an MLP (4 × 256, ELU)
  maps (H, η, ρ, ξ₀ on 8 segments) to implied volatilities on 8 maturities × 9 standardized
  log-moneyness points z = k / √w_VS(T). Training set: {sets:,} Latin-hypercube draws over
  H ∈ [0.02, 0.5], η ∈ [0.5, 4], ρ ∈ [−0.99, −0.1], each curve a snapshot curve scaled,
  tilted and perturbed; 100,000 paths per set, {label_seconds:.1f} s per set at the median.
  {missing} of the {labels:,} labels fall outside the no-arbitrage bounds and are masked.
- **Calibration.** Least squares through the network (trust region, network Jacobian by
  automatic differentiation, five starts) to the SSVI implied volatilities of the grid. Every
  calibrated point is repriced by the simulator at 400,000 paths.

## 2. Network accuracy

{n_train:,} training, {n_val:,} validation and {n_test:,} test sets; early stopping after
{epochs} epochs ({train_min:.1f} minutes on 8 CPU threads). Median over maturities of the test
error by standardized moneyness, in implied-vol points:

{network}

In the deep put wing the error is almost all label noise: the network cannot be more precise
than its targets. Elsewhere it adds 0.06 to 0.13 points of its own (√(RMSE² − noise²)).

## 3. Fit to the SPX surface

Implied-volatility RMSE in vol points against the SSVI surface, median [IQR] over the
{monthly} monthly snapshots of 2015–2019. For scale, SSVI itself fits the raw quotes with a
median RMSE of {ssvi_rmse:.2f} vol point (step 8).

{fit}

![Rough Bergomi and Heston at the short end](figures/rough-fit.png)

The network and the simulator agree on every date to {net_sim:.2f} points at most (RMSE over
the grid), close to the Monte Carlo error of the repricing ({mc_err:.2f}). Calibrated
parameters, and the stress dates:

{params}

On three dates a direct calibration on the simulator (common random numbers, starting from
the network optimum) checks that the network does not miss the optimum:

{direct}

**ρ at its bound.** ρ sits at −0.99 on {rho_bound} of the {monthly} monthly dates: with one
constant correlation the model cannot produce the full observed skew. The 30-day skew of the
calibrated model is {net_skew:.2f} times the SSVI skew at the median. This is the known shortfall
of the three-parameter rough Bergomi on SPX; skew-dependent correlation or a second factor are
the usual remedies, outside the scope of this step.

## 4. Roughness: three estimates of H

{roughness}

- **Realised.** The structure function E|log σ_(t+Δ) − log σ_t|^q of the daily 30-day ATM
  implied volatility (q = 0.5 to 3, Δ = 1 to 50 sessions) scales as Δ^(qH) (Gatheral, Jaisson
  and Rosenbaum, 2018). Implied volatility is a smoothed average of future variance, which
  raises the measured H (Livieri, Mouti, Pallavicini and Rosenbaum, 2018). The estimate is above
  the 0.1 found on realised variance, as expected, and well below 1/2.
- **Skew.** Rough volatility predicts an ATM skew decaying as T^(H − 1/2). Between 1 week and
  1 year the SSVI skew decays as fast as the SSVI bound allows on a third of the dates
  (H = 0), 17 of them in 2017 and 2018.
- **Calibrated.** The calibration balances skew decay, curvature and level across the whole
  grid, and lands between the two.

All three reject H = 1/2. The pricing measure and the time series do not give the same H.

## 5. Smile dynamics: the skew stickiness ratio

SSR = β / skew, with β the one-day regression slope of the change of the 30-day ATM volatility
on the log return, and skew the 30-day ATM skew of the SSVI surface. The model SSR is computed
as in step 8: one trading day is simulated by the hybrid scheme; on each path the forward
variance curve conditional on that day is known in closed form, and the network prices the new
30-day ATM volatility from it. The nested computation (50,000 paths, each repriced) is what the
network makes possible. Rule fixed before the reading: the median over the 60 monthly
snapshots must lie inside the 95% interval of the realised SSR over 2015–2019.

{ssr_table}

![Model SSR against the realised SSR](figures/rough-ssr.png)

Rough Bergomi fails the rule, {gap_rb:.2f} below the interval; the diffusive models miss it by
{gap_lo:.2f} to {gap_hi:.2f} above.
Measured against its own skew instead of the SSVI skew, its SSR is {ssr_net:.2f}, inside the
interval; this variant was not the rule and does not change the verdict. The gap between the
two is the same skew shortfall as ρ at its bound. The short-maturity asymptotic of rough
volatility, SSR → H + 3/2 = {ssr_asym:.3f}, sits at the upper edge of the interval; at 30 days with the
calibrated parameters the model is far from that regime. On three check dates the simulator
repriced the new ATM volatility path by path: it agrees with the network to
{atm_lo:.2f}–{atm_hi:.2f} vol points and the two slopes differ by {slope_lo:.0f}–{slope_hi:.0f}%.

## 6. Exotics under rough Bergomi

The five step 8 products, 200,000 paths, daily steps with Brownian-bridge barrier monitoring,
on the {monthly} monthly snapshots. Medians; the step 8 range is local volatility, the four LSV
mixes and Heston, relative to local volatility:

{exotics}

On the products driven by the forward skew, the forward-start call and the autocall, rough
Bergomi sits close to Heston, far from local volatility: like any stochastic volatility model it
keeps the forward skew that local volatility flattens. The forward-start price falls outside the
step 8 range on {fs_out} dates. Unlike local volatility and LSV, rough Bergomi does not reprice
the vanillas exactly ({rb:.2f} points RMSE), so part of each gap is a vanilla gap.

## 7. Limitations

- The target is the SSVI surface, not the raw quotes; its power-law exponent is bounded, which
  bounds the skew-based H at 0.
- The network is trained on the model discretized at 100 steps per maturity. At the roughest
  corner of the box, under a stress curve, the median gap to 400 steps is 2.5 vol points and the
  90th percentile 5.1 (ROUGH-PLAN, section 8; distribution in the
  [validation report](VALIDATION-REPORT.md), section 3.5). The calibrated points (H about 0.08,
  η about 2.2) are near the middle corner of the pilot, where the median gap is 0.02 points on a
  quiet curve and 0.72 on a stress curve.
- The training set was generated in two runs (30,000 sets, then the remaining 34,000) because
  the machine was shared; a first network trained on the 30,000 sets gave the same conclusions
  (ROUGH-PLAN, section 8).
- ρ at its bound on most dates: the three-parameter model is misspecified on the skew level.
- Realised H from end-of-day implied volatility, biased upward; the 2020–2023 period was read
  before, for the hedging study.
- No exotic market prices: model disagreement, not accuracy.

## 8. Reproduce

```
uv sync --group rough
uv run --frozen python -m options_lab.build_rough
uv run --frozen python -m options_lab.varswap
uv run --frozen python -m options_lab.rough_train run     (resumable; then merge --chunks 64)
uv run --frozen python -m options_lab.rough_net
uv run --frozen python -m options_lab.rough_calib         (resumable, one file per date)
uv run --frozen python -m options_lab.roughness
uv run --frozen python -m options_lab.rough_ssr           (resumable)
uv run --frozen python -m options_lab.rough_exotics       (resumable)
uv run --frozen python -m options_lab.rough_report
```
"""


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(REPO)}")
