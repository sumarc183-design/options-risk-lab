"""Write the step 8 report (docs/EXOTICS-REPORT.md) and its figures.

Reads data/wide/surfaces.json, data/exotics/{prices,convergence,ssr}.json. Statistics are over
the 60 monthly snapshots of 2015-2019; the four stress dates are shown apart.
Run: `uv run --frozen python -m options_lab.exotics_report`.
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .exotics import MIXES, PRODUCTS  # noqa: E402
from .ingest import ROOT  # noqa: E402
from .report import BLUE, INK, MUTED, ORANGE, style, table  # noqa: E402
from .ssr import LABEL_READ  # noqa: E402
from .surfaces import STRESS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "EXOTICS-REPORT.md"
FIGURES = REPO / "docs" / "figures"
LINE = [f"lsv_{m:.2f}" for m in MIXES]
FITTED = ["heston", *LINE]
NAMES = {"black_scholes": "Black–Scholes (ATM)", "heston": "Heston", "lsv_0.00": "Local vol",
         **{f"lsv_{m:.2f}": f"LSV {m:.2f}" for m in MIXES[1:]}}  # fmt: skip
PRODUCT_NAMES = {
    "dip": "Down-and-in put 100/80, 1y",
    "uoc": "Up-and-out call 100/120, 6m",
    "dnt": "Double no-touch 85–115%, 3m",
    "fs": "Forward-start ATM call 3m→6m",
    "ac_coupon": "Autocall 1y, fair coupon",
}
UNIT = {"dip": "% of spot", "uoc": "% of spot", "dnt": "% of notional", "fs": "% of spot",
        "ac_coupon": "% a year"}  # fmt: skip
STRESS_DATES = {d.isoformat() for d in STRESS}


def load(name: str, root: Path = ROOT) -> dict:
    return json.loads((root / "exotics" / name).read_text(encoding="utf-8"))


def split(days: list[dict]) -> tuple[list[dict], list[dict]]:
    monthly = [d for d in days if d["date"] not in STRESS_DATES]
    return monthly, [d for d in days if d["date"] in STRESS_DATES]


def value(day: dict, model: str, product: str) -> float:
    return 100 * day["models"][model][product][0]


def pct(x: float, digits: int = 2) -> str:
    return f"{x:.{digits}f}"


# ------------------------------------------------------------------------ tables


def vanilla_table(days):
    rows = []
    for m in FITTED:
        g = np.array([d["vanilla_gap_bps"][m] for d in days])
        rows.append([NAMES[m], pct(np.median(g), 1), pct(np.quantile(g, 0.9), 1), pct(g.max(), 1)])
    return table(["Model", "Median", "90th pct", "Worst"], rows, "lrrr")


def price_table(days):
    models = ["black_scholes", *LINE, "heston"]
    rows = [[PRODUCT_NAMES[p], UNIT[p]] + [pct(np.median([value(d, m, p) for d in days]))
                                           for m in models] for p in PRODUCTS]  # fmt: skip
    return table(["Product", "Unit"] + [NAMES[m] for m in models], rows,
                 "ll" + "r" * len(models))  # fmt: skip


def spread_table(days):
    rows = []
    for p in PRODUCTS:
        s = np.array([d["spread"][p]["all"] for d in days]) * 1e4
        line = np.array([d["spread"][p]["mixing_line"] for d in days]) * 1e4
        lv = np.array([abs(d["models"]["lsv_0.00"][p][0]) for d in days])
        rel = np.array([d["spread"][p]["all"] for d in days]) / lv
        bs = np.array([d["spread"][p]["bs_minus_lv"] for d in days]) * 1e4
        rows.append([PRODUCT_NAMES[p], pct(np.median(s), 0), pct(np.quantile(s, 0.9), 0),
                     pct(np.median(line), 0), f"{100 * np.median(rel):.1f}%",
                     pct(np.median(bs), 0)])  # fmt: skip
    return table(["Product", "Spread, median (bp)", "90th pct", "Mixing line only",
                  "Relative to LV price", "BS − LV (bp)"], rows, "lrrrrr")  # fmt: skip


def stress_table(days):
    rows = []
    for d in sorted(days, key=lambda x: x["date"]):
        cells = [d["date"]]
        for p in PRODUCTS:
            lv, hi = value(d, "lsv_0.00", p), value(d, "lsv_1.00", p)
            cells.append(f"{lv:.2f} → {hi:.2f} ({1e4 * d['spread'][p]['all']:.0f})")
        rows.append(cells)
    return table(["Date"] + [PRODUCT_NAMES[p] for p in PRODUCTS], rows, "l" + "r" * 5)


def convergence_tables(conv):
    def row(c, label):
        v = c["values"]
        return [label] + [pct(100 * v[p][0]) for p in PRODUCTS] + [pct(c["vanilla_gap_bps"], 1),
                                                                     f"{c['seconds']:.0f}"]  # fmt: skip

    head = ["Setting"] + [PRODUCT_NAMES[p] for p in PRODUCTS] + ["Vanilla gap (bp)", "Seconds"]
    quiet = [c for c in conv if c["date"] == "2017-06-01" and c["mix"] == 0.5]
    base = dict(cal_paths=100_000, steps_per_day=1.0, nodes=241, scheme="euler")

    def differs(c):
        return {k for k, v in base.items() if c[k] != v} | (
            {"seeds"} if c["seeds"] != [1, 2] else set()
        )

    rows, seen = [], set()
    for c in quiet:
        d = differs(c)
        if d == {"cal_paths"}:
            label = f"{c['cal_paths']:,} calibration paths"
        elif d == {"seeds"}:
            label = f"seeds {c['seeds'][0]}/{c['seeds'][1]}"
        elif d == {"steps_per_day"}:
            label = f"{c['steps_per_day']:g} steps a day"
        elif d == {"nodes"}:
            label = f"{c['nodes']} grid nodes"
        elif not d:
            label = "default (100,000 / 1 a day / 241 nodes)"
        else:
            continue
        if label in seen:
            continue
        seen.add(label)
        rows.append(row(c, label))
    one = table(head, rows, "l" + "r" * (len(head) - 1))
    rows = []
    for c in conv:
        if c["date"] == "2017-06-01" and c["mix"] == 0.5 and c["scheme"] == "euler":
            continue
        name = "QE, 4 a day" if c["scheme"] == "qe" else "Euler, daily"
        rows.append(row(c, f"{c['date']}, mix {c['mix']:.1f}, {name}"))
    return one, table(head, rows, "l" + "r" * (len(head) - 1))


def ssr_tables(s):
    rows = []
    for y, r in s["realised_by_year"].items():
        tag = " (" + LABEL_READ + ")" if int(y) >= 2020 else ""
        rows.append([y + tag, pct(r["ssr"]), f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]",
                     str(r["pairs"]), pct(r["median_skew"])])  # fmt: skip
    for k, r in s["realised_pooled"].items():
        tag = " (" + LABEL_READ + ")" if k.startswith("2020") else ""
        rows.append([f"**{k}{tag}**", f"**{r['ssr']:.2f}**",
                     f"**[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]**", str(r["pairs"]),
                     pct(r["median_skew"])])  # fmt: skip
    realised = table(["Year", "SSR", "95% interval", "Session pairs", "Median 30-day skew"], rows,
                     "lrrrr")  # fmt: skip
    rows = []
    for k in ["lv_pde", "heston", *LINE]:
        r = s["decision"][k]
        name = "Local vol (PDE)" if k == "lv_pde" else NAMES[k] + (" (Monte Carlo)" if k ==
                                                                    "lsv_0.00" else "")  # fmt: skip
        rows.append([name, pct(r["median_ssr"]), f"[{r['iqr'][0]:.2f}, {r['iqr'][1]:.2f}]",
                     "yes" if r["passes"] else "no"])  # fmt: skip
    decision = table(["Model", "Median SSR", "Interquartile range", "Passes"], rows, "lrrl")
    stress = []
    for m in s["models"]:
        if m["date"] in STRESS_DATES:
            stress.append([m["date"], pct(m["lv_pde"]["ssr"]), pct(m["heston"]["ssr"]),
                           pct(m["lsv_0.50"]["ssr"]), pct(m["lsv_1.00"]["ssr"])])  # fmt: skip
    stress = table(["Date", "Local vol", "Heston", "LSV 0.50", "LSV 1.00"], sorted(stress),
                   "lrrrr")  # fmt: skip
    return realised, decision, stress


# ----------------------------------------------------------------------- figures


def figure_line(days, path: Path) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(14, 3.6))
    x = np.array(MIXES)
    for ax, p in zip(axes, PRODUCTS, strict=True):
        rel = np.array([[1e4 * (d["models"][m][p][0] - d["models"]["lsv_0.00"][p][0])
                         for m in LINE] for d in days])  # fmt: skip
        q1, med, q3 = np.quantile(rel, [0.25, 0.5, 0.75], axis=0)
        ax.fill_between(x, q1, q3, color=BLUE, alpha=0.18, lw=0)
        ax.plot(x, med, color=BLUE, lw=2, marker="o", ms=5)
        h = np.array([1e4 * (d["models"]["heston"][p][0] - d["models"]["lsv_0.00"][p][0])
                      for d in days])  # fmt: skip
        ax.plot([1.12], [np.median(h)], "D", color=ORANGE, ms=7, mec="white", mew=1.5)
        ax.annotate("Heston", (1.12, np.median(h)), xytext=(4, 6), textcoords="offset points",
                    color=MUTED, fontsize=8)  # fmt: skip
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(list(MIXES), ["LV", ".25", ".5", ".75", "1"])
        ax.set_xlim(-0.08, 1.3)
        ax.set_title(PRODUCT_NAMES[p], color=INK, loc="left", fontsize=9)
        style(ax, grid="y")
    axes[0].set_ylabel("bp against local vol\n(coupon: bp a year)", color=MUTED, fontsize=9)
    fig.suptitle("Exotic prices along the LSV mixing line, against local volatility: median and"
                 " interquartile band over 60 monthly snapshots, 2015–2019", color=INK,
                 fontsize=10, x=0.01, ha="left")  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_ssr(s, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True,
                                      gridspec_kw={"width_ratios": [1.3, 1]})  # fmt: skip
    years = list(s["realised_by_year"])
    lo, hi = s["realised_pooled"]["2015-2019"]["ci95"]
    for ax in (left, right):
        ax.axhspan(lo, hi, color=BLUE, alpha=0.12, lw=0)
        ax.axhline(1, color=MUTED, lw=1, ls=":")
        ax.axhline(2, color=MUTED, lw=1, ls=":")
    for i, y in enumerate(years):
        r = s["realised_by_year"][y]
        colour = BLUE if int(y) < 2020 else MUTED
        left.plot([i, i], r["ci95"], color=colour, lw=2, solid_capstyle="round")
        left.plot(i, r["ssr"], "o", color=colour, ms=7)
    left.set_xticks(range(len(years)), years)
    left.set_title("Realised SSR by year, 95% block-bootstrap interval (grey: already read)",
                   color=INK, loc="left", fontsize=9)  # fmt: skip
    left.text(-0.4, 1.02, "sticky strike", color=MUTED, fontsize=8)
    left.text(-0.4, 2.02, "short-dated local vol", color=MUTED, fontsize=8)
    keys = ["heston", "lv_pde", *LINE[1:]]
    labels = ["Heston", "Local vol", "LSV .25", "LSV .5", "LSV .75", "LSV 1"]
    for i, k in enumerate(keys):
        r = s["decision"][k]
        right.plot([i, i], r["iqr"], color=ORANGE, lw=2, solid_capstyle="round")
        right.plot(i, r["median_ssr"], "D", color=ORANGE, ms=7, mec="white", mew=1.5)
    right.set_xticks(range(len(keys)), labels)
    right.set_title("Model SSR, median and interquartile range, 60 snapshots", color=INK,
                    loc="left", fontsize=9)  # fmt: skip
    right.text(len(keys) - 0.5, hi + 0.03, "realised 2015–2019, 95%", color=BLUE, fontsize=8,
               ha="right")  # fmt: skip
    left.set_ylabel("SSR (30-day ATM)", color=MUTED)
    for ax in (left, right):
        style(ax, grid="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------ report


def build(root: Path = ROOT) -> str:
    surfaces = json.loads((root / "wide" / "surfaces.json").read_text())["summary"]
    prices, conv, s = (
        load("prices.json", root),
        load("convergence.json", root),
        load("ssr.json", root),
    )
    monthly, stress = split(prices["dates"])
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_line(monthly, FIGURES / "exotics-mixing-line.png")
    figure_ssr(s, FIGURES / "ssr.png")
    quiet, schemes = convergence_tables(conv)
    realised, decision, ssr_stress = ssr_tables(s)
    spread = {p: np.median([d["spread"][p]["all"] for d in monthly]) * 1e4 for p in PRODUCTS}
    rel = {p: 100 * np.median([d["spread"][p]["all"] / abs(d["models"]["lsv_0.00"][p][0])
                               for d in monthly]) for p in PRODUCTS}  # fmt: skip
    gaps = {m: np.median([d["vanilla_gap_bps"][m] for d in monthly]) for m in FITTED}
    pooled = s["realised_pooled"]
    return TEXT.format(
        dates=len(prices["dates"]), monthly=len(monthly),
        iv_rmse=100 * surfaces["median_iv_rmse"], iv_p95=100 * surfaces["p95_iv_rmse"],
        longest=surfaces["median_longest_days"],
        line_gap_lo=min(gaps[m] for m in LINE), line_gap_hi=max(gaps[m] for m in LINE),
        heston_gap=gaps["heston"],
        dip=spread["dip"], dip_rel=rel["dip"], fs=spread["fs"], fs_rel=rel["fs"],
        dnt=spread["dnt"], ac=spread["ac_coupon"], ac_rel=rel["ac_coupon"],
        seconds=prices["summary"]["median_seconds_per_date"],
        vanilla=vanilla_table(monthly), prices=price_table(monthly), spread=spread_table(monthly),
        stress=stress_table(stress), quiet=quiet, schemes=schemes,
        realised=realised, decision=decision, ssr_stress=ssr_stress,
        r_dev=pooled["2015-2019"]["ssr"], r_lo=pooled["2015-2019"]["ci95"][0],
        r_hi=pooled["2015-2019"]["ci95"][1], r_read=pooled["2020-2023"]["ssr"],
        heston_ssr=s["decision"]["heston"]["median_ssr"], lv_ssr=s["decision"]["lv_pde"]["median_ssr"],
        lsv_lo=s["decision"]["lsv_0.25"]["median_ssr"], lsv_hi=s["decision"]["lsv_1.00"]["median_ssr"],
    )  # fmt: skip


TEXT = """# Exotics and model risk — step 8 report

*Generated by `options_lab/exotics_report.py` from the step 8 outputs. Plan, decision rule and
every change made during the work: [EXOTICS-PLAN.md](plans/EXOTICS-PLAN.md) (section 11). This
step adds new modules only; the frozen hedging and risk study ([REPORT.md](REPORT.md)) is not
changed.*

## Summary

Several models can reprice the same SPX vanilla surface. This step measures how far they
disagree on path-dependent products, and tests which of them moves the smile with the index the
way the market does.

- **Model risk on exotics.** On {monthly} monthly SSVI snapshots (2015–2019), Heston and the
  local-stochastic volatility (LSV) line from pure local volatility to full stochastic volatility
  reprice the vanillas within {line_gap_lo:.0f}–{line_gap_hi:.0f} bp of the forward (median; Heston,
  which cannot fit the surface exactly, {heston_gap:.0f} bp). On the exotics the median spread
  between them is {dip:.0f} bp of spot on a 1-year down-and-in put ({dip_rel:.0f}% of its price),
  {dnt:.0f} bp on a 3-month double no-touch, {fs:.0f} bp on a forward-start call ({fs_rel:.0f}%)
  and {ac:.0f} bp a year on the fair coupon of a 1-year autocall ({ac_rel:.0f}%). Moving from
  local volatility to full LSV raises the down-and-in put on every date and the up-and-out call
  on all but one, and lowers the forward-start call and the autocall coupon on every date; the
  double no-touch has no stable direction.
- **Smile dynamics.** The realised skew stickiness ratio (SSR) of the 30-day smile is
  **{r_dev:.2f}** over 2015–2019 (95% interval [{r_lo:.2f}, {r_hi:.2f}]) and {r_read:.2f} over
  2020–2023 (period already read for another question). Under the decision rule fixed in advance,
  **no model passes**: Heston {heston_ssr:.2f}, local volatility {lv_ssr:.2f}, LSV with a
  stochastic part (mix 0.25 to 1) {lsv_lo:.2f} to {lsv_hi:.2f}. Calibrated diffusive models move the at-the-money volatility too
  much with the index; adding stochastic volatility to the LSV line makes it worse, not better.
  Rough volatility, block 3 of the extension, is the natural next candidate.

No market prices of exotics are available: the spreads measure disagreement between models,
not which price is right. The SSR test is the empirical anchor.

## 1. Surfaces and models

- **Data.** A second screen for this step only: the frozen rules with wider bounds, 7 to 400
  days and |log(K/F)| ≤ 0.30 (`options_lab/wide.py`).
- **Surfaces.** SSVI with a power-law φ on {dates} dates: the first session of each month of
  2015–2019 and four stress dates (2015-08-24, 2018-02-05, 2020-03-16, 2022-06-13). Median
  implied-volatility RMSE {iv_rmse:.2f} vol point (95th percentile {iv_p95:.2f}); median longest
  expiry {longest:.0f} days. η and γ sit at their bounds on about a third of the dates, a known
  limit of the power-law form.
- **Local volatility.** Closed-form Dupire in total variance on SSVI (`localvol.py`); a
  Crank–Nicolson PDE with Rannacher start (`pde.py`) and the Monte Carlo agree on vanillas and
  barriers.
- **LSV.** Heston-type variance times a leverage L(t, S) calibrated by the particle method
  (kernel regression of E[V | X], `cpp/lsv/`), vol-of-vol scaled by a mixing factor in
  {{0, 0.25, 0.5, 0.75, 1}}: 0 is pure local volatility. Full-truncation Euler at daily steps,
  100,000 calibration and 200,000 pricing paths, antithetic, Brownian-bridge barrier correction;
  E[V | X] is floored at 1% of the mean of V. Heston is fitted to the same SSVI surface and
  simulated with QE. Black–Scholes uses the ATM volatility of each product's maturity and is a
  reference only. Median run time {seconds:.0f} s per date for all models.

Vanilla repricing gap after calibration, largest |Monte Carlo − SSVI| over calls at 80–120% of
the forward and 3, 6 and 12 months (bp of the forward), {monthly} snapshots:

{vanilla}

## 2. Exotic prices across models

Median price over the {monthly} snapshots:

{prices}

Spread between the models that reprice the surface (Heston and the five LSV points), bp of spot
(coupon: bp a year), with the spread on the mixing line alone and Black–Scholes against local
volatility:

{spread}

![Exotic prices along the mixing line](figures/exotics-mixing-line.png)

Stress dates, local volatility → full LSV, and in brackets the spread over all fitted models (bp):

{stress}

## 3. Convergence and numerical checks

Tests (`tests/test_lsv.py`, `tests/test_pde.py`): flat local volatility gives Black–Scholes;
LSV with L ≡ 1 gives the Heston Fourier price; the calibration reprices the surface for mixes
0, 0.5 and 1; Monte Carlo and PDE agree on barriers and the double no-touch under local
volatility.

On 2017-06-01, mix 0.5, one setting changed at a time (prices in the units of section 2):

{quiet}

Euler at daily steps against QE at four steps a day:

{schemes}

On the quiet date the settings move prices by a few bp, far less than the model spread, except
on the double no-touch, where they span 0.25 point of notional against a median model spread of
0.33 point. On the stress dates the two schemes differ by up to 1.6 points on the double
no-touch and 0.8 point of coupon, the same order as the model spread on those dates: a
limitation of the stress-date figures.

## 4. Smile dynamics: the skew stickiness ratio

SSR = (change of the 30-day ATM volatility per unit log-return) / (30-day ATM skew,
∂σ/∂ log K). Sticky strike gives 1; short-dated local volatility about 2, more when the skew
term structure is steep: (2 − γ)/(1 − γ) for a power-law skew T^−γ, a result checked in the
tests.

- **Realised.** Each session, a weighted quadratic is fitted to out-of-the-money implied
  volatilities near the money of every expiry of 10–70 days; level and slope are interpolated to
  30 days. SSR = Σ dσ_t r_t / Σ skew_(t−1) r_t² over consecutive sessions, 95% interval by moving
  blocks of 20 sessions.
- **Model.** The slope of each model's own one-day regression: the state moves to
  (x ± h, V ± ρξh/L) with h one daily standard deviation, since E[dV | d log S] = ρξ d log S / L.
  Local volatility by PDE, Heston by Fourier, LSV by Monte Carlo with common random numbers.
- **Decision rule (fixed before the reading).** A model passes if its median SSR over the monthly
  2015–2019 snapshots lies inside the 95% interval of the realised SSR over 2015–2019.

{realised}

{decision}

![Realised and model SSR](figures/ssr.png)

Stress dates:

{ssr_stress}

Local volatility by Monte Carlo agrees with the PDE within 0.04 on every date. The model slope
depends on the bump: a vanishing bump is ill-posed on SSVI surfaces, whose power-law skew makes
local volatility singular as t → 0. Every variant tried (bumps of 0.1% to 1%, spot alone or with
the variance) put the models between 1.9 and 3.3, above the realised interval.

## 5. Limitations

- No exotic market prices: model disagreement, not accuracy.
- SSVI is smooth but coarser than slice-by-slice SVI; local volatility inherits its wing errors
  and its singular short end.
- The Heston fit is at a parameter bound on several dates (ξ = 1.5, ρ near −1 in March 2020).
- Euler and QE differ on stress dates by as much as the model spread.
- The realised SSR uses end-of-day quotes and one maturity (30 days).
- 2020–2023 had been read for the hedging and risk study before this step; it is reported apart.

## 6. Reproduce

```
uv run --frozen python -m options_lab.wide 2015 ... 2023       (one year per command)
uv run --frozen python -m options_lab.surfaces
uv run --frozen python -m options_lab.build_lsv
uv run --frozen python -m options_lab.exotics run
uv run --frozen python -m options_lab.exotics convergence
uv run --frozen python -m options_lab.ssr
uv run --frozen python -m options_lab.exotics_report
```
"""


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(REPO)}")
