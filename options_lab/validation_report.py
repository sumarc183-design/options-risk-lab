"""Write the model validation report (docs/VALIDATION-REPORT.md), PLAN step 7.

The research reports ask what the models say about the market; this report asks whether each
component does what it claims, in the order a model validation team would: implementation
against independent references, calibration quality and stability, outcome analysis, then a
register of findings with a severity and a condition of use.

Reads only local outputs already written by the pipeline (data/pilot, data/hedging,
data/exotics, data/greeks, data/rough, data/wide); it runs no new pricing.
Run: `uv run --frozen python -m options_lab.validation_report`.
"""

import json
from pathlib import Path

import duckdb
import numpy as np

from . import exotics_report, freeze, greeks_report, report, rough_report
from .heston_fit import HIGH, LOW
from .ingest import ROOT
from .report import ci, pick, table

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "VALIDATION-REPORT.md"
PERIODS = (*report.PERIODS, report.TEST)
HESTON_PARAMS = ("v0", "kappa", "theta", "xi", "rho")
SYMBOLS = {"v0": "v0", "kappa": "κ", "theta": "θ", "xi": "ξ", "rho": "ρ"}
MC_YEARS = (2016, 2017, 2018)
PILOT_YEARS = range(2015, 2024)
JOINT_YEARS = (2016, 2017, 2018)
ROUGH_CORNERS = {"rough_steep": "H 0.03, η 3.5, ρ −0.95", "mid": "H 0.1, η 1.9, ρ −0.8",
                 "smooth": "H 0.45, η 1.0, ρ −0.4"}  # fmt: skip


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ data and surfaces


def parity_table(root: Path = ROOT) -> str:
    rows = []
    for y in PILOT_YEARS:
        s = _json(root / "pilot" / str(y) / "summary.json")
        f = _json(root / "pilot" / str(y) / "svi.json")["summary"]
        rows.append([y, f"{s['rows']:,}", f"{100 * s['median_abs_vendor_gap']:.2f}",
                     f"{s['discount_projections'] / s['slices']:.0%}",
                     f"{f['slices']:,}", f["failed"], f"{100 * f['median_iv_rmse']:.2f}",
                     f["negative_density"],
                     f"{f['negative_calendar_gap']} / {f['adjacent_comparisons']:,}"])  # fmt: skip
    head = ["Year", "Quotes inverted", "Median gap to vendor IV (vol pt)",
            "Slices with projected discount", "SVI slices", "Failed", "SVI median RMSE (vol pt)",
            "Butterfly flags", "Calendar crossings"]  # fmt: skip
    return table(head, rows)


def joint_table(root: Path = ROOT) -> str:
    rows = []
    for y in JOINT_YEARS:
        s = _json(root / "pilot" / str(y) / "ssvi.json")["summary"]
        p = _json(root / "pilot" / str(y) / "projected.json")["summary"]
        rows.append([y, s["sessions"], s["failed_days"], s["negative_density"],
                     f"{s['raw_crossings_matched']} → {s['joint_crossings_matched']}",
                     f"{100 * s['median_rmse']:.2f}", f"{p['shifted']} / {p['slices']:,}",
                     p["fallback_days"], f"{100 * p['median_rmse']:.2f}",
                     f"{p['min_calendar_gap']:.1e}"])  # fmt: skip
    head = ["Year", "Sessions", "SSVI failed days", "SSVI butterfly flags",
            "Calendar crossings, raw → SSVI", "SSVI median RMSE (vol pt)",
            "Projected: slices shifted", "Fallback days", "Projected median RMSE (vol pt)",
            "Smallest calendar gap"]  # fmt: skip
    return table(head, rows)


# ------------------------------------------------------------------ Monte Carlo


def mc_rows(root: Path = ROOT) -> list[dict]:
    out = []
    for y in MC_YEARS:
        d = _json(root / "pilot" / str(y) / "mc.json")
        for r in d["runs"]:
            out.append({"year": y, **r["summary"]})
        for c in d["coarse_rechecks"]:
            out.append({"year": y, "recheck": True, **c})
    return out


def mc_table(rows: list[dict]) -> str:
    body = []
    for r in rows:
        if r.get("recheck"):
            continue
        body.append([r["year"], r["steps"], r["contracts"], f"{r['rmse_bps']:.2f}",
                     f"{r['max_error_bps']:.2f}", f"{r['median_se_bps']:.2f}",
                     f"{r['outside_95']} ({r['outside_95'] / r['contracts']:.1%})",
                     r["outside_4se"], f"{r['paths_per_second'] / 1e6:.2f}"])  # fmt: skip
    head = ["Year", "Steps", "Contracts", "RMSE (bp)", "Max (bp)", "Median s.e. (bp)",
            "Outside 95% (share)", "Beyond 4 s.e.", "Million paths / s"]  # fmt: skip
    return table(head, body)


def recheck_table(rows: list[dict]) -> str:
    body = [[r["year"], r["day"], r["tenor_days"], f"{r['strike']:.3f}", r["steps"],
             r["replications"], f"{1e4 * r['mean_error']:+.2f}", f"{1e4 * r['se']:.2f}",
             f"{r['mean_error'] / r['se']:+.1f}"]
            for r in rows if r.get("recheck")]  # fmt: skip
    head = ["Year", "Day", "Days to expiry", "K / F", "Steps", "Replications",
            "Mean error (bp)", "s.e. (bp)", "Error / s.e."]  # fmt: skip
    return table(head, body)


# ------------------------------------------------------------------ Heston stability


def heston_daily(period: str, root: Path = ROOT) -> dict[str, np.ndarray]:
    path = (root / "hedging" / period / "heston_daily.parquet").as_posix()
    cols = ", ".join(HESTON_PARAMS)
    q = f"SELECT {cols} FROM '{path}' WHERE kappa IS NOT NULL ORDER BY quote_date"
    return {k: np.asarray(v, dtype=float) for k, v in duckdb.sql(q).fetchnumpy().items()}


def heston_stability(root: Path = ROOT) -> list[dict]:
    out = []
    for period, name in PERIODS:
        p = heston_daily(period, root)
        x = np.column_stack([p[k] for k in HESTON_PARAMS])
        rel = np.minimum(x - LOW, HIGH - x) / (HIGH - LOW)
        at = rel < 1e-4
        feller = 2 * p["kappa"] * p["theta"] < p["xi"] ** 2
        out.append({
            "period": name, "sessions": len(x),
            "at_bound": {k: float(at[:, i].mean()) for i, k in enumerate(HESTON_PARAMS)},
            "upper": {k: float((HIGH[i] - x[:, i] < 1e-4 * (HIGH[i] - LOW[i])).mean())
                      for i, k in enumerate(HESTON_PARAMS)},
            "any_bound": float(at.any(axis=1).mean()), "feller": float(feller.mean()),
            "d_rho": float(np.median(np.abs(np.diff(p["rho"])))),
            "d_xi": float(np.median(np.abs(np.diff(p["xi"])))),
            "d_kappa": float(np.median(np.abs(np.diff(p["kappa"])))),
            "d_vol0": float(np.median(np.abs(np.diff(np.sqrt(p["v0"]))))),
            "d_volbar": float(np.median(np.abs(np.diff(np.sqrt(p["theta"]))))),
        })  # fmt: skip
    return out


def stability_table(stab: list[dict]) -> str:
    rows = []
    for s in stab:
        rows.append([s["period"], s["sessions"], f"{s['any_bound']:.0%}",
                     *[f"{s['at_bound'][k]:.0%}" for k in HESTON_PARAMS],
                     f"{s['feller']:.0%}", f"{s['d_rho']:.3f}", f"{s['d_xi']:.3f}",
                     f"{s['d_kappa']:.2f}", f"{100 * s['d_vol0']:.2f}",
                     f"{100 * s['d_volbar']:.2f}"])  # fmt: skip
    head = ["Period", "Sessions", "Any bound", *[f"{SYMBOLS[k]} at bound" for k in HESTON_PARAMS],
            "Feller violated", "Median daily |Δρ|", "Median daily |Δξ|", "Median daily |Δκ|",
            "Median daily |Δ√v0| (vol pt)", "Median daily |Δ√θ| (vol pt)"]  # fmt: skip
    return table(head, rows)


# ------------------------------------------------------------------ rough discretization


def rough_pilot(root: Path = ROOT) -> list[dict]:
    cases = _json(root / "rough" / "pilot.json")["cases"]
    by = {(c["name"], c["date"], c["steps"]): c for c in cases if c["seed"] == 1}
    out = []
    for name in ROUGH_CORNERS:
        for day in ("2017-06-01", "2020-03-16"):
            ref = by[(name, day, 400)]
            a, b = np.array(by[(name, day, 100)]["iv"]), np.array(ref["iv"])
            ea, eb = np.array(by[(name, day, 100)]["err"]), np.array(ref["err"])
            gap = np.abs(a - b)
            noise = np.sqrt(ea**2 + eb**2)
            i = np.unravel_index(np.nanargmax(gap), gap.shape)
            out.append({"name": name, "date": day, "median": float(np.nanmedian(gap)),
                        "p90": float(np.nanpercentile(gap, 90)), "max": float(gap[i]),
                        "max_noise": float(noise[i]), "max_week": round(52 * rough_report.MATURITIES[i[0]]),
                        "max_z": rough_report.Z[i[1]],
                        "beyond": float(np.nanmean(gap > 3 * noise))})  # fmt: skip
    return out


def rough_pilot_table(rows: list[dict]) -> str:
    body = [[ROUGH_CORNERS[r["name"]], r["date"], f"{100 * r['median']:.2f}",
             f"{100 * r['p90']:.2f}",
             f"{100 * r['max']:.2f} ± {100 * r['max_noise']:.2f} ({r['max_week']}w, z {r['max_z']:g})",
             f"{r['beyond']:.0%}"] for r in rows]  # fmt: skip
    head = ["Corner", "Curve", "Median", "90th pct", "Largest (MC error; where)",
            "Points beyond 3 MC errors"]  # fmt: skip
    return table(head, body, "llrrrr")


# ------------------------------------------------------------------ outcomes


def backtest_summary(root: Path = ROOT) -> tuple[str, dict]:
    rows, test = [], {}
    for period, name in PERIODS:
        r = report.load(period, "risk.json", root)
        full = [b for b in r["backtests"] if b["period"] == "all" and b["reval"] == "full"]
        for method in ("fhs", "mc"):
            bs = [b for b in full if b["method"] == method]
            k95 = sum(b["var95"]["p_kupiec"] < 0.05 for b in bs)
            k99 = sum(b["var99"]["p_kupiec"] < 0.05 for b in bs)
            cc = sum(b["var95"]["p_cc"] < 0.05 for b in bs)
            es = sum(b["es975"]["p"] < 0.05 for b in bs)
            hits = sum(b["var95"]["hits"] for b in bs)
            exp = sum(b["var95"]["expected"] for b in bs)
            rows.append([name, method.upper(), len(bs), f"{hits} / {exp:.0f}",
                         f"{k95} / {len(bs)}", f"{k99} / {len(bs)}", f"{cc} / {len(bs)}",
                         f"{es} / {len(bs)}"])  # fmt: skip
            if period == "test" and method == "fhs":
                m2 = [b for b in bs if b["hedge"] == "m2"]
                test = {
                    "hits": sum(b["var95"]["hits"] for b in m2),
                    "expected": sum(b["var95"]["expected"] for b in m2),
                    "books": len(m2),
                }
    head = ["Period", "Method", "Books", "VaR 95% hits / expected (all books)",
            "Kupiec 95% rejects", "Kupiec 99% rejects", "Christoffersen 95% rejects",
            "ES Z2 rejects"]  # fmt: skip
    return table(head, rows), test


def hedging_outcomes(root: Path = ROOT) -> dict:
    out = {}
    for period, _ in PERIODS:
        b = report.load(period, "backtest.json", root)["comparisons"]
        for pair in ("m4-m2", "m3-m2", "m1-m2"):
            out[(period, pair)] = pick(b, kind="straddle", pair=pair, period="all", **report.MAIN)
    return out


def hedging_table(h: dict) -> str:
    rows = [[name, ci(h[(p, "m1-m2")]), ci(h[(p, "m3-m2")]), ci(h[(p, "m4-m2")])]
            for p, name in PERIODS]  # fmt: skip
    head = ["Period", "M1 − M2 (ATM BS)", "M3 − M2 (Heston dV/dF)", "M4 − M2 (Heston min. var.)"]
    return table(head, rows, "lrrr")


# ------------------------------------------------------------------ report


def build(root: Path = ROOT) -> str:
    manifest = freeze.check()
    mc = mc_rows(root)
    runs = [r for r in mc if not r.get("recheck")]
    outside = sum(r["outside_95"] for r in runs) / sum(r["contracts"] for r in runs)
    worst = min((r for r in mc if r.get("recheck")), key=lambda r: r["mean_error"] / r["se"])
    fine = [r for r in mc if r.get("recheck") and r["day"] == worst["day"] and r["steps"] >= 128]
    stab = heston_stability(root)
    pilot = rough_pilot(root)
    pm = {(r["name"], r["date"]): r for r in pilot}
    backs, test_bt = backtest_summary(root)
    hedge = hedging_outcomes(root)

    prices = exotics_report.load("prices.json", root)
    monthly8, _ = exotics_report.split(prices["dates"])
    gaps = {m: np.median([d["vanilla_gap_bps"][m] for d in monthly8])
            for m in exotics_report.FITTED}  # fmt: skip
    bench = greeks_report.load("greeks/benchmark.json", root)
    net = rough_report.load("rough/net_report.json", root)
    cal = rough_report.load("rough/calibration.json", root)["dates"]
    rmonthly, _ = rough_report.split(cal)
    params = np.array([c["network"]["params"] for c in rmonthly])
    oos = pick(report.load("test", "oos.json", root)["summary"], period="all", horizon=1)
    svi = [_json(root / "pilot" / str(y) / "svi.json")["summary"] for y in PILOT_YEARS]
    crossings = sum(s["negative_calendar_gap"] for s in svi)
    pairs = sum(s["adjacent_comparisons"] for s in svi)
    dev, val, tst = stab
    wide = _json(root / "wide" / "surfaces.json")["summary"]

    return TEXT.format(
        frozen_on=manifest["frozen_on"], files=len(manifest["files"]),
        coverage=report.coverage(root), parity=parity_table(root), joint=joint_table(root),
        crossings=crossings, pairs=pairs, cross_share=100 * crossings / pairs,
        wide_dates=wide["dates"], wide_fail=len(wide["failures"]),
        wide_rmse=100 * wide["median_iv_rmse"], wide_p95=100 * wide["p95_iv_rmse"],
        mc=mc_table(mc), recheck=recheck_table(mc), outside=100 * outside,
        worst_z=worst["mean_error"] / worst["se"], worst_steps=worst["steps"],
        fine_z=", ".join(f"{r['mean_error'] / r['se']:+.1f} at {r['steps']}" for r in fine),
        heston=report.heston_table(), stability=stability_table(stab),
        dev_any=100 * dev["any_bound"], tst_any=100 * tst["any_bound"],
        dev_xi=100 * dev["upper"]["xi"], tst_xi=100 * tst["upper"]["xi"],
        val_xi=100 * val["upper"]["xi"],
        dev_feller=100 * dev["feller"], tst_feller=100 * tst["feller"],
        dev_drho=dev["d_rho"], dev_dxi=dev["d_xi"], dev_dkappa=dev["d_kappa"],
        tst_dvolbar=100 * tst["d_volbar"], tst_theta=100 * tst["upper"]["theta"],
        tst_rho=100 * (tst["at_bound"]["rho"] - tst["upper"]["rho"]),
        worst_err=abs(1e4 * worst["mean_error"]),
        vanilla=exotics_report.vanilla_table(monthly8),
        lv_gap=gaps["lsv_0.00"], heston_gap=gaps["heston"],
        lsv_hi=max(gaps[m] for m in exotics_report.LINE),
        efficiency=greeks_report.efficiency_table(bench),
        network=rough_report.network_table(net), test_rmse=100 * net["test"]["rmse"],
        noise=100 * net["test"]["label_noise"], direct=rough_report.direct_table(cal),
        pilot=rough_pilot_table(pilot),
        steep_med=100 * pm[("rough_steep", "2020-03-16")]["median"],
        steep_max=100 * pm[("rough_steep", "2020-03-16")]["max"],
        steep_noise=100 * pm[("rough_steep", "2020-03-16")]["max_noise"],
        steep_p90=100 * pm[("rough_steep", "2020-03-16")]["p90"],
        beyond_lo=100 * min(r["beyond"] for r in pilot), beyond_hi=100 * max(r["beyond"] for r in pilot),
        mid_q=100 * pm[("mid", "2017-06-01")]["median"],
        mid_s=100 * pm[("mid", "2020-03-16")]["median"],
        mid_s90=100 * pm[("mid", "2020-03-16")]["p90"],
        mid_qmax=100 * pm[("mid", "2017-06-01")]["max"],
        rho_bound=int((params[:, 2] < -0.985).sum()), rmonthly=len(rmonthly),
        hedging=hedging_table(hedge), main=ci(hedge[("test", "m4-m2")]),
        m3=ci(hedge[("test", "m3-m2")]),
        oos_m2=oos["rmse_m2"], oos_heston=oos["rmse_heston"],
        backs=backs, t_hits=test_bt["hits"], t_exp=test_bt["expected"],
    )  # fmt: skip


TEXT = """# Model validation report — SPX options risk lab

*Generated by `options_lab/validation_report.py` from the local outputs of the pipeline; it runs
no new pricing. The hedging and risk code was frozen on {frozen_on} ({files} files fingerprinted
in [FREEZE.json](plans/FREEZE.json)). Regenerate with
`uv run --frozen python -m options_lab.validation_report`. Results are in the
[research report](REPORT.md) and the step 8–10 reports ([exotics](EXOTICS-REPORT.md),
[Greeks](GREEKS-REPORT.md), [rough volatility](ROUGH-REPORT.md)); this report asks whether each
component can be trusted for the use made of it.*

**Independence.** The models and this validation have the same author. A bank would require a
separate team. The mitigants are external references (QuantLib, closed forms, a second
numerical method for each engine), a protocol frozen before the test data were downloaded,
and findings stated even when they weaken a result of the study. They reduce the risk of
self-validation; they do not remove it.

## Summary

The pricing engines are verified: each one matches an independent reference within a tolerance
fixed in a test, and the Monte Carlo error bars are honest. The weaknesses are in calibration
and specification, not in the code. Heston is calibrated at a parameter bound on {dev_any:.0f}% of
development sessions and {tst_any:.0f}% of test sessions, and its dV/dF delta hedges worse than the
smile Black–Scholes delta on every book and period. The two-factor risk model is too conservative on 2020–2023. No model reproduces
the observed smile dynamics. The step 8–10 exotic figures measure model disagreement, not
accuracy, since no exotic market prices are available.

| Component | Use in the study | Rating | Main condition |
| --- | --- | --- | --- |
| Data pipeline and screening | All steps | Fit for purpose | Whole sessions lost to the strict convexity screen are reported (F8) |
| Black–Scholes pricer, Greeks, implied volatility | All steps | Fit for purpose | — |
| Raw SVI per expiry | Hedging deltas M2, valuation | Fit with conditions | Not for multi-expiry use without the calendar projection (F7) |
| Joint SSVI | Surfaces of steps 8–10 (the calendar projection was a development comparison) | Fit with conditions | Power-law parameters at their bounds on a third of dates; singular short end (F4) |
| Heston Fourier pricer | Calibration, valuation, deltas M3–M4 | Fit for purpose | Quadrature checked within the benchmarked range only |
| Heston daily calibration | Deltas M3–M4, valuation | Fit with conditions | Parameters at bounds; results read as a constrained fit (F1) |
| Heston dV/dF delta (M3) | Hedging comparison | Not fit for hedging | Kept as a comparator only (F2) |
| Heston minimum-variance delta (M4) | Main hypothesis | Fit with conditions | Gain not significant; challenger, not a replacement for M2 |
| QE Monte Carlo (C++) | Pricing check, step 8 Heston | Fit for purpose | 16-step grid too coarse for bias tests (F9) |
| Local volatility, Crank–Nicolson PDE | Step 8 exotics, step 9 reference | Fit with conditions | PDE gamma on SSVI is not a reference (F4) |
| Particle LSV (C++) | Step 8 exotics, step 9 Greeks | Fit with conditions | Stress-date figures indicative: scheme bias of the order of the model spread (F3) |
| Monte Carlo Greeks and adjoint (C++) | Step 9 | Fit for purpose | Greeks with leverage held fixed, not those of a recalibrated model |
| Rough Bergomi simulator (C++) | Step 10 | Fit with conditions | 100 steps per maturity is too coarse at the rough corner under stress (F5) |
| Neural calibration of rough Bergomi | Step 10 | Fit with conditions | ρ at its bound on most dates; 30,000 of 64,000 planned sets (F6) |
| VaR and ES (FHS, Student-t MC) | Step 6 risk study | Fit with conditions | Conservative on 2020–2023; not for limits or capital without a skew factor (F10) |

Ratings: *fit for purpose* (no open finding affects the use), *fit with conditions* (usable
within the stated limits), *not fit* (for the use named).

## 1. Scope and method

The review follows the three elements of the US supervisory guidance on model risk (SR 11-7):
evaluation of conceptual soundness, ongoing monitoring (which includes process verification and
benchmarking), and outcomes analysis. Evidence is
of five kinds:

| Kind | Meaning |
| --- | --- |
| Library | Agreement with an independent implementation (QuantLib) |
| Limit | A case with a closed form: zero vol of vol, flat surface, H = 1/2, unit leverage |
| Cross-method | Two numerical methods on the same model: Fourier and Monte Carlo, PDE and Monte Carlo, adjoint and finite differences |
| Convergence | Results against paths, steps, grid nodes and seeds |
| Outcome | Out-of-sample prices, hedging P&L, VaR backtests, smile dynamics |

Severity of a finding: *high* if it could change a conclusion of the study, *medium* if it limits
the precision or scope of a figure, *low* if it is documented and changes no conclusion.

## 2. Data

Coverage of the vendor files and of the screen:

{coverage}

In the pilot of each year, implied volatilities are recomputed from the quotes with a forward and
a discount factor implied by put-call parity. The vendor's implied volatility is used only as a check. SVI is fitted to
each expiry separately:

{parity}

The independent SVI fits cross in calendar on {crossings:,} of {pairs:,} adjacent pairs
({cross_share:.1f}%), the expected weakness of slice-by-slice fits. The joint SSVI surface
removes the crossings, and so does the projection that shifts only the level of each raw slice:

{joint}

The wide screen of steps 8–10 (7 to 400 days, |log(K/F)| ≤ 0.30) gives SSVI surfaces on
{wide_dates} dates with {wide_fail} failures, median implied-volatility RMSE {wide_rmse:.2f} vol
point and 95th percentile {wide_p95:.2f}.

## 3. Implementation

### 3.1 References fixed in tests

| Component | Reference | Evidence | Test |
| --- | --- | --- | --- |
| Black–Scholes price and Greeks | QuantLib, 72 cases (both types, 3 strikes, 3 tenors, 2 rates, 2 vols) | Library, to 1e-9 (1e-8 for implied vol) | `tests/test_black_scholes.py` |
| Heston Fourier | QuantLib analytic engine, 72 cases incl. negative Feller margin | Library, to 1e-7 | `tests/test_heston.py` |
| Heston Fourier | Zero vol of vol gives the integrated-variance Black price | Limit | `tests/test_heston.py` |
| QE Monte Carlo | Fourier prices, martingale, CIR mean | Cross-method | `tests/test_monte_carlo.py` |
| Dupire local volatility | Flat surface, analytic against finite differences, short-end skew ratio 2 − γ | Limit | `tests/test_localvol.py` |
| Crank–Nicolson PDE | Black–Scholes, down-and-out closed form, second-order convergence | Limit, convergence | `tests/test_pde.py` |
| Particle LSV | Flat local vol gives Black–Scholes; L ≡ 1 gives Heston; barriers match the PDE | Limit, cross-method | `tests/test_lsv.py` |
| Monte Carlo Greeks | Black–Scholes closed forms; pathwise equals bump and revalue; PDE on a regular surface | Limit, cross-method | `tests/test_greeks.py` |
| Adjoint | Equals forward mode; matches bumps on the Heston inputs and on single leverage nodes | Cross-method | `tests/test_greeks.py` |
| Rough Bergomi | H = 1/2 is Brownian; Volterra variance and covariance; short-dated skew asymptotics | Limit | `tests/test_rough.py` |
| Rough network | Jacobian against finite differences | Cross-method | `tests/test_rough_net.py` |
| VaR backtests | Kupiec and Christoffersen reference values; Z2 centred under the true model | Reference values | `tests/test_var_models.py` |
| Hedging engine | Carried deltas, missing deltas, half-spread on model-valued exits | Hand cases | `tests/test_backtest.py` |

The whole suite (`uv run --frozen pytest -q`) runs on synthetic inputs, without vendor data.

### 3.2 Monte Carlo against Fourier on calibrated parameters

The C++ quadratic-exponential scheme prices the calls of the monthly Heston calibrations, with
the Fourier price at the highest integration order as reference (32,768 paths, errors in bp of
the discounted forward):

{mc}

Across all runs {outside:.1f}% of contracts fall outside their 95% interval. That is close to the
5% expected; strikes share paths, so the count is not binomial. Contracts beyond four standard
errors on the coarsest grid were rerun with 20 replications per grid:

{recheck}

The coarse-grid outlier is a discretization bias: {worst_err:.2f} bp, small in price but
{worst_z:+.1f} standard errors at {worst_steps} steps, which disappears on finer grids
({fine_z} steps). The error bars measure sampling noise only, as documented; a grid of 16 steps
is too coarse for a bias test (F9).

### 3.3 Local-stochastic volatility calibration

Largest vanilla repricing gap after calibration, |Monte Carlo − SSVI| over calls at 80–120% of
the forward and 3, 6 and 12 months (bp of the forward), 60 monthly snapshots:

{vanilla}

The particle method reprices the surface to {lv_gap:.1f} bp for local volatility and at most
{lsv_hi:.1f} bp (median) along the mixing line. Heston, fitted to the same surface, misses by
{heston_gap:.1f} bp: the exotic spread of step 8 compares models that fit the vanillas equally
well only along the LSV line. The convergence tables are in the
[exotics report](EXOTICS-REPORT.md), section 3.

### 3.4 Greeks estimators

Efficiency (variance × CPU time) on 42 cases against a 20-million-path reference:

{efficiency}

The adjoint returns the pathwise values, and no estimator shows a systematic bias. The
likelihood ratio is unbiased but too noisy to be used.

### 3.5 Rough Bergomi: discretization and network

The training labels use 100 steps per maturity. Gap to 400 steps on three corners of the box
(implied-volatility points, 9 moneyness points × 8 maturities, 100,000 paths):

{pilot}

The Monte Carlo error is that of the difference, taken as independent; both runs use the same
seed, so the share of significant gaps is a conservative count. Gaps are significant on {beyond_lo:.0f}–{beyond_hi:.0f}% of
the grid, the smooth corner included, but there they stay below 0.1 point on the quiet curve:
the bias is real and small. On the quiet curve the gap is small everywhere. On the stress curve
it is not: at the rough corner the median gap is {steep_med:.2f} points and the 90th percentile
{steep_p90:.1f}. The largest gaps sit in the deep put wing, where the Monte Carlo error is as
large as the gap ({steep_max:.1f} ± {steep_noise:.1f} points), so the maximum is not a reliable
measure of the bias. The calibrated points (H about 0.08, η about 2.2) lie near the middle
corner. There the median gap is {mid_q:.2f} points on the quiet curve (largest {mid_qmax:.2f}) and
{mid_s:.2f} on the stress curve (90th percentile {mid_s90:.2f}) (F5).

Network accuracy on the 3,000 held-out sets (implied-volatility points):

{network}

The test RMSE of {test_rmse:.2f} point is close to the label noise ({noise:.2f}): the network
adds little error of its own away from the deep wing. Direct Monte Carlo calibration, without
the network, on the check dates:

{direct}

## 4. Calibration and stability

### 4.1 Heston, daily

Calibration diagnostics of the hedging study (fallback to the last valid parameters when the
fit fails or its error exceeds 15 bp):

{heston}

Which parameters sit at their bounds, and how much they move from one session to the next:

{stability}

Almost every bound hit is an upper bound; ρ reaches its lower bound (−0.98) on {tst_rho:.0f}% of
test sessions. The most frequent hit is ξ at 1.5: {dev_xi:.0f}% of development
sessions, {val_xi:.0f}% in validation and {tst_xi:.0f}% in the test period. Next comes the speed
of mean reversion κ at 12 and, in the test period, the long-run variance θ at 0.5 (a long-run
volatility of 71%) on {tst_theta:.0f}% of sessions. The Feller condition fails on
{dev_feller:.0f}% of development sessions and {tst_feller:.0f}% of test sessions. The fit
matches one day's smile with a volatility of variance the box does not let it reach, so the
parameters are a constrained compromise, not estimates of the dynamics. The deltas of the study
are taken from them anyway, as frozen.

ρ and ξ move little from one session to the next (median daily change {dev_drho:.3f} and
{dev_dxi:.3f} in development), helped by the warm start. κ and the long-run level do not: κ moves
by {dev_dkappa:.1f} a day on a range of 0.1–12, and √θ by {tst_dvolbar:.1f} vol points a day in
the test period. With three maturities a day, the speed and the level of mean reversion trade off
against each other and are not identified separately (F1).

### 4.2 Rough Bergomi

ρ is at its lower bound (−0.99) on {rho_bound} of {rmonthly} monthly dates: the three-parameter
model cannot produce the level of the SPX skew with H about 0.08 without a perfectly
anti-correlated volatility (F6).

## 5. Outcome analysis

### 5.1 Hedging

Short 30-day straddles hedged daily at 1 bp, P&L RMSE difference in bp against the smile
Black–Scholes delta M2 (95% block-bootstrap interval; * significant; negative favours the
first model):

{hedging}

M4 against M2 in the test period: {main}; M3 against M2: {m3}. The Heston dV/dF delta is worse
than M2 in all three periods. The calibrated model overstates the spot-variance covariance
(see the [research report](REPORT.md), section 2), so its smile dynamics over-correct (F2).

### 5.2 Valuation

Next-day option prices from the smile frozen at fixed strike have an RMSE of {oos_m2:.1f} bp of
the forward in the test period, against {oos_heston:.1f} bp for the daily-calibrated Heston. The
smile is the better one-day predictor of prices, consistent with F1.

### 5.3 Market risk

Full-revaluation backtests at 5% (count of books rejected; four books per method: put and
straddle, hedged with M2 and M4):

{backs}

In development the Student-t Monte Carlo and the M4 books exceed their VaR too often; the M2
books under filtered historical simulation, the reference of the risk protocol, pass. In 2019
every test passes. In the test period the filtered historical simulation gives {t_hits} exceedances of the 95% VaR
for {t_exp:.0f} expected on the two M2 books. The forecasts are too high, not too low, and the
research report traces most of it to the parallel smile shift used in revaluation. A
conservative VaR passes a regulatory traffic light, but it misallocates limits and capital
(F10). Over about 1,000 sessions a 99% VaR expects about ten exceedances, so the tests have
little power.

### 5.4 Smile dynamics

Under the rule fixed in advance (step 8), the median skew stickiness ratio of each model must lie
in the realised interval. Local volatility, Heston and LSV give 2.05–2.92, against a realised
[1.35, 1.58]; rough Bergomi gives 1.23. All models fail. The deltas and vegas of steps 8–10
therefore rest on dynamics that the data reject (F11).

## 6. Findings

| ID | Component | Finding | Severity | Condition or action |
| --- | --- | --- | --- | --- |
| F1 | Heston calibration | Parameters at a bound on {dev_any:.0f}% (development) to {tst_any:.0f}% (test) of sessions, mostly ξ at 1.5, then κ and θ; κ and θ not identified separately; Feller fails on almost every day | High | Read Heston results as a constrained fit; widening the box is a change to frozen code, logged as exploratory if made |
| F2 | Heston dV/dF delta (M3) | Worse hedge than M2 in all periods; overstated spot-variance covariance | High | Not used for hedging; comparator only |
| F3 | LSV on stress dates | Euler at daily steps and QE at four steps a day differ by up to 1.6 points on the double no-touch, the order of the model spread | Medium | Stress-date exotic figures are indicative; quiet-date figures are not affected |
| F4 | Local volatility on SSVI | Power-law skew makes the short end singular; PDE gamma changes by a factor of up to 3.5 with the grid; delta depends on the bump size | Medium | Small-move and 1% Greeks both reported; PDE gamma not used as a reference |
| F5 | Rough simulator | At 100 steps, gaps to 400 steps are large under stress at the rough corner (median {steep_med:.1f} points, 90th percentile {steep_p90:.1f}) | Medium | Stress-date rough figures are indicative; a finer grid or a second training set is needed before any use on stressed surfaces |
| F6 | Rough calibration | ρ at its bound on {rho_bound} of {rmonthly} dates; training set cut to 30,000 of 64,000 sets | Medium | Read the parameters as a constrained fit; resuming the generation is possible (checkpointed) |
| F7 | Raw SVI | Calendar crossings on {cross_share:.1f}% of adjacent pairs | Low | Multi-expiry use goes through the projection or SSVI |
| F8 | Screen | The strict convexity screen removes whole sessions (2020: 131 of 250 kept) | Low | Missing sessions carry deltas forward and are reported; unchanged after the freeze |
| F9 | QE Monte Carlo | A 16-step grid shows a bias of 0.5 bp (19 standard errors) on one contract; error bars exclude discretization bias | Low | Grids of 64 steps or more for bias tests; a convergence check per use |
| F10 | VaR model | Conservative on 2020–2023 (FHS); two risk factors only | Medium | Add a skew factor before any limit or capital use; tests have low power |
| F11 | All dynamic models | No model passes the skew stickiness test | High | Greeks of steps 8–10 are model-dependent; the Greeks report quantifies the spread |
| F12 | Exotics | No exotic market prices | Medium | Figures measure disagreement between models, not accuracy |

## 7. Limitations of this validation

- Self-validation (see the top of this report).
- The QuantLib benchmarks cover the parameter ranges of the tests; quadrature and schemes are
  not checked outside them.
- No independent re-implementation of the hedging and risk engines; their tests are hand cases.
- The 2020–2023 data were read for the hedging and risk study before steps 8–10; those steps use
  the monthly snapshots of 2015–2019 and four stress dates, two of them in 2020–2022.
- End-of-day data: no intraday checks of the deltas or of the risk forecasts.

## 8. Reproduce

```sh
uv run --frozen python -m options_lab.validation_report
```

The report reads `data/pilot/YYYY/{{summary,svi,ssvi,projected,mc}}.json`,
`data/hedging/*/{{deltas.json,heston_daily.parquet,backtest.json,oos.json,risk.json}}`,
`data/exotics/prices.json`, `data/greeks/benchmark.json`, `data/wide/surfaces.json` and
`data/rough/{{pilot,net_report,calibration}}.json`, written by the commands of the four research
reports.
"""


def main() -> None:
    OUT.write_text(build(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
