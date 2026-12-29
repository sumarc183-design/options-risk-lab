"""Step 9, task 6: Greeks model risk on the SSVI snapshots (GREEKS-PLAN section 5).

Dates: the 64 snapshots of step 8 (the 60 monthly ones of 2015-2019 and the stress dates
2015-08-24, 2018-02-05, 2020-03-16 and 2022-06-13), so that the Greek spreads sit beside the
step 8 price spreads of the same dates.

Contracts: the five step 8 exotics (`greeks.STEP8` without the vanilla call). The autocall is
one note for every model: principal plus a quarterly coupon fixed at the local-volatility fair
coupon of step 8 (data/exotics/prices.json), V = principal + coupon / 4 x coupons.

Models, all in the step 9 kernel with the same draws (common random numbers across models):
- local volatility (mix 0) and LSV at mixes 0.5 and 1, leverage calibrated then frozen;
- Heston, the step 8 fit, leverage 1 (full-truncation Euler here, QE in step 8);
- Black-Scholes, the reference apart: local volatility on a flat surface at the ATM
  volatility of the contract's maturity (`exotics.flat`).

Greeks, in fractions of spot: delta = dV/dx0 (adjoint), dxx = d2V/dx0^2 (central difference of
the adjoint delta, step 1e-3, as benchmarked in task 5), the same two for a 1% move
(delta_1pct, dxx_1pct: central differences of the smooth price at +-1%, common random numbers;
the task 2 scale dependence makes them differ from the small-move Greeks), and under local volatility and LSV the
SSVI vega buckets (`greeks.ssvi_greeks`, frozen-leverage under LSV) and their sum, the parallel
vega. Model risk = max - min across the four models that fit the surface (local volatility,
LSV 0.5, LSV 1, Heston), as in step 8; for vega across the three LSV-line models.

Output: data/greeks/model_risk.json; `--summary` prints `summary()` of an existing file.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import exotics, greeks, lsv
from .heston import Heston
from .ingest import ROOT
from .localvol import SSVIModel

SURFACES = ROOT / "wide" / "surfaces.json"
PRICES = ROOT / "exotics" / "prices.json"
OUT = ROOT / "greeks"
PRODUCTS = ("dip", "uoc", "dnt", "fs", "ac")
LINE = {"lv": 0.0, "lsv_0.50": 0.5, "lsv_1.00": 1.0}  # models with SSVI vega buckets
FITTED = (*LINE, "heston")
CAL_PATHS, PATHS, SEED = 100_000, 200_000, 2
STEP_X, MOVE = 1e-3, 1e-2
GREEKS = ("value", "delta", "dxx", "delta_1pct", "dxx_1pct", "vega_parallel")


def _inputs(day: str) -> tuple[SSVIModel, Heston, float]:
    snap = json.loads(SURFACES.read_text())["surfaces"][day]
    step8 = {d["date"]: d for d in json.loads(PRICES.read_text())["dates"]}[day]
    coupon = step8["models"]["lsv_0.00"]["ac_coupon"][0]
    return SSVIModel.from_snapshot(snap), Heston(**step8["heston"]), coupon


def _adjoint_greeks(model, h, mix, c, lev, weights) -> dict:
    """value, delta, dxx (difference of adjoint deltas) as (mean, error); delta_1pct and
    dxx_1pct as (mean, nan): differences of prices on the same draws."""
    kw = dict(paths=PATHS, seed=SEED, w_principal=weights[0], w_coupons=weights[1])
    mid = greeks.adjoint(model, h, mix, c, lev, **kw)
    up = greeks.adjoint(model, h, mix, c, lev, x0=STEP_X, **kw)["x0"]
    down = greeks.adjoint(model, h, mix, c, lev, x0=-STEP_X, **kw)["x0"]
    dxx = ((up[0] - down[0]) / (2 * STEP_X), float(np.hypot(up[1], down[1])) / (2 * STEP_X))

    def moved(x):  # one output, or the autocall's principal and coupons
        v = greeks.price(model, h, mix, c, lev, PATHS, SEED, True, x, 1.0).value
        return sum(w * a for w, a in zip(weights, v, strict=False))

    up, down = moved(MOVE), moved(-MOVE)
    v0 = mid["value"][0]
    nan = float("nan")
    return {"value": mid["value"], "delta": mid["x0"], "dxx": dxx,
            "delta_1pct": ((up - down) / (2 * MOVE), nan),
            "dxx_1pct": ((up - 2 * v0 + down) / MOVE**2, nan)}  # fmt: skip


def greeks_case(job) -> tuple:
    """All models for one date and contract."""
    day, product = job
    model, h, coupon = _inputs(day)
    c = greeks.STEP8[product]
    weights = (1.0, coupon / 4) if product == "ac" else (1.0, 0.0)
    t0 = time.process_time()
    out = {}
    for key, mix in LINE.items():
        lev = greeks.leverage_for(model, h, mix, c, paths=CAL_PATHS)
        r = _adjoint_greeks(model, h, mix, c, lev, weights)
        s = greeks.ssvi_greeks(model, h, mix, c, lev, paths=PATHS, seed=SEED,
                               w_principal=weights[0], w_coupons=weights[1])  # fmt: skip
        r["vega_parallel"] = s["vega_parallel"]
        r["vega_buckets"] = [s[f"vega_{k}"] for k in range(len(model.tenors))]
        out[key] = r
    n = len(lsv.time_grid(greeks.spec_for(c).times())) - 1
    out["heston"] = _adjoint_greeks(model, h, 1.0, c, np.ones((n, lsv.NODES)), weights)
    flat, vol = exotics.flat(model, c.maturity)
    lev = greeks.leverage_for(flat, h, 0.0, c, paths=2)  # xi = 0: deterministic leverage
    out["black_scholes"] = _adjoint_greeks(flat, h, 0.0, c, lev, weights)
    return job, {"models": out, "bs_vol": vol, "coupon": coupon if product == "ac" else None,
                 "tenors": [float(t) for t in model.tenors],
                 "seconds": time.process_time() - t0}  # fmt: skip


def spreads(models: dict) -> dict:
    """Per Greek: max - min across the fitted models (vega: the LSV line), relative to |LV|,
    the largest Monte Carlo error among them, and Black-Scholes minus local volatility."""
    out = {}
    for greek in GREEKS:
        keys = LINE if greek == "vega_parallel" else FITTED
        v = [models[k][greek][0] for k in keys]
        lv = models["lv"][greek][0]
        out[greek] = {"spread": max(v) - min(v),
                      "relative": (max(v) - min(v)) / abs(lv) if lv else float("nan"),
                      "max_error": max(models[k][greek][1] for k in keys)}  # fmt: skip
        if greek in models["black_scholes"]:
            out[greek]["bs_minus_lv"] = models["black_scholes"][greek][0] - lv
    b = np.array([[x[0] for x in models[k]["vega_buckets"]] for k in LINE])
    out["vega_buckets"] = {"spread": (b.max(0) - b.min(0)).tolist(),
                           "relative_to_parallel": float((b.max(0) - b.min(0)).sum()
                                                         / abs(models["lv"]["vega_parallel"][0]))}  # fmt: skip
    return out


def _quantiles(v) -> dict:
    v = np.asarray(v, float)
    return {"median": float(np.median(v)), "p90": float(np.quantile(v, 0.9)),
            "min": float(v.min()), "max": float(v.max())}  # fmt: skip


def summary(data: dict) -> dict:
    """Per contract, across dates: quantiles of the relative spreads of delta, dxx, parallel
    vega (also along the LSV line alone, `line_relative`) and of the summed bucket spreads,
    the step 8 relative price spread of the same dates (fair coupon for the autocall) and
    how often the spread exceeds 3 Monte Carlo errors."""
    step8 = {d["date"]: d for d in json.loads(PRICES.read_text())["dates"]}
    out = {}
    for p in PRODUCTS:
        rows = [r for r in data["cases"] if r["product"] == p]
        s8 = "ac_coupon" if p == "ac" else p
        res = {"dates": len(rows)}
        for greek in GREEKS[1:]:
            res[greek] = _quantiles([r["spread"][greek]["relative"] for r in rows])
            if not greek.endswith("_1pct"):  # no error estimate for the 1% differences
                res[greek]["above_3_errors"] = sum(
                    r["spread"][greek]["spread"] > 3 * r["spread"][greek]["max_error"] for r in rows)  # fmt: skip
            line = [[r["models"][k][greek][0] for k in LINE] for r in rows]
            res[greek]["line_relative"] = _quantiles(
                [(max(v) - min(v)) / abs(v[0]) for v in line]
            )  # LSV line alone, no Heston
            if greek != "vega_parallel":
                res[greek]["bs_minus_lv_relative"] = _quantiles(
                    [r["spread"][greek]["bs_minus_lv"] / abs(r["models"]["lv"][greek][0])
                     for r in rows])  # fmt: skip
        res["vega_buckets"] = _quantiles([r["spread"]["vega_buckets"]["relative_to_parallel"]
                                          for r in rows])  # fmt: skip
        res["lv_median"] = {g: float(np.median([r["models"]["lv"][g][0] for r in rows]))
                            for g in GREEKS}  # fmt: skip
        res["price_step8"] = _quantiles([step8[r["date"]]["spread"][s8]["all"]
                                         / abs(step8[r["date"]]["models"]["lsv_0.00"][s8][0])
                                         for r in rows])  # fmt: skip
        out[p] = res
    return out


def run(workers: int = 16, dates=None) -> dict:
    days = dates or list(json.loads(SURFACES.read_text())["surfaces"])
    jobs = [(d, p) for d in days for p in PRODUCTS]
    jobs.sort(key=lambda j: -greeks.STEP8[j[1]].maturity)  # longest first
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        results = dict(pool.map(greeks_case, jobs))
    cases = [{"date": d, "product": p, **results[(d, p)], "spread": spreads(results[(d, p)]
              ["models"])} for d in days for p in PRODUCTS]  # fmt: skip
    out = {"settings": {"paths": PATHS, "calibration_paths": CAL_PATHS, "seed": SEED,
                        "step_x": STEP_X, "line": LINE, "fitted": list(FITTED)},
           "wall_seconds": time.perf_counter() - start, "cases": cases}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model_risk.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--dates", nargs="*")
    ap.add_argument("--summary", action="store_true", help="summarize model_risk.json")
    args = ap.parse_args(argv)
    if args.summary:
        data = json.loads((OUT / "model_risk.json").read_text())
        print(json.dumps(summary(data), indent=1))
        return
    out = run(args.workers, args.dates)
    print(f"{len(out['cases'])} cases in {out['wall_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
