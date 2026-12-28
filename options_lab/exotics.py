"""Step 8, task 5: exotic prices across models on the 64 SSVI snapshots.

Models per date (EXOTICS-PLAN section 3):
- Black-Scholes, one at-the-money volatility per product maturity (reference only);
- Heston fitted to the surface, simulated with QE and leverage 1 (unbiased, see lsv.py);
- local-stochastic volatility along the mixing line {0, 0.25, 0.5, 0.75, 1} with a particle-
  calibrated leverage (mix 0 is pure local volatility), full-truncation Euler.

Products (plan section 5), in fractions of spot: down-and-in put 100/80 1y, up-and-out call
100/120 6m, double no-touch 85-115% 3m (pays 1), forward-start ATM call 3m -> 6m on the return,
autocall 1y with quarterly calls at 100% and a 70% capital barrier. The autocall is reported as
its fair annual coupon: the coupon that sets the note to par.

Model risk on a product and date is the spread max - min across the models that reprice the
vanilla surface (Heston and the five LSV points), set beside the largest vanilla repricing gap
of those same models. Black-Scholes is reported apart.

Outputs: data/exotics/prices.json (`run`) and data/exotics/convergence.json (`convergence`).
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from . import lsv
from .heston import Heston
from .ingest import ROOT
from .localvol import SSVIModel

SURFACES = ROOT / "wide" / "surfaces.json"
OUT = ROOT / "exotics"
MIXES = (0.0, 0.25, 0.5, 0.75, 1.0)
PRODUCTS = ("dip", "uoc", "dnt", "fs", "ac_coupon")
VANILLA_TIMES = (0.25, 0.5, 1.0)
VANILLA_MONEYNESS = (0.8, 0.9, 1.0, 1.1, 1.2)  # K / F_T
CAL_PATHS, PRICE_PATHS = 100_000, 200_000
NO_PRODUCTS = dict(dip=None, uoc=None, dnt=None, forward_start=None, autocall=None)


def spec() -> lsv.Spec:
    m = [np.array(VANILLA_MONEYNESS)] * len(VANILLA_TIMES)
    return lsv.Spec(vanilla_times=VANILLA_TIMES, vanilla_moneyness=m)


def product_values(r) -> dict:
    """Engine result -> product values with standard errors; the autocall as a fair coupon."""
    out = {
        "dip": (r.dip, r.dip_error),
        "uoc": (r.uoc, r.uoc_error),
        "dnt": (r.dnt, r.dnt_error),
        "fs": (r.fs, r.fs_error),
    }
    if r.ac_coupons > 0:
        coupon = 4 * (1 - r.ac_principal) / r.ac_coupons  # per year, paid quarterly
        # Delta method on the ratio, ignoring the (positive) covariance: an upper bound.
        err = 4 * np.hypot(r.ac_principal_error / r.ac_coupons,
                           (1 - r.ac_principal) * r.ac_coupons_error / r.ac_coupons**2)  # fmt: skip
        out["ac_coupon"] = (coupon, float(err))
        out["ac_principal"] = (r.ac_principal, r.ac_principal_error)
    return {k: [float(v[0]), float(v[1])] for k, v in out.items()}


def vanilla_gap_bps(model: SSVIModel, s: lsv.Spec, r) -> float:
    """Largest |MC - SSVI| normalized call gap, in bp of the forward."""
    worst = 0.0
    for t, k, row in zip(s.vanilla_times, s.vanilla_moneyness, r.vanilla, strict=True):
        f = float(model.forward(t))
        target = np.asarray(model.call(k * f, t)) / (float(model.discount(t)) * f)
        worst = max(worst, float(np.max(np.abs(np.asarray(row) - target))))
    return 1e4 * worst


def flat(model: SSVIModel, t: float) -> tuple[SSVIModel, float]:
    """Black-Scholes surface at the ATM volatility of maturity t, same curves."""
    vol = float(np.sqrt(model.theta(t) / t))
    return replace(model, theta_nodes=vol**2 * model.tenors, rho=0.0, eta=1e-9), vol


def black_scholes(model: SSVIModel, h: Heston, paths: int) -> tuple[dict, dict]:
    full = spec()
    single = {
        "dip": (full.dip[2], dict(dip=full.dip)),
        "uoc": (full.uoc[2], dict(uoc=full.uoc)),
        "dnt": (full.dnt[2], dict(dnt=full.dnt)),
        "fs": (full.forward_start[1], dict(forward_start=full.forward_start)),
        "ac_coupon": (full.autocall[0][-1], dict(autocall=full.autocall)),
    }
    prices, vols = {}, {}
    for name, (t, products) in single.items():
        bs, vols[name] = flat(model, t)
        s = lsv.Spec(**(NO_PRODUCTS | products))
        lev = lsv.calibrate(bs, h, 0.0, s, paths=2)  # xi = 0: deterministic leverage
        values = product_values(lsv.price(bs, h, 0.0, s, lev, paths=paths))
        prices[name] = values[name]
    return prices, vols


def price_date(day: str, cal_paths=CAL_PATHS, price_paths=PRICE_PATHS) -> dict:
    snap = json.loads(SURFACES.read_text())["surfaces"][day]
    model, s = SSVIModel.from_snapshot(snap), spec()
    start = time.perf_counter()
    fitted = lsv.fit_heston(model)
    h = Heston(**fitted["parameters"])
    out = {
        "date": day,
        "heston": fitted["parameters"],
        "heston_rmse_bps": fitted["rmse_bps"],
        "heston_near_bound": fitted["near_bound"],
        "models": {},
        "vanilla_gap_bps": {},
        "seconds": {},
    }
    n = len(lsv.time_grid(s.times())) - 1
    t0 = time.perf_counter()
    r = lsv.price(model, h, 1.0, s, np.ones((n, lsv.NODES)), paths=price_paths, scheme=lsv.QE)
    out["models"]["heston"] = product_values(r)
    out["vanilla_gap_bps"]["heston"] = vanilla_gap_bps(model, s, r)
    out["seconds"]["heston"] = time.perf_counter() - t0
    for mix in MIXES:
        key, t0 = f"lsv_{mix:.2f}", time.perf_counter()
        lev = lsv.calibrate(model, h, mix, s, paths=cal_paths)
        r = lsv.price(model, h, mix, s, lev, paths=price_paths)
        out["models"][key] = product_values(r)
        out["vanilla_gap_bps"][key] = vanilla_gap_bps(model, s, r)
        out["martingale_gap_" + key] = float(np.max(np.abs(np.asarray(r.martingale) - 1)))
        out["seconds"][key] = time.perf_counter() - t0
    t0 = time.perf_counter()
    out["models"]["black_scholes"], out["bs_vols"] = black_scholes(model, h, price_paths)
    out["seconds"]["black_scholes"] = time.perf_counter() - t0
    out["seconds"]["total"] = time.perf_counter() - start
    out["spread"] = spreads(out)
    return out


def spreads(day: dict) -> dict:
    """Per product: max - min over Heston and the LSV line; LSV line alone; BS - LV."""
    fitted = ["heston"] + [f"lsv_{m:.2f}" for m in MIXES]
    line = fitted[1:]
    out = {}
    for p in PRODUCTS:
        values = {k: day["models"][k][p][0] for k in fitted}
        on_line = [values[k] for k in line]
        out[p] = {
            "all": max(values.values()) - min(values.values()),
            "mixing_line": max(on_line) - min(on_line),
            "lsv1_minus_lv": values["lsv_1.00"] - values["lsv_0.00"],
            "bs_minus_lv": day["models"]["black_scholes"][p][0] - values["lsv_0.00"],
        }
    return out


def summary(days: list[dict]) -> dict:
    out = {"dates": len(days), "products": {}}
    for p in PRODUCTS:
        rows = {}
        for k in ("all", "mixing_line", "lsv1_minus_lv", "bs_minus_lv"):
            v = np.array([d["spread"][p][k] for d in days])
            rows[k] = {"median": float(np.median(v)), "p90": float(np.quantile(v, 0.9)),
                       "min": float(v.min()), "max": float(v.max())}  # fmt: skip
        lv = np.array([d["models"]["lsv_0.00"][p][0] for d in days])
        rows["lv_median_value"] = float(np.median(lv))
        rows["median_relative_spread"] = float(np.median(
            [d["spread"][p]["all"] / abs(d["models"]["lsv_0.00"][p][0]) for d in days]))  # fmt: skip
        out["products"][p] = rows
    gaps = {
        k: float(np.max([d["vanilla_gap_bps"][k] for d in days]))
        for k in days[0]["vanilla_gap_bps"]
    }
    out["worst_vanilla_gap_bps"] = gaps
    out["median_seconds_per_date"] = float(np.median([d["seconds"]["total"] for d in days]))
    return out


def run(workers: int = 12, dates: list[str] | None = None) -> dict:
    days = dates or list(json.loads(SURFACES.read_text())["surfaces"])
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(price_date, days))
    out = {"summary": summary(results), "dates": results}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "prices.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ convergence and timing

CONVERGENCE_DATE = "2017-06-01"
ROBUSTNESS_DATES = ("2015-08-24", "2018-02-05", "2020-03-16", "2022-06-13")


def _lsv_case(day, mix, cal_paths=CAL_PATHS, price_paths=PRICE_PATHS, max_step=lsv.MAX_STEP,
              scheme=lsv.EULER, nodes=lsv.NODES, seeds=(1, 2)):  # fmt: skip
    model, s = SSVIModel.from_snapshot(json.loads(SURFACES.read_text())["surfaces"][day]), spec()
    h = Heston(**lsv.fit_heston(model)["parameters"])
    t0 = time.perf_counter()
    lev = lsv.calibrate(model, h, mix, s, paths=cal_paths, seed=seeds[0], max_step=max_step,
                        scheme=scheme, nodes=nodes)  # fmt: skip
    r = lsv.price(model, h, mix, s, lev, paths=price_paths, seed=seeds[1], max_step=max_step,
                  scheme=scheme, nodes=nodes)  # fmt: skip
    return {
        "date": day, "mix": mix, "cal_paths": cal_paths, "price_paths": price_paths,
        "steps_per_day": round(1 / (365 * max_step), 3), "scheme": "qe" if scheme == lsv.QE
        else "euler", "nodes": nodes, "seeds": list(seeds),
        "values": product_values(r), "vanilla_gap_bps": vanilla_gap_bps(model, s, r),
        "seconds": time.perf_counter() - t0,
    }  # fmt: skip


def convergence_cases() -> list[dict]:
    d, cases = CONVERGENCE_DATE, []
    for paths in (25_000, 50_000, 100_000, 200_000, 400_000):  # calibration paths
        cases.append(dict(day=d, mix=0.5, cal_paths=paths))
    for seed in (11, 12, 13, 14):  # calibration noise: same settings, new seeds
        cases.append(dict(day=d, mix=0.5, seeds=(seed, seed + 100)))
    for per_day in (0.5, 2.0, 4.0):  # 1 per day is the default
        cases.append(dict(day=d, mix=0.5, max_step=1 / (365 * per_day)))
    for nodes in (121, 481):
        cases.append(dict(day=d, mix=0.5, nodes=nodes))
    for day in ROBUSTNESS_DATES + (d,):  # QE at 4 steps a day against the Euler default
        for mix in (0.5, 1.0):
            cases.append(dict(day=day, mix=mix, scheme=lsv.QE, max_step=1 / 1460))
            cases.append(dict(day=day, mix=mix))
    return cases


def _run_case(kw):
    return _lsv_case(**kw)


def convergence(workers: int = 12) -> list[dict]:
    with ProcessPoolExecutor(workers) as pool:
        out = list(pool.map(_run_case, convergence_cases()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "convergence.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["run", "convergence"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dates", nargs="*")
    a = ap.parse_args(argv)
    if a.what == "run":
        print(json.dumps(run(a.workers, a.dates)["summary"], indent=1))
    else:
        convergence(a.workers)


if __name__ == "__main__":
    main()
