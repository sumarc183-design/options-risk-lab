"""Step 9, task 5: benchmark of the Monte Carlo Greek estimators (GREEKS-PLAN section 4).

Cases: three snapshots (2017-06-01 quiet, 2018-02-05 and 2020-03-16 stress) x the six step 9
contracts (`greeks.STEP8`; the autocall as its principal and coupon legs) x two models: local
volatility (mix 0) and LSV at mix 0.5 with the leverage calibrated then frozen. Heston inputs
are the step 8 fits (data/exotics/prices.json).

Greeks: delta = dV/dx0, dxx = d2V/dx0^2 (x0 the log spot move), vega = dV/dlam (lam scales the
leverage), values in fractions of spot.

References:
- long run: bump-and-revalue of the smooth estimator with common random numbers, 20 million
  paths as 4 independent batches of 5 million (the reference error is the spread of the
  batches). Steps 1e-4 for delta and vega, where the derivative of the discretized model has
  levelled off (GREEKS-PLAN section 9, scale dependence), and 1e-3 for dxx;
- PDE (local volatility, call, down-and-in put, up-and-out call, double no-touch): steps 2e-3
  and 5e-4 in the spot, 2e-3 in lam.

Estimators, each repeated on 8 independent seeds of 100,000 paths: pathwise (dual numbers),
adjoint (same values, timed), likelihood ratio, vibrato (autocall), bump of the smooth and of
the raw estimator (steps 1e-3), and pathwise gamma (central difference of the pathwise delta,
step 1e-3). Per estimator and Greek: mean, the spread across seeds (the error of one run), bias
against the long-run reference, CPU time of one run (kernel only) and efficiency =
variance x time.

Adjoint cost (run with few workers, so timings are not contended): kernel time of the adjoint
with 0, 1, 8 and 64 projections over the time of one price; bump-and-revalue of k inputs costs
2k + 1 prices.

Output: data/greeks/benchmark.json; `--summary` prints `summary()` of an existing file.
"""

import argparse
import functools
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import _greeks, greeks
from .heston import Heston
from .ingest import ROOT
from .localvol import SSVIModel

SURFACES = ROOT / "wide" / "surfaces.json"
FITS = ROOT / "exotics" / "prices.json"
OUT = ROOT / "greeks"
DATES = ("2017-06-01", "2018-02-05", "2020-03-16")
MODELS = {"lv": 0.0, "lsv_0.50": 0.5}
CAL_PATHS = 100_000
REF_BATCHES, REF_PATHS = 4, 5_000_000
REF_STEP, REF_STEP_DXX = 1e-4, 1e-3
REPS, PATHS = 8, 100_000
STEP = 1e-3
PDE_PRODUCTS = ("call", "dip", "uoc", "dnt")
POINTS = {"mid": (0.0, 1.0), "x+": (REF_STEP, 1.0), "x-": (-REF_STEP, 1.0),
          "xx+": (REF_STEP_DXX, 1.0), "xx-": (-REF_STEP_DXX, 1.0),
          "lam+": (0.0, 1 + REF_STEP), "lam-": (0.0, 1 - REF_STEP)}  # fmt: skip


def outputs(product: str) -> list[str]:
    return ["ac_principal", "ac_coupons"] if product == "ac" else [product]


@functools.cache
def _model(day: str) -> tuple[SSVIModel, Heston]:
    snap = json.loads(SURFACES.read_text())["surfaces"][day]
    fits = {d["date"]: d["heston"] for d in json.loads(FITS.read_text())["dates"]}
    return SSVIModel.from_snapshot(snap), Heston(**fits[day])


def _leverage_path(day, model_key, product):
    return OUT / "leverage" / f"{day}_{model_key}_{product}.npy"


def _calibrate(case):
    day, model_key, product = case
    m, h = _model(day)
    lev = greeks.leverage_for(m, h, MODELS[model_key], greeks.STEP8[product], paths=CAL_PATHS)
    path = _leverage_path(day, model_key, product)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, lev)
    return case


def _kernel(day, model_key, product):
    m, h = _model(day)
    c = greeks.STEP8[product]
    lev = np.load(_leverage_path(day, model_key, product))
    g, ratio, disc, p = greeks.setup(m, c, lev)
    return greeks.kernel_heston(h, MODELS[model_key]), g, ratio, disc, p, m, c, lev


# ------------------------------------------------------------------ long-run reference


def _reference_job(job):
    day, model_key, product, point, batch = job
    hk, g, ratio, disc, p, *_ = _kernel(day, model_key, product)
    x0, lam = POINTS[point]
    r = _greeks.price(hk, g, ratio, disc, p, REF_PATHS, 1000 + batch, True, x0, lam)
    return job, list(r.value)


def _reference(values: dict) -> dict:
    """values[point][batch] = list of outputs -> per output, Greek: (mean, error)."""
    out = {}
    for o in range(len(values["mid"][0])):

        def v(point, o=o):
            return np.array([values[point][b][o] for b in range(REF_BATCHES)])

        per = {"value": v("mid"),
               "delta": (v("x+") - v("x-")) / (2 * REF_STEP),
               "dxx": (v("xx+") - 2 * v("mid") + v("xx-")) / REF_STEP_DXX**2,
               "vega": (v("lam+") - v("lam-")) / (2 * REF_STEP)}  # fmt: skip
        out[o] = {
            k: (float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))) for k, a in per.items()
        }
    return out


def _pde_job(case):
    day, product = case
    m, _ = _model(day)
    c = greeks.STEP8[product]
    coarse = greeks.pde_reference(m, c, step_x=2e-3, step_lam=2e-3)
    fine = greeks.pde_reference(m, c, step_x=5e-4, step_lam=2e-3)
    return case, {"step_2e-3": coarse, "step_5e-4": fine}


# ------------------------------------------------------------------ estimators


def _timed(f):
    t0 = time.process_time()
    r = f()
    return r, time.process_time() - t0


def _estimator_job(job):
    """One seed of every estimator: {estimator: {"seconds": t, output index: {greek: value}}}."""
    day, model_key, product, seed = job
    hk, g, ratio, disc, p, *_ = _kernel(day, model_key, product)
    n_out = len(outputs(product))
    res = {}

    def est(parts, x0=0.0):
        r = _greeks.estimators(hk, g, ratio, disc, p, PATHS, seed, x0, 1.0, parts=parts)
        return dict(zip(r.names, r.mean, strict=True))

    def key(name, o):
        return name + (("_principal", "_coupons")[o] if product == "ac" else "")

    r, t = _timed(lambda: est(1))
    res["pathwise"] = {"seconds": t, **{o: {"delta": r[key("delta_pw", o)],
                                            "vega": r[key("vega_pw", o)]} for o in range(n_out)}}  # fmt: skip
    adj, t = {}, 0.0
    for o in range(n_out):
        w = (1.0, 0.0) if o == 0 else (0.0, 1.0)
        a, dt = _timed(lambda w=w: _greeks.adjoint(hk, g, ratio, disc, p, PATHS, seed, 0.0, 1.0,
                                                   w[0], w[1]))  # fmt: skip
        adj[o] = {"delta": a.mean[1], "vega": a.mean[2]}
        t += dt
    res["adjoint"] = {"seconds": t, **adj}
    r, t = _timed(lambda: est(2))
    res["likelihood_ratio"] = {"seconds": t, **{o: {"delta": r[key("delta_lr", o)],
                                                    "dxx": r[key("dxx_lr", o)],
                                                    "vega": r[key("vega_lr", o)]}
                                                for o in range(n_out)}}  # fmt: skip
    if product == "ac":
        r, t = _timed(lambda: est(4))
        res["vibrato"] = {"seconds": t, **{o: {"delta": r[key("delta_vibrato", o)],
                                               "vega": r[key("vega_vibrato", o)]}
                                           for o in range(n_out)}}  # fmt: skip
    for name, smooth in (("bump_smooth", True), ("bump_raw", False)):
        t, v = 0.0, {}
        for pt, (x0, lam) in {"mid": (0, 1), "x+": (STEP, 1), "x-": (-STEP, 1),
                              "lam+": (0, 1 + STEP), "lam-": (0, 1 - STEP)}.items():  # fmt: skip
            r, dt = _timed(lambda x0=x0, lam=lam, smooth=smooth: _greeks.price(
                hk, g, ratio, disc, p, PATHS, seed, smooth, x0, lam))  # fmt: skip
            v[pt], t = list(r.value), t + dt
        res[name] = {"seconds": t, **{o: {
            "delta": (v["x+"][o] - v["x-"][o]) / (2 * STEP),
            "dxx": (v["x+"][o] - 2 * v["mid"][o] + v["x-"][o]) / STEP**2,
            "vega": (v["lam+"][o] - v["lam-"][o]) / (2 * STEP)} for o in range(n_out)}}  # fmt: skip
    (up, t1), (down, t2) = _timed(lambda: est(1, STEP)), _timed(lambda: est(1, -STEP))
    res["pathwise_gamma"] = {"seconds": t1 + t2, **{
        o: {"dxx": (up[key("delta_pw", o)] - down[key("delta_pw", o)]) / (2 * STEP)}
        for o in range(n_out)}}  # fmt: skip
    return job, res


def _estimator_stats(reps: list[dict], reference: dict) -> dict:
    """Across seeds: mean, error of one run (spread), bias against the reference and its
    error, CPU seconds of one run, efficiency = variance x seconds."""
    out = {}
    for name in reps[0]:
        seconds = float(np.mean([r[name]["seconds"] for r in reps]))
        out[name] = {"seconds": seconds}
        for o in (k for k in reps[0][name] if k != "seconds"):
            per = {}
            for greek in reps[0][name][o]:
                a = np.array([r[name][o][greek] for r in reps])
                sd = float(a.std(ddof=1))
                ref, ref_err = reference[o][greek]
                per[greek] = {"mean": float(a.mean()), "error": sd,
                              "bias": float(a.mean() - ref),
                              "bias_error": float(np.hypot(sd / np.sqrt(len(a)), ref_err)),
                              "efficiency": sd * sd * seconds}  # fmt: skip
            out[name][o] = per
    return out


# ------------------------------------------------------------------ adjoint cost


def _cost_job(case, repeats=3):
    day, model_key, product = case
    hk, g, ratio, disc, p, m, c, lev = _kernel(day, model_key, product)
    rng = np.random.default_rng(0)
    size = len(g.leverage)

    def best(f):
        return min(_timed(f)[1] for _ in range(repeats))

    price = best(lambda: _greeks.price(hk, g, ratio, disc, p, PATHS, 2, True, 0.0, 1.0))
    out = {"price_seconds": price, "inputs_full_grid": size + 7, "adjoint_over_price": {}}
    for k in (0, 1, 8, 64):
        proj = [rng.standard_normal(size).tolist() for _ in range(k)]
        t = best(lambda proj=proj: _greeks.adjoint(hk, g, ratio, disc, p, PATHS, 2, 0.0, 1.0,
                                                   1.0, 0.0, proj))  # fmt: skip
        out["adjoint_over_price"][str(k)] = t / price
    t0 = time.process_time()
    greeks.ssvi_greeks(m, _model(day)[1], MODELS[model_key], c, lev, paths=PATHS)
    out["ssvi_greeks_seconds"] = time.process_time() - t0  # Python chain and set-up included
    return case, out


# ------------------------------------------------------------------ driver


def run(workers: int = 16, cost_workers: int = 4, dates=DATES) -> dict:
    cases = [(d, mk, pr) for d in dates for mk in MODELS for pr in greeks.STEP8]
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(_calibrate, cases))
        ref_jobs = [(*c, pt, b) for c in cases for pt in POINTS for b in range(REF_BATCHES)]
        est_jobs = [(*c, 11 + s) for c in cases for s in range(REPS)]
        pde_jobs = [(d, pr) for d in dates for pr in PDE_PRODUCTS]
        # Longest jobs first.
        ref_jobs.sort(key=lambda j: -greeks.STEP8[j[2]].maturity)
        ref_f = [pool.submit(_reference_job, j) for j in ref_jobs]
        est_f = [pool.submit(_estimator_job, j) for j in est_jobs]
        pde_f = [pool.submit(_pde_job, j) for j in pde_jobs]
        refs, ests, pdes = {}, {}, {}
        for f in ref_f:
            (d, mk, pr, pt, b), v = f.result()
            refs.setdefault((d, mk, pr), {}).setdefault(pt, {})[b] = v
        for f in est_f:
            (d, mk, pr, s), v = f.result()
            ests.setdefault((d, mk, pr), []).append(v)
        for f in pde_f:
            (d, pr), v = f.result()
            pdes[(d, pr)] = v
    with ProcessPoolExecutor(cost_workers) as pool:
        costs = dict(pool.map(_cost_job, cases))
    results = []
    for case in cases:
        d, mk, pr = case
        reference = _reference(refs[case])
        stats = _estimator_stats(ests[case], reference)
        for o, name in enumerate(outputs(pr)):
            results.append({
                "date": d, "model": mk, "product": name,
                "reference": reference[o],
                "pde": pdes.get((d, pr)) if mk == "lv" else None,
                "estimators": {e: {"seconds": s["seconds"], **s[o]} for e, s in stats.items()},
                "cost": costs[case] if o == 0 else None,
            })  # fmt: skip
    out = {"settings": {"dates": list(dates), "models": MODELS, "reference_paths":
                        REF_BATCHES * REF_PATHS, "reference_batches": REF_BATCHES,
                        "reference_step": REF_STEP, "reference_step_dxx": REF_STEP_DXX,
                        "repeats": REPS, "paths": PATHS, "step": STEP},
           "wall_seconds": time.perf_counter() - start, "cases": results}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "benchmark.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------ summary


BASELINE = {"delta": "pathwise", "vega": "pathwise", "dxx": "bump_smooth"}


def summary(data: dict) -> dict:
    """Across cases, per estimator and Greek: number of cases, bias z-scores (count above 3,
    largest) and the median, min and max efficiency relative to the baseline (pathwise for
    delta and vega, bump of the smooth estimator for dxx; above 1 is worse). Plus the adjoint
    cost ratios and, under local volatility, the gap between the reference and the PDE."""
    rows: dict = {}
    for case in data["cases"]:
        est = case["estimators"]
        for name, per in est.items():
            for greek, s in per.items():
                if greek == "seconds":
                    continue
                r = rows.setdefault(f"{name}/{greek}", {"z": [], "rel": []})
                if s["bias_error"] > 0:
                    r["z"].append(abs(s["bias"]) / s["bias_error"])
                base = est[BASELINE[greek]][greek]["efficiency"]
                if base > 0:
                    r["rel"].append(s["efficiency"] / base)
    out = {"estimators": {k: {"cases": len(v["z"]), "z_above_3": sum(z > 3 for z in v["z"]),
                              "z_max": max(v["z"]),
                              "relative_efficiency": [float(np.median(v["rel"])),
                                                      min(v["rel"]), max(v["rel"])]}
                          for k, v in sorted(rows.items())}}  # fmt: skip
    costs = [c["cost"] for c in data["cases"] if c["cost"]]
    out["adjoint_over_price"] = {k: [float(np.median(a)), min(a), max(a)] for k in costs[0][
        "adjoint_over_price"] for a in [[c["adjoint_over_price"][k] for c in costs]]}  # fmt: skip
    ss = [c["ssvi_greeks_seconds"] / c["price_seconds"] for c in costs]
    out["ssvi_greeks_over_price"] = [float(np.median(ss)), min(ss), max(ss)]
    out["pde_gap"] = {f"{c['date']}/{c['product']}": {g: [c["reference"][g][0]] + [
        c["pde"][s][g] for s in ("step_2e-3", "step_5e-4")] for g in ("delta", "dxx", "vega")}
        for c in data["cases"] if c["pde"]}  # fmt: skip
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--cost-workers", type=int, default=4)
    ap.add_argument("--summary", action="store_true", help="summarize benchmark.json")
    args = ap.parse_args(argv)
    if args.summary:
        data = json.loads((OUT / "benchmark.json").read_text())
        print(json.dumps(summary(data), indent=1))
        return
    out = run(args.workers, args.cost_workers)
    print(f"{len(out['cases'])} cases in {out['wall_seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
