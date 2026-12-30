"""Step 10, task 5: calibration of rough Bergomi to the 64 SSVI snapshots (ROUGH-PLAN section 3).

Target: the SSVI implied volatilities of a snapshot on the network grid, k = z sqrt(w_VS(T)) at
the eight grid maturities, with the snapshot's forward variance averaged onto the network
segments (`rough_train.segment_xi`). The forward variance is fixed by the market; the fit moves
H, eta and rho only.

Network calibration: bounded Levenberg-Marquardt (trust-region reflective) on the 72 residuals
with the network's own Jacobian, from STARTS starting points; the best fit is kept. Points that
end on the boundary of the training box are flagged.

Checks: at each calibrated point the simulator reprices the grid with CHECK_PATHS paths at the
training discretization; the gap between network and simulator is reported. On CHECK_DATES a
direct calibration by Monte Carlo (common random numbers, finite-difference Jacobian) starts
from the network optimum and tests whether the network missed it.

Comparison: Heston with the step 8 fit (data/exotics/prices.json), priced by Fourier on the same
grid. Errors in implied-volatility points: whole grid, and the short end (maturities up to four
weeks).

Output: data/rough/calibration.json.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import least_squares

from . import rough_train as rt
from .heston import Heston
from .ingest import ROOT
from .localvol import SSVIModel
from .rough_net import Pricer

SURFACES = ROOT / "wide" / "surfaces.json"
PRICES = ROOT / "exotics" / "prices.json"
OUT = ROOT / "rough" / "calibration.json"
STARTS = ((0.1, 1.9, -0.9), (0.05, 3.0, -0.7), (0.3, 1.0, -0.5), (0.02, 1.5, -0.95),
          (0.45, 2.5, -0.3))  # fmt: skip
CHECK_PATHS = 400_000
CHECK_DATES = ("2017-06-01", "2018-02-05", "2020-03-16")
SHORT = rt.MATURITIES <= 4 / 52
LOWER = np.array([v[0] for v in rt.BOX.values()])
UPPER = np.array([v[1] for v in rt.BOX.values()])


def target(model: SSVIModel, xi: np.ndarray) -> np.ndarray:
    """SSVI implied vols (8, 9) on the network grid of a forward variance xi."""
    out = np.empty((len(rt.MATURITIES), len(rt.Z)))
    for i, (t, ks) in enumerate(zip(rt.MATURITIES, rt.log_strikes(xi), strict=True)):
        w = model.total_variance(np.asarray(ks), t)[0]
        out[i] = np.sqrt(w / t)
    return out


def rmse(a: np.ndarray, b: np.ndarray, rows=slice(None)) -> float:
    d = (np.asarray(a) - np.asarray(b))[rows]
    return float(np.sqrt(np.nanmean(d**2)))


def fit_network(pricer: Pricer, xi: np.ndarray, iv: np.ndarray) -> dict:
    y = iv.ravel()

    def res(p):
        return pricer(np.r_[p, xi]).ravel() - y

    def jac(p):
        return pricer.jacobian(np.r_[p, xi])[1]

    best = None
    for s in STARTS:
        r = least_squares(res, np.array(s), jac=jac, bounds=(LOWER, UPPER), method="trf",
                          x_scale=UPPER - LOWER, xtol=1e-10, ftol=1e-12)  # fmt: skip
        if best is None or r.cost < best.cost:
            best = r
    p = best.x
    edge = (np.isclose(p, LOWER, atol=1e-4) | np.isclose(p, UPPER, atol=1e-4)).tolist()
    return {"params": p.tolist(), "rmse": float(np.sqrt(np.mean(best.fun**2))),
            "at_bound": dict(zip(rt.BOX, edge, strict=True)), "nfev": int(best.nfev)}  # fmt: skip


def fit_monte_carlo(xi: np.ndarray, iv: np.ndarray, start, paths=100_000, step=0.01) -> dict:
    """Direct calibration with the simulator (common random numbers across evaluations)."""
    y = iv.ravel()
    calls = [0]

    def res(p):
        calls[0] += 1
        out = rt.label(np.r_[p, xi], paths=paths, seed=12345)[0].ravel() - y
        return np.nan_to_num(out, nan=0.0)

    r = least_squares(res, np.array(start), bounds=(LOWER, UPPER), method="trf",
                      diff_step=step, x_scale=UPPER - LOWER, max_nfev=40)  # fmt: skip
    return {"params": r.x.tolist(), "rmse": float(np.sqrt(np.mean(r.fun**2))),
            "evaluations": calls[0]}  # fmt: skip


def heston_grid(h: Heston, model: SSVIModel, xi: np.ndarray) -> np.ndarray:
    from .rough import implied_vol

    out = np.full((len(rt.MATURITIES), len(rt.Z)), np.nan)
    for i, (t, ks) in enumerate(zip(rt.MATURITIES, rt.log_strikes(xi), strict=True)):
        strikes = np.exp(ks)
        prices = h.prices(1.0, strikes, t)
        out[i] = [implied_vol(p, k, t) for p, k in zip(prices, ks, strict=True)]
    return out


def calibrate_date(day: str) -> dict:
    snap = json.loads(SURFACES.read_text())["surfaces"][day]
    model = SSVIModel.from_snapshot(snap)
    xi = rt.snapshot_curves()[day]
    iv = target(model, xi)
    pricer = Pricer.load()
    t0 = time.perf_counter()
    fit = fit_network(pricer, xi, iv)
    fit["seconds"] = time.perf_counter() - t0
    net_iv = pricer(np.r_[fit["params"], xi])[0]
    mc_iv, mc_err = rt.label(np.r_[fit["params"], xi], paths=CHECK_PATHS, seed=999)
    step8 = {d["date"]: d for d in json.loads(PRICES.read_text())["dates"]}[day]
    hes = heston_grid(Heston(**step8["heston"]), model, xi)
    out = {"date": day, "network": fit,
           "rough_rmse": {"network": rmse(net_iv, iv), "simulator": rmse(mc_iv, iv),
                          "simulator_short": rmse(mc_iv, iv, SHORT)},
           "network_vs_simulator": {"rmse": rmse(net_iv, mc_iv),
                                    "max": float(np.nanmax(np.abs(net_iv - mc_iv))),
                                    "mc_error": float(np.sqrt(np.nanmean(mc_err**2)))},
           "heston_rmse": {"all": rmse(hes, iv), "short": rmse(hes, iv, SHORT)},
           "target": iv.tolist(), "simulator_iv": mc_iv.tolist(), "heston_iv": hes.tolist()}  # fmt: skip
    if day in CHECK_DATES:
        t0 = time.perf_counter()
        out["direct"] = fit_monte_carlo(xi, iv, fit["params"])
        out["direct"]["seconds"] = time.perf_counter() - t0
    return out


def run(workers: int = 16) -> dict:
    days = list(json.loads(SURFACES.read_text())["surfaces"])
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(calibrate_date, days))
    OUT.write_text(json.dumps({"dates": results}, indent=1))
    return {"dates": len(results)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=16)
    print(run(ap.parse_args(argv).workers))


if __name__ == "__main__":
    main()
