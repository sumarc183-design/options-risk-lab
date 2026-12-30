"""Step 10, task 6 (d): the step 8 exotics under the calibrated rough Bergomi (ROUGH-PLAN section 4).

Same products, curves and time grid as step 8 (`lsv.Spec` defaults; calendar-daily steps of
1/365): down-and-in put 100/80 1y, up-and-out call 100/120 6m, double no-touch 85-115% 3m,
forward-start ATM call 3m -> 6m on the return, autocall 1y with quarterly calls at 100% and a 70%
capital barrier at maturity, reported as its fair annual coupon 4 (1 - principal) / coupons.

The simulation is vectorized in numpy, in blocks of paths: the hybrid-scheme convolution of all
steps is one matrix product with the lower-triangular Toeplitz matrix of the kernel weights.
The spot is S_t = F_t / S_0 exp(x_t) in fractions of spot, x the forward-normalized log price.
Continuous barriers use the Brownian-bridge survival probability of each step (its expectation,
not a uniform draw), with the step variance v dt. The forward variance is the snapshot's own
curve (`varswap`), flat beyond its last tenor.

Output (`run`): data/rough/exotics.json, given the calibration of task 5.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import lsv, varswap
from .ingest import ROOT
from .localvol import SSVIModel

SURFACES = ROOT / "wide" / "surfaces.json"
OUT = ROOT / "rough" / "exotics.json"
SPEC = lsv.Spec()
DT = 1 / 365
PATHS, BLOCK = 200_000, 10_000


def kernel_matrix(h: float, n: int, dt: float) -> tuple[np.ndarray, float, float, np.ndarray]:
    """Toeplitz G (n x n) with Y_i = sqrt(2H) (I_i + sum_j G[j, i] dW_j), the last-cell
    coefficients (c1, c2) and the discrete variance of Y at every step."""
    a = h - 0.5
    k = np.arange(2, n + 1)
    g = np.ones(n + 1)
    if a != 0:
        g[2:] = (((k ** (a + 1) - (k - 1) ** (a + 1)) / (a + 1)) ** (1 / a) * dt) ** a
    var_i = dt ** (2 * a + 1) / (2 * a + 1)
    c1 = dt ** (a + 1) / (a + 1) / np.sqrt(dt)
    c2 = np.sqrt(max(var_i - c1**2, 0.0))
    G = np.zeros((n, n))
    for i in range(n):  # column i: Y at step i + 1 uses dW_j, j < i, with weight g[i - j + 1]
        j = np.arange(i)
        G[j, i] = g[i - j + 1]
    var = np.r_[0.0, 2 * h * (var_i + np.r_[0.0, np.cumsum(g[2:] ** 2 * dt)])]  # steps 0..n
    return G, c1, c2, var


def _survive(x0, x1, b0, b1, s2, below: bool):
    d0, d1 = (x0 - b0, x1 - b1) if below else (b0 - x0, b1 - x1)
    p = np.where(
        (d0 > 0) & (d1 > 0), 1 - np.exp(-2 * np.maximum(d0, 0) * np.maximum(d1, 0) / s2), 0.0
    )
    return p


def simulate_products(H, eta, rho, model: SSVIModel, xi0, paths=PATHS, seed=1) -> dict:
    """Prices (mean, standard error) of the five products, in fractions of spot."""
    n = int(round(SPEC.dip[2] / DT))  # one year
    t = np.arange(n + 1) * DT
    ratio = model.forward(t) / model.spot
    disc = model.discount(t)
    G, c1, c2, var = kernel_matrix(H, n, DT)
    xi = np.asarray(xi0(t), float)
    step = {round(x, 10): int(round(x / DT)) for x in SPEC.times()}
    k_fs0, k_fs1 = step[SPEC.forward_start[0]], step[SPEC.forward_start[1]]
    ac_steps = [step[d] for d in SPEC.autocall[0]]
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("dip", "uoc", "dnt", "fs", "ac_principal", "ac_coupons")}
    for _ in range(paths // BLOCK):
        z = rng.standard_normal((BLOCK // 2, n, 3))
        for zz in (z, -z):  # antithetic halves, averaged pair by pair below
            res = _block(zz, H, eta, rho, G, c1, c2, var, xi, ratio, disc, n,
                         k_fs0, k_fs1, ac_steps)  # fmt: skip
            for key, v in res.items():
                out[key].append(v)
    prices = {}
    for key, parts in out.items():
        pair = 0.5 * (np.concatenate(parts[0::2]) + np.concatenate(parts[1::2]))
        prices[key] = (float(pair.mean()), float(pair.std(ddof=1) / np.sqrt(len(pair))))
    pr, co = prices["ac_principal"][0], prices["ac_coupons"][0]
    prices["ac_coupon"] = (4 * (1 - pr) / co, float("nan"))
    return prices


def _block(z, H, eta, rho, G, c1, c2, var, xi, ratio, disc, n, k_fs0, k_fs1, ac_steps) -> dict:
    m = len(z)
    dw = np.sqrt(DT) * z[:, :, 0]
    y = np.sqrt(2 * H) * (c1 * z[:, :, 0] + c2 * z[:, :, 1] + dw @ G)  # Y at steps 1..n
    v = np.empty((m, n + 1))
    v[:, 0] = xi[0]
    v[:, 1:] = xi[None, 1:] * np.exp(eta * y - 0.5 * eta**2 * var[None, 1:])
    dx = -0.5 * v[:, :-1] * DT + np.sqrt(v[:, :-1]) * (
        rho * dw + np.sqrt(1 - rho**2) * np.sqrt(DT) * z[:, :, 2]
    )
    x = np.concatenate([np.zeros((m, 1)), np.cumsum(dx, 1)], 1)
    s2 = np.maximum(v[:, :-1] * DT, 1e-300)
    lr = np.log(ratio)

    def survival(level, steps, below):
        b = np.log(level) - lr[: steps + 1]  # barrier in x
        p = _survive(x[:, :steps], x[:, 1:steps + 1], b[None, :steps], b[None, 1:steps + 1],
                     s2[:, :steps], below)  # fmt: skip
        return np.prod(p, 1)

    spot = ratio[None] * np.exp(x)
    k, bar, T = SPEC.dip
    i = int(round(T / DT))
    dip = (1 - survival(bar, i, True)) * disc[i] * np.maximum(k - spot[:, i], 0)
    k, bar, T = SPEC.uoc
    i = int(round(T / DT))
    uoc = survival(bar, i, False) * disc[i] * np.maximum(spot[:, i] - k, 0)
    lo, hi, T = SPEC.dnt
    i = int(round(T / DT))
    dnt = survival(lo, i, True) * survival(hi, i, False) * disc[i]
    fs = disc[k_fs1] * np.maximum(spot[:, k_fs1] / spot[:, k_fs0] - 1, 0)
    call, capital = SPEC.autocall[1], SPEC.autocall[2]
    alive = np.ones(m, bool)
    paid, count = np.zeros(m), np.zeros(m)
    for obs, i in enumerate(ac_steps, start=1):
        s = spot[:, i]
        called = alive & (s >= call)
        paid[called], count[called] = disc[i], disc[i] * obs
        alive &= ~called
        if obs == len(ac_steps):
            paid[alive] = disc[i] * np.where(s[alive] >= capital, 1.0, s[alive])
    return {"dip": dip, "uoc": uoc, "dnt": dnt, "fs": fs, "ac_principal": paid, "ac_coupons": count}


def price_date(job) -> dict:
    day, params = job
    model = SSVIModel.from_snapshot(json.loads(SURFACES.read_text())["surfaces"][day])
    fv = json.loads(varswap.OUT.read_text())[day]
    prices = simulate_products(*params, model, varswap.curve(fv))
    return {"date": day, "params": list(params), "prices": prices}


def run(workers: int = 16) -> dict:
    cal = json.loads((ROOT / "rough" / "calibration.json").read_text())["dates"]
    jobs = [(c["date"], c["network"]["params"]) for c in cal]
    with ProcessPoolExecutor(workers) as pool:
        res = list(pool.map(price_date, jobs))
    OUT.write_text(json.dumps({"dates": res}, indent=1))
    return {"dates": len(res)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=16)
    print(run(ap.parse_args(argv).workers))


if __name__ == "__main__":
    main()
