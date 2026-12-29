"""Step 10, task 2: variance swaps and the forward variance curve of each SSVI snapshot.

The fair total variance of a variance swap of maturity T is the price of the log contract,
w_VS(T) = -2 E[log(S_T / F_T)] = 2 int OTM(k) e^(-k) dk, with OTM(k) the out-of-the-money option
on the forward-normalized spot at log-moneyness k (put for k < 0, call for k > 0), priced by
Black from the SSVI total variance w(k, T) (Carr and Madan, 1998). SSVI depends on T only
through theta(T), so w_VS is computed at the SSVI tenors.

The forward variance curve of rough Bergomi (ROUGH-PLAN section 2) is piecewise constant
between the tenors, xi_i = (w_VS(T_i) - w_VS(T_(i-1))) / (T_i - T_(i-1)) with T_0 = 0, and flat
beyond the last tenor. The simulator and the network use that same curve.

Output (`run`): data/rough/forward_variance.json.
"""

import json

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from .ingest import ROOT
from .localvol import SSVIModel

SURFACES = ROOT / "wide" / "surfaces.json"
OUT = ROOT / "rough" / "forward_variance.json"


def _integrand(k: float, w: float) -> float:
    """2 OTM(k) e^(-k) on a unit forward, written to avoid overflow in the far wings."""
    s = np.sqrt(w)
    d1 = -k / s + s / 2
    d2 = d1 - s
    if k >= 0:  # call: e^(-k) N(d1) - N(d2)
        return 2 * float(np.exp(-k + norm.logcdf(d1)) - norm.cdf(d2))
    return 2 * float(norm.cdf(-d2) - np.exp(-k + norm.logcdf(-d1)))  # put


def variance_swap(model: SSVIModel, t: float, tol: float = 1e-14) -> float:
    """Fair total variance of the variance swap of maturity t (log-contract integral), on
    [-L, L] with L doubled until the integrand is below tol at both ends."""

    def f(k):
        return _integrand(k, float(model.total_variance(k, t)[0]))

    lim = 1.0
    while max(abs(f(lim)), abs(f(-lim))) > tol and lim < 512:
        lim *= 2
    kw = dict(limit=400, epsabs=1e-13, epsrel=1e-11)
    return quad(f, -lim, 0, **kw)[0] + quad(f, 0, lim, **kw)[0]


def forward_variance(model: SSVIModel) -> dict:
    """Variance-swap total variance at the tenors and the piecewise-constant forward variance."""
    tenors = np.asarray(model.tenors, float)
    w = np.array([variance_swap(model, t) for t in tenors])
    xi = np.diff(np.r_[0.0, w]) / np.diff(np.r_[0.0, tenors])
    return {"tenors": tenors.tolist(), "w_vs": w.tolist(), "xi": xi.tolist(),
            "atm_theta": np.asarray(model.theta_nodes, float).tolist()}  # fmt: skip


def curve(fv: dict):
    """xi_0(t) as a vectorized callable: xi_i on (T_(i-1), T_i], the last value beyond."""
    edges, xi = np.asarray(fv["tenors"]), np.asarray(fv["xi"])

    def xi0(t):
        i = np.clip(np.searchsorted(edges, np.asarray(t, float), side="left"), 0, len(xi) - 1)
        return xi[i]

    return xi0


def run() -> dict:
    surfaces = json.loads(SURFACES.read_text())["surfaces"]
    out = {day: forward_variance(SSVIModel.from_snapshot(s)) for day, s in surfaces.items()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    res = run()
    xi = np.array([v["xi"][0] for v in res.values()])
    print(f"{len(res)} snapshots; first-segment forward vol: median {np.median(np.sqrt(xi)):.3f}")
