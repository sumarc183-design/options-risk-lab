"""Step 10, task 6 (c): skew stickiness ratio of the calibrated rough Bergomi (ROUGH-PLAN section 4).

Given the information at time d, rough Bergomi is again rough Bergomi, with the forward variance
curve xi_d(u) = E[v_u | F_d] = xi_0(u) exp(eta sqrt(2H) G(u) - eta^2 (u^2H - (u - d)^2H) / 2),
G(u) = int_0^d (u - s)^(H - 1/2) dW_s. One trading day (d = 1/252, as in step 8) is simulated on
SUB sub-steps by the hybrid scheme, in numpy. On each path the new curve is averaged onto the
network segments in remaining time, and the network prices the new 30-day ATM volatility.

Model SSR = beta / skew, with beta the regression slope of the change of the 30-day ATM
volatility on the one-day log return across paths, and skew the 30-day ATM skew of the SSVI
surface (`ssr.ssvi_skew`, as for local volatility and LSV in step 8). The network's own 30-day
skew is reported beside it. Check on CHECK_DATES: on a subsample of paths, the simulator
reprices the new 30-day ATM volatility from each path's curve.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import rough, ssr
from . import rough_train as rt
from .ingest import ROOT
from .rough_calib import CHECK_DATES
from .rough_calib import OUT as CALIBRATION
from .rough_net import Pricer
from .surfaces import STRESS

DAY, SUB, NODES = 1 / ssr.TRADING_DAYS, 16, 10
TENOR = ssr.TENOR


def kernel_weights(h: float, u: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """w_j(u) with w_j^2 dt = int over cell j of (u - s)^(2H - 1) ds: each cell's variance exact."""
    u = np.asarray(u)[:, None]
    a, b = edges[None, :-1], edges[None, 1:]
    cell = ((u - a) ** (2 * h) - (u - b) ** (2 * h)) / (2 * h)
    return np.sqrt(cell / (b - a))


def one_day(H, eta, rho, xi: np.ndarray, paths: int = 50_000, seed: int = 3):
    """Log returns over one day and the new forward variance on the network segments, (paths, 8).

    Antithetic pairs are the two halves of the sample."""
    rng = np.random.default_rng(seed)
    half = paths // 2
    z = rng.standard_normal((half, SUB, 3))
    z = np.concatenate([z, -z])
    dt, a = DAY / SUB, H - 0.5
    xi0 = rt.xi_function(xi)
    dw = np.sqrt(dt) * z[:, :, 0]
    var_i = dt ** (2 * a + 1) / (2 * a + 1)
    c1 = dt ** (a + 1) / (a + 1) / np.sqrt(dt)
    c2 = np.sqrt(max(var_i - c1**2, 0.0))
    k = np.arange(2, SUB + 1)
    gam = np.r_[0.0, 0.0, np.ones(SUB - 1)]  # H = 1/2: kernel 1
    if a != 0:
        gam[2:] = (((k ** (a + 1) - (k - 1) ** (a + 1)) / (a + 1)) ** (1 / a) * dt) ** a
    v_prev = np.full(paths, xi0(0.0))
    x = np.zeros(paths)
    var_acc = var_i
    for i in range(1, SUB + 1):
        if i >= 2:
            var_acc += gam[i] ** 2 * dt
        x += -0.5 * v_prev * dt + np.sqrt(v_prev) * (rho * dw[:, i - 1]
                                                    + np.sqrt(1 - rho**2) * np.sqrt(dt) * z[:, i - 1, 2])  # fmt: skip
        conv = c1 * z[:, i - 1, 0] + c2 * z[:, i - 1, 1]
        for kk in range(2, i + 1):
            conv += gam[kk] * dw[:, i - kk]
        y = np.sqrt(2 * H) * conv
        v_prev = xi0(i * dt) * np.exp(eta * y - 0.5 * eta**2 * 2 * H * var_acc)
    u = DAY + node_taus()
    w = kernel_weights(H, u, np.linspace(0.0, DAY, SUB + 1))  # (nodes, SUB)
    g = dw @ w.T  # (paths, nodes)
    comp = u ** (2 * H) - (u - DAY) ** (2 * H)
    new = xi0(u)[None] * np.exp(eta * np.sqrt(2 * H) * g - 0.5 * eta**2 * comp[None])
    return x, new.reshape(paths, len(rt.MATURITIES), NODES).mean(2)


def node_taus() -> np.ndarray:
    """Remaining times at the midpoints of NODES sub-intervals of each network segment."""
    edges_t = np.r_[0.0, rt.MATURITIES]
    return np.concatenate([lo + (np.arange(NODES) + 0.5) * (hi - lo) / NODES
                           for lo, hi in zip(edges_t[:-1], edges_t[1:], strict=True)])  # fmt: skip


def atm_and_skew(iv: np.ndarray, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """30-day ATM vol (total variance interpolated between the 4- and 8-week points, z = 0) and
    ATM skew d sigma / d k (from z = +-0.5), for grids (n, 8, 9) with curves (n, 8)."""
    i0, i1 = 2, 3  # 4 and 8 weeks
    t0, t1 = rt.MATURITIES[i0], rt.MATURITIES[i1]
    u = (TENOR - t0) / (t1 - t0)
    zc, zm, zp = 5, 4, 6
    w = (1 - u) * iv[:, i0, zc] ** 2 * t0 + u * iv[:, i1, zc] ** 2 * t1
    atm = np.sqrt(w / TENOR)
    sq = np.sqrt(np.array([rt.total_vs(c) for c in np.atleast_2d(xi)]))
    s0 = (iv[:, i0, zp] - iv[:, i0, zm]) / (sq[:, i0] * (rt.Z[zp] - rt.Z[zm]))
    s1 = (iv[:, i1, zp] - iv[:, i1, zm]) / (sq[:, i1] * (rt.Z[zp] - rt.Z[zm]))
    return atm, (1 - u) * s0 + u * s1


def model_ssr(pricer, params, xi: np.ndarray, ssvi_skew: float, paths=50_000, seed=3) -> dict:
    x, new = one_day(*params, xi, paths=paths, seed=seed)
    before, net_skew = atm_and_skew(pricer(np.r_[params, xi]), xi[None])
    after, _ = atm_and_skew(pricer(np.column_stack([np.tile(params, (len(x), 1)), new])), new)
    d = after - before[0]
    beta = float(np.cov(d, x)[0, 1] / np.var(x, ddof=1))
    ns = float(net_skew[0])
    return {"beta": beta, "ssr": beta / ssvi_skew, "ssr_network_skew": beta / ns if ns else np.nan,
            "network_skew": ns, "atm": float(before[0]),
            "mean_change": float(d.mean()), "returns": x, "changes": d, "curves": new}  # fmt: skip


def simulator_atm(params, curve: np.ndarray, paths=20_000, seed=5) -> float:
    """30-day ATM implied vol by the simulator under a piecewise-constant curve (network
    segments), at the training discretization."""
    f = rt.xi_function(curve)
    p = rough.call_prices(*params, f, [TENOR], [[0.0]], paths=paths, seed=seed)[0][0][0]
    return rough.implied_vol(p, 0.0, TENOR)


# ------------------------------------------------------------------------------ run

OUT = ROOT / "rough" / "ssr.json"
CHECK_PATHS = 40  # paths repriced by the simulator on each check date


def ssr_date(case: dict) -> dict:
    """Model SSR on one date; on the check dates, the network's new ATM vols against the
    simulator's on CHECK_PATHS paths."""
    day, params, xi, skew = (
        case["date"],
        np.array(case["params"]),
        np.array(case["xi"]),
        case["skew"],
    )
    pricer = Pricer.load()
    r = model_ssr(pricer, params, xi, skew)
    out = {"date": day, "params": params.tolist(), "ssvi_skew": skew} | {
        k: r[k] for k in ("beta", "ssr", "ssr_network_skew", "network_skew", "atm", "mean_change")
    }
    if day in CHECK_DATES:
        before = simulator_atm(params, xi)
        sim = np.array([simulator_atm(params, c) for c in r["curves"][:CHECK_PATHS]])
        net = r["changes"][:CHECK_PATHS] + r["atm"]
        x = r["returns"][:CHECK_PATHS]
        out["check"] = {"paths": CHECK_PATHS, "atm_simulator": before,
                        "rmse_vs_network": float(np.sqrt(np.mean((sim - net) ** 2))),
                        "beta_network": float(np.polyfit(x, net, 1)[0]),
                        "beta_simulator": float(np.polyfit(x, sim, 1)[0])}  # fmt: skip
    return out


def run(workers: int = 12) -> dict:
    step8 = json.loads(ssr.OUT.read_text())
    skews = {m["date"]: m["ssvi_skew"] for m in step8["models"]}
    calib = json.loads(CALIBRATION.read_text())["dates"]
    curves = rt.snapshot_curves()
    stress = {d.isoformat() for d in STRESS}
    cases = [{"date": c["date"], "params": c["network"]["params"], "xi": list(curves[c["date"]]),
              "skew": skews[c["date"]]} for c in calib]  # fmt: skip
    with ProcessPoolExecutor(workers) as pool:
        models = list(pool.map(ssr_date, cases))
    monthly = [m for m in models if m["date"] not in stress]
    lo, hi = step8["realised_pooled"]["2015-2019"]["ci95"]
    vals = [m["ssr"] for m in monthly]
    med = float(np.median(vals))
    decision = {"median_ssr": med, "passes": bool(lo <= med <= hi), "interval": [lo, hi],
                "iqr": [float(np.quantile(vals, q)) for q in (0.25, 0.75)],
                "median_ssr_network_skew": float(np.median([m["ssr_network_skew"] for m in monthly])),
                "step8": step8["decision"]}  # fmt: skip
    out = {"monthly_dates": len(monthly), "decision": decision, "models": models}
    OUT.write_text(json.dumps(out, indent=1))
    return decision


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=12)
    print(json.dumps(run(ap.parse_args(argv).workers), indent=1))


if __name__ == "__main__":
    main()
