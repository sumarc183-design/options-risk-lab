"""Step 8, task 6: the skew stickiness ratio (SSR), realised and model-implied.

SSR = beta / skew, with beta the regression slope of the change of the 30-day at-the-money
(forward) volatility on the log-return of the index and skew = d sigma / d log K at the money,
30 days. Sticky strike gives 1, sticky moneyness 0, local volatility about 2 at short maturity.

Realised (EXOTICS-PLAN section 6): each session, a weighted quadratic in y = log(K/F) is fitted
to out-of-the-money implied volatilities near the money of every expiry from 10 to 70 days;
level and slope at y = 0 are interpolated to 30 days (total variance and slope linear in T).
Over consecutive sessions, SSR = sum(d sigma_t r_t) / sum(skew_{t-1} r_t^2), with a 95%
moving-block bootstrap interval (blocks of 20 sessions).

Model: the slope of the model's own one-day regression of the 30-day ATM vol on log S, taken
at +-1 daily standard deviation h = sigma_ATM / sqrt(252), the scale of the realised moves. With
dlog S = L sqrt(V) dW1 and dV = ... + xi sqrt(V) dW2, E[dV | dlog S] = rho xi dlog S / L, so the
state moves to (x +- h, V +- rho xi h / L). Local volatility moves x only (PDE, local volatility
fixed in absolute strike); Heston, homogeneous in spot, moves V only (Fourier); LSV moves both
(Monte Carlo, common random numbers, calibrated leverage held fixed). A vanishing bump is not
used: SSVI's power-law skew makes local volatility singular at t -> 0 and the slope at h -> 0
moves by 15% between bumps of 0.5% and 0.1% on quiet dates. LV and LSV divide by the SSVI skew
they reprice; Heston by its own.

Decision rule, fixed before any reading: a model passes if its median SSR over the monthly
2015-2019 snapshots lies inside the 95% interval of the realised SSR over 2015-2019.
2020-2023 is reported apart, labelled "period already read for another question".

Output: data/exotics/ssr.json.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from . import lsv, pde
from .black_scholes import European
from .heston import Heston
from .ingest import ROOT
from .localvol import SSVIModel
from .surfaces import STRESS

WIDE = ROOT / "wide"
OUT = ROOT / "exotics" / "ssr.json"
TENOR = 30 / 365
DAYS = (10, 70)
WINDOW = 0.04  # |y| for a 30-day expiry, scaled by sqrt(T / 30 days)
MIN_POINTS = 5
BLOCK, DRAWS = 20, 2000
TRADING_DAYS = 252
STEP = 1 / (365 * 16)  # daily steps misprice the 30-day ATM by ~0.2 vol pt; 16 a day converge
MIXES = (0.0, 0.25, 0.5, 0.75, 1.0)
DEVELOPMENT = tuple(range(2015, 2020))
READ = tuple(range(2020, 2024))
LABEL_READ = "period already read for another question"

# ------------------------------------------------------------------------------ realised


def slice_fit(y: np.ndarray, iv: np.ndarray, t: float) -> tuple[float, float] | None:
    """ATM level and slope of a weighted quadratic near the money, or None."""
    half = WINDOW * np.sqrt(t / TENOR)
    keep = np.abs(y) <= half
    if keep.sum() < MIN_POINTS or (y[keep] < 0).sum() < 2 or (y[keep] > 0).sum() < 2:
        return None
    y, iv = y[keep], iv[keep]
    w = np.sqrt(1 - (y / half) ** 2 + 1e-3)  # more weight at the money
    a = np.vander(y, 3, increasing=True) * w[:, None]
    coef = np.linalg.lstsq(a, iv * w, rcond=None)[0]
    return float(coef[0]), float(coef[1])


def daily_points(quotes: pd.DataFrame) -> pd.DataFrame:
    """One row per session: spot, 30-day ATM volatility and skew."""
    q = quotes[(quotes.calendar_days >= DAYS[0]) & (quotes.calendar_days <= DAYS[1])]
    q = q[q.iv.notna() & (q.iv > 0)]
    y = np.log(q.strike / q.forward_price)
    q = q[((y < 0) & (q.side == "put")) | ((y >= 0) & (q.side == "call"))]
    rows = []
    for day, g in q.groupby("quote_date"):
        fits = []
        for days, s in g.groupby("calendar_days"):
            t = days / 365
            f = slice_fit(np.log(s.strike / s.forward_price).to_numpy(), s.iv.to_numpy(), t)
            if f:
                fits.append((t, *f))
        below = [f for f in fits if f[0] <= TENOR]
        above = [f for f in fits if f[0] > TENOR]
        if not below or not above:
            continue
        (t0, a0, b0), (t1, a1, b1) = max(below), min(above)
        u = (TENOR - t0) / (t1 - t0)
        w = (1 - u) * a0**2 * t0 + u * a1**2 * t1
        rows.append({"date": pd.Timestamp(day), "spot": float(g.spot.iloc[0]),
                     "atm": float(np.sqrt(w / TENOR)), "skew": (1 - u) * b0 + u * b1})  # fmt: skip
    return pd.DataFrame(rows)


def year_points(year: int) -> pd.DataFrame:
    cols = ["quote_date", "spot", "strike", "calendar_days", "forward_price", "side", "iv"]
    return daily_points(pd.read_parquet(WIDE / str(year) / "parity_iv.parquet", columns=cols))


def pairs(points: pd.DataFrame, max_gap_days: int = 5) -> pd.DataFrame:
    p = points.sort_values("date").reset_index(drop=True)
    out = pd.DataFrame({
        "date": p.date[1:].to_numpy(),
        "r": np.diff(np.log(p.spot.to_numpy())),
        "dsigma": np.diff(p["atm"].to_numpy()),
        "skew_prev": p["skew"].to_numpy()[:-1],
        "gap": np.diff(p.date.to_numpy()).astype("timedelta64[D]").astype(int),
    })  # fmt: skip
    return out[out.gap <= max_gap_days].reset_index(drop=True)


def ssr_estimate(pr: pd.DataFrame) -> float:
    return float((pr.dsigma * pr.r).sum() / (pr.skew_prev * pr.r**2).sum())


def realised(pr: pd.DataFrame, seed: int = 8) -> dict:
    n = len(pr)
    num, den = (pr.dsigma * pr.r).to_numpy(), (pr.skew_prev * pr.r**2).to_numpy()
    rng, starts = np.random.default_rng(seed), np.arange(max(n - BLOCK + 1, 1))
    blocks = int(np.ceil(n / BLOCK))
    draws = np.empty(DRAWS)
    for i in range(DRAWS):
        idx = (rng.choice(starts, blocks)[:, None] + np.arange(BLOCK)[None, :]).ravel()[:n]
        draws[i] = num[idx].sum() / den[idx].sum()
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"ssr": float(num.sum() / den.sum()), "ci95": [float(lo), float(hi)], "pairs": n,
            "median_skew": float(np.median(pr.skew_prev))}  # fmt: skip


# ------------------------------------------------------------------------------ models


def _iv(price: float, k: float, t: float) -> float:
    return European("call", 1.0, k, t, 0.0).implied_volatility(max(price, 1e-12))


def ssvi_skew(model: SSVIModel, t: float = TENOR) -> tuple[float, float]:
    w, w_y, _, _ = model.total_variance(0.0, t)
    return float(np.sqrt(w / t)), float(w_y / (2 * np.sqrt(w * t)))


def daily_move(model: SSVIModel) -> float:
    """One-day standard deviation of log S at the 30-day ATM volatility."""
    return ssvi_skew(model)[0] * np.sqrt(1 / TRADING_DAYS)


def lv_beta(model: SSVIModel, move: float | None = None, t: float = TENOR) -> float:
    """Slope of the 30-day ATM vol over log-spot moves of +-move, local vol fixed in strike."""
    move = daily_move(model) if move is None else move
    out = []
    for x in (move, -move):
        m = pde.Market(model.spot * np.exp(x), lambda u, x=x: model.forward(u) * np.exp(x),
                       model.discount, lambda z, u, x=x: model.local_variance(z + x, u))  # fmt: skip
        f = float(m.forward(t))
        c = pde.vanilla(m, "call", f, t, nodes=800, steps=400)
        out.append(_iv(c / (float(model.discount(t)) * f), 1.0, t))
    return (out[0] - out[1]) / (2 * move)


def heston_ssr(h: Heston, move: float, t: float = TENOR) -> dict:
    """Heston is homogeneous in spot: only the variance moves, by rho xi per unit log-return."""
    eps = 0.002
    k = np.exp(np.array([-eps, 0.0, eps]))
    vols = [_iv(c, kk, t) for c, kk in zip(h.prices(1.0, k, t), k, strict=True)]
    skew = (vols[2] - vols[0]) / (2 * eps)
    dv = h.rho * h.xi * move
    up, down = replace(h, v0=max(h.v0 + dv, 1e-8)), replace(h, v0=max(h.v0 - dv, 1e-8))
    beta = (_iv(up.prices(1.0, [1.0], t)[0], 1.0, t)
            - _iv(down.prices(1.0, [1.0], t)[0], 1.0, t)) / (2 * move)  # fmt: skip
    return {"atm": vols[1], "skew": skew, "beta": beta, "variance_floored": bool(abs(dv) >= h.v0),
            "ssr": beta / skew if skew else float("nan")}  # fmt: skip


def lsv_beta(model, h: Heston, mix: float, move: float | None = None, paths=200_000,
             cal_paths=100_000, max_step=STEP, seed=1) -> dict:  # fmt: skip
    move = daily_move(model) if move is None else move
    spec = lsv.Spec(vanilla_times=(TENOR,), vanilla_moneyness=[np.array([1.0])],
                    dip=None, uoc=None, dnt=None, forward_start=None, autocall=None)  # fmt: skip
    lev = lsv.calibrate(model, h, mix, spec, paths=cal_paths, seed=seed, max_step=max_step)
    lev0 = float(model.local_vol(0.0, 0.5 / 365)) / np.sqrt(h.v0)
    dv = h.rho * mix * h.xi * move / lev0  # E[dV | dlog S] = rho xi dlog S / L

    def atm(x0, v0):
        spec.vanilla_moneyness = [np.array([np.exp(x0)])]
        r = lsv.price(model, replace(h, v0=max(v0, 1e-8)), mix, spec, lev, paths=paths,
                      seed=seed + 1, max_step=max_step, x0=x0)  # fmt: skip
        return _iv(r.vanilla[0][0] / np.exp(x0), 1.0, TENOR)

    up, down = atm(move, h.v0 + dv), atm(-move, h.v0 - dv)
    spot_only = (atm(move, h.v0) - atm(-move, h.v0)) / (2 * move)
    return {"beta": (up - down) / (2 * move), "beta_spot_only": spot_only, "leverage0": lev0,
            "variance_floored": bool(abs(dv) >= h.v0)}  # fmt: skip


def model_date(day: str, heston_params: dict) -> dict:
    snaps = json.loads((WIDE / "surfaces.json").read_text())["surfaces"]
    model, h = SSVIModel.from_snapshot(snaps[day]), Heston(**heston_params)
    atm, skew = ssvi_skew(model)
    move = daily_move(model)
    out = {"date": day, "ssvi_atm": atm, "ssvi_skew": skew, "move": move}
    beta = lv_beta(model, move)
    out["lv_pde"] = {"beta": beta, "ssr": beta / skew}
    out["heston"] = heston_ssr(h, move)
    for mix in MIXES:
        b = lsv_beta(model, h, mix, move)
        b["ssr"] = b["beta"] / skew
        out[f"lsv_{mix:.2f}"] = b
    return out


def _model_case(args):
    return model_date(*args)


# ------------------------------------------------------------------------------ run


def _plain(o):
    """numpy scalars to Python, for json."""
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def run(workers: int = 12) -> dict:
    with ProcessPoolExecutor(min(workers, 9)) as pool:
        points = dict(zip(DEVELOPMENT + READ, pool.map(year_points, DEVELOPMENT + READ),
                          strict=True))  # fmt: skip
    by_year = {str(y): realised(pairs(points[y])) for y in points}
    pooled = {
        "2015-2019": realised(pd.concat([pairs(points[y]) for y in DEVELOPMENT])),
        "2020-2023": realised(pd.concat([pairs(points[y]) for y in READ])) | {"label": LABEL_READ},
    }
    prices = json.loads((ROOT / "exotics" / "prices.json").read_text())["dates"]
    with ProcessPoolExecutor(workers) as pool:
        models = list(pool.map(_model_case, [(d["date"], d["heston"]) for d in prices]))
    stress = {d.isoformat() for d in STRESS}
    monthly = [m for m in models if m["date"] not in stress]
    names = ["lv_pde", "heston"] + [f"lsv_{x:.2f}" for x in MIXES]
    lo, hi = pooled["2015-2019"]["ci95"]
    decision = {}
    for name in names:
        med = float(np.median([m[name]["ssr"] for m in monthly]))
        decision[name] = {"median_ssr": med, "passes": bool(lo <= med <= hi),
                          "iqr": [float(np.quantile([m[name]["ssr"] for m in monthly], q))
                                  for q in (0.25, 0.75)]}  # fmt: skip
    out = {"realised_by_year": by_year, "realised_pooled": pooled, "monthly_dates": len(monthly),
           "decision": decision, "models": models}  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, default=_plain))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args(argv)
    out = run(a.workers)
    print(json.dumps({k: out[k] for k in ("realised_by_year", "realised_pooled", "decision")},
                     indent=1, default=_plain))  # fmt: skip


if __name__ == "__main__":
    main()
