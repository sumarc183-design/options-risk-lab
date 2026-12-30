"""Step 10, task 6 (a, b): two estimates of the Hurst exponent H that need no rough model.

(a) Realised, from the time series of the daily 30-day ATM implied volatility of step 8
(`ssr.year_points`). Structure function m(q, D) = mean |log sigma_(t+D) - log sigma_t|^q over
sessions t, for lags D of 1 to 50 sessions. Under rough volatility log m(q, D) = zeta_q log D +
c_q with zeta_q = q H (Gatheral, Jaisson and Rosenbaum, 2018); H is the slope of zeta_q against
q through the origin. The 30-day implied volatility averages the future spot variance, which
smooths the path and biases H upward (Livieri, Mouti, Pallavicini and Rosenbaum, 2018): stated,
not corrected. 95% interval by resampling blocks of BLOCK sessions, increments taken within
blocks. 2015-2019; 2020-2023 (already read for another question) reported apart.

(b) From the ATM skew term structure. SSVI's power-law phi(theta) ~ eta theta^(-gamma) gives an
ATM skew decaying as T^(-gamma) at short maturities, and rough volatility predicts T^(H - 1/2),
so H = 1/2 - gamma on each snapshot. SSVI bounds gamma by 1/2, hence H by 0: the share of
snapshots at the bound is reported.

Output: data/rough/roughness.json; the daily series is cached in data/rough/atm_series.csv.
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import ssr
from .ingest import ROOT
from .surfaces import STRESS

OUT = ROOT / "rough"
SERIES = OUT / "atm_series.csv"
Q = (0.5, 1.0, 1.5, 2.0, 3.0)
LAGS = np.arange(1, 51)
BLOCK, DRAWS = 100, 1000
DEVELOPMENT, READ = ssr.DEVELOPMENT, ssr.READ


def atm_series(workers: int = 3) -> pd.DataFrame:
    """Daily 30-day ATM volatility and skew, 2015-2023 (cached)."""
    if SERIES.exists():
        return pd.read_csv(SERIES, parse_dates=["date"])
    years = DEVELOPMENT + READ
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(ssr.year_points, years))
    df = pd.concat(parts).sort_values("date").reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(SERIES, index=False)
    return df


def structure(logvol: np.ndarray, q=Q, lags=LAGS) -> np.ndarray:
    """m(q, D) for each q (rows) and lag D (columns), over one contiguous series."""
    out = np.empty((len(q), len(lags)))
    for j, d in enumerate(lags):
        inc = np.abs(logvol[d:] - logvol[:-d])
        for i, qq in enumerate(q):
            out[i, j] = np.mean(inc**qq)
    return out


def hurst(m: np.ndarray, q=Q, lags=LAGS) -> tuple[float, np.ndarray]:
    """zeta_q from the log-log slopes, and H from zeta_q = q H (least squares through 0)."""
    x = np.log(lags)
    zeta = np.array([np.polyfit(x, np.log(row), 1)[0] for row in m])
    q = np.asarray(q)
    return float(q @ zeta / (q @ q)), zeta


def _blocks(logvol: np.ndarray, block: int = BLOCK) -> list[np.ndarray]:
    n = len(logvol) // block
    return [logvol[i * block : (i + 1) * block] for i in range(n)]


def _pooled(blocks: list[np.ndarray], q=Q, lags=LAGS) -> np.ndarray:
    """m(q, D) pooled over blocks, increments within blocks only."""
    num = np.zeros((len(q), len(lags)))
    cnt = np.zeros(len(lags))
    for b in blocks:
        for j, d in enumerate(lags):
            inc = np.abs(b[d:] - b[:-d])
            cnt[j] += len(inc)
            for i, qq in enumerate(q):
                num[i, j] += np.sum(inc**qq)
    return num / cnt


def realised(series: pd.DataFrame, years, seed: int = 8) -> dict:
    s = series[series.date.dt.year.isin(years)].sort_values("date")
    logvol = np.log(s["atm"].to_numpy())
    blocks = _blocks(logvol)
    h, zeta = hurst(_pooled(blocks))
    rng = np.random.default_rng(seed)
    draws = [hurst(_pooled([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]))[0]
             for _ in range(DRAWS)]  # fmt: skip
    lo, hi = np.quantile(draws, [0.025, 0.975])
    zetas = {str(q): z for q, z in zip(Q, zeta.tolist(), strict=True)}
    return {"H": h, "ci95": [float(lo), float(hi)], "zeta": zetas, "sessions": len(logvol),
            "blocks": len(blocks)}  # fmt: skip


def from_skew(surfaces: dict) -> dict:
    stress = {d.isoformat() for d in STRESS}
    monthly = {d: s for d, s in surfaces.items() if d not in stress}
    h = np.array([0.5 - s["gamma"] for s in monthly.values()])
    return {"median_H": float(np.median(h)), "iqr": [float(np.quantile(h, 0.25)),
            float(np.quantile(h, 0.75))], "at_bound": int(np.sum(h < 1e-6)), "dates": len(h),
            "by_date": {d: 0.5 - s["gamma"] for d, s in surfaces.items()}}  # fmt: skip


def run() -> dict:
    series = atm_series()
    surfaces = json.loads(ssr.WIDE.joinpath("surfaces.json").read_text())["surfaces"]
    out = {"realised": {"2015-2019": realised(series, DEVELOPMENT),
                        "2020-2023": realised(series, READ) | {"label": ssr.LABEL_READ}},
           "skew": from_skew(surfaces)}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "roughness.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    r = run()
    dev = r["realised"]["2015-2019"]
    print(
        f"realised H {dev['H']:.3f} [{dev['ci95'][0]:.3f}, {dev['ci95'][1]:.3f}]; "
        f"skew H median {r['skew']['median_H']:.3f}, {r['skew']['at_bound']} at the bound"
    )
