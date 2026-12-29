"""Step 10, task 3: training set of the rough Bergomi network (ROUGH-PLAN section 3).

Grid of the network. Eight maturities, MATURITIES (1 week to 1 year), and on each one nine
standardized log-moneyness points k = z sqrt(w_VS(T)), with w_VS the variance-swap total
variance implied by the input forward variance. The grid then follows the volatility level of
the sample. Outputs: the 72 implied volatilities.

Inputs: H, eta, rho and the forward variance xi on the eight segments (0, T_1], ..., (T_7, T_8],
piecewise constant. A snapshot's curve (task 2) is mapped to these segments by averaging, which
keeps w_VS exact at every grid maturity.

Sampling: Latin hypercube for H in [0.02, 0.5], eta in [0.5, 4], rho in [-0.99, -0.1]. The
curve is the curve of a random snapshot of the 64, multiplied by a level exp(U[-0.7, 0.7]), a
tilt exp(a log(T / 0.25)) with a in U[-0.25, 0.25], and independent lognormal noise of 10% on
each segment.

Labels: conditional Monte Carlo prices (rough.py), one grid of STEPS steps per maturity, then
Black inversion. The Monte Carlo error of each implied volatility is price error / Black vega.

Size: 64 chunks of 1,000 sets, 100,000 paths and 100 steps per maturity (pilot, ROUGH-PLAN
section 8). Each chunk is saved when done, so the run can be resumed; the label seed of set i
is 1 + i.

Outputs: data/rough/pilot.json (`pilot`), data/rough/train/chunk_NNN.npz and the merged
data/rough/train.npz (`run`).
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import norm, qmc

from . import rough, varswap
from .ingest import ROOT

OUT = ROOT / "rough"
MATURITIES = np.array([1, 2, 4, 8, 13, 26, 39, 52]) / 52  # weeks
Z = np.array([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])
BOX = {"H": (0.02, 0.5), "eta": (0.5, 4.0), "rho": (-0.99, -0.1)}
PATHS, STEPS = 100_000, 100
CHUNKS, CHUNK = 64, 1_000
SAMPLE_SEED = 10


def segment_xi(fv: dict) -> np.ndarray:
    """A snapshot's piecewise-constant forward variance averaged on the network segments: the
    integrated curve W(t) is piecewise linear through (T_i, w_VS(T_i)), flat slope beyond."""
    tenors, w, xi = np.r_[0.0, fv["tenors"]], np.r_[0.0, fv["w_vs"]], fv["xi"]
    edges = np.r_[0.0, MATURITIES]
    big = np.interp(edges, tenors, w) + xi[-1] * np.maximum(edges - tenors[-1], 0)
    return np.diff(big) / np.diff(edges)


def xi_function(xi: np.ndarray):
    edges = MATURITIES

    def f(t):
        i = np.clip(np.searchsorted(edges, np.asarray(t, float), side="left"), 0, len(xi) - 1)
        return xi[i]

    return f


def total_vs(xi: np.ndarray) -> np.ndarray:
    """Variance-swap total variance at the grid maturities."""
    return np.cumsum(xi * np.diff(np.r_[0.0, MATURITIES]))


def log_strikes(xi: np.ndarray) -> list[list[float]]:
    return [list(Z * np.sqrt(w)) for w in total_vs(xi)]


def sample(n: int, seed: int, curves: list[np.ndarray]) -> np.ndarray:
    """n rows of (H, eta, rho, xi_1..xi_8)."""
    rng = np.random.default_rng(seed)
    u = qmc.LatinHypercube(d=3, seed=rng).random(n)
    lo, hi = np.array([v[0] for v in BOX.values()]), np.array([v[1] for v in BOX.values()])
    params = lo + u * (hi - lo)
    base = np.array([curves[i] for i in rng.integers(len(curves), size=n)])
    level = np.exp(rng.uniform(-0.7, 0.7, n))[:, None]
    tilt = np.exp(rng.uniform(-0.25, 0.25, n)[:, None] * np.log(MATURITIES / 0.25)[None])
    noise = np.exp(0.1 * rng.standard_normal(base.shape))
    return np.hstack([params, base * level * tilt * noise])


def label(row: np.ndarray, paths: int = PATHS, steps: int = STEPS, seed: int = 1):
    """Implied vols on the grid and their Monte Carlo errors, both (8, 9)."""
    h, eta, rho, xi = row[0], row[1], row[2], np.asarray(row[3:])
    ks = log_strikes(xi)
    prices, errors = rough.call_prices(h, eta, rho, xi_function(xi), MATURITIES, ks,
                                       paths=paths, seed=seed, steps=steps)  # fmt: skip
    iv = np.full((len(MATURITIES), len(Z)), np.nan)
    err = np.full_like(iv, np.nan)
    for i, (t, k, p, e) in enumerate(zip(MATURITIES, ks, prices, errors, strict=True)):
        for j in range(len(Z)):
            v = rough.implied_vol(p[j], k[j], t)
            if np.isfinite(v):
                s = v * np.sqrt(t)
                vega = np.sqrt(t) * norm.pdf(-k[j] / s + s / 2)
                iv[i, j], err[i, j] = v, e[j] / vega
    return iv, err


def snapshot_curves() -> dict[str, np.ndarray]:
    fv = json.loads(varswap.OUT.read_text())
    return {day: segment_xi(v) for day, v in fv.items()}


# ------------------------------------------------------------------ pilot


HARD = {  # corners of the box on a quiet and a stress curve
    "rough_steep": (0.03, 3.5, -0.95),
    "mid": (0.1, 1.9, -0.8),
    "smooth": (0.45, 1.0, -0.4),
}


def _pilot_job(job):
    name, day, steps, paths, seed = job
    curve = snapshot_curves()[day]
    row = np.r_[HARD[name], curve]
    t0 = time.process_time()
    iv, err = label(row, paths=paths, steps=steps, seed=seed)
    return job, {"iv": iv.tolist(), "err": err.tolist(), "seconds": time.process_time() - t0}


def pilot(workers: int = 16) -> dict:
    """Cost per set and discretization error against 400 steps, on hard corners of the box."""
    jobs = [(n, d, s, 100_000, 1) for n in HARD for d in ("2017-06-01", "2020-03-16")
            for s in (25, 50, 100, 200, 400)]  # fmt: skip
    jobs += [(n, d, 100, 100_000, seed) for n in HARD for d in ("2017-06-01",) for seed in (2, 3)]
    with ProcessPoolExecutor(workers) as pool:
        res = dict(pool.map(_pilot_job, jobs))
    out = {"cases": [{"name": j[0], "date": j[1], "steps": j[2], "paths": j[3], "seed": j[4], **r}
                     for j, r in res.items()]}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pilot.json").write_text(json.dumps(out))
    return out


# ------------------------------------------------------------------ generation


def _label_job(job):
    index, row = job
    t0 = time.process_time()
    iv, err = label(row, seed=1 + index)
    return iv, err, time.process_time() - t0


def inputs() -> np.ndarray:
    """All CHUNKS x CHUNK input rows, drawn once from SAMPLE_SEED."""
    return sample(CHUNKS * CHUNK, SAMPLE_SEED, list(snapshot_curves().values()))


def run(workers: int = 16, chunks: int = CHUNKS) -> dict:
    rows = inputs()
    folder = OUT / "train"
    folder.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for c in range(chunks):
            path = folder / f"chunk_{c:03d}.npz"
            if path.exists():
                continue
            idx = range(c * CHUNK, (c + 1) * CHUNK)
            res = list(pool.map(_label_job, [(i, rows[i]) for i in idx], chunksize=4))
            np.savez(path, x=rows[c * CHUNK:(c + 1) * CHUNK],
                     iv=np.array([r[0] for r in res]), err=np.array([r[1] for r in res]),
                     seconds=np.array([r[2] for r in res]))  # fmt: skip
            print(f"chunk {c} done, {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    return merge(chunks)


def merge(chunks: int = CHUNKS) -> dict:
    parts = [np.load(OUT / "train" / f"chunk_{c:03d}.npz") for c in range(chunks)]
    data = {k: np.concatenate([p[k] for p in parts]) for k in ("x", "iv", "err", "seconds")}
    np.savez(OUT / "train.npz", **data, maturities=MATURITIES, z=Z)
    return {"sets": len(data["x"]), "missing": int(np.isnan(data["iv"]).sum()),
            "median_seconds": float(np.median(data["seconds"]))}  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["pilot", "run", "merge"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--chunks", type=int, default=CHUNKS)
    args = ap.parse_args(argv)
    if args.command == "pilot":
        pilot(args.workers)
    elif args.command == "run":
        print(run(args.workers, args.chunks))
    else:
        print(merge(args.chunks))


if __name__ == "__main__":
    main()
