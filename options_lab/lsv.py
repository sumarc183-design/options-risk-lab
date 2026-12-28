"""Step 8 Python side of the C++ LSV engine: grids, calibration, pricing.

`calibrate` runs the particle method and returns the leverage grid; `price` reprices with fresh
antithetic paths (full-truncation Euler by default, see EULER). The mixing factor scales the
vol-of-vol of the Heston variance: 0 is pure local volatility, 1 the full stochastic part. Heston itself is fitted to the same SSVI surface with the
step 3 calibrator (normalized calls, vega-weighted).
"""

from dataclasses import dataclass, field
from math import pi, sqrt

import numpy as np

from . import _lsv
from .heston import Heston
from .heston_fit import Chain, fit
from .localvol import SSVIModel

NODES = 241  # log-moneyness nodes per step
WIDTH = 7.0  # half-width of each step's grid, in ATM total-variance standard deviations
MAX_STEP = 1 / 365
QE, EULER = 0, 1
# Default scheme: full-truncation Euler. Andersen's QE with the leverage frozen over a daily step
# drifts in the particle calibration (a self-reinforcing leverage in the left wing); it is kept
# as an option and matches Euler at quarter-day steps. With L = 1, QE matches the Heston Fourier
# price within noise; Euler is a few bp off when Feller fails badly, a bias the calibrated
# leverage absorbs on vanillas but not on path-dependent payoffs.


@dataclass
class Spec:
    """Products in fractions of spot and observation times in years."""

    vanilla_times: tuple = ()
    vanilla_moneyness: tuple = ()  # K / F_T per time
    dip: tuple | None = (1.0, 0.8, 1.0)  # strike, barrier, maturity
    uoc: tuple | None = (1.0, 1.2, 0.5)
    dnt: tuple | None = (0.85, 1.15, 0.25)  # low, high, maturity
    forward_start: tuple | None = (0.25, 0.5)  # start, end
    autocall: tuple | None = ((0.25, 0.5, 0.75, 1.0), 1.0, 0.7)  # dates, call level, capital
    extra_times: list = field(default_factory=list)

    def times(self) -> list[float]:
        out = list(self.vanilla_times) + list(self.extra_times)
        if self.dip:
            out.append(self.dip[2])
        if self.uoc:
            out.append(self.uoc[2])
        if self.dnt:
            out.append(self.dnt[2])
        if self.forward_start:
            out += list(self.forward_start)
        if self.autocall:
            out += list(self.autocall[0])
        return sorted(set(round(t, 10) for t in out))


def time_grid(nodes: list[float], max_step: float = MAX_STEP) -> np.ndarray:
    """Step boundaries from 0 through every node, no step longer than max_step."""
    edges, start = [0.0], 0.0
    for node in nodes:
        n = max(1, int(np.ceil((node - start) / max_step - 1e-9)))
        edges += list(np.linspace(start, node, n + 1)[1:])
        start = node
    return np.array(edges)


def _setup(model: SSVIModel, spec: Spec, max_step: float, nodes_x: int = NODES):
    times = time_grid(spec.times(), max_step)
    grid = _lsv.Grid()
    grid.times = times.tolist()
    mids = 0.5 * (times[1:] + times[:-1])
    half = WIDTH * np.sqrt(np.maximum(model.theta(times[1:]), 1e-8)) + 0.01
    low = -half - 0.5 * model.theta(times[1:])
    step_x = 2 * half / (nodes_x - 1)
    grid.x_low, grid.x_step, grid.nodes = low.tolist(), step_x.tolist(), nodes_x
    nodes = low[:, None] + step_x[:, None] * np.arange(nodes_x)[None, :]
    grid.local = np.concatenate(
        [model.local_vol(x, t) for x, t in zip(nodes, mids, strict=True)]
    ).tolist()
    ratio = (model.forward(times) / model.spot).tolist()
    disc = model.discount(times).tolist()

    def step(t):
        return int(np.argmin(abs(times - t)))

    p = _lsv.Products()
    p.vanilla_steps = [step(t) for t in spec.vanilla_times]
    p.moneyness = [list(map(float, m)) for m in spec.vanilla_moneyness]
    if spec.dip:
        p.dip_strike, p.dip_barrier, p.dip_step = spec.dip[0], spec.dip[1], step(spec.dip[2])
    if spec.uoc:
        p.uoc_strike, p.uoc_barrier, p.uoc_step = spec.uoc[0], spec.uoc[1], step(spec.uoc[2])
    if spec.dnt:
        p.dnt_low, p.dnt_high, p.dnt_step = spec.dnt[0], spec.dnt[1], step(spec.dnt[2])
    if spec.forward_start:
        p.fs_start, p.fs_end = (step(t) for t in spec.forward_start)
    if spec.autocall:
        dates, p.ac_call, p.ac_capital = spec.autocall
        p.ac_steps = [step(t) for t in dates]
    return grid, ratio, disc, p, len(times) - 1


def engine_heston(h: Heston, mix: float) -> "_lsv.Heston":
    return _lsv.Heston(h.v0, h.kappa, h.theta, mix * h.xi, h.rho)


def calibrate(model, h: Heston, mix: float, spec: Spec, paths=100_000, seed=1,
              max_step=MAX_STEP, bandwidth=1.5, scheme=EULER, nodes=NODES) -> np.ndarray:  # fmt: skip
    grid, ratio, disc, p, n = _setup(model, spec, max_step, nodes)
    r = _lsv.run(engine_heston(h, mix), grid, ratio, disc, p, paths, seed, True, [], bandwidth,
                 scheme)  # fmt: skip
    return np.asarray(r.leverage).reshape(n, nodes)


def price(model, h: Heston, mix: float, spec: Spec, leverage: np.ndarray, paths=200_000,
          seed=2, max_step=MAX_STEP, scheme=EULER, nodes=NODES, x0=0.0):  # fmt: skip
    """Reprice with a fixed leverage. x0 = log(1 + h) starts the paths at a spot bumped by h,
    the leverage staying a function of the unbumped log-moneyness (used for the SSR)."""
    grid, ratio, disc, p, n = _setup(model, spec, max_step, nodes)
    if leverage.shape != (n, nodes):
        raise ValueError("Leverage grid does not match the time grid")
    lev = leverage.ravel().tolist()
    return _lsv.run(engine_heston(h, mix), grid, ratio, disc, p, paths, seed, False, lev, 1.5,
                    scheme, x0)  # fmt: skip


def vanilla_prices(model: SSVIModel, spec: Spec, result) -> list[np.ndarray]:
    """Discounted call prices in currency from the engine's normalized output."""
    out = []
    for t, row in zip(spec.vanilla_times, result.vanilla, strict=True):
        out.append(model.discount(t) * model.forward(t) * np.asarray(row))
    return out


def fit_heston(model: SSVIModel, tenors=(30, 60, 90, 180, 270, 365), strikes=11) -> dict:
    """Heston on the SSVI surface: normalized calls at fixed log-moneyness per tenor."""
    chains = []
    for days in tenors:
        t = days / 365
        if t > model.tenors[-1] * 1.05:
            continue
        sd = sqrt(float(model.theta(t)))
        y = np.linspace(-2.0 * sd, 1.0 * sd, strikes)
        k = np.exp(y)
        f = float(model.forward(t))
        calls = np.asarray(model.call(k * f, t)) / (float(model.discount(t)) * f)
        w = model.total_variance(y, t)[0]
        d1 = -y / np.sqrt(w) + np.sqrt(w) / 2
        vegas = np.exp(-0.5 * d1**2) * np.sqrt(t / (2 * pi))
        chains.append(Chain(t, k, calls, vegas))
    return fit(chains)
