"""Step 9 Python side of the Greeks kernel (cpp/greeks): products, grids and pricing.

The kernel prices one product per run with the leverage frozen (local volatility is the case
xi = 0). Grids, time steps and the calibrated leverage are those of step 8 (`lsv.py`), so the
same model is priced; `smooth=True` selects the estimator that is Lipschitz in the inputs
(conditional barrier survival, one-step survival and a closed-form last step for the autocall).
"""

from dataclasses import dataclass

import numpy as np

from . import _greeks, lsv
from .heston import Heston
from .localvol import SSVIModel

PRODUCTS = ("call", "dip", "uoc", "dnt", "fs", "ac")


@dataclass(frozen=True)
class Contract:
    """One step 8 product, levels in fractions of spot, times in years."""

    kind: str
    maturity: float
    strike: float = 1.0
    low: float = 0.8
    high: float = 1.2
    start: float = 0.0  # forward start
    dates: tuple = ()  # autocall observation dates
    call: float = 1.0
    capital: float = 0.7

    def times(self) -> list[float]:
        if self.kind == "fs":
            return [self.start, self.maturity]
        if self.kind == "ac":
            return list(self.dates)
        return [self.maturity]


STEP8 = {
    "call": Contract("call", 1.0),
    "dip": Contract("dip", 1.0, strike=1.0, low=0.8),
    "uoc": Contract("uoc", 0.5, strike=1.0, high=1.2),
    "dnt": Contract("dnt", 0.25, low=0.85, high=1.15),
    "fs": Contract("fs", 0.5, start=0.25),
    "ac": Contract("ac", 1.0, dates=(0.25, 0.5, 0.75, 1.0), call=1.0, capital=0.7),
}


def spec_for(c: Contract) -> lsv.Spec:
    """A step 8 spec whose time grid contains the contract's dates."""
    return lsv.Spec(extra_times=c.times(), dip=None, uoc=None, dnt=None, forward_start=None,
                    autocall=None)  # fmt: skip


def setup(model: SSVIModel, c: Contract, leverage: np.ndarray, max_step=lsv.MAX_STEP):
    """Kernel grid, curves and product for a contract and a leverage on the same time grid."""
    s = spec_for(c)
    grid8, ratio, disc, _, n = lsv._setup(model, s, max_step)
    if leverage.shape != (n, lsv.NODES):
        raise ValueError("Leverage grid does not match the contract's time grid")
    g = _greeks.Grid()
    g.times, g.x_low, g.x_step, g.nodes = grid8.times, grid8.x_low, grid8.x_step, grid8.nodes
    g.leverage = np.ascontiguousarray(leverage, float).ravel().tolist()
    times = np.asarray(grid8.times)

    def step(t):
        return int(np.argmin(abs(times - t)))

    p = _greeks.Product()
    p.kind = getattr(_greeks, c.kind.upper())
    p.strike, p.low, p.high, p.call, p.capital = c.strike, c.low, c.high, c.call, c.capital
    p.steps = [step(t) for t in c.times()]
    return g, ratio, disc, p


def leverage_for(model: SSVIModel, h: Heston, mix: float, c: Contract, paths=100_000, seed=1,
                 max_step=lsv.MAX_STEP) -> np.ndarray:  # fmt: skip
    """Particle-calibrated leverage on the contract's time grid (step 8 calibration)."""
    return lsv.calibrate(model, h, mix, spec_for(c), paths=paths, seed=seed, max_step=max_step)


def price(model, h: Heston, mix: float, c: Contract, leverage, paths=200_000, seed=2,
          smooth=True, x0=0.0, max_step=lsv.MAX_STEP):  # fmt: skip
    g, ratio, disc, p = setup(model, c, leverage, max_step)
    return _greeks.price(kernel_heston(h, mix), g, ratio, disc, p, paths, seed, smooth, x0)


def kernel_heston(h: Heston, mix: float) -> "_greeks.Heston":
    return _greeks.Heston(h.v0, h.kappa, h.theta, mix * h.xi, h.rho)
