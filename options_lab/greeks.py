"""Step 9 Python side of the Greeks kernel (cpp/greeks): products, grids and pricing.

The kernel prices one product per run with the leverage frozen (local volatility is the case
xi = 0). Grids, time steps and the calibrated leverage are those of step 8 (`lsv.py`), so the
same model is priced; `smooth=True` selects the estimator that is Lipschitz in the inputs
(conditional barrier survival, one-step survival and a closed-form last step for the autocall).
"""

from dataclasses import dataclass

import numpy as np

from . import _greeks, lsv, pde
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
          smooth=True, x0=0.0, lam=1.0, max_step=lsv.MAX_STEP):  # fmt: skip
    """x0: log spot bump (leverage fixed in the unbumped log-moneyness); lam scales L."""
    g, ratio, disc, p = setup(model, c, leverage, max_step)
    return _greeks.price(kernel_heston(h, mix), g, ratio, disc, p, paths, seed, smooth, x0, lam)


# ------------------------------------------------------------------------------- Greeks
# Conventions, all values in fractions of S_0: delta = dV/dx0 with x0 the log spot bump (the
# local volatility stays fixed in absolute strike), dxx = d2V/dx0^2, so the cash gamma
# S0 * d2Price/dS2 / S0 = dxx - delta; vega = dV/dlam for a parallel scale lam of the leverage
# (of the local volatility when xi = 0).


def estimators(model, h: Heston, mix: float, c: Contract, leverage, paths=200_000, seed=2,
               x0=0.0, lam=1.0, max_step=lsv.MAX_STEP) -> dict:  # fmt: skip
    """Pathwise (smooth), likelihood-ratio (raw) and, for the autocall, vibrato estimators."""
    g, ratio, disc, p = setup(model, c, leverage, max_step)
    r = _greeks.estimators(kernel_heston(h, mix), g, ratio, disc, p, paths, seed, x0, lam)
    return {k: (m, e) for k, m, e in zip(r.names, r.mean, r.error, strict=True)}


def adjoint(model, h: Heston, mix: float, c: Contract, leverage, paths=200_000, seed=2,
            x0=0.0, lam=1.0, w_principal=1.0, w_coupons=0.0, max_step=lsv.MAX_STEP) -> dict:  # fmt: skip
    """Adjoint (reverse-mode) gradient of the smooth estimator on the price() draws.

    Returns the value and dV/d(x0, lam, v0, kappa, theta, xi, rho) as (mean, error), the
    kernel xi being mix * h.xi, and "leverage": dV/dL on the (steps x nodes) leverage grid.
    For the autocall V = w_principal * principal + w_coupons * coupons.
    """
    g, ratio, disc, p = setup(model, c, leverage, max_step)
    r = _greeks.adjoint(kernel_heston(h, mix), g, ratio, disc, p, paths, seed, x0, lam,
                        w_principal, w_coupons)  # fmt: skip
    out = {k: (m, e) for k, m, e in zip(r.names, r.mean, r.error, strict=True)}
    out["leverage"] = np.asarray(r.leverage).reshape(len(g.x_low), g.nodes)
    return out


def pathwise_gamma(model, h: Heston, mix: float, c: Contract, leverage, paths=200_000, seed=2,
                   step_x=5e-3, output="", max_step=lsv.MAX_STEP) -> tuple[float, float]:  # fmt: skip
    """d2V/dx0^2 as the central difference of the pathwise delta (common random numbers)."""
    key = "delta_pw" + (f"_{output}" if output else "")
    up = estimators(model, h, mix, c, leverage, paths, seed, x0=step_x, max_step=max_step)[key]
    down = estimators(model, h, mix, c, leverage, paths, seed, x0=-step_x, max_step=max_step)[key]
    return (up[0] - down[0]) / (2 * step_x), np.hypot(up[1], down[1]) / (2 * step_x)


def bump(model, h: Heston, mix: float, c: Contract, leverage, paths=200_000, seed=2,
         step_x=1e-3, step_lam=1e-3, smooth=True, output=0, max_step=lsv.MAX_STEP) -> dict:  # fmt: skip
    """Central differences with common random numbers (same seed for every run)."""

    def v(x0=0.0, lam=1.0):
        return price(model, h, mix, c, leverage, paths, seed, smooth, x0, lam, max_step).value[
            output
        ]

    mid, up, down = v(), v(x0=step_x), v(x0=-step_x)
    return {"value": mid, "delta": (up - down) / (2 * step_x),
            "dxx": (up - 2 * mid + down) / step_x**2,
            "vega": (v(lam=1 + step_lam) - v(lam=1 - step_lam)) / (2 * step_lam)}  # fmt: skip


def pde_value(model: SSVIModel, c: Contract, x0=0.0, lam=1.0) -> float:
    """PDE price under local volatility, spot moved by exp(x0), local vol scaled by lam."""
    s0 = model.spot
    market = pde.Market(s0 * np.exp(x0), lambda t: model.forward(t) * np.exp(x0), model.discount,
                        lambda z, t: lam * lam * model.local_variance(z + x0, t))  # fmt: skip
    kw = dict(nodes=800, steps=800)
    if c.kind == "call":
        out = pde.vanilla(market, "call", c.strike * s0, c.maturity, **kw)
    elif c.kind == "dip":
        out = pde.down_and_in(market, "put", c.strike * s0, c.low * s0, c.maturity, **kw)
    elif c.kind == "uoc":
        out = pde.up_and_out(market, "call", c.strike * s0, c.high * s0, c.maturity, **kw)
    elif c.kind == "dnt":
        return pde.double_no_touch(market, c.low * s0, c.high * s0, c.maturity, **kw)
    else:
        raise ValueError(f"No PDE for {c.kind}")
    return out / s0


def pde_reference(model: SSVIModel, c: Contract, step_x=2e-3, step_lam=2e-3) -> dict:
    mid, up, down = pde_value(model, c), pde_value(model, c, step_x), pde_value(model, c, -step_x)
    return {"value": mid, "delta": (up - down) / (2 * step_x),
            "dxx": (up - 2 * mid + down) / step_x**2,
            "vega": (pde_value(model, c, lam=1 + step_lam)
                     - pde_value(model, c, lam=1 - step_lam)) / (2 * step_lam)}  # fmt: skip


def kernel_heston(h: Heston, mix: float) -> "_greeks.Heston":
    return _greeks.Heston(h.v0, h.kappa, h.theta, mix * h.xi, h.rho)
