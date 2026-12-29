"""Step 10 Python side of the rough Bergomi simulator (cpp/rough, ROUGH-PLAN section 2).

Each maturity is simulated on its own uniform grid with a fixed number of steps. Under a flat
forward variance the model is self-similar, so the error of the hybrid scheme depends on the
number of steps, not on the maturity; daily steps would understate the short-dated skew
(ROUGH-PLAN section 8). All maturities share the seed, so the prices of one parameter set use
common random numbers across the term structure.

Prices are forward calls divided by the forward, E[(S_T / F_T - e^k)^+], with k the log
moneyness; implied volatilities follow by inversion of the Black formula.
"""

from collections.abc import Callable, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from . import _rough

STEPS = 100


def xi_grid(xi: Callable[[np.ndarray], np.ndarray] | float, maturity: float, steps: int):
    """Forward variance on the grid 0, dt, ..., maturity."""
    t = np.linspace(0.0, maturity, steps + 1)
    values = np.full_like(t, float(xi)) if np.isscalar(xi) else np.asarray(xi(t), float)
    return maturity / steps, values.tolist()


def call_prices(H: float, eta: float, rho: float, xi, maturities: Sequence[float],
                log_strikes: Sequence[Sequence[float]], paths: int = 100_000, seed: int = 1,
                steps: int = STEPS, conditional: bool = True) -> tuple[list, list]:  # fmt: skip
    """Per maturity: arrays of normalized call prices and their standard errors."""
    prices, errors = [], []
    for t, ks in zip(maturities, log_strikes, strict=True):
        dt, grid = xi_grid(xi, t, steps)
        r = _rough.vanillas(H, eta, rho, dt, grid, [steps], [list(ks)], paths, seed, conditional)
        prices.append(np.asarray(r.price))
        errors.append(np.asarray(r.error))
    return prices, errors


def black_call(k: float, t: float, vol: float) -> float:
    """Forward call divided by the forward, log moneyness k."""
    s = vol * np.sqrt(t)
    d1 = -k / s + s / 2
    return float(norm.cdf(d1) - np.exp(k) * norm.cdf(d1 - s))


def implied_vol(price: float, k: float, t: float) -> float:
    """Black implied volatility of a normalized call; nan outside the no-arbitrage bounds."""
    lower = max(1 - np.exp(k), 0.0)
    if not lower < price < 1:
        return float("nan")
    return brentq(lambda v: black_call(k, t, v) - price, 1e-4, 10.0, xtol=1e-10)


def implied_vols(H, eta, rho, xi, maturities, log_strikes, **kw) -> list[np.ndarray]:
    prices, _ = call_prices(H, eta, rho, xi, maturities, log_strikes, **kw)
    return [np.array([implied_vol(p, k, t) for p, k in zip(ps, ks, strict=True)])
            for ps, ks, t in zip(prices, log_strikes, maturities, strict=True)]  # fmt: skip


def skew_asymptotic(H: float, eta: float, rho: float, t: float) -> float:
    """Leading short-maturity ATM skew d sigma / d k of rough Bergomi under a flat forward
    variance (Bayer, Friz, Gulisashvili, Horvath and Stemper, 2019)."""
    return rho * eta * np.sqrt(2 * H) / (2 * (H + 0.5) * (H + 1.5)) * t ** (H - 0.5)
