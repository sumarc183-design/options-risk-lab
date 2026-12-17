"""Heston European option prices in forward units, with a Black control variate."""

from dataclasses import dataclass
from functools import lru_cache
from math import exp, expm1, isfinite, pi, sqrt

import numpy as np
from scipy.special import ndtr, roots_legendre


@lru_cache(maxsize=12)
def _quadrature(order):
    if not isinstance(order, int) or not 32 <= order <= 2048:
        raise ValueError("Expected 32 to 2048 integration nodes")
    x, w = roots_legendre(order)
    z = np.tan((x + 1) * pi / 4)
    return z, w * (1 + z * z) * pi / 4


@dataclass(frozen=True)
class Heston:
    """Risk-neutral parameters. v0 and theta are variances. xi is vol of vol."""

    v0: float
    kappa: float
    theta: float
    xi: float
    rho: float

    def __post_init__(self):
        if not all(map(isfinite, (self.v0, self.kappa, self.theta, self.xi, self.rho))):
            raise ValueError("Non-finite Heston parameter")
        if min(self.v0, self.kappa, self.theta) <= 0 or self.xi < 0 or abs(self.rho) >= 1:
            raise ValueError("Invalid Heston parameter")

    @property
    def feller_margin(self):
        return 2 * self.kappa * self.theta - self.xi**2

    def _integrated(self, t):
        return self.theta * t + (self.v0 - self.theta) * (-expm1(-self.kappa * t)) / self.kappa

    def _fourier(self, t, order):
        z, weights = _quadrature(order)
        u = z / sqrt(t)
        arg = u - 0.5j
        q = u * u + 0.25
        beta = self.kappa - 1j * self.rho * self.xi * arg
        d = np.sqrt(beta**2 + self.xi**2 * q)
        # Rationalize (beta-d)/xi² to retain precision for small xi.
        quotient = -q / (beta + d)
        decay = -np.expm1(-d * t)
        ratio = quotient * decay / (2 * d)
        x = self.xi**2 * ratio
        log_term = ratio * (1 - x / 2 + x**2 / 3)
        mask = np.abs(x) > 1e-5
        log_term[mask] = np.log1p(x[mask]) / self.xi**2
        constant = self.kappa * self.theta * (quotient * t - 2 * log_term)
        linear = quotient * decay / (1 - self.xi**2 * quotient / (beta + d) * (1 - decay))
        phi = np.exp(constant + self.v0 * linear)
        gaussian = np.exp(-0.5 * self._integrated(t) * q)
        return u, (gaussian - phi) * weights / (pi * sqrt(t) * q)

    def prices(self, forward, strikes, t, discount=1.0, *, side="call", order=768):
        """Price one expiry. Return a vector in strike order."""
        k = np.asarray(strikes, dtype=float)
        if k.ndim != 1 or not k.size or not np.isfinite(k).all() or np.any(k <= 0):
            raise ValueError("Expected a non-empty vector of positive strikes")
        if not all(map(isfinite, (forward, t, discount))) or min(forward, t, discount) <= 0:
            raise ValueError("Positive finite forward, maturity and discount required")
        if side not in ("call", "put"):
            raise ValueError("Expected call or put")
        log_k = np.log(k / forward)
        width = sqrt(self._integrated(t))
        d1 = -log_k / width + width / 2
        d2 = d1 - width
        sign = 1 if side == "call" else -1
        values = sign * (forward * ndtr(sign * d1) - k * ndtr(sign * d2))
        if self.xi > 0:
            u, integrand = self._fourier(t, order)
            phase = np.exp(-1j * log_k[:, None] * u)
            values += np.sqrt(forward * k) * np.real(phase * integrand).sum(axis=1)
        if not np.all(np.isfinite(values)):
            raise ArithmeticError("Non-finite price during Fourier inversion")
        return discount * values

    def price(self, option, *, order=768):
        t = option.maturity
        fwd = option.spot * exp((option.rate - option.dividend) * t)
        return float(
            self.prices(
                fwd, [option.strike], t, exp(-option.rate * t), side=option.side, order=order
            )[0]
        )
