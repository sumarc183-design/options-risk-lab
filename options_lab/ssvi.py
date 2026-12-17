"""Joint daily SSVI calibration with a damped power-law shape function."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .svi import Smile


@dataclass(frozen=True)
class Surface:
    """One day of ATM total variances and shared shape parameters."""

    tenors: tuple[float, ...]
    theta: tuple[float, ...]
    rho: float
    eta: float
    gamma: float

    def __post_init__(self):
        if not self.tenors or len(self.tenors) != len(self.theta):
            raise ValueError("Mismatched surface nodes")
        if not np.all(np.isfinite([*self.tenors, *self.theta, self.rho, self.eta, self.gamma])):
            raise ValueError("Non-finite SSVI inputs")
        if self.tenors[0] <= 0 or np.any(np.diff(self.tenors) <= 0):
            raise ValueError("Tenors must be positive and strictly increasing")
        if self.theta[0] <= 0 or np.any(np.diff(self.theta) < 0):
            raise ValueError("ATM total variance must be positive and non-decreasing")
        if abs(self.rho) >= 1 or not 0 < self.gamma <= 0.5 or self.eta <= 0:
            raise ValueError("Invalid SSVI shape")
        if self.eta * (1 + abs(self.rho)) >= 4 or self.eta**2 * (1 + abs(self.rho)) >= 4:
            raise ValueError("Outside sufficient butterfly bounds")

    def smile(self, t: float) -> Smile:
        if not np.isfinite(t) or not self.tenors[0] <= t <= self.tenors[-1]:
            raise ValueError("Tenor outside observed range")
        theta = float(np.interp(t, self.tenors, self.theta))
        phi = self.eta / (theta**self.gamma * (1 + theta) ** (1 - self.gamma))
        return Smile(
            a=theta * (1 - self.rho**2) / 2,
            b=theta * phi / 2,
            rho=self.rho,
            m=-self.rho / phi,
            sigma=np.sqrt(1 - self.rho**2) / phi,
        )


def _model(p, k, index, t):
    """Return annualized volatilities and derivatives by parameter."""
    rho, eta, gamma = p[:3]
    theta = np.cumsum(p[3:])[index]
    log_ratio = np.log1p(theta) - np.log(theta)
    x = k * eta * np.exp(gamma * log_ratio) / (1 + theta)
    radius = np.sqrt((rho + x) ** 2 + 1 - rho**2)
    v = (1 + rho * x + radius) / 2
    vol = np.sqrt(theta * v / t)
    v_log_x = x * (rho + (x + rho) / radius) / 2
    v_rho = x * (1 + 1 / radius) / 2
    slope = v - v_log_x * (gamma + theta) / (1 + theta)
    increments = (np.arange(len(p) - 3) <= index[:, None]) * slope[:, None]
    jac = np.column_stack(
        (theta * v_rho, theta * v_log_x / eta, theta * v_log_x * log_ratio, increments)
    )
    return vol, jac / (2 * t * vol)[:, None]


def fit_surface(chains) -> Surface:
    """Fit one day, with equal mean squared IV weight per expiry."""
    if len(chains) < 2:
        raise ValueError("Need at least two maturities")
    tenors = np.asarray([r[0] for r in chains], float)
    if not np.isfinite(tenors).all() or tenors[0] <= 0 or np.any(np.diff(tenors) <= 0):
        raise ValueError("Tenors must increase")
    atm = []
    sizes = []
    for t, ks, ivs in chains:
        ks = np.asarray(ks, float)
        ivs = np.asarray(ivs, float)
        if ks.ndim != 1 or ks.shape != ivs.shape or len(ks) < 3 or np.any(np.diff(ks) <= 0):
            raise ValueError("Each expiry needs ordered strikes and matching IVs")
        if not np.all(np.isfinite([ks, ivs])) or np.any(ivs <= 0):
            raise ValueError("Invalid strikes or volatilities")
        atm.append(t * np.interp(0, ks, ivs) ** 2)
        sizes.append(len(ks))
    index = np.repeat(np.arange(len(sizes)), sizes)
    k = np.concatenate([row[1] for row in chains])
    target = np.concatenate([row[2] for row in chains])
    times = tenors[index]
    weights = 1 / np.sqrt(np.asarray(sizes)[index])
    start = np.maximum(np.diff(np.maximum.accumulate(atm), prepend=0.0), 1e-8)

    def residual(p):
        return (_model(p, k, index, times)[0] - target) * weights

    def jac(p):
        return _model(p, k, index, times)[1] * weights[:, None]

    result = least_squares(
        residual,
        np.r_[-0.55, 0.8, 0.4, start],
        jac=jac,
        x_scale="jac",
        bounds=(
            np.r_[-0.995, 1e-5, 0.01, np.full(len(sizes), 1e-12)],
            np.r_[0.995, 1.4, 0.5, np.full(len(sizes), np.inf)],
        ),
        max_nfev=200,
        gtol=1e-11,
        ftol=1e-10,
        xtol=1e-11,
    )
    if not result.success:
        raise RuntimeError(result.message)
    return Surface(
        tuple(tenors.tolist()), tuple(np.cumsum(result.x[3:]).tolist()), *result.x[:3].tolist()
    )
