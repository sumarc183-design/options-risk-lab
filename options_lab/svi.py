"""Raw SVI for total variance as a function of log-forward moneyness."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class Smile:
    a: float
    b: float
    rho: float
    m: float
    sigma: float

    def __post_init__(self):
        if not np.isfinite([self.a, self.b, self.rho, self.m, self.sigma]).all():
            raise ValueError("Non-finite SVI parameter")
        if self.sigma <= 0 or self.b < 0 or abs(self.rho) >= 1:
            raise ValueError("Invalid SVI shape")
        if self.a + self.b * self.sigma * np.sqrt(1 - self.rho**2) <= 0:
            raise ValueError("Non-positive minimum variance")

    def variance(self, k):
        x = np.asarray(k) - self.m
        return self.a + self.b * (self.rho * x + np.hypot(x, self.sigma))

    def density_factor(self, k):
        """Gatheral–Jacquier g(k). A negative value signals butterfly arbitrage."""
        k = np.asarray(k)
        x = k - self.m
        r = np.hypot(x, self.sigma)
        w = self.variance(k)
        first = self.b * (self.rho + x / r)
        second = self.b * self.sigma**2 / r**3
        return (1 - k * first / (2 * w)) ** 2 - first**2 / 4 * (1 / w + 0.25) + second / 2


def _seeds(k, w, scale):
    # For fixed m and sigma, raw SVI is linear in (a, b*rho, b).
    m, s = np.meshgrid(np.linspace(-0.12, 0.12, 13), [0.005, 0.015, 0.03, 0.05, 0.08, 0.12])
    m, s = m.ravel(), s.ravel()
    x = k[None, :] - m[:, None]
    design = np.stack((np.ones_like(x), x, np.hypot(x, s[:, None])), axis=2)
    a, c, b = (np.linalg.pinv(design) @ w).T
    valid = (b > 0) & (b <= 1) & (abs(c) < 0.98 * b)
    rho = np.divide(c, b, out=np.zeros_like(c), where=valid)
    floor = a + b * s * np.sqrt(1 - rho**2)
    score = np.sum((a[:, None] + c[:, None] * x + b[:, None] * design[:, :, 2] - w) ** 2, axis=1)
    starts = []
    for i in np.argsort(score):
        if valid[i] and floor[i] > 1e-12:
            starts.append([floor[i], b[i], rho[i], m[i], s[i]])
            if len(starts) == 2:
                break
    for skew, center, width in ((-0.6, 0.0, 0.04), (0.0, 0.02, 0.10)):
        if len(starts) < 2:
            starts.append(
                [max(1e-10, min(w) * 0.9), np.clip(scale * 10, 1e-5, 0.8), skew, center, width]
            )
    return starts


def calibrate(k, iv, t: float) -> Smile:
    """Refine the best admissible linear fits by constrained least squares."""
    k = np.asarray(k, dtype=float)
    iv = np.asarray(iv, dtype=float)
    if k.ndim != 1 or k.shape != iv.shape or len(np.unique(k)) < 10:
        raise ValueError("Need at least ten distinct strikes with matching IVs")
    if (
        not np.isfinite(t)
        or t <= 0
        or not np.isfinite(k).all()
        or not np.isfinite(iv).all()
        or min(iv) <= 0
    ):
        raise ValueError("Expected finite inputs, positive maturity and IV")
    w = t * iv**2
    scale = np.median(w)

    def residual(p):
        floor, b, rho, m, s = p
        x = k - m
        return (floor + b * (rho * x + np.hypot(x, s) - s * np.sqrt(1 - rho * rho)) - w) / scale

    def jacobian(p):
        _, b, rho, m, s = p
        x = k - m
        r = np.hypot(x, s)
        z = np.sqrt(1 - rho * rho)
        return (
            np.column_stack(
                (
                    np.ones_like(k),
                    rho * x + r - s * z,
                    b * (x + s * rho / z),
                    -b * (rho + x / r),
                    b * (s / r - z),
                )
            )
            / scale
        )

    best = None
    for start in _seeds(k, w, scale):
        result = least_squares(
            residual,
            start,
            jac=jacobian,
            x_scale="jac",
            ftol=1e-6,
            max_nfev=600,
            bounds=([1e-12, 0, -0.98, -0.12, 1e-4], [np.inf, 1, 0.98, 0.12, 0.12]),
        )
        if result.success and (best is None or result.cost < best.cost):
            best = result
    if best is None:
        raise RuntimeError("Both SVI optimizations failed")
    floor, b, rho, m, s = map(float, best.x)
    return Smile(floor - b * s * np.sqrt(1 - rho * rho), b, rho, m, s)


def calendar_gap(short: Smile, long: Smile, left: float, right: float) -> float:
    """Minimum long minus short total variance on the common observed range."""
    if left >= right:
        raise ValueError("No common strike range")
    grid = np.linspace(left, right, 201)
    return float(np.min(long.variance(grid) - short.variance(grid)))
