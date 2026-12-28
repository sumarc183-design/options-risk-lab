"""Step 8 Dupire local volatility from an SSVI surface, in closed form.

In total implied variance w(y, T), with y = log(K / F_T), Dupire's formula reads (Gatheral)

    sigma_loc^2(y, T) = (dw/dT) / (1 - (y/w) w_y + (1/4)(-1/4 - 1/w + y^2/w^2) w_y^2 + w_yy / 2)

and the local volatility of the index at time t and level S is sigma_loc(log(S / F_t), t).
SSVI gives w and its derivatives analytically. The ATM total variance theta(T) is linear between
the fitted tenors, as in `ssvi.Surface.smile`, and is extended beyond the last tenor at the last
slope (constant forward variance); before the first tenor it is linear from zero. Forwards and
discounts are log-linear in T between the parity-implied expiries.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

FLOOR = 1e-8


@dataclass(frozen=True)
class SSVIModel:
    tenors: np.ndarray
    theta_nodes: np.ndarray
    rho: float
    eta: float
    gamma: float
    spot: float
    expiry_t: np.ndarray
    forwards: np.ndarray
    discounts: np.ndarray

    @classmethod
    def from_snapshot(cls, snap: dict) -> "SSVIModel":
        e = snap["expiries"]
        return cls(
            tenors=np.asarray(snap["tenors"], float),
            theta_nodes=np.asarray(snap["theta"], float),
            rho=float(snap["rho"]),
            eta=float(snap["eta"]),
            gamma=float(snap["gamma"]),
            spot=float(snap["spot"]),
            expiry_t=np.asarray([x["days"] / 365 for x in e], float),
            forwards=np.asarray([x["forward"] for x in e], float),
            discounts=np.asarray([x["discount"] for x in e], float),
        )

    # ---------------------------------------------------------------- curves

    def _nodes(self):
        t = np.r_[0.0, self.tenors]
        th = np.r_[0.0, self.theta_nodes]
        return t, th

    def theta(self, t):
        t = np.asarray(t, float)
        nodes, values = self._nodes()
        slope = self.dtheta(t)
        inside = np.interp(t, nodes, values)
        beyond = values[-1] + slope * (t - nodes[-1])
        return np.where(t > nodes[-1], beyond, inside)

    def dtheta(self, t):
        """Right derivative of theta: constant on each segment, last slope beyond."""
        t = np.asarray(t, float)
        nodes, values = self._nodes()
        slopes = np.diff(values) / np.diff(nodes)
        i = np.clip(np.searchsorted(nodes, t, side="right") - 1, 0, len(slopes) - 1)
        return slopes[i]

    def _log_curve(self, t, values):
        t = np.asarray(t, float)
        x = np.r_[0.0, self.expiry_t]
        y = np.r_[0.0, np.log(values)]
        slope = (y[-1] - y[-2]) / (x[-1] - x[-2])
        return np.exp(np.where(t > x[-1], y[-1] + slope * (t - x[-1]), np.interp(t, x, y)))

    def forward(self, t):
        return self.spot * self._log_curve(t, self.forwards / self.spot)

    def discount(self, t):
        return self._log_curve(t, self.discounts)

    # ---------------------------------------------------------------- surface

    def _phi(self, th):
        return self.eta / (th**self.gamma * (1 + th) ** (1 - self.gamma))

    def total_variance(self, y, t):
        """w(y, t) and its derivatives w_y, w_yy, w_t."""
        y = np.asarray(y, float)
        th = np.maximum(self.theta(t), FLOOR)
        phi = self._phi(th)
        dphi = phi * (-self.gamma / th + (self.gamma - 1) / (1 + th))
        z = phi * y
        root = np.sqrt((z + self.rho) ** 2 + 1 - self.rho**2)
        w = th / 2 * (1 + self.rho * z + root)
        slope = self.rho + (z + self.rho) / root
        w_y = th / 2 * phi * slope
        w_yy = th / 2 * phi**2 * (1 - self.rho**2) / root**3
        w_theta = (1 + self.rho * z + root) / 2 + th / 2 * slope * y * dphi
        return w, w_y, w_yy, w_theta * self.dtheta(t)

    def implied_vol(self, strikes, t):
        y = np.log(np.asarray(strikes, float) / self.forward(t))
        return np.sqrt(self.total_variance(y, t)[0] / t)

    def call(self, strikes, t):
        """Undiscounted-then-discounted Black call on the surface."""
        k = np.asarray(strikes, float)
        f = self.forward(t)
        w = self.total_variance(np.log(k / f), t)[0]
        s = np.sqrt(w)
        d1 = np.log(f / k) / s + s / 2
        return self.discount(t) * (f * ndtr(d1) - k * ndtr(d1 - s))

    def local_variance(self, y, t):
        """Dupire local variance at log-moneyness y = log(S / F_t) and time t."""
        w, w_y, w_yy, w_t = self.total_variance(y, t)
        y = np.asarray(y, float)
        denom = 1 - y / w * w_y + 0.25 * (-0.25 - 1 / w + y**2 / w**2) * w_y**2 + 0.5 * w_yy
        if np.any(denom <= 0):
            raise ArithmeticError("Negative Dupire denominator: butterfly arbitrage")
        return np.maximum(w_t, 0.0) / denom

    def local_vol(self, y, t):
        return np.sqrt(np.maximum(self.local_variance(y, t), FLOOR))

    def grid(self, times, ys):
        """Local volatility on a (time, log-moneyness) grid, for the C++ engine."""
        return np.array([self.local_vol(ys, t) for t in times])
