"""Step 8 Crank-Nicolson solver for European and barrier options under local volatility.

Backward PDE in y = log S, with r(t) and the drift mu(t) = d log F / dt read off the curves:

    V_t + (mu - sigma^2 / 2) V_y + (sigma^2 / 2) V_yy - r V = 0,  sigma = sigma_loc(y - log F_t, t).

The grid is non-uniform, dense around a chosen centre (sinh map); continuous barriers are grid
edges with V = 0 there. Time stepping is Crank-Nicolson after a Rannacher start (two
fully implicit half steps) that damps the payoff kink. Coefficients are taken at mid-step.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded


@dataclass(frozen=True)
class Market:
    """Curves and local variance as functions of time (and log-moneyness for the variance)."""

    spot: float
    forward: Callable  # t -> F_t
    discount: Callable  # t -> D_t
    local_variance: Callable  # (y - log F_t, t) -> sigma^2

    @classmethod
    def from_model(cls, model) -> "Market":
        return cls(model.spot, model.forward, model.discount, model.local_variance)

    @classmethod
    def flat(cls, spot: float, vol: float, rate: float, dividend: float = 0.0) -> "Market":
        return cls(
            spot,
            lambda t: spot * np.exp((rate - dividend) * np.asarray(t, float)),
            lambda t: np.exp(-rate * np.asarray(t, float)),
            lambda y, t: np.full(np.shape(y), vol * vol),
        )


def grid(low: float, high: float, centre: float, n: int, density: float = 4.0) -> np.ndarray:
    """n + 1 nodes on [low, high], concentrated around centre by a sinh map."""
    u = np.linspace(0.0, 1.0, n + 1)
    a, b = np.arcsinh(density * (low - centre)), np.arcsinh(density * (high - centre))
    nodes = centre + np.sinh(a + (b - a) * u) / density
    nodes[0], nodes[-1] = low, high
    return nodes


def _operator(y, market, t, dt_rate):
    """Tridiagonal L (interior rows) at time t, as (lower, diag, upper)."""
    h = np.diff(y)
    hm, hp = h[:-1], h[1:]
    yi = y[1:-1]
    eps = 1e-6
    mu = (np.log(market.forward(t + eps)) - np.log(market.forward(max(t - eps, 0.0)))) / (
        t + eps - max(t - eps, 0.0)
    )
    var = market.local_variance(yi - np.log(market.forward(t)), t)
    drift = mu - 0.5 * var
    lower = (var - drift * hp) / (hm * (hm + hp))
    upper = (var + drift * hm) / (hp * (hm + hp))
    diag = -(lower + upper) - dt_rate
    return lower, diag, upper


def solve(
    market: Market,
    payoff: Callable,
    maturity: float,
    *,
    low: float,
    high: float,
    centre: float | None = None,
    nodes: int = 400,
    steps: int = 200,
    lower_value: Callable | None = None,
    upper_value: Callable | None = None,
) -> float:
    """Price at t = 0, S = spot. Bounds in log-spot; boundary values are functions of
    (t, S) giving the option value at the edge (None means zero: an absorbing barrier)."""
    y = grid(low, high, np.log(market.spot) if centre is None else centre, nodes)
    s = np.exp(y)
    v = payoff(s).astype(float)
    times = np.linspace(maturity, 0.0, steps + 1)
    schedule = []
    for i in range(steps):
        t0, t1 = times[i], times[i + 1]
        if i == 0:
            mid = (t0 + t1) / 2
            schedule += [(t0, mid, 1.0), (mid, t1, 1.0)]
        else:
            schedule.append((t0, t1, 0.5))
    for t_hi, t_lo, theta in schedule:
        dt = t_hi - t_lo
        tm = (t_hi + t_lo) / 2
        rate = np.log(market.discount(max(tm - 1e-6, 0.0))) - np.log(market.discount(tm + 1e-6))
        rate /= tm + 1e-6 - max(tm - 1e-6, 0.0)
        lower, diag, upper = _operator(y, market, tm, rate)
        interior = v[1:-1]
        explicit = interior + (1 - theta) * dt * (lower * v[:-2] + diag * interior + upper * v[2:])
        edge_lo = 0.0 if lower_value is None else float(lower_value(t_lo, s[0]))
        edge_hi = 0.0 if upper_value is None else float(upper_value(t_lo, s[-1]))
        explicit[0] += theta * dt * lower[0] * edge_lo
        explicit[-1] += theta * dt * upper[-1] * edge_hi
        band = np.zeros((3, len(interior)))
        band[0, 1:] = -theta * dt * upper[:-1]
        band[1] = 1 - theta * dt * diag
        band[2, :-1] = -theta * dt * lower[1:]
        v = np.r_[edge_lo, solve_banded((1, 1), band, explicit), edge_hi]
    return float(np.interp(np.log(market.spot), y, v))


# ------------------------------------------------------------------- products


def _forward_from(market, t, maturity, s):
    """Forward to maturity seen from time t at spot s, and the discount factor t -> T."""
    return s * market.forward(maturity) / market.forward(t), market.discount(maturity) / (
        market.discount(t)
    )


def _width(market, maturity, sigma_cap=0.6, sds=5.0):
    return sds * sigma_cap * np.sqrt(maturity)


def vanilla(market, side, strike, maturity, **kw) -> float:
    w = _width(market, maturity)
    ls = np.log(market.spot)

    def edge_call(t, s):
        f, d = _forward_from(market, t, maturity, s)
        return d * max(f - strike, 0.0)

    def edge_put(t, s):
        f, d = _forward_from(market, t, maturity, s)
        return d * max(strike - f, 0.0)

    edge = edge_call if side == "call" else edge_put
    payoff = (
        (lambda s: np.maximum(s - strike, 0))
        if side == "call"
        else (lambda s: np.maximum(strike - s, 0))
    )
    return solve(market, payoff, maturity, low=ls - w, high=ls + w, centre=np.log(strike),
                 lower_value=edge, upper_value=edge, **kw)  # fmt: skip


def down_and_out(market, side, strike, barrier, maturity, **kw) -> float:
    """Continuously monitored knock-out below `barrier` (< spot)."""
    w = _width(market, maturity)
    payoff = (
        (lambda s: np.maximum(s - strike, 0))
        if side == "call"
        else (lambda s: np.maximum(strike - s, 0))
    )

    def edge(t, s):
        f, d = _forward_from(market, t, maturity, s)
        return d * max(f - strike, 0.0) if side == "call" else 0.0

    return solve(market, payoff, maturity, low=np.log(barrier), high=np.log(market.spot) + w,
                 centre=np.log(market.spot), upper_value=edge, **kw)  # fmt: skip


def down_and_in(market, side, strike, barrier, maturity, **kw) -> float:
    """In-out parity: vanilla minus the knock-out."""
    return vanilla(market, side, strike, maturity, **kw) - down_and_out(
        market, side, strike, barrier, maturity, **kw
    )


def up_and_out(market, side, strike, barrier, maturity, **kw) -> float:
    """Continuously monitored knock-out above `barrier` (> spot)."""
    w = _width(market, maturity)
    payoff = (
        (lambda s: np.maximum(s - strike, 0))
        if side == "call"
        else (lambda s: np.maximum(strike - s, 0))
    )

    def edge(t, s):
        f, d = _forward_from(market, t, maturity, s)
        return 0.0 if side == "call" else d * max(strike - f, 0.0)

    return solve(market, payoff, maturity, low=np.log(market.spot) - w, high=np.log(barrier),
                 centre=np.log(market.spot), lower_value=edge, **kw)  # fmt: skip


def double_no_touch(market, low_barrier, high_barrier, maturity, **kw) -> float:
    """Pays 1 at maturity if the spot never touches either barrier."""
    return solve(market, lambda s: np.ones_like(s), maturity, low=np.log(low_barrier),
                 high=np.log(high_barrier), centre=np.log(market.spot), **kw)  # fmt: skip
