"""Self-financing accounting for a short option hedged with a futures-style forward.

Prices, deltas and marks refer to one option on one unit of the index. A forward
position of h contracts gains h * (F[i+1] - F[i]) at each step, credited to cash.
Cash, including the premium received, accrues at the step's continuous rate.
"""

from dataclasses import dataclass, replace
from math import erfc, exp, isfinite, log, sqrt

import numpy as np

from .heston import Heston

BP = 1e-4


def _cdf(x: float) -> float:
    return erfc(-x / sqrt(2)) / 2


def black_delta(side: str, forward: float, strike: float, t: float, discount: float, vol: float):
    """Derivative of the discounted Black price with respect to the forward."""
    if side not in ("call", "put"):
        raise ValueError("Expected call or put")
    values = (forward, strike, t, discount, vol)
    if not all(map(isfinite, values)) or min(values) <= 0:
        raise ValueError("Positive finite inputs required")
    width = vol * sqrt(t)
    d1 = log(forward / strike) / width + width / 2
    return discount * (_cdf(d1) if side == "call" else _cdf(d1) - 1)


def heston_deltas(
    model: Heston,
    side: str,
    forward: float,
    strike: float,
    t: float,
    discount: float,
    *,
    order: int = 384,
    bump: float = 1e-5,
):
    """Return the forward delta at fixed variance and the minimum-variance delta.

    `strike` may be a vector of strikes of one expiry; the result is then two arrays.

    Under dF = sqrt(v) F dW and dv = ... + xi sqrt(v) dZ with corr(dW, dZ) = rho,
    the local hedge ratio Cov(dV, dF) / Var(dF) equals V_F + rho * xi * V_v / F.
    """

    strikes = np.atleast_1d(np.asarray(strike, dtype=float))

    def price(m, f):
        return m.prices(f, strikes, t, discount, side=side, order=order)

    df = forward * bump
    delta = (price(model, forward + df) - price(model, forward - df)) / (2 * df)
    dv = model.v0 * 1e-3
    up, down = replace(model, v0=model.v0 + dv), replace(model, v0=model.v0 - dv)
    vega_v = (price(up, forward) - price(down, forward)) / (2 * dv)
    minimum = delta + model.rho * model.xi * vega_v / forward
    if np.ndim(strike) == 0:
        return float(delta[0]), float(minimum[0])
    return delta, minimum


@dataclass(frozen=True)
class Outcome:
    pnl: float
    option: float
    hedge: float
    carry: float
    cost: float
    turnover: float
    daily: np.ndarray | None

    def bps(self, forward: float) -> float:
        return self.pnl / (forward * BP)


def hedge(
    *,
    times,
    forwards,
    rates,
    deltas,
    entry: float,
    exit: float,
    marks=None,
    every: int = 1,
    hedge_bp: float = 0.0,
) -> Outcome:
    """Short one option at `entry`, buy it back at `exit`, hedge with `deltas`.

    `times` are year fractions of the usable sessions, first entry and last exit.
    `rates` has one value per step. `deltas[i]` is the long option's forward delta
    at session i; against the short option the hedge holds +delta forwards. It is
    reset every `every` sessions from entry and closed at exit.
    `marks`, if given, are option values per session used for the daily P&L series.
    """
    t = np.asarray(times, dtype=float)
    f = np.asarray(forwards, dtype=float)
    d = np.asarray(deltas, dtype=float)
    n = t.size
    r = np.broadcast_to(np.asarray(rates, dtype=float), (n - 1,)) if n > 1 else None
    if n < 2 or f.shape != (n,) or d.shape != (n,):
        raise ValueError("Expected matching vectors with at least two sessions")
    if np.any(np.diff(t) <= 0) or not np.isfinite(np.r_[t, f, d, r]).all() or np.any(f <= 0):
        raise ValueError("Increasing times and positive finite forwards required")
    if not (isinstance(every, int) and every >= 1) or not hedge_bp >= 0:
        raise ValueError("Expected every >= 1 and a non-negative cost")
    if not (isfinite(entry) and isfinite(exit)):
        raise ValueError("Finite entry and exit prices required")
    m = None if marks is None else np.asarray(marks, dtype=float)
    if m is not None and m.shape != (n,):
        raise ValueError("Expected one mark per session")

    cash, held = float(entry), 0.0
    gains = carry = cost = turnover = 0.0
    value = None if m is None else [cash - m[0]]
    for i in range(n - 1):
        if i % every == 0:
            trade = abs(d[i] - held)
            turnover += trade
            cost += hedge_bp * BP * trade * f[i]
            cash -= hedge_bp * BP * trade * f[i]
            held = float(d[i])
        interest = cash * (exp(r[i] * (t[i + 1] - t[i])) - 1)
        gain = held * (f[i + 1] - f[i])
        carry += interest
        gains += gain
        cash += interest + gain
        if value is not None and i < n - 2:
            value.append(cash - m[i + 1])
    turnover += abs(held)
    cost += hedge_bp * BP * abs(held) * f[-1]
    cash -= hedge_bp * BP * abs(held) * f[-1] + exit
    if value is not None:
        value.append(cash)
    # One value per session; the first is the entry price against the mark.
    daily = None if value is None else np.diff(np.r_[0.0, value])
    return Outcome(cash, entry - exit, gains, carry, cost, turnover, daily)
