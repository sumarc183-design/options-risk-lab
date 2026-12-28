"""Scenario generation, VaR and Expected Shortfall estimates, and their backtests.

- GARCH(1,1) with zero mean, fitted by Gaussian quasi-maximum likelihood.
- Filtered historical simulation (FHS): standardised residuals of each factor, paired by
  date, rescaled by tomorrow's GARCH volatility.
- Monte Carlo: bivariate Student-t scaled to an EWMA covariance.
- Kupiec, Christoffersen and Acerbi–Székely Z2 tests.
Losses are positive numbers throughout.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

NU, LAMBDA = 5, 0.94


@dataclass(frozen=True)
class Garch:
    omega: float
    alpha: float
    beta: float

    def variances(self, r):
        """Conditional variances of r[0..n-1] and the forecast for the next step."""
        r = np.asarray(r, dtype=float)
        v = np.empty(r.size + 1)
        v[0] = np.var(r)
        for i in range(r.size):
            v[i + 1] = self.omega + self.alpha * r[i] ** 2 + self.beta * v[i]
        return v[:-1], float(v[-1])


def fit_garch(r, start=None):
    """Quasi-maximum likelihood with variance targeting, alpha, beta >= 0, alpha + beta < 1.

    Return the model and the raw optimiser vector, to warm-start the next fit.
    """
    r = np.asarray(r, dtype=float)
    var = float(np.var(r))
    if r.size < 50 or not var > 0:
        raise ValueError("Need at least 50 returns with positive variance")

    def unpack(p):
        share, persistence = 1 / (1 + np.exp(-p[0])), 0.9999 / (1 + np.exp(-p[1]))
        alpha, beta = share * persistence, (1 - share) * persistence
        return Garch(var * (1 - persistence), alpha, beta)

    def nll(p):
        v, _ = unpack(p).variances(r)
        return 0.5 * np.sum(np.log(v) + r * r / v)

    x0 = np.array([-2.0, 2.5]) if start is None else start
    result = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
    return unpack(result.x), result.x


def fhs(x, y, gx: Garch, gy: Garch):
    """Joint FHS scenarios for tomorrow's (x, y) from paired histories."""
    vx, fx = gx.variances(x)
    vy, fy = gy.variances(y)
    return np.sqrt(fx) * np.asarray(x) / np.sqrt(vx), np.sqrt(fy) * np.asarray(y) / np.sqrt(vy)


def ewma_cov(x, y, lam=LAMBDA):
    data = np.column_stack([x, y])
    cov = np.cov(data.T)
    for row in data:
        cov = lam * cov + (1 - lam) * np.outer(row, row)
    return cov


def student(cov, n, seed, nu=NU):
    """n draws of a bivariate Student-t whose covariance equals cov."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 2)) @ np.linalg.cholesky(cov).T
    w = rng.chisquare(nu, size=(n, 1))
    draws = z / np.sqrt(w / nu) * np.sqrt((nu - 2) / nu)
    return draws[:, 0], draws[:, 1]


def var_es(losses, levels=(0.95, 0.99, 0.975), es_level=0.975):
    """VaR at each level and the ES at es_level, from scenario losses."""
    losses = np.asarray(losses, dtype=float)
    vars_ = {q: float(np.quantile(losses, q)) for q in levels}
    cut = np.quantile(losses, es_level)
    return vars_, float(losses[losses >= cut].mean())


def _xlogy(k, q):
    return k * np.log(q) if k else 0.0


def kupiec(hits, p):
    """Proportion-of-failures likelihood ratio and its chi-square(1) p-value."""
    hits = np.asarray(hits, dtype=bool)
    n, x = hits.size, int(hits.sum())
    phat = x / n
    lr = -2 * (_xlogy(n - x, 1 - p) + _xlogy(x, p) - _xlogy(n - x, 1 - phat) - _xlogy(x, phat))
    return float(lr), float(chi2.sf(lr, 1))


def christoffersen(hits, p):
    """Independence and conditional-coverage likelihood ratios with p-values."""
    h = np.asarray(hits, dtype=int)
    pairs = list(zip(h[:-1], h[1:], strict=True))
    n = {(a, b): sum(1 for x in pairs if x == (a, b)) for a in (0, 1) for b in (0, 1)}
    n0, n1 = n[0, 0] + n[0, 1], n[1, 0] + n[1, 1]
    pi = (n[0, 1] + n[1, 1]) / max(n0 + n1, 1)
    p0, p1 = n[0, 1] / max(n0, 1), n[1, 1] / max(n1, 1)

    term = _xlogy
    unrestricted = (
        term(n[0, 0], 1 - p0) + term(n[0, 1], p0) + term(n[1, 0], 1 - p1) + term(n[1, 1], p1)
    )
    restricted = term(n[0, 0] + n[1, 0], 1 - pi) + term(n[0, 1] + n[1, 1], pi)
    lr_ind = float(-2 * (restricted - unrestricted))
    lr_cc = kupiec(hits, p)[0] + lr_ind
    return {
        "lr_ind": lr_ind,
        "p_ind": float(chi2.sf(lr_ind, 1)),
        "lr_cc": lr_cc,
        "p_cc": float(chi2.sf(lr_cc, 2)),
    }


def z2(losses, var975, es975, alpha=0.025):
    """Acerbi–Székely Z2: zero under a correct ES, positive when ES is too small."""
    losses, var975, es975 = map(np.asarray, (losses, var975, es975))
    tail = losses * (losses > var975)
    return float(np.sum(tail / es975) / (losses.size * alpha) - 1)


def z2_test(losses, var975, es975, scenarios, draws=2000, seed=7, alpha=0.025):
    """Z2 with a one-sided p-value: losses redrawn from each day's own scenarios."""
    observed = z2(losses, var975, es975, alpha)
    rng = np.random.default_rng(seed)
    var975, es975 = np.asarray(var975), np.asarray(es975)
    total = np.zeros(draws)
    for s, v, e in zip(scenarios, var975, es975, strict=True):
        sample = np.asarray(s)[rng.integers(0, len(s), draws)]
        total += sample * (sample > v) / e
    sims = total / (len(scenarios) * alpha) - 1
    return observed, float(np.mean(sims >= observed))
