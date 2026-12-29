import numpy as np
import pytest
from scipy.integrate import quad

_rough = pytest.importorskip("options_lab._rough", exc_type=ImportError)
from options_lab import rough  # noqa: E402

H, ETA, RHO = 0.1, 1.5, -0.7


def _paths(h=H, eta=ETA, rho=RHO, xi=None, n=40, dt=1 / 252, paths=100_000, seed=1):
    xi = [0.04] * (n + 1) if xi is None else xi
    return _rough.simulate(h, eta, rho, dt, xi, paths, seed)


def test_forward_variance_and_martingale():
    n, dt = 40, 1 / 252
    xi = list(0.03 + 0.5 * np.arange(n + 1) * dt)  # rising forward variance
    _, v, x, _ = _paths(xi=xi, n=n, dt=dt)
    se = v.std(0) / np.sqrt(len(v))
    assert np.all(np.abs(v.mean(0) - xi) < 4 * se + 1e-12)
    s = np.exp(x)
    assert np.all(np.abs(s.mean(0) - 1) < 4 * s.std(0) / np.sqrt(len(s)) + 1e-12)


def test_volterra_variance_and_covariance():
    n, dt = 40, 1 / 252
    y = _paths(n=n, dt=dt, paths=400_000)[0]  # the two paths of a pair give the same Y_i Y_j
    t = np.arange(n + 1) * dt
    assert y[:, 1:].var(0) == pytest.approx(t[1:] ** (2 * H), rel=0.02)
    a, i, j = H - 0.5, 20, 40
    # Covariance of the discrete hybrid scheme: shared earlier cells, plus the last cell of i
    # (drawn jointly with its increment) against the kernel weight of that increment in j.
    k = np.arange(2, n + 1)
    b = ((k ** (a + 1) - (k - 1) ** (a + 1)) / (a + 1)) ** (1 / a)
    g = np.r_[0, 0, (b * dt) ** a]  # g[k] for k >= 2
    m = np.arange(1, i)
    scheme = 2 * H * (np.sum(g[i - m + 1] * g[j - m + 1]) * dt
                      + dt ** (a + 1) / (a + 1) * g[j - i + 1])  # fmt: skip
    assert np.cov(y[:, i], y[:, j])[0, 1] == pytest.approx(scheme, rel=0.02)
    exact = 2 * H * quad(lambda u: (t[j] - u) ** a * (t[i] - u) ** a, 0, t[i])[0]
    assert scheme == pytest.approx(exact, rel=0.05)  # discretization error of 40 steps


def test_half_is_brownian():
    # H = 1/2: Y is the Brownian motion itself, with independent increments.
    y = _paths(h=0.5, n=20)[0]
    t = np.arange(21) / 252
    assert y[:, 1:].var(0) == pytest.approx(t[1:], rel=0.02)
    assert np.corrcoef(y[:, 10], y[:, 20] - y[:, 10])[0, 1] == pytest.approx(0, abs=0.01)


def test_rough_increments_are_negatively_correlated():
    y = _paths(n=20)[0]
    assert np.corrcoef(y[:, 10], y[:, 20] - y[:, 10])[0, 1] < -0.1


def test_conditional_estimator_is_unbiased_and_less_noisy():
    ks = [[-0.1, 0.0, 0.1]]
    p, e = rough.call_prices(H, ETA, RHO, 0.04, [0.25], ks, paths=200_000, steps=50)
    q, f = rough.call_prices(H, ETA, RHO, 0.04, [0.25], ks, paths=200_000, steps=50, seed=2,
                             conditional=False)  # fmt: skip
    assert np.all(np.abs(p[0] - q[0]) < 4 * np.hypot(e[0], f[0]))
    assert np.all(e[0] < f[0])


def test_short_dated_skew_matches_the_asymptotic_formula():
    # Small vol-of-vol, so that the leading term dominates; 80 steps per maturity.
    eta = 0.5
    out = {}
    for t in (5 / 252, 10 / 252):
        h = 0.02 * np.sqrt(t / (21 / 252))
        iv = rough.implied_vols(H, eta, RHO, 0.04, [t], [[-h, h]], paths=400_000, steps=80)[0]
        out[t] = (iv[1] - iv[0]) / (2 * h)
        assert out[t] == pytest.approx(rough.skew_asymptotic(H, eta, RHO, t), rel=0.06)
    slope = np.log(out[5 / 252] / out[10 / 252]) / np.log(0.5)
    assert slope == pytest.approx(H - 0.5, abs=0.06)


def test_flat_vol_without_vol_of_vol_is_black():
    # rho = 0 and no vol-of-vol: the conditional estimator is the Black price on every path.
    iv = rough.implied_vols(H, 1e-8, 0.0, 0.04, [0.5], [[-0.2, 0.0, 0.2]], paths=2_000)[0]
    assert iv == pytest.approx(0.2, abs=1e-6)


def test_same_seed_same_prices_and_validation():
    a = rough.call_prices(H, ETA, RHO, 0.04, [0.1], [[0.0]], paths=2_000, seed=3)[0]
    b = rough.call_prices(H, ETA, RHO, 0.04, [0.1], [[0.0]], paths=2_000, seed=3)[0]
    c = rough.call_prices(H, ETA, RHO, 0.04, [0.1], [[0.0]], paths=2_000, seed=4)[0]
    assert a[0][0] == b[0][0] != c[0][0]
    for bad in (dict(h=0.0), dict(h=0.6), dict(rho=-1.5)):
        with pytest.raises(ValueError):
            _paths(paths=2, **bad)
    with pytest.raises(ValueError):
        _paths(paths=3)
    with pytest.raises(ValueError):
        _rough.vanillas(H, ETA, RHO, 0.01, [0.04] * 11, [12], [[0.0]], 2, 1)
