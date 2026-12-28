import json

import numpy as np
import pytest

from options_lab.ingest import ROOT
from options_lab.localvol import SSVIModel

SURFACES = ROOT / "wide" / "surfaces.json"


def model(rho=-0.7, eta=1.0, gamma=0.4, theta=(0.003, 0.009, 0.018, 0.036)):
    tenors = np.array([30, 90, 180, 365]) / 365
    return SSVIModel(tenors, np.array(theta), rho, eta, gamma, spot=100.0,
                     expiry_t=tenors, forwards=100 * np.exp(0.01 * tenors),
                     discounts=np.exp(-0.03 * tenors))  # fmt: skip


def test_flat_surface_gives_constant_local_vol():
    t = np.array([30, 90, 180, 365]) / 365
    flat = model(rho=0.0, eta=1e-9, theta=tuple(0.04 * t))
    for time in (0.01, 0.1, 0.4, 0.9, 1.5):
        assert flat.local_vol(np.linspace(-0.3, 0.3, 7), time) == pytest.approx(0.2, rel=1e-6)


def test_analytic_derivatives_match_finite_differences():
    m, y, t, h = model(), np.linspace(-0.3, 0.2, 11), 0.3, 1e-5
    w, w_y, w_yy, w_t = m.total_variance(y, t)
    up, down = m.total_variance(y + h, t)[0], m.total_variance(y - h, t)[0]
    assert w_y == pytest.approx((up - down) / (2 * h), rel=1e-6)
    assert w_yy == pytest.approx((up - 2 * w + down) / h**2, rel=1e-4)
    later = m.total_variance(y, t + h)[0]
    assert w_t == pytest.approx((later - w) / h, rel=1e-4)


def test_curves_interpolate_and_extrapolate():
    m = model()
    assert m.forward(0.0) == pytest.approx(100.0)
    assert m.forward(0.5) == pytest.approx(100 * np.exp(0.005))
    assert m.discount(2.0) == pytest.approx(np.exp(-0.06))
    assert m.theta(365 / 365) == pytest.approx(0.036)
    assert m.theta(2.0) == pytest.approx(0.036 + 0.018 / (185 / 365) * (2 - 1))


@pytest.mark.parametrize("gamma", [0.1, 0.4])
def test_short_maturity_skew_ratio_is_two_minus_the_skew_exponent(gamma):
    # Implied skew ~ c T^-a averages the local skew over [0, T] with weight 2u, so the ratio
    # local / implied tends to 2 - a. SSVI's power law gives a = gamma at short maturity
    # (the textbook factor 2 is the case of a flat skew term structure, a = 0).
    m, h, t = model(gamma=gamma), 1e-4, 0.05 / 365
    implied = np.sqrt(m.total_variance(h, t)[0] / t) - np.sqrt(m.total_variance(-h, t)[0] / t)
    local = m.local_vol(h, t) - m.local_vol(-h, t)
    assert local / implied == pytest.approx(2 - gamma, rel=0.03)


def test_monte_carlo_under_local_vol_reprices_the_surface():
    m, t, steps, n = model(), 0.25, 200, 200_000
    rng = np.random.default_rng(7)
    x, dt = np.zeros(n), t / steps
    for i in range(steps):
        z = rng.standard_normal(n // 2)
        var = m.local_variance(x, i * dt)
        x += -0.5 * var * dt + np.sqrt(var * dt) * np.r_[z, -z]
    s = m.forward(t) * np.exp(x)
    for k in (85.0, 100.0, 110.0):
        payoff = m.discount(t) * np.maximum(s - k, 0)
        error = payoff.std() / np.sqrt(n)
        assert payoff.mean() == pytest.approx(float(m.call(k, t)), abs=4 * error + 0.01)


@pytest.mark.skipif(not SURFACES.exists(), reason="surfaces not built")
def test_every_snapshot_surface_has_a_local_vol():
    surfaces = json.loads(SURFACES.read_text())["surfaces"]
    for snap in surfaces.values():
        m = SSVIModel.from_snapshot(snap)
        for t in (7 / 365, 0.25, 0.5, 1.0):
            vol = m.local_vol(np.linspace(-0.5, 0.4, 19), t)
            assert np.all(np.isfinite(vol)) and np.all(vol < 3)
