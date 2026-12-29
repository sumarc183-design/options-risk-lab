import json

import numpy as np
import pytest

from options_lab import varswap
from options_lab.localvol import SSVIModel


def _model(rho=-0.7, eta=1.2, gamma=0.45):
    tenors = np.array([0.04, 0.1, 0.25, 0.5, 1.0])
    theta = 0.04 * tenors + 0.01 * np.sqrt(tenors)  # increasing total ATM variance
    return SSVIModel(tenors=tenors, theta_nodes=theta, rho=rho, eta=eta, gamma=gamma, spot=100.0,
                     expiry_t=tenors, forwards=np.full(5, 100.0), discounts=np.ones(5))  # fmt: skip


def test_flat_smile_gives_the_atm_variance():
    m = _model(rho=0.0, eta=1e-9)
    for t in m.tenors:
        assert varswap.variance_swap(m, t) == pytest.approx(float(m.theta(t)), rel=1e-8)


def test_log_contract_matches_the_fukasawa_formula():
    # Independent route: w_VS = int w(k) phi(z) dz with z = -d2(k) = k / sqrt(w) + sqrt(w) / 2,
    # integrated on a fine grid (Fukasawa, 2012).
    m = _model()
    for t in (0.04, 0.25, 1.0):
        k = np.linspace(-8, 4, 400_001)
        w = m.total_variance(k, t)[0]
        z = k / np.sqrt(w) + np.sqrt(w) / 2
        assert np.all(np.diff(z) > 0)
        f = w * np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
        fuka = np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(z))
        assert varswap.variance_swap(m, t) == pytest.approx(fuka, rel=1e-6)


def test_skew_raises_the_variance_swap_above_the_atm_variance():
    m = _model()
    assert varswap.variance_swap(m, 0.25) > 1.05 * float(m.theta(0.25))


def test_piecewise_constant_curve_integrates_to_the_swaps():
    fv = varswap.forward_variance(_model())
    xi0 = varswap.curve(fv)
    t = np.linspace(0, 1.0, 200_001)
    integral = np.cumsum(xi0(t[1:])) * (t[1] - t[0])
    for ti, w in zip(fv["tenors"], fv["w_vs"], strict=True):
        assert integral[np.searchsorted(t[1:], ti)] == pytest.approx(w, rel=2e-4)
    assert xi0(2.0) == fv["xi"][-1]  # flat beyond the last tenor
    assert xi0(0.0) == fv["xi"][0]


@pytest.mark.skipif(not varswap.OUT.exists(), reason="forward variance not computed")
def test_every_snapshot_has_a_positive_increasing_curve():
    data = json.loads(varswap.OUT.read_text())
    assert len(data) == 64
    for day, fv in data.items():
        assert min(fv["xi"]) > 0, day
        assert np.all(np.diff(fv["w_vs"]) > 0), day
        assert np.all(np.array(fv["w_vs"]) > np.array(fv["atm_theta"])), day
