import numpy as np
import pytest

from options_lab.ssvi import Surface, _model, fit_surface


def test_recover_joint_smile_and_interpolate():
    exact = Surface((0.05, 0.1, 0.2), (0.003, 0.0045, 0.008), -0.62, 1.1, 0.38)
    k = np.linspace(-0.15, 0.15, 25)
    chains = [(t, k, np.sqrt(exact.smile(t).variance(k) / t)) for t in exact.tenors]
    estimated = fit_surface(chains)
    for t in (*exact.tenors, 0.15):
        np.testing.assert_allclose(
            estimated.smile(t).variance(k), exact.smile(t).variance(k), atol=1e-8
        )
    with pytest.raises(ValueError):
        estimated.smile(0.21)


def test_partial_derivatives():
    p = np.array([-0.7, 1.2, 0.45, 0.005, 0.002])
    k = np.array([-0.12, 0, 0.05, -0.01, 0.1])
    index = np.array([0, 0, 0, 1, 1])
    t = np.array([0.1, 0.2])[index]
    iv, jac = _model(p, k, index, t)
    assert iv[1] == pytest.approx(np.sqrt(0.005 / 0.1))
    for j in range(len(p)):
        step = np.eye(len(p))[j] * 1e-7
        diff = (_model(p + step, k, index, t)[0] - _model(p - step, k, index, t)[0]) / 2e-7
        np.testing.assert_allclose(diff, jac[:, j], rtol=1e-6, atol=1e-8)


def test_crossing_quotes_are_fitted_monotonically():
    k = np.linspace(-0.1, 0.1, 25)
    result = fit_surface([(0.1, k, np.full(25, 0.4)), (0.2, k, np.full(25, 0.2))])
    assert result.theta[1] >= result.theta[0]
    assert np.min(result.smile(0.2).variance(k) - result.smile(0.1).variance(k)) >= -1e-12


@pytest.mark.parametrize("rho", [-0.995, 0, 0.995])
def test_extreme_shapes(rho):
    s = Surface((0.02, 0.1, 1), (0.0001, 0.005, 0.8), rho, 1.4, 0.5)
    k = np.linspace(-1, 1, 2001)
    prev = 0
    for t in np.linspace(0.02, 1, 30):
        smile = s.smile(t)
        assert np.min(smile.density_factor(k)) >= 0
        assert np.min(smile.variance(k) - prev) >= -1e-12
        prev = smile.variance(k)


def test_invalid():
    with pytest.raises(ValueError, match="non-decreasing"):
        Surface((0.1, 0.2), (0.02, 0.01), -0.2, 1.1, 0.2)
    with pytest.raises(ValueError, match="butterfly"):
        Surface((0.1, 0.2), (0.02, 0.03), -0.9, 1.8, 0.3)
    with pytest.raises(ValueError):
        fit_surface([(1, [0, 1, 2], [0.2] * 3), (2, [0, 1, 2], [0.1, 0.2, np.nan])])
