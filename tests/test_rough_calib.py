import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("options_lab._rough", exc_type=ImportError)
from options_lab import rough_calib as rc  # noqa: E402
from options_lab import rough_train as rt  # noqa: E402
from options_lab.heston import Heston  # noqa: E402
from options_lab.localvol import SSVIModel  # noqa: E402


class LinearPricer:
    """iv = base + A (H, eta, rho): a stand-in network with an exact Jacobian."""

    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.a = rng.standard_normal((72, 3)) * 0.01
        self.base = np.full(72, 0.2)

    def __call__(self, x):
        p = np.atleast_2d(x)[:, :3]
        return (self.base + p @ self.a.T).reshape(-1, 8, 9)

    def jacobian(self, x):
        return self(x).ravel(), self.a


def test_network_fit_recovers_the_parameters_and_flags_the_box():
    pricer, xi = LinearPricer(), np.full(8, 0.04)
    true = np.array([0.12, 2.2, -0.75])
    fit = rc.fit_network(pricer, xi, pricer(np.r_[true, xi])[0])
    assert fit["params"] == pytest.approx(true, abs=1e-6)
    assert fit["rmse"] < 1e-9 and not any(fit["at_bound"].values())
    outside = rc.fit_network(pricer, xi, pricer(np.r_[0.01, 2.2, -0.75, xi])[0])
    assert outside["at_bound"]["H"] and outside["params"][0] == pytest.approx(0.02)


def test_target_on_a_flat_surface_is_flat():
    tenors = np.array([0.05, 0.25, 1.0])
    m = SSVIModel(tenors=tenors, theta_nodes=0.04 * tenors, rho=0.0, eta=1e-9, gamma=0.5,
                  spot=1.0, expiry_t=tenors, forwards=np.ones(3), discounts=np.ones(3))  # fmt: skip
    iv = rc.target(m, np.full(8, 0.04))
    assert iv == pytest.approx(0.2, abs=1e-6)


def test_heston_grid_without_vol_of_vol_is_flat():
    h = Heston(v0=0.04, kappa=1.0, theta=0.04, xi=1e-4, rho=-0.5)
    iv = rc.heston_grid(h, None, np.full(8, 0.04))
    assert np.nanmax(np.abs(iv - 0.2)) < 1e-4
    assert rc.rmse(iv, np.full_like(iv, 0.2), rc.SHORT) < 1e-4
    assert rc.SHORT.sum() == 3 and len(rc.SHORT) == len(rt.MATURITIES)
