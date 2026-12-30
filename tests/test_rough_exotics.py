import numpy as np
import pytest

from options_lab import exotics, lsv
from options_lab import rough_exotics as rx
from options_lab.heston import Heston
from options_lab.localvol import SSVIModel

_rough = pytest.importorskip("options_lab._rough", exc_type=ImportError)


def _flat(vol=0.2):
    tenors = np.array([0.1, 0.5, 1.0])
    return SSVIModel(tenors=tenors, theta_nodes=vol**2 * tenors, rho=0.0, eta=1e-9, gamma=0.5,
                     spot=100.0, expiry_t=tenors, forwards=100 * np.exp(0.02 * tenors),
                     discounts=np.exp(-0.03 * tenors))  # fmt: skip


def test_kernel_matrix_matches_the_simulator():
    G, c1, c2, var = rx.kernel_matrix(0.1, 40, 1 / 252)
    y = _rough.simulate(0.1, 1.5, -0.7, 1 / 252, [0.04] * 41, 200_000, 1)[0]
    assert y.var(0)[1:] == pytest.approx(var[1:], rel=0.02)
    assert np.allclose(np.tril(G), 0)  # Y at step i uses earlier increments only
    G, *_ = rx.kernel_matrix(0.5, 5, 0.1)
    assert np.allclose(G[np.triu_indices(5, 1)], 1)  # H = 1/2: Brownian motion


def test_flat_surface_agrees_with_the_step8_engine():
    model = _flat()
    r = rx.simulate_products(0.1, 1e-8, -0.7, model, lambda t: np.full_like(np.asarray(t, float), 0.04),
                             paths=100_000)  # fmt: skip
    h = Heston(v0=0.04, kappa=1.0, theta=0.04, xi=0.5, rho=-0.7)
    s = lsv.Spec()
    q = exotics.product_values(lsv.price(model, h, 0.0, s, lsv.calibrate(model, h, 0.0, s, paths=2),
                                         paths=200_000))  # fmt: skip
    for k in ("dip", "uoc", "dnt", "fs", "ac_principal"):
        assert abs(r[k][0] - q[k][0]) < 4 * np.hypot(r[k][1], q[k][1]), k
