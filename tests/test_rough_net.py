import numpy as np
import pytest

torch = pytest.importorskip("torch")
from options_lab import rough_net  # noqa: E402


def _data(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.uniform(0.02, 0.5, n), rng.uniform(0.5, 4, n),
                         rng.uniform(-0.99, -0.1, n), rng.uniform(0.01, 0.1, (n, 8))])  # fmt: skip
    z = np.linspace(-3, 1.5, 9)
    atm = np.sqrt(x[:, 3:])  # (n, 8)
    iv = atm[:, :, None] * (
        1 + 0.1 * x[:, 2, None, None] * z[None, None] * (1 - x[:, 0, None, None])
    )
    err = np.full_like(iv, 1e-3)
    iv[0, 0, 0] = np.nan  # a label that could not be inverted is masked
    return x, iv, err


def test_network_learns_a_smooth_map_and_reports_its_errors():
    torch.set_num_threads(2)
    x, iv, err = _data()
    pricer, report = rough_net.train(x, iv, err, epochs=60, patience=60, hidden=64, layers=3,
                                     verbose=False)  # fmt: skip
    assert report["test"]["rmse"] < 0.01  # under one vol point on a 10-30% surface
    assert report["sizes"] == [2400, 300, 300]
    assert pricer(x[:5]).shape == (5, 8, 9)


def test_jacobian_matches_finite_differences(tmp_path):
    torch.set_num_threads(2)
    x, iv, err = _data(600)
    pricer, _ = rough_net.train(x, iv, err, epochs=3, hidden=32, layers=2, verbose=False)
    point = x[10].copy()
    value, jac = pricer.jacobian(point)
    assert value == pytest.approx(pricer(point).ravel())
    for j in range(3):
        up, down = point.copy(), point.copy()
        up[j] += 1e-6
        down[j] -= 1e-6
        fd = (pricer(up) - pricer(down)).ravel() / 2e-6
        assert jac[:, j] == pytest.approx(fd, rel=1e-5, abs=1e-8)
    pricer.save(tmp_path / "net.pt", report={"x": 1})
    again = rough_net.Pricer.load(tmp_path / "net.pt")
    assert again(point) == pytest.approx(pricer(point))
    assert again.info["report"] == {"x": 1}
