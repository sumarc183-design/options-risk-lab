import numpy as np
import pytest

from options_lab import rough_ssr as rs
from options_lab import rough_train as rt


def test_forward_variance_stays_a_martingale_over_the_day():
    xi = 0.04 * np.exp(0.2 * np.log(rt.MATURITIES / 0.25))
    x, new = rs.one_day(0.1, 1.9, -0.8, xi, paths=200_000)
    se = new.std(0) / np.sqrt(len(new))
    shifted = rt.xi_function(xi)(rs.DAY + rs.node_taus()).reshape(8, rs.NODES).mean(1)
    assert np.all(np.abs(new.mean(0) - shifted) < 4 * se)
    assert abs(np.exp(x).mean() - 1) < 4 * np.exp(x).std() / np.sqrt(len(x))
    # Spot down, variance up: rho < 0 moves the short end most.
    c = [np.corrcoef(x, new[:, j])[0, 1] for j in range(len(xi))]
    assert c[0] < c[-1] < 0


def test_half_and_flat_moves_the_curve_in_parallel():
    _, new = rs.one_day(0.5, 1.0, -0.5, np.full(8, 0.04), paths=20_000)
    logs = np.log(new)
    assert np.allclose(logs - logs[:, :1], 0, atol=1e-10)  # kernel 1: G(u) = W_d for every u


def test_kernel_weights_give_the_exact_cell_variance():
    edges = np.linspace(0, 1 / 252, 17)
    w = rs.kernel_weights(0.1, np.array([0.05]), edges)
    dt = edges[1] - edges[0]
    total = np.sum(w**2) * dt
    assert total == pytest.approx((0.05**0.2 - (0.05 - 1 / 252) ** 0.2) / 0.2, rel=1e-12)


def test_atm_and_skew_read_the_grid():
    xi = np.full((1, 8), 0.04)
    k = np.array(rt.log_strikes(xi[0]))  # (8, 9)
    iv = (0.2 - 0.5 * k)[None]  # ATM 20%, skew -0.5 at every maturity
    atm, skew = rs.atm_and_skew(iv, xi)
    assert atm[0] == pytest.approx(0.2)
    assert skew[0] == pytest.approx(-0.5)


class FlatPricer:
    """iv = sqrt(mean of the first two forward variance segments), on every point."""

    def __call__(self, x):
        x = np.atleast_2d(x)
        return np.repeat(np.sqrt(x[:, 3:5].mean(axis=1)), 72).reshape(-1, 8, 9)


def test_ssr_date_gives_a_negative_beta_under_negative_correlation(monkeypatch):
    monkeypatch.setattr(rs.Pricer, "load", staticmethod(lambda *a, **k: FlatPricer()))
    case = {"date": "2016-01-04", "params": [0.1, 1.9, -0.9], "xi": [0.03] * 8, "skew": -0.1}
    out = rs.ssr_date(case)
    assert out["beta"] < 0 and np.isfinite(out["ssr"]) and "check" not in out
    assert out["ssr"] == pytest.approx(out["beta"] / -0.1)
