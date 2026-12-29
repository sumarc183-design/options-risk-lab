import numpy as np
import pytest

pytest.importorskip("options_lab._rough", exc_type=ImportError)
from options_lab import rough_train as rt  # noqa: E402
from options_lab import varswap  # noqa: E402


def _fv():
    tenors = [0.03, 0.1, 0.3, 0.6, 0.9]
    xi = [0.01, 0.02, 0.03, 0.04, 0.05]
    w = np.cumsum(np.array(xi) * np.diff(np.r_[0.0, tenors]))
    return {"tenors": tenors, "xi": xi, "w_vs": w.tolist()}


def test_segment_average_keeps_the_variance_swaps():
    fv = _fv()
    seg = rt.segment_xi(fv)
    xi0 = varswap.curve(fv)
    t = np.linspace(0, rt.MATURITIES[-1], 400_001)
    exact = np.cumsum(xi0(t[1:] - 0.5 * (t[1] - t[0]))) * (t[1] - t[0])
    for m, w in zip(rt.MATURITIES, rt.total_vs(seg), strict=True):
        assert w == pytest.approx(exact[np.searchsorted(t[1:], m) - 1], rel=1e-4)


def test_samples_stay_in_the_box():
    x = rt.sample(500, 1, [rt.segment_xi(_fv())])
    for j, (lo, hi) in enumerate(rt.BOX.values()):
        assert lo <= x[:, j].min() and x[:, j].max() <= hi
    assert np.all(x[:, 3:] > 0)
    assert x.shape == (500, 3 + len(rt.MATURITIES))


def test_labels_of_a_black_scholes_point_are_flat():
    # No vol-of-vol and rho = 0 would be outside the box; the label function still applies.
    xi = np.full(len(rt.MATURITIES), 0.04)
    iv, err = rt.label(np.r_[0.1, 1e-8, 0.0, xi], paths=2_000, steps=10)
    assert iv.shape == (len(rt.MATURITIES), len(rt.Z))
    assert iv == pytest.approx(0.2, abs=1e-6)
    assert np.all(err < 1e-6)


def test_grid_follows_the_volatility_level():
    xi = np.full(len(rt.MATURITIES), 0.04)
    ks = rt.log_strikes(xi)
    assert ks[-1][0] == pytest.approx(-3 * 0.2 * np.sqrt(rt.MATURITIES[-1]))
    assert np.array(rt.log_strikes(4 * xi))[0] == pytest.approx(2 * np.array(ks[0]))
