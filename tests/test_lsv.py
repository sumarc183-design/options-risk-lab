import numpy as np
import pytest
from scipy.stats import norm

lsv = pytest.importorskip("options_lab.lsv", exc_type=ImportError)

from options_lab import pde  # noqa: E402
from options_lab.heston import Heston  # noqa: E402
from options_lab.localvol import SSVIModel  # noqa: E402

TENORS = np.array([30, 90, 180, 365]) / 365
HESTON = Heston(0.03, 1.5, 0.04, 0.6, -0.7)
TIMES = (0.25, 0.5)
MONEYNESS = [np.exp(np.linspace(-0.25, 0.12, 6))] * 2
BARE = dict(dip=None, uoc=None, dnt=None, forward_start=None, autocall=None)


def model(rho=-0.7, eta=1.0, gamma=0.4, theta=(0.003, 0.009, 0.018, 0.036)):
    return SSVIModel(TENORS, np.array(theta), rho, eta, gamma, spot=100.0,
                     expiry_t=TENORS, forwards=100 * np.exp(0.01 * TENORS),
                     discounts=np.exp(-0.03 * TENORS))  # fmt: skip


def vanillas(**kw):
    return lsv.Spec(vanilla_times=TIMES, vanilla_moneyness=MONEYNESS, **(BARE | kw))


def normalized_black(k, t, vol):
    d1 = (-np.log(k) + vol * vol * t / 2) / (vol * np.sqrt(t))
    return norm.cdf(d1) - k * norm.cdf(d1 - vol * np.sqrt(t))


def test_pure_local_vol_on_a_flat_surface_is_black_scholes():
    flat, spec = model(rho=0.0, eta=1e-9, theta=tuple(0.04 * TENORS)), vanillas()
    lev = lsv.calibrate(flat, HESTON, 0.0, spec, paths=20_000)
    r = lsv.price(flat, HESTON, 0.0, spec, lev, paths=50_000)
    for t, k, row, err, mart in zip(TIMES, MONEYNESS, r.vanilla, r.vanilla_error,
                                    r.martingale, strict=True):  # fmt: skip
        gap = np.abs(np.asarray(row) - normalized_black(k, t, 0.2))
        assert np.all(gap < 4 * np.asarray(err) + 2e-4)
        assert mart == pytest.approx(1.0, abs=2e-3)


@pytest.mark.parametrize("scheme, slack", [(lsv.QE, 2e-4), (lsv.EULER, 1e-3)])
def test_unit_leverage_with_full_mixing_is_heston(scheme, slack):
    # QE is unbiased here; full-truncation Euler carries a few bp of discretization bias when
    # the Feller condition fails badly (2 kappa theta = 0.12 < xi^2 = 0.36). With a calibrated
    # leverage that bias is absorbed on the vanillas (next test), not on path-dependent payoffs.
    m, spec = model(), vanillas()
    n = len(lsv.time_grid(spec.times())) - 1
    r = lsv.price(m, HESTON, 1.0, spec, np.ones((n, lsv.NODES)), paths=100_000, scheme=scheme)
    for t, k, row, err in zip(TIMES, MONEYNESS, r.vanilla, r.vanilla_error, strict=True):
        exact = HESTON.prices(1.0, k, t)
        assert np.all(np.abs(np.asarray(row) - exact) < 4 * np.asarray(err) + slack)


@pytest.mark.parametrize("mix", [0.0, 0.5, 1.0])
def test_particle_calibration_reprices_the_surface(mix):
    m, spec = model(), vanillas()
    lev = lsv.calibrate(m, HESTON, mix, spec, paths=50_000)
    r = lsv.price(m, HESTON, mix, spec, lev, paths=100_000)
    for t, k, row in zip(TIMES, MONEYNESS, r.vanilla, strict=True):
        f = m.forward(t)
        target = m.call(k * f, t) / (m.discount(t) * f)
        assert np.max(np.abs(np.asarray(row) - target)) < 1e-3  # 10 bp of the forward


def test_local_vol_barriers_agree_with_the_pde():
    m = model()
    spec = lsv.Spec(dip=(1.0, 0.85, 0.5), uoc=(1.0, 1.15, 0.25), dnt=(0.9, 1.1, 0.25),
                    forward_start=None, autocall=None)  # fmt: skip
    lev = lsv.calibrate(m, HESTON, 0.0, spec, paths=20_000)
    r = lsv.price(m, HESTON, 0.0, spec, lev, paths=100_000)
    market = pde.Market.from_model(m)
    checks = (
        (r.dip, r.dip_error, pde.down_and_in(market, "put", 100.0, 85.0, 0.5) / 100.0),
        (r.uoc, r.uoc_error, pde.up_and_out(market, "call", 100.0, 115.0, 0.25) / 100.0),
        (r.dnt, r.dnt_error, pde.double_no_touch(market, 90.0, 110.0, 0.25)),  # pays 1
    )
    for mc, err, grid in checks:
        assert mc == pytest.approx(grid, abs=4 * err + 5e-4)


def test_leverage_must_match_the_time_grid():
    with pytest.raises(ValueError):
        lsv.price(model(), HESTON, 1.0, vanillas(), np.ones((3, lsv.NODES)), paths=1_000)


def test_leverage_stays_bounded_when_feller_fails():
    # Truncated variances pile up at zero; without the floor on E[V | X] the leverage reached
    # 2e4 at the grid edge on two 2017 snapshots.
    m, spec, h = model(), vanillas(), Heston(0.02, 1.0, 0.04, 1.2, -0.8)
    lev = lsv.calibrate(m, h, 1.0, spec, paths=20_000)
    t = lsv.time_grid(spec.times())[:-1]
    mean_v = h.theta + (h.v0 - h.theta) * np.exp(-h.kappa * t)
    top = np.max([m.local_vol(np.linspace(-1.5, 1.5, 301), max(u, 1e-4)).max() for u in t])
    assert lev.max() <= 1.2 * top / np.sqrt(0.01 * mean_v.min())
