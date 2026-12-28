from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import norm

gk = pytest.importorskip("options_lab.greeks", exc_type=ImportError)

from options_lab import lsv  # noqa: E402
from options_lab.heston import Heston  # noqa: E402
from options_lab.localvol import SSVIModel  # noqa: E402

TENORS = np.array([30, 90, 180, 365]) / 365
HESTON = Heston(0.03, 1.5, 0.04, 0.6, -0.7)
SHORT = {
    "call": gk.Contract("call", 0.5),
    "dip": gk.Contract("dip", 0.5, strike=1.0, low=0.85),
    "uoc": gk.Contract("uoc", 0.25, strike=1.0, high=1.1),
    "dnt": gk.Contract("dnt", 0.25, low=0.9, high=1.1),
    "fs": gk.Contract("fs", 0.5, start=0.25),
    "ac": gk.Contract("ac", 0.5, dates=(0.25, 0.5), call=1.0, capital=0.8),
}


def model(**kw):
    base = SSVIModel(TENORS, np.array([0.003, 0.009, 0.018, 0.036]), -0.7, 1.0, 0.4, spot=100.0,
                     expiry_t=TENORS, forwards=100 * np.exp(0.01 * TENORS),
                     discounts=np.exp(-0.03 * TENORS))  # fmt: skip
    return replace(base, **kw)


def flat():
    return model(theta_nodes=0.04 * TENORS, rho=0.0, eta=1e-9)


@pytest.mark.parametrize("mix", [0.0, 1.0])
@pytest.mark.parametrize("name", list(SHORT))
def test_smooth_and_raw_estimators_agree(name, mix):
    m, c = model(), SHORT[name]
    lev = gk.leverage_for(m, HESTON, mix, c, paths=20_000)
    smooth = gk.price(m, HESTON, mix, c, lev, paths=40_000, smooth=True)
    raw = gk.price(m, HESTON, mix, c, lev, paths=40_000, smooth=False)
    for a, b, ea, eb in zip(smooth.value, raw.value, smooth.error, raw.error, strict=True):
        assert a == pytest.approx(b, abs=4 * np.hypot(ea, eb) + 1e-6)


def test_kernel_matches_the_step8_engine_under_local_vol():
    m = model()
    spec = lsv.Spec(dip=(1.0, 0.85, 0.5), uoc=(1.0, 1.1, 0.25), dnt=(0.9, 1.1, 0.25),
                    forward_start=(0.25, 0.5), autocall=((0.25, 0.5), 1.0, 0.8))  # fmt: skip
    step8 = lsv.price(m, HESTON, 0.0, spec, lsv.calibrate(m, HESTON, 0.0, spec, paths=2),
                      paths=100_000)  # fmt: skip
    expected = {"dip": (step8.dip, step8.dip_error), "uoc": (step8.uoc, step8.uoc_error),
                "dnt": (step8.dnt, step8.dnt_error), "fs": (step8.fs, step8.fs_error),
                "ac": (step8.ac_principal, step8.ac_principal_error)}  # fmt: skip
    for name, (value, error) in expected.items():
        c = SHORT[name]
        r = gk.price(m, HESTON, 0.0, c, gk.leverage_for(m, HESTON, 0.0, c, paths=2),
                     paths=100_000)  # fmt: skip
        assert r.value[0] == pytest.approx(value, abs=4 * np.hypot(error, r.error[0]) + 1e-6)


def test_call_and_one_date_autocall_match_black_scholes():
    m, t, vol = flat(), 0.5, 0.2
    f, d = float(m.forward(t) / m.spot), float(m.discount(t))

    def d1(k):
        return (np.log(f / k) + 0.5 * vol * vol * t) / (vol * np.sqrt(t))

    call = gk.Contract("call", t, strike=1.0)
    r = gk.price(m, HESTON, 0.0, call, gk.leverage_for(m, HESTON, 0.0, call, paths=2),
                 paths=100_000)  # fmt: skip
    exact = d * (f * norm.cdf(d1(1.0)) - norm.cdf(d1(1.0) - vol * np.sqrt(t)))
    assert r.value[0] == pytest.approx(exact, abs=4 * r.error[0] + 2e-4)
    ac = gk.Contract("ac", t, dates=(t,), call=1.05, capital=0.8)
    lev = gk.leverage_for(m, HESTON, 0.0, ac, paths=2)
    principal = d * (norm.cdf(d1(0.8) - vol * np.sqrt(t)) + f * norm.cdf(-d1(0.8)))
    coupons = d * norm.cdf(d1(1.05) - vol * np.sqrt(t))
    for smooth in (True, False):
        r = gk.price(m, HESTON, 0.0, ac, lev, paths=100_000, smooth=smooth)
        assert r.value[0] == pytest.approx(principal, abs=4 * r.error[0] + 2e-4)
        assert r.value[1] == pytest.approx(coupons, abs=4 * r.error[1] + 2e-4)


@pytest.mark.parametrize("name", ["dnt", "dip", "ac"])
def test_smooth_estimator_has_a_stable_small_bump_delta(name):
    # With common random numbers the raw estimator's difference quotient degenerates as the
    # bump shrinks (indicators flip on few paths); the smooth one converges to a derivative.
    m, c = model(), SHORT[name]
    lev = gk.leverage_for(m, HESTON, 0.5, c, paths=20_000)

    def delta(eps):
        up = gk.price(m, HESTON, 0.5, c, lev, paths=20_000, x0=np.log1p(eps)).value[0]
        down = gk.price(m, HESTON, 0.5, c, lev, paths=20_000, x0=np.log1p(-eps)).value[0]
        return (up - down) / (2 * eps)

    assert delta(1e-5) == pytest.approx(delta(1e-4), rel=0.03)


def test_contracts_are_checked():
    m = model()
    c = gk.Contract("ac", 0.5, dates=(0.25, 0.5), call=0.7, capital=0.8)
    with pytest.raises(ValueError):
        gk.price(m, HESTON, 0.0, c, gk.leverage_for(m, HESTON, 0.0, c, paths=2), paths=100)
    with pytest.raises(ValueError):
        gk.price(m, HESTON, 0.0, SHORT["dnt"], np.ones((2, lsv.NODES)), paths=100)
