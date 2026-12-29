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


# ------------------------------------------------------------------ task 2: estimators


def black(t, vol=0.2, k=1.0, x0=0.0):
    m = flat()
    f, d = float(m.forward(t) / m.spot) * np.exp(x0), float(m.discount(t))
    d1 = (np.log(f / k) + 0.5 * vol * vol * t) / (vol * np.sqrt(t))
    delta = d * f * norm.cdf(d1)  # dV/dx0 = S dC/dS in fractions of S0
    vega = d * f * norm.pdf(d1) * np.sqrt(t) * vol  # dV/dlambda, sigma -> lambda sigma
    gamma = d * f * norm.pdf(d1) / (vol * np.sqrt(t))  # S^2 d2C/dS2 / S0
    return delta, vega, gamma + delta  # dxx = S^2 Gamma + S Delta


def test_estimators_on_black_scholes():
    m, c = flat(), gk.Contract("call", 0.5)
    lev = gk.leverage_for(m, HESTON, 0.0, c, paths=2)
    e = gk.estimators(m, HESTON, 0.0, c, lev, paths=100_000)
    delta, vega, dxx = black(0.5)
    for key, exact, slack in (("delta_pw", delta, 2e-3), ("vega_pw", vega, 2e-3),
                              ("delta_lr", delta, 0.0), ("vega_lr", vega, 0.0),
                              ("dxx_lr", dxx, 0.0)):  # fmt: skip
        mean, err = e[key]
        assert mean == pytest.approx(exact, abs=4 * err + slack), key
    assert e["delta_lr"][1] > 10 * e["delta_pw"][1]  # the first-step score is costly
    gamma, err = gk.pathwise_gamma(m, HESTON, 0.0, c, lev, paths=100_000)
    assert gamma == pytest.approx(dxx, abs=4 * err + 0.02 * dxx)


@pytest.mark.parametrize("name", list(SHORT))
def test_pathwise_equals_bump_and_revalue(name):
    m, c = model(), SHORT[name]
    lev = gk.leverage_for(m, HESTON, 1.0, c, paths=20_000)
    e = gk.estimators(m, HESTON, 1.0, c, lev, paths=20_000)
    b = gk.bump(m, HESTON, 1.0, c, lev, paths=20_000, step_x=1e-4, step_lam=1e-4)
    suffix = "_principal" if name == "ac" else ""
    for key, greek in (("delta_pw", "delta"), ("vega_pw", "vega")):
        mean, err = e[key + suffix]
        assert b[greek] == pytest.approx(mean, abs=0.2 * err + 1e-4), key


def regular():
    return model(gamma=0.0, eta=0.3)  # SSVI skew flat in maturity: local vol regular at t = 0


@pytest.mark.parametrize("name", ["call", "dip", "uoc", "dnt"])
def test_monte_carlo_greeks_match_the_pde_on_a_regular_surface(name):
    m, c = regular(), SHORT[name]
    ref = gk.pde_reference(m, c)
    lev = gk.leverage_for(m, HESTON, 0.0, c, paths=2)
    e = gk.estimators(m, HESTON, 0.0, c, lev, paths=100_000)
    for key, greek in (("delta_pw", "delta"), ("vega_pw", "vega")):
        mean, err = e[key]
        assert mean == pytest.approx(ref[greek], abs=4 * err + 0.02 * abs(ref[greek])), key


def test_vibrato_agrees_with_the_closed_form_autocall():
    m, c = model(), SHORT["ac"]
    lev = gk.leverage_for(m, HESTON, 0.5, c, paths=20_000)
    e = gk.estimators(m, HESTON, 0.5, c, lev, paths=40_000)
    for leg in ("principal", "coupons"):
        for greek in ("delta", "vega"):
            pw, vib = e[f"{greek}_pw_{leg}"], e[f"{greek}_vibrato_{leg}"]
            assert vib[0] == pytest.approx(pw[0], abs=4 * np.hypot(pw[1], vib[1]))
            assert vib[1] >= 0.9 * pw[1]  # the closed form is the lower-variance estimator


def _leverage(name, mix):
    m, c = model(), SHORT[name]
    return m, c, gk.leverage_for(m, HESTON, mix, c, paths=20_000)


@pytest.mark.parametrize("mix", [0.0, 1.0])
@pytest.mark.parametrize("name", list(SHORT))
def test_adjoint_equals_forward_mode_and_is_homogeneous(name, mix):
    m, c, lev = _leverage(name, mix)
    e = gk.estimators(m, HESTON, mix, c, lev, paths=2000)
    a = gk.adjoint(m, HESTON, mix, c, lev, paths=2000)
    suffix = "_principal" if name == "ac" else ""
    assert a["value"][0] == pytest.approx(e["value" + suffix][0], abs=1e-13)
    assert a["x0"][0] == pytest.approx(e["delta_pw" + suffix][0], abs=1e-12)
    assert a["lam"][0] == pytest.approx(e["vega_pw" + suffix][0], abs=1e-12)
    # l = lam * L(x): the leverage gradient summed against L is the lam derivative.
    assert (a["leverage"] * lev).sum() == pytest.approx(a["lam"][0], abs=1e-12)


@pytest.mark.parametrize("name", ["call", "dnt", "ac"])
def test_adjoint_matches_bumps_on_heston_inputs_and_single_nodes(name):
    m, c, lev = _leverage(name, 1.0)
    paths = 2000
    a = gk.adjoint(m, HESTON, 1.0, c, lev, paths=paths)

    def v(h=HESTON, leverage=lev):
        return gk.price(m, h, 1.0, c, leverage, paths=paths).value[0]

    # Small steps: the full-truncation kinks make larger bumps differ (checked down to 1e-10).
    step = 1e-8
    for k in ("v0", "kappa", "theta", "xi", "rho"):
        x = getattr(HESTON, k)
        fd = (v(replace(HESTON, **{k: x + step})) - v(replace(HESTON, **{k: x - step}))) / (
            2 * step
        )
        assert a[k][0] == pytest.approx(fd, rel=1e-4, abs=1e-6), k
    g = a["leverage"]
    for i, j in zip(*np.unravel_index(np.argsort(-abs(g), axis=None)[:3], g.shape), strict=True):
        up, down = lev.copy(), lev.copy()
        up[i, j] += 1e-6
        down[i, j] -= 1e-6
        assert g[i, j] == pytest.approx((v(leverage=up) - v(leverage=down)) / 2e-6, rel=1e-4)


def test_adjoint_of_weighted_autocall_legs():
    m, c, lev = _leverage("ac", 0.5)
    e = gk.estimators(m, HESTON, 0.5, c, lev, paths=2000)
    a = gk.adjoint(m, HESTON, 0.5, c, lev, paths=2000, w_principal=0.3, w_coupons=2.0)
    for out, key in (("value", "value"), ("x0", "delta_pw"), ("lam", "vega_pw")):
        expected = 0.3 * e[f"{key}_principal"][0] + 2.0 * e[f"{key}_coupons"][0]
        assert a[out][0] == pytest.approx(expected, abs=1e-12)


def _moves(m):
    """SSVI moves e -> surface, keyed like ssvi_greeks (vega_parallel: all ATM vols + e)."""
    k = len(m.tenors)
    out = {f"theta_{i}": (lambda e, i=i: replace(m, theta_nodes=m.theta_nodes + e * np.eye(k)[i]))
           for i in range(k)}  # fmt: skip
    for name in ("rho", "eta", "gamma"):
        out[name] = lambda e, name=name: replace(m, **{name: getattr(m, name) + e})
    vol = np.sqrt(m.theta_nodes / m.tenors)
    out["vega_parallel"] = lambda e: replace(m, theta_nodes=(vol + e) ** 2 * m.tenors)
    return out


def test_local_vol_jacobian_matches_finite_differences():
    m, c = model(), SHORT["call"]
    g = gk.setup(m, c, gk.leverage_for(m, HESTON, 0.0, c, paths=2))[0]
    mids, y = gk.grid_nodes(g)
    sigma, jac = gk.local_vol_jacobian(m, g)

    def grid(mm):
        return np.array([mm.local_vol(x, t) for x, t in zip(y, mids, strict=True)])

    assert np.array_equal(sigma, grid(m))
    for name, move in _moves(m).items():
        if name == "vega_parallel":
            continue
        fd = (grid(move(1e-6)) - grid(move(-1e-6))) / 2e-6
        assert np.abs(fd - jac[name]).max() <= 1e-6 * (1 + np.abs(jac[name]).max()), name


@pytest.mark.parametrize("mix", [0.0, 1.0])
@pytest.mark.parametrize("name", ["call", "dnt", "ac"])
def test_ssvi_greeks_match_bumps_of_the_surface(name, mix):
    m, c, lev = _leverage(name, mix)
    r = gk.ssvi_greeks(m, HESTON, mix, c, lev, paths=2000)

    def v(moved):
        return gk.price(m, HESTON, mix, c, gk.moved_leverage(m, moved, c, lev), paths=2000).value[0]

    # Small step: with theta_0 near the singular short end, steps of 1e-6 still differ by 0.2%.
    for key, move in _moves(m).items():
        fd = (v(move(1e-8)) - v(move(-1e-8))) / 2e-8
        assert r[key][0] == pytest.approx(fd, rel=1e-3, abs=1e-6), key
    buckets = sum(r[f"vega_{i}"][0] for i in range(len(m.tenors)))
    assert buckets == pytest.approx(r["vega_parallel"][0], abs=1e-12)


def test_vega_on_a_flat_surface_is_black_scholes():
    m, t, vol = flat(), 0.5, 0.2
    c = gk.Contract("call", t, strike=1.0)
    r = gk.ssvi_greeks(
        m, HESTON, 0.0, c, gk.leverage_for(m, HESTON, 0.0, c, paths=2), paths=100_000
    )
    f, d = float(m.forward(t) / m.spot), float(m.discount(t))
    d1 = (np.log(f) + 0.5 * vol * vol * t) / (vol * np.sqrt(t))
    exact = d * f * norm.pdf(d1) * np.sqrt(t)
    mean, err = r["vega_parallel"]
    assert mean == pytest.approx(exact, abs=4 * err + 2e-3 * exact)
    assert r["lam"][0] == pytest.approx(vol * mean, rel=1e-3)  # flat: lam scales the one vol


@pytest.mark.parametrize("name", ["call", "dnt"])
def test_parallel_vega_matches_the_pde_on_a_regular_surface(name):
    m, c = regular(), SHORT[name]
    r = gk.ssvi_greeks(
        m, HESTON, 0.0, c, gk.leverage_for(m, HESTON, 0.0, c, paths=2), paths=100_000
    )
    move = _moves(m)["vega_parallel"]
    ref = (gk.pde_value(move(2e-3), c) - gk.pde_value(move(-2e-3), c)) / 4e-3
    mean, err = r["vega_parallel"]
    assert mean == pytest.approx(ref, abs=4 * err + 0.02 * abs(ref))


def test_estimator_parts_run_alone_with_the_same_values():
    m, c, lev = _leverage("ac", 0.5)
    full = gk.estimators(m, HESTON, 0.5, c, lev, paths=2000)
    groups = {1: ("value", "delta_pw", "vega_pw"), 2: ("value_raw", "delta_lr", "dxx_lr", "vega_lr"),
              4: ("delta_vibrato", "vega_vibrato")}  # fmt: skip
    for parts, keys in groups.items():
        alone = gk.estimators(m, HESTON, 0.5, c, lev, paths=2000, parts=parts)
        for name, value in alone.items():
            if name.rsplit("_", 1)[0] in keys:
                assert value[0] == full[name][0], name
            else:
                assert value[0] == 0.0, name
