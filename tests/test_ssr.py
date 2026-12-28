from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from options_lab import ssr
from options_lab.heston import Heston
from options_lab.localvol import SSVIModel

TENORS = np.array([30, 90, 180, 365]) / 365


def model(**kw):
    base = SSVIModel(TENORS, np.array([0.003, 0.009, 0.018, 0.036]), -0.7, 1.0, 0.4, spot=100.0,
                     expiry_t=TENORS, forwards=100 * np.exp(0.01 * TENORS),
                     discounts=np.exp(-0.03 * TENORS))  # fmt: skip
    return replace(base, **kw)


def quotes(day, spot, atm, skew, days=(20, 41)):
    rows = []
    for d in days:
        f = spot * np.exp(0.01 * d / 365)
        for k in np.linspace(0.95, 1.05, 41) * f:
            y = np.log(k / f)
            for side in ("put", "call"):
                rows.append({"quote_date": day, "spot": spot, "strike": k, "calendar_days": d,
                             "forward_price": f, "side": side,
                             "iv": atm + skew * y + 0.5 * y * y})  # fmt: skip
    return pd.DataFrame(rows)


def test_slice_fit_recovers_level_and_slope():
    y = np.linspace(-0.05, 0.05, 21)
    assert ssr.slice_fit(y, 0.2 - 1.1 * y + 3 * y * y, ssr.TENOR) == pytest.approx((0.2, -1.1))
    assert ssr.slice_fit(y[y < 0], 0.2 - y[y < 0], ssr.TENOR) is None  # one side only


def test_daily_points_interpolate_to_thirty_days():
    pts = ssr.daily_points(quotes(pd.Timestamp("2017-01-03"), 2000.0, 0.15, -0.9))
    assert len(pts) == 1
    assert pts["atm"][0] == pytest.approx(0.15, abs=1e-4)
    assert pts["skew"][0] == pytest.approx(-0.9, abs=1e-3)


def test_estimator_recovers_a_known_ssr():
    rng = np.random.default_rng(0)
    n, true = 500, 1.4
    r, skew = 0.01 * rng.standard_normal(n), -1.0 + 0.1 * rng.standard_normal(n)
    pr = pd.DataFrame({"r": r, "skew_prev": skew,
                       "dsigma": true * skew * r + 0.001 * rng.standard_normal(n)})  # fmt: skip
    out = ssr.realised(pr)
    assert out["ssr"] == pytest.approx(true, abs=0.05)
    assert out["ci95"][0] < true < out["ci95"][1]


def test_pairs_drop_long_gaps():
    pts = pd.DataFrame({"date": pd.to_datetime(["2017-01-03", "2017-01-04", "2017-01-20"]),
                        "spot": [100.0, 101.0, 102.0], "atm": [0.1, 0.11, 0.12],
                        "skew": [-1.0, -1.0, -1.0]})  # fmt: skip
    pr = ssr.pairs(pts)
    assert len(pr) == 1 and pr.r[0] == pytest.approx(np.log(1.01))


def test_heston_without_correlation_has_zero_ssr():
    out = ssr.heston_ssr(Heston(0.04, 2.0, 0.04, 0.5, 0.0), 0.01)
    assert out["beta"] == 0.0


def test_flat_local_vol_has_zero_beta():
    flat = model(theta_nodes=0.04 * TENORS, rho=0.0, eta=1e-9)
    assert ssr.lv_beta(flat) == pytest.approx(0.0, abs=2e-3)


@pytest.mark.parametrize("gamma", [0.1, 0.4])
def test_local_vol_ssr_matches_the_power_law_heuristic(gamma):
    # Short maturity: beta ~ the time average of the local skew, (2 - g) c t^-g, over [0, T],
    # and the implied skew is c T^-g, so SSR ~ (2 - g) / (1 - g): 2 only for a flat skew term
    # structure (g = 0), 2.67 for g = 0.4.
    m = model(gamma=gamma)
    _, skew = ssr.ssvi_skew(m)
    assert ssr.lv_beta(m, move=0.0025) / skew == pytest.approx((2 - gamma) / (1 - gamma), rel=0.08)


def test_monte_carlo_local_vol_agrees_with_the_pde():
    pytest.importorskip("options_lab._lsv")
    m = model()
    mc = ssr.lsv_beta(m, Heston(0.03, 1.5, 0.04, 0.6, -0.7), 0.0, paths=100_000,
                      cal_paths=20_000, max_step=1 / (365 * 8))  # fmt: skip
    assert mc["beta"] == mc["beta_spot_only"]  # mix 0: the variance does not move
    assert mc["beta"] == pytest.approx(ssr.lv_beta(m), rel=0.05)
