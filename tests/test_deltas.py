from datetime import date
from math import isnan, sqrt

import numpy as np
import pytest

from options_lab import deltas
from options_lab.hedging import black_delta, heston_deltas
from options_lab.heston import Heston
from options_lab.heston_fit import Chain, fit
from options_lab.svi import Smile

DAY = date(2017, 3, 1)
KEY = np.datetime64(DAY, "D")


def flat(vol, t):
    """SVI with total variance vol^2 t, nearly flat in k."""
    return Smile(vol * vol * t - 1e-8 * 0.1, 1e-8, 0.0, 0.0, 0.1)


def day_rows(*pairs):
    return [(d / 365, KEY + np.timedelta64(d, "D"), flat(v, d / 365)) for d, v in pairs]


def test_atm_vol_interpolates_total_variance_to_30_days():
    rows = day_rows((20, 0.10), (40, 0.20))
    w = 0.01 * 20 / 365 + (0.04 * 40 / 365 - 0.01 * 20 / 365) * 0.5
    assert deltas.atm_vol(rows) == pytest.approx(sqrt(w * 365 / 30), rel=1e-6)
    assert deltas.atm_vol(day_rows((40, 0.2), (60, 0.3))) == pytest.approx(0.2, rel=1e-6)


def test_strike_vol_sources():
    rows = day_rows((20, 0.10), (40, 0.20))
    assert deltas.strike_vol(rows, KEY + np.timedelta64(20, "D"), 20 / 365, 0.0) == (
        pytest.approx(0.1),
        "fitted",
    )
    vol, source = deltas.strike_vol(rows, KEY + np.timedelta64(30, "D"), 30 / 365, 0.0)
    assert source == "interpolated" and 0.1 < vol < 0.2
    vol, source = deltas.strike_vol(rows, KEY + np.timedelta64(10, "D"), 10 / 365, 0.0)
    assert source == "flat" and vol == pytest.approx(0.1, rel=1e-6)


def test_validate_uses_bound_fits_and_keeps_last_valid_otherwise():
    base = dict(
        v0=0.04,
        kappa=2.0,
        theta=0.04,
        xi=0.5,
        rho=-0.7,
        rmse_bps=1.0,
        near_bound=False,
        integration_ok=True,
        error=None,
    )
    records = [
        {**base, "quote_date": 1},
        {**base, "quote_date": 2, "near_bound": True, "v0": 0.09},
        {**base, "quote_date": 3, "error": "boom"},
        {**base, "quote_date": 4, "rmse_bps": 9.0},
        {**base, "quote_date": 5, "integration_ok": False},
    ]
    used = deltas.validate(records, limit=5.0)
    assert [used[i][1] for i in range(1, 6)] == [
        "ok",
        "bound",
        "failed",
        "high_error",
        "integration",
    ]
    assert used[1][0].v0 == 0.04
    assert all(used[i][0].v0 == 0.09 for i in range(2, 6))  # a fit at a bound is used
    assert deltas.validate([{**base, "quote_date": 1, "error": "x"}])[1] == (None, "failed")


def test_vector_heston_deltas_match_scalar_calls():
    model = Heston(0.04, 2.0, 0.04, 0.6, -0.7)
    strikes = np.array([95.0, 100.0, 103.0])
    m3, m4 = heston_deltas(model, "put", 100.0, strikes, 0.08, 0.999)
    for i, k in enumerate(strikes):
        assert (m3[i], m4[i]) == pytest.approx(heston_deltas(model, "put", 100.0, k, 0.08, 0.999))


def test_compute_black_and_heston_columns():
    smiles = {KEY: day_rows((20, 0.2), (40, 0.2))}
    model = Heston(0.04, 2.0, 0.04, 0.5, -0.7)
    contracts = [
        (DAY, date(2017, 3, 31), 100.0, "call", 100.0, 0.999, 0.01),
        (DAY, date(2017, 3, 31), 95.0, "put", 100.0, 0.999, 0.01),
        (date(2017, 3, 2), date(2017, 3, 31), 95.0, "put", 100.0, 0.999, 0.01),
    ]
    rows = deltas.compute(contracts, smiles, {DAY: (model, "ok")})
    by_side = {(r[0], r[3]): r for r in rows}
    call = by_side[(DAY, "call")]
    t = 30 / 365
    assert call[10] == "interpolated" and call[15] == "ok"
    assert call[11] == pytest.approx(black_delta("call", 100.0, 100.0, t, 0.999, 0.2), rel=1e-5)
    assert call[12] == pytest.approx(call[11], rel=1e-5)
    m3, m4 = heston_deltas(model, "call", 100.0, 100.0, t, 0.999)
    assert (call[13], call[14]) == pytest.approx((m3, m4))
    put = by_side[(DAY, "put")]
    assert put[11] == pytest.approx(black_delta("put", 100.0, 95.0, t, 0.999, 0.2), rel=1e-5)
    missing = by_side[(date(2017, 3, 2), "put")]
    assert missing[10] == missing[15] == "no_chain" and isnan(missing[13])


def test_warm_start_outside_bounds_is_clipped():
    target = Heston(0.035, 2.4, 0.055, 0.4, -0.5)
    strikes = np.linspace(0.94, 1.06, 9)
    chains = [
        Chain(t, strikes, target.prices(1, strikes, t), np.full(9, 0.1)) for t in (0.05, 0.15, 0.25)
    ]
    report = fit(chains, [[0.035, 50.0, 0.055, 0.4, -0.5]])
    assert report["parameters"]["kappa"] == pytest.approx(2.4, rel=1e-3)


def test_refuses_test_years():
    for years in ([2024], [2018, 2019], [2019, 2020]):
        with pytest.raises(ValueError, match="Development"):
            deltas.load_smiles(years)


def test_black_greeks_match_finite_differences():
    side, f, k, t, d, vol = "put", 100.0, 95.0, 0.08, 0.999, 0.22
    value, gamma, vega = deltas.black_greeks(side, f, k, t, d, vol)
    h = 1e-3
    up = deltas.black_greeks(side, f + h, k, t, d, vol)[0]
    down = deltas.black_greeks(side, f - h, k, t, d, vol)[0]
    assert (up - down) / (2 * h) == pytest.approx(black_delta(side, f, k, t, d, vol), rel=1e-6)
    assert (up - 2 * value + down) / h**2 == pytest.approx(gamma, rel=1e-4)
    vu = deltas.black_greeks(side, f, k, t, d, vol + 1e-5)[0]
    vd = deltas.black_greeks(side, f, k, t, d, vol - 1e-5)[0]
    assert (vu - vd) / 2e-5 == pytest.approx(vega, rel=1e-6)
