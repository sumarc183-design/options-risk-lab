from math import exp, sqrt

import numpy as np
import pytest

from options_lab.black_scholes import European
from options_lab.hedging import black_delta, hedge, heston_deltas
from options_lab.heston import Heston

DAY = 1 / 365


def black_price(side, f, k, t, discount, vol):
    return European(side, f, k, t, 0.0, 0.0).price(vol) * discount


@pytest.mark.parametrize("side", ["call", "put"])
@pytest.mark.parametrize("strike", [90.0, 100.0, 110.0])
def test_black_delta_matches_spot_delta_when_forward_equals_spot(side, strike):
    t, r, vol = 0.1, 0.03, 0.22
    option = European(side, 100.0, strike, t, r, r)
    assert black_delta(side, 100.0, strike, t, exp(-r * t), vol) == pytest.approx(
        option.value(vol).delta, abs=1e-12
    )


@pytest.mark.parametrize("strike", [95.0, 100.0, 103.0])
def test_heston_deltas_reduce_to_black_without_vol_of_vol(strike):
    model = Heston(0.04, 1.5, 0.04, 0.0, -0.7)
    delta, mv = heston_deltas(model, "call", 100.0, strike, 0.08, 0.998)
    assert delta == pytest.approx(black_delta("call", 100.0, strike, 0.08, 0.998, 0.2), abs=1e-7)
    assert mv == delta


def test_heston_call_put_deltas_respect_parity():
    model = Heston(0.03, 1.2, 0.06, 0.65, -0.8)
    call = heston_deltas(model, "call", 100.0, 98.0, 0.08, 0.997)
    put = heston_deltas(model, "put", 100.0, 98.0, 0.08, 0.997)
    assert call[0] - put[0] == pytest.approx(0.997, abs=1e-6)
    assert call[1] - put[1] == pytest.approx(0.997, abs=1e-6)
    assert call[1] < call[0]  # negative correlation lowers the hedge ratio


def test_unhedged_pnl_is_premium_carry_minus_buyback():
    times = np.arange(5) * DAY
    out = hedge(
        times=times,
        forwards=[100, 101, 99, 98, 102],
        rates=0.0,
        deltas=np.zeros(5),
        entry=3.0,
        exit=2.2,
    )
    assert out.pnl == pytest.approx(0.8, abs=1e-15)
    out = hedge(
        times=times, forwards=[100] * 5, rates=0.05, deltas=np.zeros(5), entry=3.0, exit=2.2
    )
    assert out.pnl == pytest.approx(3.0 * exp(0.05 * 4 * DAY) - 2.2, abs=1e-12)
    assert out.carry == pytest.approx(out.pnl - out.option, abs=1e-12)


def test_costs_follow_traded_forward_notional():
    out = hedge(
        times=np.arange(4) * DAY,
        forwards=[100, 102, 101, 103],
        rates=0.0,
        deltas=[0.5, 0.6, 0.4, 0.9],
        entry=0.0,
        exit=0.0,
        hedge_bp=2.0,
    )
    traded = 0.5 * 100 + 0.1 * 102 + 0.2 * 101 + 0.4 * 103
    assert out.turnover == pytest.approx(0.5 + 0.1 + 0.2 + 0.4)
    assert out.cost == pytest.approx(2e-4 * traded)
    assert out.hedge == pytest.approx(0.5 * 2 + 0.6 * -1 + 0.4 * 2)
    assert out.pnl == pytest.approx(out.hedge - out.cost)


def test_skipped_session_matches_a_held_hedge():
    times = np.array([0, 1, 2, 4]) * DAY
    kept = hedge(
        times=times,
        forwards=[100, 101, 100.5, 102],
        rates=0.0,
        deltas=[0.4, 0.5, 0.5, 0.3],
        entry=2.0,
        exit=1.1,
        hedge_bp=1.0,
    )
    skipped = hedge(
        times=times[[0, 1, 3]],
        forwards=[100, 101, 102],
        rates=0.0,
        deltas=[0.4, 0.5, 0.3],
        entry=2.0,
        exit=1.1,
        hedge_bp=1.0,
    )
    assert skipped.pnl == pytest.approx(kept.pnl, abs=1e-12)


def test_daily_series_sums_to_total():
    out = hedge(
        times=np.arange(4) * DAY,
        forwards=[100, 99, 101, 100],
        rates=0.01,
        deltas=[0.5, 0.4, 0.6, 0.5],
        entry=1.95,
        exit=2.05,
        marks=[2.0, 2.4, 1.6, 2.0],
        hedge_bp=1.0,
    )
    assert out.daily.shape == (4,)
    assert out.daily[0] == pytest.approx(-0.05)
    assert out.daily.sum() == pytest.approx(out.pnl, abs=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [{"every": 0}, {"hedge_bp": -1.0}, {"forwards": [100, -1, 100]}, {"times": [0, 0, DAY]}],
)
def test_invalid_inputs(kwargs):
    base = dict(
        times=[0, DAY, 2 * DAY],
        forwards=[100, 100, 100],
        rates=0.0,
        deltas=[0, 0, 0],
        entry=1.0,
        exit=1.0,
    )
    with pytest.raises(ValueError):
        hedge(**(base | kwargs))


def run_black_world(every, paths=2000, seed=7):
    rng = np.random.default_rng(seed)
    vol, r, k, days = 0.2, 0.02, 100.0, 23
    life = 30 * DAY
    times = np.arange(days + 1) * DAY
    shocks = rng.standard_normal((paths, days))
    errors = []
    for z in shocks:
        f = 100.0 * np.exp(np.cumsum(np.r_[0.0, vol * sqrt(DAY) * z - vol**2 * DAY / 2]))
        tau = life - times
        disc = np.exp(-r * tau)
        prices = [black_price("call", f[i], k, tau[i], disc[i], vol) for i in range(days + 1)]
        deltas = [black_delta("call", f[i], k, tau[i], disc[i], vol) for i in range(days + 1)]
        out = hedge(
            times=times,
            forwards=f,
            rates=r,
            deltas=deltas,
            entry=prices[0],
            exit=prices[-1],
            every=every,
        )
        errors.append(out.pnl)
    return np.asarray(errors), prices[0]


def test_black_world_replication_error_is_small_and_shrinks_with_frequency():
    daily, premium = run_black_world(1)
    weekly, _ = run_black_world(5)
    rmse_daily = sqrt(np.mean(daily**2))
    rmse_weekly = sqrt(np.mean(weekly**2))
    assert abs(daily.mean()) < 4 * daily.std() / sqrt(daily.size)
    assert rmse_daily < 0.15 * premium
    assert rmse_weekly > 1.6 * rmse_daily


def simulate_heston(model, f0, days, paths, seed, substeps=24):
    """Full-truncation Euler on (log F, v), sampled once per day."""
    rng = np.random.default_rng(seed)
    dt = DAY / substeps
    logf = np.full(paths, np.log(f0))
    v = np.full(paths, model.v0)
    out_f, out_v = [np.exp(logf)], [v.copy()]
    for _ in range(days):
        for _ in range(substeps):
            z1 = rng.standard_normal(paths)
            z2 = model.rho * z1 + sqrt(1 - model.rho**2) * rng.standard_normal(paths)
            vp = np.maximum(v, 0.0)
            logf += -vp * dt / 2 + np.sqrt(vp * dt) * z1
            v = v + model.kappa * (model.theta - vp) * dt + model.xi * np.sqrt(vp * dt) * z2
        out_f.append(np.exp(logf))
        out_v.append(np.maximum(v, 1e-8))
    return np.array(out_f).T, np.array(out_v).T


def test_heston_world_minimum_variance_delta_beats_fixed_variance_delta():
    model = Heston(0.04, 2.0, 0.04, 0.6, -0.75)
    days, paths, k = 23, 120, 100.0
    life = 30 * DAY
    times = np.arange(days + 1) * DAY
    fwd, var = simulate_heston(model, 100.0, days, paths, seed=11)
    errors = {"m3": [], "m4": []}
    for f, v in zip(fwd, var, strict=True):
        prices, m3, m4 = [], [], []
        for i in range(days + 1):
            tau = life - times[i]
            state = Heston(v[i], model.kappa, model.theta, model.xi, model.rho)
            prices.append(state.prices(f[i], [k], tau, side="put", order=384)[0])
            a, b = heston_deltas(state, "put", f[i], k, tau, 1.0)
            m3.append(a)
            m4.append(b)
        for name, d in (("m3", m3), ("m4", m4)):
            out = hedge(
                times=times, forwards=f, rates=0.0, deltas=d, entry=prices[0], exit=prices[-1]
            )
            errors[name].append(out.pnl)
    m3, m4 = (np.asarray(errors[x]) for x in ("m3", "m4"))
    assert sqrt(np.mean(m4**2)) < sqrt(np.mean(m3**2))
    diff = m3**2 - m4**2
    assert diff.mean() > 2 * diff.std() / sqrt(diff.size)
