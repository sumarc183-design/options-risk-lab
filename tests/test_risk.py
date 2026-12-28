from collections import defaultdict
from datetime import date

import numpy as np
import pytest

from options_lab import risk
from options_lab.deltas import black_greeks
from options_lab.hedging import black_delta

T, F, D, VOL, DT = 20 / 365, 2500.0, 0.999, 0.15, 1 / 365


def leg(side, strike):
    value, gamma, vega = black_greeks(side, F, strike, T, D, VOL)
    delta = black_delta(side, F, strike, T, D, VOL)
    return (side, strike, T, F, D, VOL, value, delta, gamma, vega)


def book(kind="straddle", hedge_m2=None, hedge_m4=0.0):
    legs = [leg("call", 2500.0), leg("put", 2500.0)] if kind == "straddle" else [leg("put", 2375.0)]
    delta = sum(x[7] for x in legs)
    hedges = defaultdict(dict)
    hedges["m2"][1] = delta if hedge_m2 is None else hedge_m2
    hedges["m4"][1] = hedge_m4
    return {
        "next": date(2017, 3, 2),
        "legs": legs,
        "owner": [1] * len(legs),
        "pids": [1],
        "hedge": hedges,
        "realised": defaultdict(float),
    }


def test_no_move_loses_only_time_decay():
    b = book()
    out = risk.revalue(b, np.zeros(1), np.zeros(1), DT)
    theta = sum(
        black_greeks(x[0], F, x[1], T - DT, D ** ((T - DT) / T), VOL)[0] - x[6] for x in b["legs"]
    )
    full, approx = out["m2"]
    assert full[0] == pytest.approx(theta) and approx[0] == pytest.approx(theta)
    assert theta < 0  # the long option loses value, so the short book gains


def test_approximation_matches_full_revaluation_for_small_moves():
    x, y = np.array([0.002, -0.002, 0.0]), np.array([0.0, 0.0, 0.002])
    full, approx = risk.revalue(book(), x, y, DT)["m2"]
    assert approx == pytest.approx(full, abs=0.05)
    big = risk.revalue(book(), np.array([-0.08]), np.array([0.10]), DT)["m2"]
    assert abs(big[0][0] - big[1][0]) > 1.0  # large shocks expose the approximation


def test_delta_hedge_removes_first_order_index_risk():
    x = np.array([0.001, -0.001])
    out = risk.revalue(book("put", hedge_m4=0.0), x, np.zeros(2), 0.0)  # no charm
    hedged, unhedged = out["m2"][0], out["m4"][0]
    assert abs(hedged[0] - hedged[1]) < 0.02 * abs(unhedged[0] - unhedged[1])


def test_forecast_skips_warmup_and_days_without_smile():
    days = [date(2016, 1, 1).fromordinal(date(2016, 1, 1).toordinal() + i) for i in range(400)]
    rng = np.random.default_rng(0)
    obs = [(d, 0.01 * rng.standard_normal(), 0.005 * rng.standard_normal()) for d in days]
    spot = {d: F for d in days}
    early, late, blank = book(), book(), book()
    early["next"], late["next"] = days[101], days[301]
    blank["legs"] = [(*blank["legs"][0][:5], float("nan"), *blank["legs"][0][6:])]
    books_ = {
        (days[100], "straddle"): early,
        (days[300], "straddle"): late,
        (days[302], "straddle"): blank,
    }
    records, kept, skipped = risk.forecast(books_, obs, spot, {2016, 2017})
    assert skipped == {"warmup": 1, "no_smile": 1}
    assert len(records) == 2 * 2 * 2  # methods x hedges x revaluations, one day
    first = records[0]
    assert first[5] < first[7] <= first[8]  # VaR95 < VaR97.5 <= ES97.5
    assert all(len(v[0]) <= risk.KEEP for v in kept.values())
