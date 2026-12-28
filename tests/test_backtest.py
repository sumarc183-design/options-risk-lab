from datetime import date, timedelta
from math import exp

import numpy as np
import pytest

from options_lab import backtest


def position(n=4, delta=0.5):
    days = [date(2017, 3, 1) + timedelta(days=i) for i in range(n)]
    return {
        "day": np.array(days),
        "bid": np.full(n, 9.0),
        "ask": np.full(n, 11.0),
        "valid": np.ones(n, bool),
        "forward": np.array([100.0, 101.0, 99.0, 100.0][:n]),
        "rate": np.full(n, 0.02),
        **{m: np.full(n, delta) for m in ("m1", "m2", "m3", "m4")},
    }


def test_carried_holds_previous_delta_and_starts_at_zero():
    d, filled = backtest.carried([np.nan, 0.3, np.nan, np.nan, 0.5])
    assert d.tolist() == [0.0, 0.3, 0.3, 0.3, 0.5] and filled == 3


def test_unhedged_net_and_mid_prices():
    p = position()
    out, filled, _ = backtest.simulate(p, "m0", "net", 1.0, 1)
    assert filled == 0 and out.hedge == 0 and out.cost == 0
    assert out.pnl == pytest.approx(9.0 * exp(0.02 * 3 / 365) - 11.0)
    mid, _, _ = backtest.simulate(p, "m0", "mid", 1.0, 1)
    assert mid.pnl == pytest.approx(10.0 * exp(0.02 * 3 / 365) - 10.0)


def test_hedged_gain_and_missing_delta_keeps_the_hedge():
    p = position()
    full, _, _ = backtest.simulate(p, "m2", "mid", 0.0, 1)
    assert full.hedge == pytest.approx(0.5 * (100.0 - 100.0))
    p["m2"] = np.array([0.5, np.nan, 0.2, 0.2])
    out, filled, d = backtest.simulate(p, "m2", "mid", 0.0, 1)
    assert filled == 1 and d.tolist() == [0.5, 0.5, 0.2, 0.2]
    assert out.hedge == pytest.approx(0.5 * 1 + 0.5 * -2 + 0.2 * 1)
    assert out.daily.sum() == pytest.approx(out.pnl)


def test_measures_tail_and_rmse():
    x = np.arange(-20.0, 20.0)  # 40 values; the 2.5% tail is the worst one
    m = backtest.measures(x)
    assert m["n"] == 40 and m["es975"] == 20.0
    assert m["rmse"] == pytest.approx(np.sqrt(np.mean(x**2)))


def test_block_bootstrap_detects_clear_differences_only():
    rng = np.random.default_rng(0)
    sids = np.repeat(np.arange(200), 3)
    a = rng.normal(0, 1, sids.size)
    point, low, high = backtest.block_bootstrap(sids, a, a, draws=500)
    assert point == low == high == 0
    point, low, high = backtest.block_bootstrap(sids, 2 * a, a, draws=500)
    assert low > 0 and low < point < high
    b = rng.normal(0, 1, sids.size)
    _, low, high = backtest.block_bootstrap(sids, a, b, draws=500)
    assert low < 0 < high


def test_model_valued_exit_adds_half_the_entry_spread():
    p = position()
    p["fallback"] = True
    p["value"] = np.array([10.0, 10.0, 10.0, 12.0])
    p["valid"][-1] = False
    net, _, _ = backtest.simulate(p, "m0", "net", 0.0, 1)
    mid, _, _ = backtest.simulate(p, "m0", "mid", 0.0, 1)
    assert net.option == pytest.approx(9.0 - 12.0 * 1.1)  # half spread: 1 / 10
    assert mid.option == pytest.approx(10.0 - 12.0)
    p["value"][-1] = np.nan
    with pytest.raises(ValueError, match="Model-valued exit"):
        backtest.simulate(p, "m0", "net", 0.0, 1)
