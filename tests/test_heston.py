from itertools import product
from math import exp, sqrt

import numpy as np
import pytest
import QuantLib as ql

from options_lab.black_scholes import European
from options_lab.heston import Heston

PARAMS = [
    Heston(0.04, 1.8, 0.04, 0.25, -0.65),
    Heston(0.03, 1.2, 0.06, 0.65, -0.8),
    Heston(0.09, 2.1, 0.05, 0.4, 0.35),
]
GRID = list(product(PARAMS, ("call", "put"), (7, 30, 90, 365), (90, 100, 110)))
ABS_PRICE = 1e-7


def benchmark(params, side, days, strike):
    reference = ql.Date(3, ql.January, 2017)
    dc = ql.Actual365Fixed()

    def curve(rate):
        return ql.YieldTermStructureHandle(ql.FlatForward(reference, rate, dc))

    process = ql.HestonProcess(
        curve(0.03),
        curve(0.012),
        ql.QuoteHandle(ql.SimpleQuote(100.0)),
        params.v0,
        params.kappa,
        params.theta,
        params.xi,
        params.rho,
    )
    engine = ql.AnalyticHestonEngine(ql.HestonModel(process), 1e-11, 10000)
    payoff = ql.PlainVanillaPayoff(ql.Option.Call if side == "call" else ql.Option.Put, strike)
    vanilla = ql.VanillaOption(payoff, ql.EuropeanExercise(reference + days))
    vanilla.setPricingEngine(engine)
    old = ql.Settings.instance().evaluationDate
    try:
        ql.Settings.instance().evaluationDate = reference
        expected = vanilla.NPV()
    finally:
        ql.Settings.instance().evaluationDate = old
    opt = European(side, 100, strike, days / 365, 0.03, 0.012)
    return abs(params.price(opt) - expected)


@pytest.mark.parametrize("case", GRID)
def test_independent_quantlib_prices(case):
    assert benchmark(*case) < ABS_PRICE


def test_parity_and_order_convergence():
    k = np.linspace(92, 108, 11)
    model = PARAMS[1]
    assert model.feller_margin < 0
    calls = model.prices(100, k, 0.2, 0.99)
    puts = model.prices(100, k, 0.2, 0.99, side="put")
    np.testing.assert_allclose(calls - puts, 0.99 * (100 - k), atol=1e-12)
    np.testing.assert_allclose(
        calls, model.prices(100, k, 0.2, 0.99, order=1536), atol=ABS_PRICE, rtol=0
    )


def test_deterministic_variance_limit():
    model = Heston(0.04, 2, 0.09, 0, -0.6)
    option = European("put", 100, 110, 0.25, -0.01, 0.02)
    avg = 0.09 + (0.04 - 0.09) * (1 - exp(-0.5)) / 0.5
    assert model.price(option) == pytest.approx(option.price(sqrt(avg)), abs=1e-12)
    almost = Heston(0.04, 2, 0.09, 1e-9, -0.6)
    assert almost.price(option) == pytest.approx(model.price(option), abs=1e-7)


def test_reject_invalid_valuation():
    with pytest.raises(ValueError):
        Heston(0.04, 1.1, 0.03, 0.2, 1.0)
    with pytest.raises(ValueError):
        PARAMS[0].prices(100, [100, np.nan], 0.25)
    with pytest.raises(ValueError):
        PARAMS[0].prices(100, [100], 0)
