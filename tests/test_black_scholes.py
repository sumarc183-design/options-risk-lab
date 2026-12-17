from dataclasses import replace
from itertools import product
from math import exp, inf, nan, sqrt

import pytest
import QuantLib as ql

from options_lab.black_scholes import European

GRID = list(
    product(("call", "put"), (95, 100, 105), (7 / 365, 0.25, 1.0), (-0.01, 0.04), (0.18, 0.40))
)
# Defined before running the comparisons on the fixed grid.
ABS_VALUE = 1e-9
ABS_IV = 1e-8


def compare(side, strike, t, rate, vol):
    spot, dividend = 100.0, 0.02
    option = European(side, spot, strike, t, rate, dividend)
    forward = spot * exp((rate - dividend) * t)
    discount = exp(-rate * t)
    kind = ql.Option.Call if side == "call" else ql.Option.Put
    ref = ql.BlackCalculator(ql.PlainVanillaPayoff(kind, strike), forward, vol * sqrt(t), discount)
    actual = option.value(vol)
    errors = {
        "price": abs(actual.price - ref.value()),
        "delta": abs(actual.delta - ref.delta(spot)),
        "gamma": abs(actual.gamma - ref.gamma(spot)),
        "vega": abs(actual.vega - ref.vega(t)),
        "theta": abs(actual.theta - ref.theta(spot, t)),
        "rho": abs(actual.rho - ref.rho(t)),
    }
    reference_iv = ql.blackFormulaImpliedStdDev(
        kind, strike, forward, ref.value(), discount, 0.0, 0.3 * sqrt(t), 1e-13, 200
    ) / sqrt(t)
    iv = option.implied_volatility(ref.value())
    return errors, abs(iv - reference_iv), abs(iv - vol)


@pytest.mark.parametrize("case", GRID)
def test_against_quantlib(case):
    errors, iv_error, recovery = compare(*case)
    assert max(errors.values()) < ABS_VALUE, errors
    assert max(iv_error, recovery) < ABS_IV


def test_put_call_parity_and_limits():
    call = European("call", 100, 110, 1, 0.05, 0.01)
    put = replace(call, side="put")
    for vol in (0, 0.2, 0.9):
        assert call.price(vol) - put.price(vol) == pytest.approx(
            100 * exp(-0.01) - 110 * exp(-0.05)
        )
    assert put.implied_volatility(put.price(0)) == 0
    assert call.implied_volatility(call.price(1.7)) == pytest.approx(1.7)
    for premium in (nan, inf, put.bounds()[0] - 0.01, put.bounds()[1]):
        with pytest.raises(ValueError):
            put.implied_volatility(premium)


@pytest.mark.parametrize("side", ["call", "put"])
def test_finite_differences(side):
    option = European(side, 101, 103, 0.4, -0.01, 0.03)
    vol = 0.25
    g = option.value(vol)

    def bump(field, step):
        return replace(option, **{field: getattr(option, field) + step}).price(vol)

    for field, expected in (("spot", g.delta), ("rate", g.rho), ("maturity", -g.theta)):
        h = 1e-5
        assert (bump(field, h) - bump(field, -h)) / (2 * h) == pytest.approx(expected, abs=1e-7)
    h = 0.01
    assert (bump("spot", h) - 2 * g.price + bump("spot", -h)) / h**2 == pytest.approx(
        g.gamma, abs=1e-7
    )
    h = 1e-5
    assert (option.price(vol + h) - option.price(vol - h)) / (2 * h) == pytest.approx(
        g.vega, abs=1e-7
    )


def test_invalid_inputs():
    option = European("put", 100, 100, 1, 0)
    for args in ({"spot": 0}, {"strike": nan}, {"maturity": 0}, {"rate": inf}, {"side": "bad"}):
        with pytest.raises(ValueError):
            replace(option, **args)
    for vol in (0, -1, nan, inf):
        with pytest.raises(ValueError):
            option.value(vol)
