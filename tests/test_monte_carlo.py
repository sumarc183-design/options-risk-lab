from math import exp, nan

import numpy as np
import pytest

from options_lab.heston import Heston
from options_lab.monte_carlo import simulate

pytest.importorskip(
    "options_lab._qe",
    reason="Run python -m options_lab.build_native first",
    exc_type=ModuleNotFoundError,
)

MODELS = [
    Heston(0.04, 1.8, 0.04, 0.25, -0.65),
    Heston(0.03, 1.2, 0.06, 0.65, -0.8),
    Heston(0.09, 2.1, 0.05, 0.4, 0.35),
    Heston(0.01, 4, 0.03, 1.2, -0.75),
]


@pytest.mark.parametrize("model", MODELS)
def test_fourier_prices_martingale_and_cir_mean(model):
    strikes = [95, 100, 105]
    expected = model.prices(100, strikes, 0.25, 0.99, order=1536)
    result = simulate(model, 100, strikes, 0.25, 0.99, paths=32768, steps=96)
    assert np.all(np.abs(result.prices - expected) <= 5 * np.array(result.errors) + 1e-8)
    assert np.all(np.array(result.errors) > 0)
    assert abs(result.mean_ratio - 1) <= 5 * result.ratio_error
    terminal = model.theta + (model.v0 - model.theta) * exp(-model.kappa * 0.25)
    assert abs(result.mean_variance - terminal) <= 5 * result.variance_error
    if model.feller_margin < 0:
        assert 0 < result.zero_share < 1
    else:
        assert result.zero_share == 0


def test_put_call_parity_and_seed():
    k = np.array([104.0, 96.0, 100.0])
    args = (MODELS[1], 100, k, 0.5, 0.97)
    calls = simulate(*args, paths=1000, seed=23)
    puts = simulate(*args, paths=1000, seed=23, side="put")
    np.testing.assert_allclose(np.array(calls.prices) - puts.prices, 0.97 * (100 - k), atol=1e-12)
    assert calls.errors == puts.errors
    assert simulate(*args, paths=1000, seed=23).prices == calls.prices
    assert simulate(*args, paths=1000, seed=24).prices != calls.prices


@pytest.mark.parametrize("xi", [0, 1e-9])
def test_deterministic_limit(xi):
    model = Heston(0.04, 2, 0.09, xi, -0.6)
    k = [95, 100, 105]
    result = simulate(model, 100, k, 0.25, paths=4096, steps=64)
    expected = model.prices(100, k, 0.25)
    np.testing.assert_allclose(
        result.prices, expected, rtol=0, atol=1e-12 if xi == 0 else 5 * max(result.errors) + 1e-4
    )
    if xi == 0:
        assert result.errors == [0, 0, 0]


@pytest.mark.parametrize("kwargs", [{"steps": 0}, {"paths": 1}, {"side": "bad"}, {"discount": nan}])
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        simulate(MODELS[0], 100, [90], 0.25, **kwargs)


def test_invalid_strikes():
    for strikes in ([], [100, nan], [-1]):
        with pytest.raises(ValueError):
            simulate(MODELS[0], 100, strikes, 0.25)
