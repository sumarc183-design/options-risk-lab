import numpy as np
import pytest
from scipy.linalg import cholesky

from options_lab import roughness


def _fbm(h, n, seed):
    """Exact fractional Brownian motion on n unit steps (Cholesky of the covariance)."""
    t = np.arange(1, n + 1, dtype=float)
    cov = 0.5 * (
        t[:, None] ** (2 * h) + t[None] ** (2 * h) - np.abs(t[:, None] - t[None]) ** (2 * h)
    )
    return cholesky(cov, lower=True) @ np.random.default_rng(seed).standard_normal(n)


@pytest.mark.parametrize("h", [0.1, 0.3])
def test_structure_function_recovers_the_hurst_exponent(h):
    # log-volatility = 0.3 x fBm: the scale does not change the slopes.
    estimates = [roughness.hurst(roughness.structure(0.3 * _fbm(h, 1500, s)))[0] for s in range(4)]
    assert np.mean(estimates) == pytest.approx(h, abs=0.03)


def test_pooled_blocks_equal_the_whole_series_for_one_block():
    x = _fbm(0.2, 300, 1)
    whole = roughness.structure(x[:300], lags=np.arange(1, 11))
    pooled = roughness._pooled([x[:300]], lags=np.arange(1, 11))
    assert pooled == pytest.approx(whole)


def test_skew_estimate_and_bound():
    surfaces = {"2017-06-01": {"gamma": 0.4}, "2017-07-03": {"gamma": 0.5},
                "2020-03-16": {"gamma": 0.1}}  # fmt: skip
    s = roughness.from_skew(surfaces)
    assert s["dates"] == 2 and s["at_bound"] == 1  # the stress date is kept apart
    assert s["median_H"] == pytest.approx(0.05)
    assert s["by_date"]["2020-03-16"] == pytest.approx(0.4)
