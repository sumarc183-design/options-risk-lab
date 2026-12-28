import numpy as np
import pytest

from options_lab.svi import Smile, calendar_gap, calibrate
from options_lab.svi_pilot import evaluate, run


def test_recover_variance_on_unseen_strikes():
    exact = Smile(0.0015, 0.04, -0.5, 0.02, 0.04)
    k = np.linspace(-0.15, 0.15, 41)
    vol = np.sqrt(exact.variance(k) / 0.25)
    model = calibrate(k, vol, 0.25)
    between = (k[1:] + k[:-1]) / 2
    np.testing.assert_allclose(model.variance(between), exact.variance(between), atol=1e-9)


def test_density_and_calendar_diagnostics():
    low = Smile(0.01, 0, 0, 0, 0.1)
    high = Smile(0.02, 0, 0, 0, 0.1)
    grid = np.linspace(-0.1, 0.1, 101)
    np.testing.assert_allclose(low.density_factor(grid), 1)
    assert calendar_gap(low, high, -0.1, 0.1) == pytest.approx(0.01)
    assert calendar_gap(high, low, -0.1, 0.1) < 0
    assert min(Smile(0.0001, 0.9, -0.6, 0.02, 0.001).density_factor(grid)) < 0
    with pytest.raises(ValueError):
        calendar_gap(low, high, 0.2, 0.1)


def test_date_boundary_is_not_a_calendar_spread():
    k = np.linspace(-0.08, 0.08, 15)
    vols = np.sqrt(Smile(0.002, 0.05, -0.4, 0.01, 0.05).variance(k) * 10)
    fitted = evaluate([(1, 30, 29, k, vols), (1, 60, 59, k, vols), (2, 30, 28, k, vols)])
    assert fitted[1]["calendar_gap"] > 0
    assert "calendar_gap" not in fitted[2]


def test_reject_bad_inputs(tmp_path):
    with pytest.raises(ValueError):
        Smile(-1, 0.2, 0.5, 0, 0.1)
    with pytest.raises(ValueError):
        calibrate([0] * 10, [0.15] * 10, 0.5)
    with pytest.raises(ValueError):
        calibrate(np.arange(10), [-0.1] * 10, 0.5)
    with pytest.raises(ValueError, match="Development"):
        run(2024, tmp_path)
