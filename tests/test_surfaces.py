from datetime import date, timedelta

import numpy as np
import pytest

from options_lab import surfaces
from options_lab.ssvi import Surface


def test_ladder_takes_the_nearest_expiry_once_per_target():
    expiries = [(i, d) for i, d in enumerate((7, 9, 14, 28, 31, 63, 95, 180, 360))]
    chosen = surfaces.ladder(expiries, targets=(14, 30, 60, 90, 365))
    assert [d for _, d in chosen] == [14, 31, 63, 95, 360]


def test_ladder_skips_targets_without_a_close_expiry():
    chosen = surfaces.ladder([(0, 14), (1, 30)], targets=(14, 30, 365))
    assert [d for _, d in chosen] == [14, 30]


def test_fit_day_recovers_a_known_surface():
    truth = Surface((30 / 365, 90 / 365, 180 / 365, 365 / 365), (0.003, 0.009, 0.018, 0.036),
                    rho=-0.7, eta=1.0, gamma=0.4)  # fmt: skip
    start = date(2017, 1, 3)
    rows = []
    for days in (30, 90, 180, 365):
        t = days / 365
        k = np.linspace(-0.3, 0.12, 30)
        iv = np.sqrt(truth.smile(t).variance(k) / t)
        rows.append((start + timedelta(days), days, 2300.0, 0.99, 2280.0, list(k), list(iv)))
    fitted = surfaces.fit_day(rows)
    assert fitted["rho"] == pytest.approx(-0.7, abs=1e-4)
    assert fitted["theta"] == pytest.approx(list(truth.theta), rel=1e-4)
    assert max(e["iv_rmse"] for e in fitted["expiries"]) < 1e-6
    assert fitted["expiries"][0]["forward"] == 2300.0


def test_fit_day_needs_three_expiries():
    rows = [(date(2017, 2, 1), 30, 1.0, 1.0, 1.0, [-0.1, 0, 0.1] * 4, [0.2] * 12)]
    with pytest.raises(ValueError, match="three"):
        surfaces.fit_day(rows)
