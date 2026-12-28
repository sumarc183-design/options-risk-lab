from datetime import date
from math import log

import numpy as np
import pytest

from options_lab import oos
from options_lab.black_scholes import European
from options_lab.heston import Heston
from options_lab.svi import Smile

BASE, EXPIRY = date(2017, 3, 1), date(2017, 3, 31)


def smile_rows(vol=0.2, slope=0.0):
    rows = []
    for d in (20, 40):
        t = d / 365
        rows.append(
            (
                t,
                np.datetime64(BASE, "D") + np.timedelta64(d, "D"),
                Smile(vol * vol * t - 1e-10, 1e-9 + slope, 0.0, 0.0, 0.1),
            )
        )
    return rows


def test_black_matches_reference_pricer():
    t, f, d = 0.1, 100.0, 0.99
    rate = -log(d) / t
    for side in ("call", "put"):
        ref = European(side, f, 95.0, t, rate, rate).price(0.25)
        got = oos.black(side, f, np.array([95.0]), t, d, np.array([0.25]))[0]
        assert got == pytest.approx(ref, rel=1e-10)


def test_errors_vanish_when_market_matches_the_model():
    strikes = np.array([95.0, 100.0, 105.0])
    t = 29 / 365
    mids = oos.black("put", 100.0, strikes, t, 0.999, np.full(3, 0.2))
    later = {(EXPIRY, "put"): (2300.0, 100.0, 0.999, 29, strikes, mids)}
    model = Heston(0.04, 2.0, 0.04, 0.5, -0.7)
    rows = oos.price_day(BASE, 2300.0, later, smile_rows(), model)
    assert len(rows) == 3
    for _, side, k, days, lm, m1, m2, _ in rows:
        assert side == "put" and days == 29 and lm == pytest.approx(log(k / 100))
        assert abs(m1) < 1e-3 and abs(m2) < 1e-3  # flat smile: both equal the market
    heston = model.prices(100.0, strikes, t, 0.999, side="put", order=oos.ORDER)
    assert rows[0][7] == pytest.approx((heston[0] - mids[0]) / 0.01)


def test_sticky_strike_uses_the_index_move():
    # With a skewed smile, M2 reads the volatility at the strike's moneyness on day t.
    smiles = smile_rows(slope=0.05)
    later = {(EXPIRY, "call"): (2300.0, 100.0, 1.0, 29, np.array([100.0]), np.array([2.0]))}
    up = oos.price_day(BASE, 2300.0 / 1.02, later, smiles, None)[0]
    flat = oos.price_day(BASE, 2300.0, later, smiles, None)[0]
    assert up[6] != pytest.approx(flat[6]) and np.isnan(up[7])
