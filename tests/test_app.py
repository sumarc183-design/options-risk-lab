from pathlib import Path

import numpy as np
import pytest

from app import logic
from options_lab.black_scholes import European
from options_lab.heston import Heston

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def test_zero_vol_of_vol_gives_a_flat_smile():
    model = Heston(v0=0.04, kappa=2.0, theta=0.04, xi=0.0, rho=-0.5)
    vols = logic.heston_smile(model, 100.0, 0.5, np.array([80.0, 100.0, 120.0]))
    assert vols == pytest.approx([0.2, 0.2, 0.2], abs=1e-6)


def test_negative_correlation_gives_a_skew():
    model = Heston(v0=0.04, kappa=2.0, theta=0.04, xi=1.0, rho=-0.7)
    low, atm, high = logic.heston_smile(model, 100.0, 0.25, np.array([90.0, 100.0, 110.0]))
    assert low > atm > high


def test_black_greeks_are_scaled_for_display():
    g = logic.black_greeks("call", 100.0, 100.0, 0.5, 0.02, 0.2)
    raw = European("call", 100.0, 100.0, 0.5, 0.02).value(0.2)
    assert g["Price"] == raw.price and g["Vega (per vol point)"] == pytest.approx(raw.vega / 100)
    assert g["Theta (per day)"] == pytest.approx(raw.theta / 365)


def test_series_flags_exceedances():
    rows = [
        ["2020-01-02", "put", "m2", "fhs", 10.0, 20.0, 25.0, 15.0],
        ["2020-01-02", "put", "m2", "mc", 10.0, 20.0, 25.0, 15.0],
        ["2020-01-03", "put", "m2", "fhs", 10.0, 20.0, 25.0, 30.0],
    ]
    out = logic.series(rows, "put", "m2", "fhs")
    assert [(r["hit95"], r["hit99"]) for r in out] == [(True, False), (True, True)]


def test_setting_rows_and_spans():
    rows = [
        {"prices": "net", "hedge_bp": 1.0, "every": 1, "period": 2021},
        {"prices": "net", "hedge_bp": 1.0, "every": 1, "period": "all"},
        {"prices": "mid", "hedge_bp": 1.0, "every": 1, "period": "all"},
    ]
    main = logic.setting_rows(rows, "Net prices, 1 bp, daily (main)")
    assert len(main) == 2 and logic.spans(main) == ["all", 2021]


@pytest.mark.skipif(not logic.BUNDLE.exists(), reason="bundle not exported")
def test_app_runs_without_errors():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception
    raw = {"Period": list(logic.PERIOD_NAMES), "Position": ["put", "call", "straddle"]}
    raw |= {"Book": ["put", "straddle"], "Hedge": ["m4", "m2"], "Scenarios": ["mc", "fhs"]}
    for index in range(len(app.selectbox)):
        box = app.selectbox[index]
        for value in raw.get(box.label, []):
            box.set_value(value).run()
            assert not app.exception, (box.label, value)
            box = app.selectbox[index]
    for label, value in (("Side", "put"), ("VaR level", "95%")):
        next(r for r in app.radio if r.label == label).set_value(value).run()
        assert not app.exception, label
