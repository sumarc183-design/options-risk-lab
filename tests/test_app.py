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
    raw |= {"Product": list(logic.PRODUCTS), "Snapshot date": ["2015-08-24", "2017-06-01"]}
    raw |= {"Contract": list(logic.GREEK_PRODUCTS), "Greeks date": ["2020-03-16", "2017-06-01"]}
    raw |= {"Snapshot": ["2020-03-16", "2017-06-01"], "Maturity": [7, 0]}
    for index in range(len(app.selectbox)):
        box = app.selectbox[index]
        for value in raw.get(box.label, []):
            box.set_value(value).run()
            assert not app.exception, (box.label, value)
            box = app.selectbox[index]
    for label, value in (
        ("Side", "put"),
        ("VaR level", "95%"),
        ("Fit error over", "All 72 grid points"),
    ):
        next(r for r in app.radio if r.label == label).set_value(value).run()
        assert not app.exception, label


def day(shift, stress=False):
    values = {k: {p: 0.01 * (1 + shift) for p in logic.PRODUCTS} for k in logic.EXOTIC_MODELS}
    values["lsv_1.00"]["dip"] += 0.002
    return {
        "date": "d",
        "stress": stress,
        "values": values,
        "vanilla_gap_bps": {k: 1.0 for k in logic.EXOTIC_MODELS if k != "black_scholes"},
    }


def test_mixing_line_is_relative_to_local_vol_and_skips_stress_dates():
    days = [day(0.0), day(1.0), day(5.0, stress=True)]
    out = logic.mixing_line(days, "dip")
    assert out[0]["median"] == 0.0 and out[-1]["median"] == pytest.approx(20.0)
    assert [r["mix"] for r in out] == list(logic.MIXES)


def test_date_prices_in_percent():
    rows = logic.date_prices(day(0.0))
    assert len(rows) == len(logic.EXOTIC_MODELS)
    bs = next(r for r in rows if r["Model"].startswith("Black"))
    assert bs[logic.PRODUCTS["dip"][0]] == pytest.approx(1.0) and bs["Vanilla gap (bp)"] is None


def greek_case(date, product, stress=False, scale=1.0):
    greeks = {m: {"value": 1.0, "delta": scale * (5 - i), "delta_1pct": 1.0, "dxx_1pct": 1.0}
              for i, m in enumerate(logic.GREEK_MODELS)}  # fmt: skip
    for m in ("lv", "lsv_0.50", "lsv_1.00"):
        greeks[m]["vega_parallel"] = 0.2
    buckets = {m: [0.1, 0.1] for m in ("lv", "lsv_0.50", "lsv_1.00")}
    return {"date": date, "product": product, "stress": stress, "tenors": [0.25, 0.5],
            "greeks": greeks, "buckets": buckets}  # fmt: skip


def test_greek_helpers():
    cases = [greek_case("a", "dip"), greek_case("b", "dip", scale=3.0),
             greek_case("c", "dip", stress=True, scale=100.0)]  # fmt: skip
    rows = logic.delta_by_model(cases, "dip")
    assert rows[0]["Model"] == "Local vol" and rows[0]["median"] == pytest.approx(10.0)
    table = logic.date_greeks(cases, "a", "dip")
    assert len(table) == 5 and table[-1]["Parallel vega"] is None
    assert len(logic.bucket_rows(cases, "a", "dip")) == 6
    bench = {"estimators": {"pathwise/delta": {"relative_efficiency": [1.0, 1.0, 1.0]}}}
    eff = logic.efficiency_rows(bench)
    assert eff[0]["Delta"] == 1.0 and eff[0]["Gamma"] is None


def rough_bundle():
    grid = [[20.0] * 9 for _ in range(8)]
    dates = [{"date": d, "stress": d == "2020-03-16", "params": [0.1, 2.0, -0.9],
              "rmse": {"rough": 0.4, "rough_short": 0.3, "heston": 0.8, "heston_short": 1.2},
              "target": grid, "rough_iv": grid, "heston_iv": grid}
             for d in ("2017-06-01", "2020-03-16")]  # fmt: skip
    ex = [{"product": "fs", "vs_lv": -0.1, "vs_heston": -0.02, "inside": 9, "dates": 60,
           "spread": 0.089, "spread_with_rough": 0.105}]  # fmt: skip
    return {"dates": dates, "z": [-3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5], "exotics": ex}


def test_rough_helpers():
    rv = rough_bundle()
    fit = logic.rough_fit_rows(rv, short=True)
    assert [r["RMSE"] for r in fit] == [0.3, 1.2]  # stress date left out
    smile = logic.rough_smile_rows(rv, "2017-06-01", 0)
    assert len(smile) == 27 and {r["Curve"] for r in smile} == set(logic.SMILE_CURVES.values())
    row = logic.rough_exotic_rows(rv)[0]
    assert row["Rough vs LV"] == -10.0 and row["Inside step 8 range"] == "9 of 60"
