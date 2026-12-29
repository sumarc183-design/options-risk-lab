import json
import math

import pytest

gr = pytest.importorskip("options_lab.greeks_risk", exc_type=ImportError)


def _models(scale):
    """Five models whose Greeks are scale x (1, 2, 3, 4, 5) in the order lv, lsv 0.5, lsv 1,
    Heston, Black-Scholes; vega buckets on the LSV line only."""
    out = {}
    for i, k in enumerate(("lv", "lsv_0.50", "lsv_1.00", "heston", "black_scholes")):
        v = scale * (i + 1)
        out[k] = {g: (v, 0.1) for g in gr.GREEKS if g != "vega_parallel"}
        if k in gr.LINE:
            out[k]["vega_parallel"] = (v, 0.1)
            out[k]["vega_buckets"] = [(v / 2, 0.1), (v / 2, 0.1)]
    return out


def test_spreads_over_fitted_models_and_the_lsv_line():
    s = gr.spreads(_models(1.0))
    assert s["delta"]["spread"] == 3.0  # lv 1 ... heston 4; Black-Scholes apart
    assert s["delta"]["relative"] == 3.0
    assert s["delta"]["max_error"] == 0.1
    assert s["delta"]["bs_minus_lv"] == 4.0
    assert s["vega_parallel"]["spread"] == 2.0  # lv 1 ... lsv 1 3
    assert "bs_minus_lv" not in s["vega_parallel"]
    assert s["vega_buckets"]["spread"] == [1.0, 1.0]
    assert s["vega_buckets"]["relative_to_parallel"] == 2.0


def test_summary_against_step8_prices(tmp_path, monkeypatch):
    days = ("d1", "d2")
    step8 = {"dates": [{"date": d, "spread": {p: {"all": 0.1} for p in ("dip", "ac_coupon")},
                        "models": {"lsv_0.00": {"dip": [0.5, 0.0], "ac_coupon": [0.2, 0.0]}}}
                       for d in days]}  # fmt: skip
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(step8))
    monkeypatch.setattr(gr, "PRICES", path)
    monkeypatch.setattr(gr, "PRODUCTS", ("dip", "ac"))
    cases = []
    for d, scale in zip(days, (1.0, 2.0), strict=True):
        for p in ("dip", "ac"):
            m = _models(scale)
            cases.append({"date": d, "product": p, "models": m, "spread": gr.spreads(m)})
    s = gr.summary({"cases": cases})
    assert s["dip"]["dates"] == 2
    assert s["dip"]["delta"]["median"] == 3.0  # relative spread does not depend on the scale
    assert s["dip"]["delta"]["above_3_errors"] == 2
    assert "above_3_errors" not in s["dip"]["delta_1pct"]
    assert s["dip"]["delta"]["line_relative"]["median"] == 2.0  # lv 1 ... lsv 1 3
    assert s["dip"]["delta"]["bs_minus_lv_relative"]["median"] == 4.0
    assert s["dip"]["price_step8"]["median"] == pytest.approx(0.2)
    assert s["ac"]["price_step8"]["median"] == pytest.approx(0.5)  # fair coupon
    assert s["dip"]["lv_median"]["delta"] == 1.5
    assert not math.isnan(s["dip"]["vega_buckets"]["median"])
