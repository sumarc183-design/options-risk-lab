import numpy as np
import pytest

gb = pytest.importorskip("options_lab.greeks_bench", exc_type=ImportError)


def test_reference_greeks_from_batches():
    # V(x0, lam) = 2 + 3 x0 + 5 x0^2 + 7 (lam - 1), plus a batch offset common to all points.
    def v(x0, lam, b):
        return [2 + 3 * x0 + 5 * x0**2 + 7 * (lam - 1) + 0.01 * b]

    values = {pt: {b: v(*gb.POINTS[pt], b) for b in range(gb.REF_BATCHES)} for pt in gb.POINTS}
    ref = gb._reference(values)[0]
    assert ref["delta"][0] == pytest.approx(3, abs=1e-8)
    assert ref["dxx"][0] == pytest.approx(10, abs=1e-4)
    assert ref["vega"][0] == pytest.approx(7, abs=1e-8)
    assert ref["delta"][1] == pytest.approx(0, abs=1e-8)  # common offset: no spread
    assert ref["value"][1] == pytest.approx(np.std([0, 0.01, 0.02, 0.03], ddof=1) / 2)


def test_estimator_stats():
    reps = [{"pathwise": {"seconds": t, 0: {"delta": d}}} for t, d in ((1.0, 0.9), (3.0, 1.1))]
    s = gb._estimator_stats(reps, {0: {"delta": (1.05, 0.0)}})["pathwise"]
    sd = np.std([0.9, 1.1], ddof=1)
    assert s["seconds"] == 2.0
    assert s[0]["delta"]["mean"] == pytest.approx(1.0)
    assert s[0]["delta"]["error"] == pytest.approx(sd)
    assert s[0]["delta"]["bias"] == pytest.approx(-0.05)
    assert s[0]["delta"]["bias_error"] == pytest.approx(sd / np.sqrt(2))
    assert s[0]["delta"]["efficiency"] == pytest.approx(sd**2 * 2.0)


def test_summary_counts_and_ratios():
    def est(sd_pw, bias):
        s = {"mean": 0.0, "error": sd_pw, "bias": bias, "bias_error": 1.0}
        return {"pathwise": {"seconds": 1.0, "delta": {**s, "efficiency": sd_pw**2}},
                "bump_smooth": {"seconds": 4.0, "delta": {**s, "efficiency": 4 * sd_pw**2},
                                "dxx": {**s, "efficiency": 1.0}}}  # fmt: skip

    cost = {"price_seconds": 2.0, "ssvi_greeks_seconds": 4.0, "adjoint_over_price": {"0": 1.2}}
    data = {"cases": [{"estimators": est(1.0, 0.5), "cost": cost, "pde": None},
                      {"estimators": est(2.0, 4.0), "cost": None, "pde": None}]}  # fmt: skip
    s = gb.summary(data)
    bump = s["estimators"]["bump_smooth/delta"]
    assert bump["cases"] == 2 and bump["z_above_3"] == 1 and bump["z_max"] == 4.0
    assert bump["relative_efficiency"] == [4.0, 4.0, 4.0]
    assert s["estimators"]["bump_smooth/dxx"]["relative_efficiency"][0] == 1.0
    assert s["adjoint_over_price"]["0"] == [1.2, 1.2, 1.2]
    assert s["ssvi_greeks_over_price"] == [2.0, 2.0, 2.0]
