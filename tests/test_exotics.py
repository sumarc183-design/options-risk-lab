from types import SimpleNamespace

import numpy as np
import pytest

exotics = pytest.importorskip("options_lab.exotics", exc_type=ImportError)

from options_lab.localvol import SSVIModel  # noqa: E402

TENORS = np.array([30, 90, 180, 365]) / 365


def model():
    return SSVIModel(TENORS, np.array([0.003, 0.009, 0.018, 0.036]), -0.7, 1.0, 0.4, spot=100.0,
                     expiry_t=TENORS, forwards=100 * np.exp(0.01 * TENORS),
                     discounts=np.exp(-0.03 * TENORS))  # fmt: skip


def test_fair_coupon_sets_the_note_to_par():
    r = SimpleNamespace(dip=0.04, dip_error=1e-4, uoc=0.03, uoc_error=1e-4, dnt=0.9,
                        dnt_error=1e-3, fs=0.02, fs_error=1e-4, ac_principal=0.97,
                        ac_principal_error=1e-3, ac_coupons=1.5, ac_coupons_error=1e-2)  # fmt: skip
    values = exotics.product_values(r)
    quarterly = values["ac_coupon"][0] / 4
    assert r.ac_principal + quarterly * r.ac_coupons == pytest.approx(1.0)
    assert values["ac_coupon"][1] > 0


def test_flat_surface_has_the_atm_volatility_everywhere():
    m = model()
    bs, vol = exotics.flat(m, 0.5)
    assert vol == pytest.approx(np.sqrt(m.theta(0.5) / 0.5))
    for t in (0.05, 0.5, 1.0):
        assert bs.local_vol(np.linspace(-0.3, 0.3, 5), t) == pytest.approx(vol, rel=1e-6)
    assert bs.forward(0.7) == pytest.approx(m.forward(0.7))


def test_spreads_and_summary():
    def day(shift):
        names = ["heston", "black_scholes"] + [f"lsv_{m:.2f}" for m in exotics.MIXES]
        models = {k: {p: [1.0 + shift, 0.0] for p in exotics.PRODUCTS} for k in names}
        models["lsv_1.00"]["dip"][0] = 1.5 + shift
        models["heston"]["dip"][0] = 0.8 + shift
        d = {"models": models, "vanilla_gap_bps": {"heston": 2.0}, "seconds": {"total": 1.0}}
        d["spread"] = exotics.spreads(d)
        return d

    d = day(0.0)
    assert d["spread"]["dip"]["all"] == pytest.approx(0.7)
    assert d["spread"]["dip"]["mixing_line"] == pytest.approx(0.5)
    assert d["spread"]["dip"]["lsv1_minus_lv"] == pytest.approx(0.5)
    assert d["spread"]["uoc"]["all"] == 0.0
    s = exotics.summary([d, day(1.0)])
    assert s["products"]["dip"]["all"]["median"] == pytest.approx(0.7)
    assert s["worst_vanilla_gap_bps"]["heston"] == 2.0


def test_one_date_end_to_end(monkeypatch, tmp_path):
    import json

    snap = {"spot": 100.0, "tenors": TENORS.tolist(), "theta": [0.003, 0.009, 0.018, 0.036],
            "rho": -0.7, "eta": 1.0, "gamma": 0.4,
            "expiries": [{"days": d, "forward": 100 * np.exp(0.01 * d / 365),
                          "discount": np.exp(-0.03 * d / 365)} for d in (30, 90, 180, 365)]}  # fmt: skip
    path = tmp_path / "surfaces.json"
    path.write_text(json.dumps({"surfaces": {"d": snap}}))
    monkeypatch.setattr(exotics, "SURFACES", path)
    monkeypatch.setattr(exotics, "MIXES", (0.0, 1.0))
    out = exotics.price_date("d", cal_paths=4_000, price_paths=8_000)
    assert set(out["models"]) == {"heston", "lsv_0.00", "lsv_1.00", "black_scholes"}
    assert 0 < out["models"]["lsv_0.00"]["dnt"][0] < 1
    assert out["bs_vols"]["dnt"] == pytest.approx(np.sqrt(0.009 / (90 / 365)), rel=1e-6)
