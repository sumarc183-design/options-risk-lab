import pytest

from options_lab import exotics_report as er
from options_lab.exotics import MIXES, PRODUCTS

MODELS = ["black_scholes", "heston"] + [f"lsv_{m:.2f}" for m in MIXES]


def day(date, shift=0.0):
    values = {m: {p: [0.05 + shift + 0.001 * i, 1e-4] for p in PRODUCTS}
              for i, m in enumerate(MODELS)}  # fmt: skip
    spread = {p: {"all": 0.006, "mixing_line": 0.004, "lsv1_minus_lv": 0.004,
                  "bs_minus_lv": -0.002} for p in PRODUCTS}  # fmt: skip
    return {"date": date, "models": values, "spread": spread,
            "vanilla_gap_bps": {m: 2.0 for m in er.FITTED}}  # fmt: skip


def test_stress_dates_are_kept_apart():
    monthly, stress = er.split([day("2017-06-01"), day("2020-03-16"), day("2017-07-03")])
    assert [d["date"] for d in monthly] == ["2017-06-01", "2017-07-03"]
    assert [d["date"] for d in stress] == ["2020-03-16"]


def test_tables_have_one_row_per_model_and_product():
    days = [day("2017-06-01"), day("2017-07-03", 0.01)]
    assert len(er.vanilla_table(days).splitlines()) == 2 + len(er.FITTED)
    prices = er.price_table(days).splitlines()
    assert len(prices) == 2 + len(PRODUCTS)
    assert "| 5.60 |" in prices[2]  # median of 5.10 and 6.10 for Black-Scholes, in percent
    spread = er.spread_table(days).splitlines()[2]
    assert "| 60 |" in spread  # 0.006 of spot = 60 bp


def test_mixing_line_figure_is_written(tmp_path):
    er.figure_line([day("2017-06-01"), day("2017-07-03", 0.01)], tmp_path / "line.png")
    assert (tmp_path / "line.png").stat().st_size > 10_000


@pytest.mark.skipif(not (er.ROOT / "exotics" / "ssr.json").exists(), reason="step 8 not run")
def test_report_builds_from_the_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(er, "FIGURES", tmp_path)
    text = er.build()
    assert "no model passes" in text and "{" not in text.split("## 1.")[0]
