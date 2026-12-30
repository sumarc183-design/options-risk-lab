import numpy as np
import pytest

from options_lab import rough_report as rr


def calibration(day, h=0.1):
    grid = np.full((8, 9), 0.2).tolist()
    return {"date": day, "network": {"params": [h, 2.0, -0.9], "seconds": 10.0},
            "rough_rmse": {"network": 0.004, "simulator": 0.005, "simulator_short": 0.006},
            "heston_rmse": {"all": 0.01, "short": 0.02},
            "network_vs_simulator": {"rmse": 0.001, "mc_error": 0.001},
            "target": grid, "simulator_iv": grid, "heston_iv": grid}  # fmt: skip


def test_stress_dates_are_kept_apart():
    monthly, stress = rr.split([calibration("2017-06-01"), calibration("2020-03-16")])
    assert [c["date"] for c in monthly] == ["2017-06-01"]
    assert [c["date"] for c in stress] == ["2020-03-16"]


def test_network_table_reports_the_excess_over_label_noise():
    test = {"rmse_by_point": [0.005] * 72, "noise_by_point": [0.003] * 72}
    rows = rr.network_table({"test": test}).splitlines()
    assert len(rows) == 5 and "| 0.50 |" in rows[2] and "| 0.40 |" in rows[4]  # sqrt(.5² - .3²)


def test_fit_table_gives_median_and_quartiles():
    text = rr.fit_table([calibration("2017-06-01"), calibration("2017-07-03")])
    assert "0.50 [0.50, 0.50]" in text and "2.00 [2.00, 2.00]" in text


def test_exotic_rows_place_the_rough_price_against_the_step8_range():
    models = {m: {p: [1.0 + 0.1 * i, 0] for p in rr.PRODUCTS}
              for i, m in enumerate(rr.STEP8_MODELS)}  # fmt: skip
    step8 = {"2017-06-01": {"models": models}}
    rough = {"2017-06-01": {"prices": {p: [1.6, 0] for p in rr.PRODUCTS}}}
    row = rr.exotic_rows(rough, step8, ["2017-06-01"])[0]
    assert row["vs_lv"] == pytest.approx(0.6) and row["inside"] == 0
    assert row["spread"] == pytest.approx(0.5) and row["spread_with_rough"] == pytest.approx(0.6)


def test_fit_figure_is_written(tmp_path):
    cases = [calibration(f"201{y}-0{m}-01") for y in (5, 6) for m in (1, 2, 3)]
    rr.figure_fit(cases, tmp_path / "fit.png", day="2015-01-01")
    assert (tmp_path / "fit.png").stat().st_size > 10_000


@pytest.mark.skipif(not (rr.ROOT / "rough" / "exotics.json").exists(), reason="not run")
def test_report_builds_from_the_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(rr, "FIGURES", tmp_path)
    text = rr.build()
    assert "{" not in text and "Rough Bergomi" in text
