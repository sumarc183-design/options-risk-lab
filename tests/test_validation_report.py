import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from options_lab import validation_report as vr
from options_lab.heston_fit import HIGH, LOW


def test_mc_tables_split_runs_and_rechecks():
    rows = [
        {"year": 2017, "steps": 16, "contracts": 100, "rmse_bps": 1.0, "max_error_bps": 3.0,
         "median_se_bps": 0.2, "outside_95": 5, "outside_4se": 1, "paths_per_second": 1e6},
        {"year": 2017, "recheck": True, "day": "2017-12-01", "tenor_days": 89, "strike": 1.03,
         "steps": 16, "replications": 20, "mean_error": -4e-5, "se": 2e-6},
    ]  # fmt: skip
    assert "5 (5.0%)" in vr.mc_table(rows) and "2017-12-01" not in vr.mc_table(rows)
    assert "| -0.40 | 0.02 | -20.0 |" in vr.recheck_table(rows)


def test_heston_stability_counts_upper_bounds_and_feller(tmp_path):
    x = np.tile((LOW + HIGH) / 2, (4, 1))
    x[:2, 3] = HIGH[3]  # xi at its upper bound on two sessions
    for period, _ in vr.PERIODS:
        folder = tmp_path / "hedging" / period
        folder.mkdir(parents=True)
        cols = dict(zip(vr.HESTON_PARAMS, x.T, strict=True))
        days = np.arange(np.datetime64("2017-01-02"), np.datetime64("2017-01-06"))
        duckdb.from_df(pd.DataFrame({"quote_date": days, **cols})).write_parquet(
            str(folder / "heston_daily.parquet")
        )
    s = vr.heston_stability(tmp_path)[0]
    assert s["upper"]["xi"] == pytest.approx(0.5) and s["any_bound"] == pytest.approx(0.5)
    assert s["feller"] == pytest.approx(np.mean(2 * x[:, 1] * x[:, 2] < x[:, 3] ** 2))
    assert s["d_rho"] == 0


def test_rough_pilot_measures_gaps_against_400_steps(tmp_path):
    base = np.full((8, 9), 0.2)
    cases = []
    for name in vr.ROUGH_CORNERS:
        for day in ("2017-06-01", "2020-03-16"):
            for steps, shift in ((100, 0.01), (400, 0.0)):
                cases.append({"name": name, "date": day, "steps": steps, "seed": 1,
                              "iv": (base + shift).tolist(), "err": np.full((8, 9), 1e-3).tolist()})  # fmt: skip
    (tmp_path / "rough").mkdir()
    (tmp_path / "rough" / "pilot.json").write_text(json.dumps({"cases": cases}))
    rows = vr.rough_pilot(tmp_path)
    assert len(rows) == 6 and all(r["median"] == pytest.approx(0.01) for r in rows)
    assert all(r["beyond"] == 1.0 for r in rows)  # 0.01 > 3 * sqrt(2) * 0.001


@pytest.mark.skipif(not (vr.ROOT / "rough" / "pilot.json").exists(), reason="not run")
def test_report_builds_from_the_outputs():
    text = vr.build()
    assert "{" not in text.replace("{summary", "").replace("{deltas", "").replace("{pilot", "")
    assert "## 6. Findings" in text and "F12" in text
