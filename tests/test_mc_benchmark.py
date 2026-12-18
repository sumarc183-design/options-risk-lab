import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from options_lab import mc_benchmark as benchmark
from options_lab.heston_fit import Chain


def test_separated_price_and_forward_diagnostics():
    records = [
        {
            "errors": [0.0001, -0.0005],
            "se": [0.0001, 0.0001],
            "forward_error": 0.0,
            "forward_se": 0.01,
        }
    ]
    stats = benchmark.summarize(records, 2.0, 1000, 16)
    assert stats["mae_bps"] == pytest.approx(3.0)
    assert stats["contracts"] == 2
    assert stats["outside_95"] == stats["outside_4se"] == 1
    assert stats["forward_outside_4se"] == 0
    assert stats["paths_per_second"] == 500


def test_recheck_only_outliers_on_fresh_paths(monkeypatch):
    def measure(case, paths, steps, seed):
        return {"errors": [0.0, 1.0 / steps + seed % 2]}

    monkeypatch.setattr(benchmark, "measure", measure)
    records = [
        {
            "day": "synthetic",
            "tenor_days": 30,
            "strikes": [1.0, 1.1],
            "errors": [0.1, 0.5],
            "se": [0.1, 0.1],
        }
    ]
    with ThreadPoolExecutor(max_workers=1) as pool:
        results = benchmark.recheck([None], records, 1024, [16, 64], pool)
    assert [r["steps"] for r in results] == [16, 64, 128]
    assert all(r["replications"] == 20 and r["strike"] == 1.1 for r in results)
    assert results[0]["mean_error"] == pytest.approx(0.5625)
    assert results[0]["se"] == pytest.approx((0.25 / 19) ** 0.5)


def test_refuse_reserved_years_or_ambiguous_grid(tmp_path):
    with pytest.raises(ValueError, match="Development"):
        benchmark.run(2019, tmp_path)
    with pytest.raises(ValueError, match="settings"):
        benchmark.run(2017, tmp_path, levels=(1, 1))
    assert not list(tmp_path.iterdir())


def test_native_benchmark_round_trip(tmp_path, monkeypatch):
    pytest.importorskip("options_lab._qe", exc_type=ModuleNotFoundError)
    model = benchmark.Heston(0.04, 2, 0.06, 0, -0.5)
    strikes = np.array([0.95, 1, 1.05])
    ref = model.prices(1, strikes, 0.25)
    chain = Chain(0.25, strikes, ref, np.ones(3))
    cases = [("2017-01-03", model, chain, ref)]
    monkeypatch.setattr(benchmark, "load_cases", lambda year, root: (cases, "synthetic"))
    dest = tmp_path / "pilot" / "2017" / "mc.json"
    dest.parent.mkdir(parents=True)
    report = benchmark.run(2017, tmp_path, paths=100, levels=[64, 16])
    assert json.loads(dest.read_text()) == report
    assert [r["summary"]["steps"] for r in report["runs"]] == [16, 64]
    assert report["runs"][0]["summary"]["rmse_bps"] < 1e-10
    assert not report["coarse_rechecks"]
