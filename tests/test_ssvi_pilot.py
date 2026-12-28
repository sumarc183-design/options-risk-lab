import pytest

from options_lab.ssvi_pilot import evaluate, run, summarize


def test_matched_comparisons_exclude_missing_baseline():
    fits = [
        {"rmse": 0.002, "raw_rmse": 0.001, "min_g": 0.1},
        {"rmse": 0.9, "raw_rmse": None, "min_g": -0.1, "gap": 0.1, "raw_gap": None},
        {"rmse": 0.004, "raw_rmse": 0.002, "min_g": 0.1, "gap": 0.1, "raw_gap": None},
        {"rmse": 0.003, "raw_rmse": 0.003, "min_g": 0.1, "gap": 0.02, "raw_gap": -0.001},
    ]
    summary = summarize(
        [{"expiries": 4, "fits": fits}, {"expiries": 2, "fits": [], "error": "failed"}]
    )
    assert summary["total_slices"] == 6
    assert summary["failed_days"] == 1
    assert summary["common_slices"] == 3
    assert summary["median_rmse"] == 0.003
    assert summary["raw_crossings_matched"] == summary["common_calendar_pairs"] == 1
    assert summary["joint_crossings_matched"] == 0
    assert summary["negative_density"] == 1


def test_missing_baseline_and_holdout(tmp_path):
    with pytest.raises(ValueError, match="baseline keys"):
        evaluate([(1, 2, 1, [0], [0.2])], [{"date": "1", "expiry": "3", "strikes": 1}])
    with pytest.raises(ValueError, match="Development"):
        run(2024, tmp_path)
