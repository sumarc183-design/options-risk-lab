import pytest

from options_lab import report


def test_table_aligns_columns():
    text = report.table(["Period", "RMSE"], [["2020", 1.5]])
    assert text.splitlines() == ["| Period | RMSE |", "| --- | ---: |", "| 2020 | 1.5 |"]


def test_interval_marks_significance():
    row = {"rmse_diff": -14.55, "low": -29.6, "high": 5.5, "significant": False}
    assert report.ci(row) == "-14.6 [-29.6, +5.5]"
    assert report.ci(row | {"high": -1.0, "significant": True}).endswith("*")


def test_pick_needs_exactly_one_row():
    rows = [{"kind": "put", "period": "all"}, {"kind": "put", "period": 2020}]
    assert report.pick(rows, kind="put", period=2020)["period"] == 2020
    with pytest.raises(KeyError):
        report.pick(rows, kind="put")


def test_yearly_rows_only_for_the_test_period():
    rows = [{"period": "all"}, {"period": 2021}, {"period": 2020}]
    assert report.spans("test", rows) == ["all", 2020, 2021]
    assert report.spans("validation", rows) == ["all"]
    assert report.label("test", 2020) == "  2020" and report.label("test", "all").startswith("Test")


def test_oos_figure_is_written(tmp_path, monkeypatch):
    summary = [
        {"period": "all", "horizon": h, "rmse_m1": 30 + h, "rmse_m2": 1 + h, "rmse_heston": 10 + h}
        for h in (0, 1, 5)
    ]
    monkeypatch.setattr(report, "load", lambda period, name: {"summary": summary})
    report.figure_oos(tmp_path / "oos.png")
    assert (tmp_path / "oos.png").stat().st_size > 10_000
