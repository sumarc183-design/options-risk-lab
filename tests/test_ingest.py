import json
from datetime import timedelta

import duckdb
import pytest

from options_lab.ingest import ingest, sessions, sources


@pytest.fixture
def raw(tmp_path):
    folder = tmp_path / "raw" / "spx_eod_2017"
    folder.mkdir(parents=True)
    days = sorted(sessions(2017))
    for month in range(1, 13):
        d = next(day for day in days if day.month == month)
        (folder / f"spx_eod_2017{month:02d}.txt").write_text(
            "[QUOTE_DATE], [QUOTE_READTIME], [QUOTE_UNIXTIME], [EXPIRE_DATE], [STRIKE], "
            "[UNDERLYING_LAST], [C_BID], [C_ASK], [P_BID], [P_ASK], [C_VOLUME], "
            "[P_VOLUME], [C_IV], [P_IV]\n"
            f"{d}, {d} 16:00, 123, {d + timedelta(days=30)}, 100, 100, "
            "2, 2.1, 2, 2.1, , 0, , 0.22\n",
            encoding="utf-8",
        )
    return tmp_path


@pytest.mark.parametrize("year", [2014, 2019, 2020, 2021, 2022, 2023])
def test_guard_before_file_access(tmp_path, year):
    with pytest.raises(ValueError, match="Development"):
        ingest(year, tmp_path)
    assert not list(tmp_path.iterdir())


def test_complete_read_and_rerun(raw):
    folder = ingest(2017, raw)
    stats = json.loads((folder / "manifest.json").read_text())
    assert stats["rows"] == stats["sessions"] == len(stats["inputs"]) == 12
    assert len(stats["missing_sessions"]) == 239
    assert stats["early_closes"] == ["2017-07-03"]
    with duckdb.connect() as db:
        assert db.execute(
            "SELECT DISTINCT c_volume,p_volume FROM read_parquet(?)",
            [str(folder / "quotes.parquet")],
        ).fetchall() == [(None, 0)]
    assert ingest(2017, raw) == folder


def test_bad_month_preserves_previous_run(raw):
    folder = ingest(2017, raw)
    previous = (folder / "quotes.parquet").read_bytes()
    jan, feb, *_ = sources(raw, 2017)
    jan.write_bytes(feb.read_bytes())
    with pytest.raises(ValueError, match="month"):
        ingest(2017, raw)
    assert (folder / "quotes.parquet").read_bytes() == previous


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="201701"):
        ingest(2017, tmp_path)
