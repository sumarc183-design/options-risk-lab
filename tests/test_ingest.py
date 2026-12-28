import json
from datetime import date, timedelta
from pathlib import Path

import duckdb
import pytest

from options_lab import freeze
from options_lab.ingest import fix_expiries, hedging_folder, ingest, period, sessions, sources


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


@pytest.mark.parametrize("year", [2014, 2024])
def test_guard_before_file_access(tmp_path, year):
    with pytest.raises(ValueError, match="Development"):
        ingest(year, tmp_path)
    assert not list(tmp_path.iterdir())


def test_periods_and_validation_year():
    assert period([2015, 2018]) == "development" and period([2019]) == "validation"
    for years in ([], [2018, 2019], [2019, 2020], [2024]):
        with pytest.raises(ValueError, match="Development"):
            period(years)
    assert hedging_folder(Path("d"), [2019]) == Path("d") / "hedging" / "validation"
    with pytest.raises(FileNotFoundError):  # 2019 passes the guard, then needs its files
        sources(Path("missing"), 2019)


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


def test_confirmed_closure_is_counted_but_not_exported(tmp_path):
    folder = tmp_path / "raw" / "spx_eod_2018"
    folder.mkdir(parents=True)
    trading = sorted(sessions(2018))
    for month in range(1, 13):
        days = [next(day for day in trading if day.month == month)]
        if month == 12:
            days.append(date(2018, 12, 5))
        (folder / f"spx_eod_2018{month:02d}.txt").write_text(
            "quote_date,quote_readtime,quote_unixtime,expire_date,strike,underlying_last,"
            "c_bid,c_ask,p_bid,p_ask,c_volume,p_volume,c_iv,p_iv\n"
            + "".join(f"{d},{d} 16:00,1,{d},100,100,2,2.1,2,2.1,0,0,0.2,0.2\n" for d in days)
        )
    out = ingest(2018, tmp_path)
    stats = json.loads((out / "manifest.json").read_text())
    assert stats["raw_rows"] == 13
    assert stats["rows"] == stats["sessions"] == 12
    assert stats["excluded_closures"] == {"2018-12-05": 1}
    assert "2018-12-05" not in stats["missing_sessions"]
    with duckdb.connect() as db:
        assert db.execute(
            "SELECT count(*), countif(quote_date = '2018-12-05') FROM read_parquet(?)",
            [str(out / "quotes.parquet")],
        ).fetchall() == [(12, 0)]


def test_unknown_non_session_still_fails(raw):
    jan = sources(raw, 2017)[0]
    jan.write_text(jan.read_text().replace("2017-01-03", "2017-01-08"))
    with pytest.raises(ValueError, match="Unexpected sessions"):
        ingest(2017, raw)


def test_vendor_expiry_shift_is_undone():
    db = duckdb.connect()
    db.execute("CREATE TABLE quotes (quote_date DATE, expire_date DATE, strike DOUBLE)")
    rows = [
        ("2019-04-10", "2019-04-18", 100.0),  # before Good Friday: kept
        ("2019-04-10", "2019-04-28", 100.0),  # really April 29
        ("2019-04-10", "2019-04-29", 100.0),  # really April 30: a chain, nothing dropped
        ("2019-04-10", "2019-05-16", 100.0),  # really May 17: collides with the monthly
        ("2019-04-10", "2019-05-17", 100.0),  # third-Friday monthly: kept
        ("2019-04-17", "2019-04-29", 100.0),  # outside the window: kept
    ]
    db.executemany("INSERT INTO quotes VALUES (?, ?, ?)", rows)
    assert fix_expiries(db) == (2, 1)
    got = db.execute("SELECT quote_date::VARCHAR, expire_date::VARCHAR FROM quotes ORDER BY 1, 2")
    assert got.fetchall() == [
        ("2019-04-10", "2019-04-18"),
        ("2019-04-10", "2019-04-29"),
        ("2019-04-10", "2019-04-30"),
        ("2019-04-10", "2019-05-17"),
        ("2019-04-17", "2019-04-29"),
    ]


def test_test_years_open_only_under_the_freeze(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze, "check", lambda: (_ for _ in ()).throw(freeze.NotFrozen("x")))
    with pytest.raises(freeze.NotFrozen):
        period([2020, 2023])
    with pytest.raises(freeze.NotFrozen):
        ingest(2021, tmp_path)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(freeze, "check", lambda: {})
    assert period([2020, 2023]) == "test"
    assert hedging_folder(Path("d"), [2022]) == Path("d") / "hedging" / "test"


def test_vendor_holiday_snapshots_are_counted_but_not_exported(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze, "check", lambda: {})
    folder = tmp_path / "raw" / "spx_eod_2022"
    folder.mkdir(parents=True)
    trading = sorted(sessions(2022))
    for month in range(1, 13):
        days = [next(day for day in trading if day.month == month)]
        if month == 1:
            days.append(date(2022, 1, 17))  # Martin Luther King Jr. Day
        (folder / f"spx_eod_2022{month:02d}.txt").write_text(
            "quote_date,quote_readtime,quote_unixtime,expire_date,strike,underlying_last,"
            "c_bid,c_ask,p_bid,p_ask,c_volume,p_volume,c_iv,p_iv\n"
            + "".join(f"{d},{d} 16:00,1,{d},100,100,2,2.1,2,2.1,0,0,0.2,0.2\n" for d in days)
        )
    stats = json.loads((ingest(2022, tmp_path) / "manifest.json").read_text())
    assert stats["rows"] == stats["sessions"] == 12
    assert stats["excluded_holiday_snapshots"] == {"2022-01-17": 1}
    assert stats["excluded_closures"] == {}
    (folder / "spx_eod_202202.txt").write_text(
        (folder / "spx_eod_202202.txt").read_text()
        + "2022-02-19,2022-02-19 16:00,1,2022-02-19,100,100,2,2.1,2,2.1,0,0,0.2,0.2\n"
    )
    with pytest.raises(ValueError, match="Unexpected sessions"):
        ingest(2022, tmp_path)
