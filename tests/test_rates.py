from datetime import date
from math import isclose, log

import duckdb
import pytest

from options_lab import rates

OLD = 'Date,"1 Mo","3 Mo","6 Mo","1 Yr","2 Yr"\n01/05/2017,0.50,0.60,0.70,0.80,1.20\n'
NEW = 'Date,"1 Mo","2 Mo","3 Mo","6 Mo","1 Yr"\n10/16/2018,2.00,N/A,2.30,2.40,2.60\n'


def curve_db(tmp_path, text=OLD):
    path = tmp_path / "t.csv"
    path.write_text(text, encoding="utf-8")
    db = duckdb.connect()
    rates.create_curve(db, rates.parse(path))
    return db


def rate_for(db, quote, expire):
    db.execute(
        "CREATE OR REPLACE TABLE pairs AS SELECT ?::DATE AS quote_date, ?::DATE AS expire_date",
        [quote, expire],
    )
    rates.discount(db, "pairs", "out")
    return db.execute("SELECT bill_yield, discount, rate, curve_date FROM out").fetchone()


def test_parse_keeps_bills_and_skips_missing(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text(NEW, encoding="utf-8")
    rows = rates.parse(path)
    assert [round(t, 2) for _, t, _ in rows] == [30.42, 91.25, 182.5, 365.0]
    assert rows[0] == (date(2018, 10, 16), 365 / 12, 0.02)


def test_interpolation_flat_ends_and_bill_discount(tmp_path):
    db = curve_db(tmp_path)
    t1, t3 = 365 / 12, 3 * 365 / 12
    y, d, r, _ = rate_for(db, "2017-01-05", "2017-02-14")  # 40 days
    assert isclose(y, 0.005 + 0.001 * (40 - t1) / (t3 - t1))
    assert isclose(d, 1 / (1 + y * 40 / 365))
    assert isclose(r, -log(d) / (40 / 365))
    assert isclose(rate_for(db, "2017-01-05", "2017-01-12")[0], 0.005)  # below 1 Mo
    assert isclose(rate_for(db, "2017-01-05", "2018-06-01")[0], 0.008)  # beyond 1 Yr


def test_uses_last_earlier_curve_within_lag(tmp_path):
    db = curve_db(tmp_path)
    assert rate_for(db, "2017-01-09", "2017-02-09")[3] == date(2017, 1, 5)
    with pytest.raises(ValueError, match="usable Treasury curve"):
        rate_for(db, "2017-01-11", "2017-02-11")
    with pytest.raises(ValueError, match="usable Treasury curve"):
        rate_for(db, "2017-01-04", "2017-02-04")


def test_rejects_repeated_dates_and_empty_files(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text(OLD, encoding="utf-8")
    db = duckdb.connect()
    with pytest.raises(ValueError, match="Repeated"):
        rates.create_curve(db, rates.parse(path) * 2)
    path.write_text('Date,"2 Yr"\n01/05/2017,1.2\n', encoding="utf-8")
    with pytest.raises(ValueError, match="No bill yields"):
        rates.parse(path)
