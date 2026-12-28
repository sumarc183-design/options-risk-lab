from datetime import date
from math import isclose

import duckdb
import pytest

from options_lab import forwards

QUOTE, EXPIRE = date(2017, 3, 1), date(2017, 3, 31)
YIELD = 0.01
D = 1 / (1 + YIELD * 30 / 365)


def build(forward=2300.0, spot=2290.0, strikes=range(2250, 2345, 5), wide=(), early=False):
    db = duckdb.connect()
    db.execute(
        "CREATE TABLE curve AS SELECT DATE '2017-03-01' AS curve_date, 365/12 AS tenor, ? AS yield",
        [YIELD],
    )
    rows = []
    for k in strikes:
        put = 20.0 + max(k - forward, 0)
        call = put + D * (forward - k)
        half = 0.3 * call if k in wide else 0.05
        rows.append(
            (QUOTE, EXPIRE, float(k), spot, call - half, call + half, put - 0.05, put + 0.05, early)
        )
    db.execute(
        "CREATE TABLE raw (quote_date DATE, expire_date DATE, strike DOUBLE, spot DOUBLE, "
        "c_bid DOUBLE, c_ask DOUBLE, p_bid DOUBLE, p_ask DOUBLE, early_close BOOLEAN)"
    )
    db.executemany("INSERT INTO raw VALUES (?,?,?,?,?,?,?,?,?)", rows)
    db.execute("CREATE VIEW held AS SELECT DISTINCT quote_date, expire_date FROM raw")
    return db


def test_recovers_forward_and_discount():
    db = build()
    report = forwards.estimate(db)
    f, d, n = db.execute("SELECT forward, discount, strikes FROM forwards").fetchone()
    assert isclose(f, 2300.0, rel_tol=1e-12) and isclose(d, D) and n == forwards.NEAREST
    assert report["pairs"] == 1 and report["max_range_bp"] < 1e-8


def test_wide_quotes_are_ignored():
    db = build(wide=(2290,), forward=2300.0)
    db.execute("UPDATE raw SET c_bid = c_bid + 40 WHERE strike = 2290")  # bad mid, wide spread
    forwards.estimate(db)
    f, n = db.execute("SELECT forward, strikes FROM forwards").fetchone()
    assert isclose(f, 2300.0, rel_tol=1e-12) and n == forwards.NEAREST


def test_too_few_strikes_or_early_close_raise():
    with pytest.raises(ValueError, match="fewer than"):
        forwards.estimate(build(strikes=(2285, 2290)))
    with pytest.raises(ValueError, match="fewer than"):
        forwards.estimate(build(early=True))


def test_missing_curve_raises():
    db = build()
    db.execute("UPDATE curve SET curve_date = curve_date - 10")
    with pytest.raises(ValueError, match="Treasury curve"):
        forwards.estimate(db)


def test_check_against_pilot():
    db = build()
    forwards.estimate(db)
    db.execute(
        "CREATE TABLE parity AS SELECT ?::DATE AS quote_date, ?::DATE AS expire_date, "
        "2300.23 AS forward_price, ? AS discount, 30 AS calendar_days",
        [QUOTE, EXPIRE, D * (1 - 1e-4)],
    )
    report = forwards.check(db)
    assert report["pilot_pairs"] == 1 and isclose(report["median_gap_bp"], 1.0, rel_tol=1e-3)
    assert 0 < report["median_parity_minus_treasury_rate_bp"] < 20


def test_run_refuses_test_years(tmp_path):
    for years in ([2024], [2018, 2019], [2019, 2020]):
        with pytest.raises(ValueError, match="Development"):
            forwards.run(years, tmp_path)
