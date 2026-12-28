from math import exp

import duckdb
import pytest

from options_lab.black_scholes import European
from options_lab.pilot import fit, run


def test_recover_synthetic_smile_and_forward():
    days, rate, dividend = 60, 0.045, 0.018
    maturity = days / 365
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE quotes (quote_date DATE, expire_date DATE, spot DOUBLE, strike DOUBLE,
                calendar_days INTEGER, c_mid DOUBLE, p_mid DOUBLE, c_bid DOUBLE,
                c_ask DOUBLE,p_bid DOUBLE,p_ask DOUBLE,vendor_call_iv DOUBLE,vendor_put_iv DOUBLE);
            CREATE TABLE diagnostics AS SELECT date '2017-01-03' quote_date,
                date '2017-03-04' expire_date, 0.95 discount_min, 1.0 discount_max
        """)
        for k in range(90, 111, 2):
            vol = 0.2 + 0.001 * (100 - k)
            call, put = [
                European(s, 100, k, maturity, rate, dividend).price(vol) for s in ("call", "put")
            ]
            db.execute(
                """
                INSERT INTO quotes VALUES ('2017-01-03','2017-03-04',100,?,?,?,?,?,?,?,?,?,?)
            """,
                [k, days, call, put, call - 0.01, call + 0.01, put - 0.01, put + 0.01, vol, vol],
            )
        result = fit(db)
        assert result["rows"] == result["positive_ivs"] == 11
        assert result["discount_projections"] == 0
        for k, side, iv, forward in db.execute(
            "SELECT strike, side, iv, forward_price FROM pilot"
        ).fetchall():
            assert iv == pytest.approx(0.2 + 0.001 * (100 - k), abs=1e-10)
            assert forward == pytest.approx(100 * exp((rate - dividend) * maturity), abs=1e-10)
            assert side == ("call" if k >= forward else "put")


def test_pilot_rejects_reserved_year(tmp_path):
    with pytest.raises(ValueError, match="Development"):
        run(2020, tmp_path)
