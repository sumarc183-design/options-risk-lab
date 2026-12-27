from datetime import date, timedelta

import duckdb
import pytest

from options_lab.positions import load, select, track

START = date(2017, 1, 2)
EXPIRIES = {"near": START + timedelta(days=28), "far": START + timedelta(days=32)}
STRIKES = [94.0, 95.0, 96.0, 99.0, 100.0, 101.0, 102.0, 103.0, 104.0]


def build(db, *, sessions=30, early=(), invalid=(), chains_drop=(), forward=100.0):
    db.execute("""
        CREATE TABLE raw (quote_date DATE, expire_date DATE, strike DOUBLE, spot DOUBLE,
            c_bid DOUBLE, c_ask DOUBLE, p_bid DOUBLE, p_ask DOUBLE, early_close BOOLEAN);
        CREATE TABLE chains (quote_date DATE, expire_date DATE, strike DOUBLE);
        CREATE TABLE parity (quote_date DATE, expire_date DATE, forward_price DOUBLE,
            calendar_days BIGINT);
    """)
    for i in range(sessions):
        day = START + timedelta(days=i)
        for name, expiry in EXPIRIES.items():
            days = (expiry - day).days
            if days < 0:
                continue
            db.execute("INSERT INTO parity VALUES (?, ?, ?, ?)", [day, expiry, forward, days])
            for k in STRIKES:
                bad = (i, name, k) in invalid
                quote = [None, None, None, None] if bad else [1.0, 1.1, 1.0, 1.1]
                db.execute(
                    "INSERT INTO raw VALUES (?, ?, ?, 100, ?, ?, ?, ?, ?)",
                    [day, expiry, k, *quote, i in early],
                )
                if (i, k) not in chains_drop:
                    db.execute("INSERT INTO chains VALUES (?, ?, ?)", [day, expiry, k])


def opened(db, kind):
    return db.execute(
        "SELECT entry_date, expire_date, strike, entry_sid, exit_sid FROM positions "
        "WHERE kind = ? AND skipped IS NULL ORDER BY entry_date",
        [kind],
    ).fetchall()


def test_expiry_strike_and_exit_rules():
    with duckdb.connect() as db:
        build(db)
        counts = select(db)
        first = opened(db, "put")[0]
        # Day 0: 28 and 32 days are equally close to 30; the shorter expiry wins.
        assert first[1] == EXPIRIES["near"]
        # Targets 95, 100 and 103 match listed strikes.
        assert opened(db, "put")[0][2] == 95.0
        assert opened(db, "straddle")[0][2] == 100.0
        assert opened(db, "call")[0][2] == 103.0
        # Exit at the first session with at most 7 calendar days left: day 21.
        assert first[4] - first[3] == 21
        assert counts["put.opened"] == 8  # later sessions lack a 25-35 day expiry
        assert counts["put.no_expiry"] == 22


def test_positions_must_exit_and_wait_inside_the_period():
    with duckdb.connect() as db:
        build(db, sessions=24)  # day 0 exits on session 22 and may wait until 25
        counts = select(db)
        assert counts["put.beyond_period"] == 8
        assert "put.opened" not in counts


def test_ties_choose_the_lower_strike_and_far_strikes_are_skipped():
    with duckdb.connect() as db:
        build(db, forward=100.5)  # straddle target lies halfway between 100 and 101
        select(db)
        assert opened(db, "straddle")[0][2] == 100.0
    with duckdb.connect() as db:
        build(db, forward=97.5)  # nearest listed strikes, 96 and 99, are 1.5 points away
        counts = select(db)
        assert counts["straddle.strike_far"] == 8
    with duckdb.connect() as db:
        build(db, chains_drop={(0, 103.0), (0, 102.0), (0, 104.0)})
        counts = select(db)
        reasons = db.execute(
            "SELECT skipped FROM positions WHERE entry_sid = 1 AND kind = 'call'"
        ).fetchone()
        assert reasons == ("strike_far",)
        assert counts["call.strike_far"] == 1


def test_early_closes_are_not_sessions():
    with duckdb.connect() as db:
        build(db, early={5})
        select(db)
        dates = [d for (d,) in db.execute("SELECT quote_date FROM sessions").fetchall()]
        assert START + timedelta(days=5) not in dates
        assert len(dates) == 29


def test_missing_marks_delayed_and_fallback_exits():
    with duckdb.connect() as db:
        # Position from day 0 holds the near expiry and plans to exit on day 21.
        build(db, invalid={(3, "near", 95.0), (21, "near", 95.0), (22, "near", 95.0)})
        select(db)
        report = track(db)
        put = db.execute("""
            SELECT e.exit_sid, e.planned_sid, e.fallback, e.missing_marks FROM exits e
            JOIN positions p USING (position_id) WHERE p.kind = 'put' AND p.entry_sid = 1
        """).fetchone()
        assert put == (24, 22, False, 1)
        last = db.execute("""
            SELECT max(m.sid) FROM marks m JOIN positions p USING (position_id)
            WHERE p.kind = 'put' AND p.entry_sid = 1
        """).fetchone()
        assert last == (24,)
        assert report["delayed_exits"] >= 1
    with duckdb.connect() as db:
        build(db, invalid={(i, "near", 100.0) for i in range(21, 25)})
        select(db)
        track(db)
        straddle = db.execute("""
            SELECT e.exit_sid, e.fallback FROM exits e JOIN positions p USING (position_id)
            WHERE p.kind = 'straddle' AND p.entry_sid = 1
        """).fetchone()
        assert straddle == (25, True)


def test_load_rejects_test_years(tmp_path):
    with duckdb.connect() as db, pytest.raises(ValueError):
        load(db, [2018, 2019], tmp_path)
    with duckdb.connect() as db, pytest.raises(ValueError):
        load(db, [2015, 2017], tmp_path)
    with duckdb.connect() as db, pytest.raises(FileNotFoundError):
        load(db, [2017], tmp_path)
