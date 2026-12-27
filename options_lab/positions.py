"""Select the hedging study's positions and track their raw quotes.

Views expected in the DuckDB connection:
- `raw`: typed vendor quotes (staging), all strikes and expiries.
- `chains`: screened quotes eligible on the entry day.
- `parity`: parity pilot rows with one forward per date and expiry.

Sessions are raw quote dates without an early close. Entries use screened quotes.
Marks use raw quotes of the held contract on every session until exit.
"""

import argparse
import json
from pathlib import Path

import duckdb

from .ingest import ROOT, YEARS

TARGETS = {"put": 0.95, "straddle": 1.0, "call": 1.03}
TENOR, WINDOW, EXIT_DAYS, WAIT, TOLERANCE = 30, 5, 7, 3, 0.005


def load(db, years, root: Path = ROOT):
    years = sorted(set(years))
    if not years or any(y not in YEARS for y in years):
        raise ValueError("Development only: select 2015–2018")
    if years != list(range(years[0], years[-1] + 1)):
        raise ValueError("Expected consecutive years")
    for view, sub, name in (
        ("raw", "staging", "quotes"),
        ("chains", "processed", "chains"),
        ("parity", "pilot", "parity_iv"),
    ):
        files = [str(root / sub / str(y) / f"{name}.parquet") for y in years]
        missing = [f for f in files if not Path(f).exists()]
        if missing:
            raise FileNotFoundError(f"Run the earlier steps first: {missing[0]}")
        db.read_parquet(files).create_view(view)


def select(db) -> dict:
    """Create `sessions` and `positions`. Return counts of skipped entries by reason."""
    db.execute("""
        CREATE OR REPLACE TABLE sessions AS
        SELECT quote_date, row_number() OVER (ORDER BY quote_date) AS sid
        FROM (SELECT DISTINCT quote_date FROM raw WHERE NOT early_close);
    """)
    last = db.execute("SELECT max(sid) FROM sessions").fetchone()[0]
    db.execute(
        """
        CREATE OR REPLACE TABLE entries AS
        WITH slices AS (
            SELECT quote_date, expire_date, any_value(forward_price) AS forward,
                   any_value(calendar_days) AS days
            FROM parity GROUP BY ALL
        ), ranked AS (
            SELECT *, row_number() OVER (
                PARTITION BY quote_date ORDER BY abs(days - $tenor), days) AS rk
            FROM slices WHERE days BETWEEN $tenor - $window AND $tenor + $window
        )
        SELECT s.quote_date, s.sid, r.expire_date, r.forward, r.days
        FROM sessions s LEFT JOIN ranked r ON r.quote_date = s.quote_date AND r.rk = 1
        """,
        {"tenor": TENOR, "window": WINDOW},
    )
    db.execute(
        """
        CREATE OR REPLACE TABLE positions AS
        WITH kinds AS (SELECT * FROM (VALUES ('put', $put), ('straddle', $straddle),
                                             ('call', $call)) k(kind, target)),
        exits AS (
            SELECT e.quote_date, min(s.sid) AS exit_sid
            FROM entries e JOIN sessions s
              ON s.sid > e.sid AND date_diff('day', s.quote_date, e.expire_date) <= $exit_days
            GROUP BY e.quote_date
        ), strikes AS (
            SELECT e.quote_date, k.kind, c.strike, e.forward * k.target AS target,
                   row_number() OVER (PARTITION BY e.quote_date, k.kind
                       ORDER BY abs(c.strike - e.forward * k.target), c.strike) AS rk
            FROM entries e CROSS JOIN kinds k
            JOIN chains c ON c.quote_date = e.quote_date AND c.expire_date = e.expire_date
        )
        SELECT row_number() OVER (ORDER BY e.quote_date, k.kind) AS position_id,
               e.quote_date AS entry_date, e.sid AS entry_sid, x.exit_sid,
               e.expire_date, e.days AS entry_days, e.forward AS entry_forward,
               k.kind, s.strike, s.target,
               CASE
                   WHEN e.expire_date IS NULL THEN 'no_expiry'
                   WHEN x.exit_sid IS NULL OR x.exit_sid + $wait > $last THEN 'beyond_period'
                   WHEN s.strike IS NULL THEN 'no_strike'
                   WHEN abs(s.strike / s.target - 1) > $tolerance THEN 'strike_far'
               END AS skipped
        FROM entries e CROSS JOIN kinds k
        LEFT JOIN exits x USING (quote_date)
        LEFT JOIN strikes s ON s.quote_date = e.quote_date AND s.kind = k.kind AND s.rk = 1
        """,
        {
            **{k: v for k, v in TARGETS.items()},
            "exit_days": EXIT_DAYS,
            "wait": WAIT,
            "last": last,
            "tolerance": TOLERANCE,
        },
    )
    rows = db.execute(
        "SELECT kind, coalesce(skipped, 'opened'), count(*) FROM positions GROUP BY ALL ORDER BY 1, 2"
    ).fetchall()
    return {f"{kind}.{reason}": n for kind, reason, n in rows}


def track(db) -> dict:
    """Create `marks` per leg and session, then `exits` with the realized exit session."""
    db.execute(
        """
        CREATE OR REPLACE TABLE marks AS
        WITH legs AS (
            SELECT position_id, entry_sid, exit_sid, expire_date, strike, side
            FROM positions,
                 unnest(CASE kind WHEN 'put' THEN ['put'] WHEN 'call' THEN ['call']
                                  ELSE ['call', 'put'] END) AS t(side)
            WHERE skipped IS NULL
        )
        SELECT l.position_id, l.side, s.sid, s.quote_date,
               CASE l.side WHEN 'call' THEN r.c_bid ELSE r.p_bid END AS bid,
               CASE l.side WHEN 'call' THEN r.c_ask ELSE r.p_ask END AS ask,
               r.spot
        FROM legs l
        JOIN sessions s ON s.sid BETWEEN l.entry_sid AND l.exit_sid + $wait
        LEFT JOIN raw r ON r.quote_date = s.quote_date AND r.expire_date = l.expire_date
                       AND r.strike = l.strike
        """,
        {"wait": WAIT},
    )
    db.execute(
        """
        ALTER TABLE marks ADD COLUMN valid BOOLEAN;
        UPDATE marks SET valid = coalesce(bid >= 0 AND ask > 0 AND ask >= bid, false);
        CREATE OR REPLACE TABLE exits AS
        WITH ok AS (
            SELECT position_id, sid, bool_and(valid) AS valid
            FROM marks GROUP BY ALL
        )
        SELECT p.position_id, p.exit_sid AS planned_sid,
               coalesce(min(ok.sid) FILTER (WHERE ok.valid AND ok.sid >= p.exit_sid),
                        p.exit_sid + $wait) AS exit_sid,
               min(ok.sid) FILTER (WHERE ok.valid AND ok.sid >= p.exit_sid) IS NULL AS fallback,
               count(*) FILTER (WHERE NOT ok.valid AND ok.sid < p.exit_sid) AS missing_marks,
               bool_and(ok.valid) FILTER (WHERE ok.sid = p.entry_sid) AS entry_valid
        FROM positions p JOIN ok USING (position_id)
        WHERE p.skipped IS NULL
        GROUP BY p.position_id, p.entry_sid, p.exit_sid
    """.replace("$wait", str(WAIT))
    )
    db.execute("""
        DELETE FROM marks m USING exits e
        WHERE m.position_id = e.position_id AND m.sid > e.exit_sid
    """)
    return dict(
        zip(
            ("positions", "delayed_exits", "fallback_exits", "missing_marks", "invalid_entries"),
            db.execute("""
                SELECT count(*), countif(exit_sid > planned_sid AND NOT fallback),
                       countif(fallback), sum(missing_marks), countif(NOT entry_valid)
                FROM exits
            """).fetchone(),
            strict=True,
        )
    )


def run(years, root: Path = ROOT) -> dict:
    out = root / "hedging"
    out.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={"threads": 2}) as db:
        load(db, years, root)
        report = {"years": sorted(set(years)), "selection": select(db), "tracking": track(db)}
        for table in ("positions", "marks", "exits"):
            db.execute(f"COPY {table} TO '{(out / table).as_posix()}.parquet' (FORMAT parquet)")
    (out / "selection.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("years", nargs="+", type=int)
    print(json.dumps(run(parser.parse_args().years), indent=2))


if __name__ == "__main__":
    main()
