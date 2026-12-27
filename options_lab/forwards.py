"""Daily forward of each held expiry, from raw quotes and the Treasury discount.

The held slice can fail the screens on a given day, so the parity pilot has no forward
then. Parity at strike K gives F = K + (C - P) / D. Each day, F is the median over the
NEAREST strikes to spot whose call and put both have a positive bid, ask >= bid and a
relative spread of at most MAX_SPREAD. Near the money C - P is small, so an error on D
moves F very little. The pilot forward, where it exists, serves as a check.

Views expected in the DuckDB connection:
- `raw`: typed vendor quotes (staging).
- `held`: quote_date and expire_date of every mark of a held position.
- `curve`: Treasury bill yields (see rates.py).
- `parity` (optional for the check): parity pilot rows.
"""

import argparse
import json
from pathlib import Path

import duckdb

from . import rates
from .ingest import ROOT, YEARS

NEAREST, MIN_STRIKES, MAX_SPREAD = 6, 3, 0.20


def estimate(db) -> dict:
    """Create table `forwards`. Raise if a held pair has too few usable strikes."""
    rates.discount(db, "held", "held_rates")
    db.execute(
        """
        CREATE OR REPLACE TABLE forwards AS
        WITH q AS (
            SELECT r.quote_date, r.expire_date, r.strike, r.spot, h.discount,
                   r.strike + ((r.c_bid + r.c_ask) - (r.p_bid + r.p_ask)) / 2 / h.discount AS f
            FROM raw r JOIN held_rates h USING (quote_date, expire_date)
            WHERE NOT r.early_close AND r.c_bid > 0 AND r.p_bid > 0
              AND r.c_ask >= r.c_bid AND r.p_ask >= r.p_bid
              AND r.c_ask - r.c_bid <= $spread * (r.c_ask + r.c_bid) / 2
              AND r.p_ask - r.p_bid <= $spread * (r.p_ask + r.p_bid) / 2
        ), ranked AS (
            SELECT *, row_number() OVER (
                PARTITION BY quote_date, expire_date ORDER BY abs(strike - spot), strike) AS rk
            FROM q
        ), fitted AS (
            SELECT quote_date, expire_date, median(f) AS forward, count(*) AS strikes,
                   (max(f) - min(f)) / median(f) * 1e4 AS range_bp, any_value(spot) AS spot
            FROM ranked WHERE rk <= $nearest GROUP BY ALL
        )
        SELECT h.quote_date, h.expire_date, f.forward, f.spot, h.discount, h.rate,
               h.bill_yield, h.curve_date, coalesce(f.strikes, 0) AS strikes, f.range_bp
        FROM held_rates h LEFT JOIN fitted f USING (quote_date, expire_date)
        ORDER BY expire_date, quote_date
        """,
        {"spread": MAX_SPREAD, "nearest": NEAREST},
    )
    pairs, short, worst, median_range = db.execute(
        "SELECT count(*), countif(strikes < $m), max(range_bp), median(range_bp) FROM forwards",
        {"m": MIN_STRIKES},
    ).fetchone()
    if short:
        raise ValueError(f"{short} held pairs with fewer than {MIN_STRIKES} usable strikes")
    return {"pairs": pairs, "median_range_bp": median_range, "max_range_bp": worst}


def check(db) -> dict:
    """Compare with the parity pilot forward and discount where the slice was screened."""
    n, gap, gap99, gap_max, spread = db.execute("""
        WITH p AS (
            SELECT quote_date, expire_date, any_value(forward_price) AS pf,
                   any_value(discount) AS pd, any_value(calendar_days) AS dte
            FROM parity GROUP BY ALL
        ), j AS (
            SELECT abs(f.forward / p.pf - 1) * 1e4 AS gap,
                   (-ln(p.pd) / (p.dte / 365) - f.rate) * 1e4 AS spread
            FROM forwards f JOIN p USING (quote_date, expire_date)
        )
        SELECT count(*), median(gap), quantile_cont(gap, 0.99), max(gap), median(spread) FROM j
    """).fetchone()
    return {
        "pilot_pairs": n,
        "median_gap_bp": gap,
        "p99_gap_bp": gap99,
        "max_gap_bp": gap_max,
        "median_parity_minus_treasury_rate_bp": spread,
    }


def run(years, root: Path = ROOT) -> dict:
    years = sorted(set(years))
    if not years or any(y not in YEARS for y in years):
        raise ValueError("Development only: select 2015–2018")
    out = root / "hedging"
    with duckdb.connect(config={"threads": 2}) as db:
        db.read_parquet(
            [str(root / "staging" / str(y) / "quotes.parquet") for y in years]
        ).create_view("raw")
        db.read_parquet(
            [str(root / "pilot" / str(y) / "parity_iv.parquet") for y in years]
        ).create_view("parity")
        db.read_parquet(str(root / "rates" / "curve.parquet")).create_view("curve")
        db.execute(f"""
            CREATE VIEW held AS
            SELECT DISTINCT m.quote_date, p.expire_date
            FROM '{(out / "marks.parquet").as_posix()}' m
            JOIN '{(out / "positions.parquet").as_posix()}' p USING (position_id)
        """)
        report = {"years": years, "estimate": estimate(db), "check": check(db)}
        db.execute(f"COPY forwards TO '{(out / 'forwards.parquet').as_posix()}' (FORMAT parquet)")
    (out / "forwards.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("years", nargs="+", type=int)
    print(json.dumps(run(parser.parse_args().years), indent=2))
