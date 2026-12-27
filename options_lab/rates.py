"""US Treasury daily par yield curve: download, parse and interpolate.

Source: U.S. Department of the Treasury, "Daily Treasury Par Yield Curve Rates".
Works of the U.S. Government are in the public domain (17 U.S.C. 105).

Only bill tenors (one year or less) are kept. Bill yields are bond-equivalent,
so a tenor of tau years discounts with D = 1 / (1 + y * tau). Yields are interpolated
linearly in calendar days between tenors and held flat outside them. A quote date
without a curve (bond market closed) uses the last earlier curve.
"""

import argparse
import csv
import hashlib
import json
import time
import urllib.request
from datetime import date, datetime
from pathlib import Path

import duckdb

from .ingest import ROOT

URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
TENORS = {"1 Mo": 1, "2 Mo": 2, "3 Mo": 3, "4 Mo": 4, "6 Mo": 6, "1 Yr": 12}
MAX_LAG = 5  # calendar days between a quote date and the curve it uses


def download(year: int, folder: Path, attempts: int = 5) -> Path:
    path = folder / f"treasury_{year}.csv"
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(URL.format(year=year), headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
            break
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    path.write_bytes(body)
    return path


def parse(path: Path) -> list[tuple[date, float, float]]:
    """Return (curve_date, tenor_days, yield) rows, yields as decimals."""
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for record in csv.DictReader(handle):
            day = datetime.strptime(record["Date"], "%m/%d/%Y").date()
            for column, months in TENORS.items():
                value = (record.get(column) or "").strip()
                if value and value != "N/A":
                    rows.append((day, months * 365 / 12, float(value) / 100))
    if not rows:
        raise ValueError(f"No bill yields in {path}")
    return rows


def create_curve(db, rows) -> None:
    db.execute("CREATE OR REPLACE TABLE curve (curve_date DATE, tenor DOUBLE, yield DOUBLE)")
    db.executemany("INSERT INTO curve VALUES (?, ?, ?)", rows)
    dupes = db.execute(
        "SELECT count(*) FROM (SELECT 1 FROM curve GROUP BY curve_date, tenor HAVING count(*) > 1)"
    ).fetchone()[0]
    if dupes:
        raise ValueError("Repeated curve dates")


def discount(db, pairs: str, out: str) -> None:
    """Create table `out` with discount and continuous rate for each row of `pairs`.

    `pairs` must expose quote_date and expire_date. Raise if a curve is missing or stale.
    """
    db.execute(f"""
        CREATE OR REPLACE TABLE {out} AS
        WITH p AS (
            SELECT DISTINCT quote_date, expire_date,
                   (expire_date - quote_date)::DOUBLE AS dte
            FROM {pairs}
        ), dated AS (
            SELECT p.*, max(c.curve_date) AS curve_date
            FROM p LEFT JOIN (SELECT DISTINCT curve_date FROM curve) c
                ON c.curve_date <= p.quote_date
            GROUP BY ALL
        ), bracket AS (
            SELECT d.quote_date, d.expire_date, d.dte, d.curve_date,
                   arg_max(c.yield, c.tenor) FILTER (WHERE c.tenor <= d.dte) AS y_lo,
                   max(c.tenor) FILTER (WHERE c.tenor <= d.dte) AS t_lo,
                   arg_min(c.yield, c.tenor) FILTER (WHERE c.tenor > d.dte) AS y_hi,
                   min(c.tenor) FILTER (WHERE c.tenor > d.dte) AS t_hi
            FROM dated d LEFT JOIN curve c USING (curve_date)
            GROUP BY ALL
        ), rates AS (
            SELECT *, CASE
                WHEN t_lo IS NULL THEN y_hi
                WHEN t_hi IS NULL THEN y_lo
                ELSE y_lo + (y_hi - y_lo) * (dte - t_lo) / (t_hi - t_lo)
            END AS bill_yield
            FROM bracket
        )
        SELECT quote_date, expire_date, curve_date, bill_yield,
               1 / (1 + bill_yield * dte / 365) AS discount,
               ln(1 + bill_yield * dte / 365) / (dte / 365) AS rate
        FROM rates
    """)
    bad = db.execute(f"""
        SELECT count(*) FROM {out}
        WHERE curve_date IS NULL OR quote_date - curve_date > {MAX_LAG}
           OR bill_yield IS NULL OR expire_date <= quote_date
    """).fetchone()[0]
    if bad:
        raise ValueError(f"{bad} pairs without a usable Treasury curve")


def run(years, root: Path = ROOT) -> dict:
    folder = root / "rates"
    files = [download(y, folder) for y in sorted(set(years))]
    rows = [r for f in files for r in parse(f)]
    with duckdb.connect() as db:
        create_curve(db, rows)
        db.execute(f"COPY curve TO '{(folder / 'curve.parquet').as_posix()}' (FORMAT parquet)")
        days, first, last = db.execute(
            "SELECT count(DISTINCT curve_date), min(curve_date), max(curve_date) FROM curve"
        ).fetchone()
    report = {
        "source": "U.S. Treasury Daily Par Yield Curve Rates (public domain)",
        "curve_days": days,
        "first": str(first),
        "last": str(last),
        "files_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    }
    (folder / "curve.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, nargs="+")
    print(run(parser.parse_args().years))
