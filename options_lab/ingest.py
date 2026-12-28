"""Convert one year of end-of-day chains into typed Parquet."""

import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import QuantLib as ql

from . import freeze

DEVELOPMENT = range(2015, 2019)
VALIDATION = range(2019, 2020)
TEST = range(2020, 2024)  # opens only while the joint freeze holds
YEARS = DEVELOPMENT  # modules outside the hedging study stay on development data
PIPELINE = range(DEVELOPMENT.start, TEST.stop)  # years the data pipeline may process
# Cboe national day of mourning. Other unexpected dates must still stop ingestion.
CONFIRMED_CLOSURES = {date(2018, 12, 5)}
# Vendor snapshots dated on the 2022 exchange holidays: the index sits at the previous close
# and no session took place. Counted and dropped like a closure; any other date still stops.
HOLIDAY_SNAPSHOTS = {
    date(2022, 1, 17),
    date(2022, 2, 21),
    date(2022, 4, 15),
    date(2022, 5, 30),
    date(2022, 6, 20),
    date(2022, 7, 4),
    date(2022, 9, 5),
    date(2022, 11, 24),
    date(2022, 12, 26),
}
EARLY = {
    "2015-11-27",
    "2015-12-24",
    "2016-11-25",
    "2017-07-03",
    "2017-11-24",
    "2018-07-03",
    "2018-11-23",
    "2018-12-24",
    "2019-07-03",
    "2019-11-29",
    "2019-12-24",
    "2020-11-27",
    "2020-12-24",
    "2021-11-26",
    "2022-11-25",
    "2023-07-03",
    "2023-11-24",
}
# Vendor labelling error: from April 4 to April 16, 2019, every expiry after Good Friday
# (April 19) except the third-Friday monthlies is dated one day early. Quotes are monotone
# in the corrected dates, and each corrected date is listed outside the window.
# (first quote date, last quote date, labels after this date are shifted)
EXPIRY_SHIFTS = ((date(2019, 4, 4), date(2019, 4, 16), date(2019, 4, 19)),)
ROOT = Path(__file__).resolve().parents[1] / "data"


def sessions(year: int) -> set[date]:
    calendar = ql.UnitedStates(ql.UnitedStates.NYSE)
    day = date(year, 1, 1)
    result = set()
    while day.year == year:
        if calendar.isBusinessDay(ql.Date(day.day, day.month, day.year)):
            result.add(day)
        day += timedelta(days=1)
    return result


def period(years) -> str:
    """Name the single study period that holds `years`: development, validation or test."""
    chosen = set(years)
    if chosen and chosen <= set(DEVELOPMENT):
        return "development"
    if chosen and chosen <= set(VALIDATION):
        return "validation"
    if chosen and chosen <= set(TEST):
        freeze.check()
        return "test"
    raise ValueError(
        "Development years 2015–2018, validation year 2019 or test years 2020–2023, never mixed"
    )


def hedging_folder(root: Path, years) -> Path:
    return root / "hedging" / period(years)


def sources(root: Path, year: int) -> list[Path]:
    period([year])
    folder = root / "raw" / f"spx_eod_{year}"
    files = [folder / f"spx_eod_{year}{m:02d}.txt" for m in range(1, 13)]
    for path in files:
        if path.resolve() != path.absolute():
            raise ValueError(f"Redirected input: {path.name}")
        if not path.is_file():
            raise FileNotFoundError(path.name)
    return files


def fix_expiries(db) -> tuple[int, int]:
    """Undo EXPIRY_SHIFTS. A shifted row landing on an unshifted third-Friday key is dropped."""
    shifted = dropped = 0
    third_friday = "(isodow(expire_date) = 5 AND day(expire_date) BETWEEN 15 AND 21)"
    for first, last, after in EXPIRY_SHIFTS:
        target = f"""quote_date BETWEEN DATE '{first}' AND DATE '{last}'
            AND expire_date > DATE '{after}' AND NOT {third_friday}"""
        dropped += db.execute(f"""
            DELETE FROM quotes q WHERE {target}
                AND isodow(expire_date + 1) = 5 AND day(expire_date + 1) BETWEEN 15 AND 21
                AND EXISTS (
                SELECT 1 FROM quotes o WHERE o.quote_date = q.quote_date
                AND o.strike = q.strike AND o.expire_date = q.expire_date + 1)
        """).fetchone()[0]
        shifted += db.execute(
            f"UPDATE quotes SET expire_date = expire_date + 1 WHERE {target}"
        ).fetchone()[0]
    return shifted, dropped


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export(db, table: str, dest: Path) -> None:
    db.table(table).order("quote_date, expire_date, strike").write_parquet(
        str(dest), compression="zstd"
    )
    if db.read_parquet(str(dest)).count("*").fetchall() != db.table(table).count("*").fetchall():
        raise ValueError("Parquet row count mismatch")


def read_year(db, files: list[Path], year: int) -> dict:
    headers = set()
    for path in files:
        with path.open("rb") as stream:
            headers.add(stream.readline().strip())
    if len(headers) != 1:
        raise ValueError("Inconsistent monthly headers")
    db.execute(
        """
        CREATE TEMP TABLE quotes AS
        SELECT parse_filename(filename) AS source_file,
               trim(quote_date)::DATE AS quote_date,
               trim(quote_readtime)::TIMESTAMP AS quote_time,
               trim(quote_unixtime)::BIGINT AS epoch_seconds,
               trim(expire_date)::DATE AS expire_date,
               trim(strike)::DOUBLE AS strike,
               trim(underlying_last)::DOUBLE AS spot,
               nullif(trim(c_bid),'')::DOUBLE AS c_bid, nullif(trim(c_ask),'')::DOUBLE AS c_ask,
               nullif(trim(p_bid),'')::DOUBLE AS p_bid, nullif(trim(p_ask),'')::DOUBLE AS p_ask,
               nullif(trim(c_volume),'')::DOUBLE AS c_volume,
               nullif(trim(p_volume),'')::DOUBLE AS p_volume,
               nullif(trim(c_iv),'')::DOUBLE AS vendor_call_iv,
               nullif(trim(p_iv),'')::DOUBLE AS vendor_put_iv
        FROM read_csv(?, header=true, delim=',', all_varchar=true, normalize_names=true,
                      filename=true, strict_mode=true, union_by_name=false)
        """,
        [[str(path) for path in files]],
    )
    bad = db.execute("""
        SELECT count(*) FROM quotes
        WHERE quote_date IS NULL OR expire_date IS NULL OR quote_time IS NULL
           OR epoch_seconds IS NULL OR quote_time::DATE <> quote_date
           OR right(source_file,10) <> strftime(quote_date, '%Y%m') || '.txt'
           OR strike IS NULL OR spot IS NULL OR NOT isfinite(strike) OR NOT isfinite(spot)
           OR strike<=0 OR spot<=0 OR expire_date < quote_date
    """).fetchone()[0]
    if bad:
        raise ValueError(f"{bad} invalid keys, timestamps or month assignments")
    dates = db.execute("""
        SELECT quote_date, count(*), count(distinct spot), count(distinct quote_time),
               count(distinct epoch_seconds) FROM quotes GROUP BY quote_date ORDER BY quote_date
    """).fetchall()
    if any((ns, nt, ne) != (1, 1, 1) for _, _, ns, nt, ne in dates):
        raise ValueError("Inconsistent daily spot or snapshot time")
    excluded = {day: n for day, n, *_ in dates if day in CONFIRMED_CLOSURES | HOLIDAY_SNAPSHOTS}
    observed = {row[0] for row in dates} - excluded.keys()
    expected = sessions(year)
    if observed - expected:
        raise ValueError(f"Unexpected sessions: {sorted(observed - expected)}")
    if len({day.month for day in observed}) != 12:
        raise ValueError("A monthly file has no records")
    for day in excluded:
        db.execute("DELETE FROM quotes WHERE quote_date = ?", [day])
    shifted, dropped = fix_expiries(db)
    db.execute("ALTER TABLE quotes ADD COLUMN early_close BOOLEAN")
    db.execute(
        "UPDATE quotes SET early_close = quote_date IN (SELECT unnest(?)::DATE)", [sorted(EARLY)]
    )
    return {
        "year": year,
        "raw_rows": sum(row[1] for row in dates),
        "excluded_closures": {
            d.isoformat(): n for d, n in excluded.items() if d in CONFIRMED_CLOSURES
        },
        "excluded_holiday_snapshots": {
            d.isoformat(): n for d, n in excluded.items() if d in HOLIDAY_SNAPSHOTS
        },
        "rows": sum(row[1] for row in dates if row[0] in observed) - dropped,
        "sessions": len(observed),
        "missing_sessions": [d.isoformat() for d in sorted(expected - observed)],
        "early_closes": sorted({d.isoformat() for d in observed} & EARLY),
        "expiry_labels_shifted": shifted,
        "shifted_duplicates_dropped": dropped,
    }


def ingest(year: int, root: Path = ROOT) -> Path:
    files = sources(root, year)
    folder = root / "staging" / str(year)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        temp = Path(tmp)
        with duckdb.connect(config={"threads": 4}) as db:
            stats = read_year(db, files, year)
            export(db, "quotes", temp / "quotes.parquet")
        stats["inputs"] = {p.name: digest(p) for p in files}
        stats["sha256"] = digest(temp / "quotes.parquet")
        (temp / "manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        folder.mkdir(exist_ok=True)
        for name in ("quotes.parquet", "manifest.json"):
            (temp / name).replace(folder / name)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, choices=PIPELINE)
    print(ingest(parser.parse_args().year))
