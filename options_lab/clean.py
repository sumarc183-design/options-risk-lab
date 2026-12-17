"""Apply development-only quote and static arbitrage filters."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .ingest import ROOT, YEARS, digest, export

SQL = Path(__file__).with_name("screen.sql")


def screen(db) -> dict:
    db.execute(SQL.read_text(encoding="utf-8"))
    counts = dict(
        db.execute("SELECT decision,count(*) FROM reviewed GROUP BY 1 ORDER BY 1").fetchall()
    )
    total = db.execute("SELECT count(*) FROM quotes").fetchall()[0][0]
    if total != sum(counts.values()):
        raise ValueError("Screening changed the number of input rows")
    days, expiries = db.execute(
        "SELECT count(distinct quote_date),count(distinct (quote_date,expire_date)) FROM clean"
    ).fetchall()[0]
    flags = db.execute("""
        SELECT countif(monotonicity), countif(slope), countif(convexity), countif(parity)
        FROM slices WHERE strikes >= 10
    """).fetchall()[0]
    fields = ("monotonicity", "slope", "convexity", "parity")
    return {
        "input_rows": total,
        "decisions": counts,
        "retained_sessions": days,
        "retained_slices": expiries,
        "slice_flags": dict(zip(fields, flags, strict=True)),
    }


def clean(year: int, root: Path = ROOT) -> Path:
    if year not in YEARS:
        raise ValueError("Development only: select 2015–2018")
    staging = root / "staging" / str(year)
    src = staging / "quotes.parquet"
    manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    if manifest["year"] != year or manifest["sha256"] != digest(src):
        raise ValueError("Staging checksum or year mismatch")
    folder = root / "processed" / str(year)
    folder.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        temp = Path(tmp)
        with duckdb.connect(config={"threads": 4}) as db:
            db.read_parquet(str(src)).create_view("quotes")
            result = screen(db)
            if result["input_rows"] != manifest["rows"] or not result["retained_sessions"]:
                raise ValueError("Inconsistent input count or no usable sessions")
            export(db, "clean", temp / "chains.parquet")
            db.table("slices").order("quote_date, expire_date").write_parquet(
                str(temp / "slices.parquet")
            )
            decisions = db.execute("""
                SELECT quote_date,decision,count(*) FROM reviewed
                GROUP BY 1,2 ORDER BY 1,2
            """).fetchall()
            by_day = {d: {"missing_session": 0} for d in manifest["missing_sessions"]}
            for day, reason, count in decisions:
                by_day.setdefault(day.isoformat(), {})[reason] = count
        result.update(
            year=year,
            source_sha256=manifest["sha256"],
            rules_sha256=digest(SQL),
            output_sha256=digest(temp / "chains.parquet"),
            slices_sha256=digest(temp / "slices.parquet"),
            by_day=by_day,
        )
        (temp / "quality.json").write_text(
            json.dumps(result, indent=2, sort_keys=True), encoding="utf-8"
        )
        folder.mkdir(exist_ok=True)
        for name in ("chains.parquet", "slices.parquet", "quality.json"):
            (temp / name).replace(folder / name)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, choices=YEARS)
    print(clean(parser.parse_args().year))
