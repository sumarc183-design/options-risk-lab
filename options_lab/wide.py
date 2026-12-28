"""Step 8 screen: the frozen step 1 rules with wider maturity and moneyness bounds.

The frozen `screen.sql` keeps 7-90 calendar days and strikes within 10% of spot. Exotic
products up to one year need longer maturities and deeper wings, so this module applies the
same rules with 7-400 days and |log(K/S)| <= 0.30 (spot, as at screening in step 1), then the
step 1 parity inversion. The frozen screen, its outputs and its modules are not touched.
Outputs go to data/wide/<year>/.
"""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .clean import SQL
from .ingest import PIPELINE, ROOT, digest, export, period
from .pilot import fit

MAX_DAYS = 400
MAX_LOG_MONEYNESS = 0.30
FROZEN_RULES = (
    "WHEN expire_date - quote_date NOT BETWEEN 7 AND 90 THEN 'maturity'",
    "WHEN abs(strike / spot - 1) > 0.10 + 1e-12 THEN 'moneyness'",
)
WIDE_RULES = (
    f"WHEN expire_date - quote_date NOT BETWEEN 7 AND {MAX_DAYS} THEN 'maturity'",
    f"WHEN abs(ln(strike / spot)) > {MAX_LOG_MONEYNESS} + 1e-12 THEN 'moneyness'",
)


def rules() -> str:
    """The frozen screen with the two bounds replaced, each found exactly once."""
    text = SQL.read_text(encoding="utf-8")
    for old, new in zip(FROZEN_RULES, WIDE_RULES, strict=True):
        if text.count(old) != 1:
            raise ValueError(f"Frozen rule not found exactly once: {old}")
        text = text.replace(old, new)
    return text


def screen(db) -> dict:
    db.execute(rules())
    counts = dict(
        db.execute("SELECT decision, count(*) FROM reviewed GROUP BY 1 ORDER BY 1").fetchall()
    )
    total = db.execute("SELECT count(*) FROM quotes").fetchall()[0][0]
    if total != sum(counts.values()):
        raise ValueError("Screening changed the number of input rows")
    days, slices = db.execute(
        "SELECT count(distinct quote_date), count(distinct (quote_date, expire_date)) FROM clean"
    ).fetchall()[0]
    longest = db.execute("SELECT max(calendar_days) FROM clean").fetchall()[0][0]
    return {
        "input_rows": total,
        "decisions": counts,
        "retained_sessions": days,
        "retained_slices": slices,
        "longest_kept_days": longest,
    }


def run(year: int, root: Path = ROOT) -> dict:
    period([year])
    staging = root / "staging" / str(year)
    src = staging / "quotes.parquet"
    manifest = json.loads((staging / "manifest.json").read_text(encoding="utf-8"))
    if manifest["year"] != year or manifest["sha256"] != digest(src):
        raise ValueError("Staging checksum or year mismatch")
    out = root / "wide" / str(year)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        temp = Path(tmp)
        with duckdb.connect(config={"threads": 4}) as db:
            db.read_parquet(str(src)).create_view("quotes")
            report = screen(db)
            if report["input_rows"] != manifest["rows"] or not report["retained_sessions"]:
                raise ValueError("Inconsistent input count or no usable sessions")
            export(db, "clean", temp / "chains.parquet")
            db.table("slices").order("quote_date, expire_date").write_parquet(
                str(temp / "slices.parquet")
            )
        with duckdb.connect(config={"threads": 2}) as db:
            db.read_parquet(str(temp / "chains.parquet")).create_view("quotes")
            db.read_parquet(str(temp / "slices.parquet")).create_view("diagnostics")
            inversion = fit(db)
            if inversion["rows"] != report["decisions"]["kept"]:
                raise ValueError("Missing or repeated parity inputs")
            export(db, "pilot", temp / "parity_iv.parquet")
        report.update(
            year=year,
            bounds={"max_days": MAX_DAYS, "max_abs_log_moneyness": MAX_LOG_MONEYNESS},
            source_sha256=manifest["sha256"],
            rules_sha256=hashlib.sha256(rules().encode()).hexdigest(),
            inversion=inversion,
            output_sha256=digest(temp / "parity_iv.parquet"),
        )
        (temp / "quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        out.mkdir(exist_ok=True)
        for name in ("chains.parquet", "slices.parquet", "parity_iv.parquet", "quality.json"):
            (temp / name).replace(out / name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("years", type=int, nargs="+", choices=PIPELINE)
    for y in parser.parse_args().years:
        r = run(y)
        print(y, r["retained_sessions"], "sessions,", r["retained_slices"], "slices, longest",
              r["longest_kept_days"], "days,", r["decisions"].get("kept"), "rows kept")  # fmt: skip
