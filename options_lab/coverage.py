"""Check the development pipeline and measure attrition on large-move days."""

import argparse
import json
from pathlib import Path

import duckdb

from .ingest import ROOT, YEARS, digest, sessions


def movement_counts(calendar, spots, kept):
    """Count end-of-day selection against the preceding scheduled close."""
    counts = {key: {"observed": 0, "retained": 0} for key in ("below_1pct", "at_least_1pct")}
    previous = None
    for day in sorted(calendar):
        current = spots.get(day)
        if current is not None and previous is not None:
            move = abs(current - previous) / previous
            group = counts["at_least_1pct" if move >= 0.01 else "below_1pct"]
            group["observed"] += 1
            group["retained"] += int(day in kept)
        previous = current
    return counts


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(year: int, root: Path = ROOT):
    if year not in YEARS:
        raise ValueError("Development only: select 2015–2018")
    staged = root / "staging" / str(year)
    processed = root / "processed" / str(year)
    pilot = root / "pilot" / str(year)
    manifest = _load(staged / "manifest.json")
    quality = _load(processed / "quality.json")
    iv = _load(pilot / "summary.json")
    svi = _load(pilot / "svi.json")
    stats = svi["summary"]
    if any(x["year"] != year for x in (manifest, quality, iv, stats)):
        raise ValueError("Mismatched year")
    for path, hashes in [
        (staged / "quotes.parquet", [manifest["sha256"], quality["source_sha256"]]),
        (processed / "chains.parquet", [quality["output_sha256"], iv["input_sha256"]]),
        (processed / "slices.parquet", [quality["slices_sha256"]]),
        (pilot / "parity_iv.parquet", [stats["input_sha256"]]),
    ]:
        if set(hashes) != {digest(path)}:
            raise ValueError(f"Stale inputs: {path.name}")
    with duckdb.connect() as db:
        raw = db.execute(
            """
            SELECT quote_date,min(spot),count(*) FROM read_parquet(?) GROUP BY quote_date
        """,
            [str(staged / "quotes.parquet")],
        ).fetchall()
        sizes = db.execute(
            """
            SELECT quote_date,expire_date,count(*) FROM read_parquet(?) GROUP BY 1,2
        """,
            [str(processed / "chains.parquet")],
        ).fetchall()
        mismatches = db.execute(
            """
            WITH kept AS (SELECT quote_date,expire_date,strike FROM read_parquet(?)),
            fitted AS (SELECT quote_date,expire_date,strike FROM read_parquet(?))
            SELECT count(*) FROM (
                (FROM kept EXCEPT ALL FROM fitted) UNION ALL (FROM fitted EXCEPT ALL FROM kept)
            )
        """,
            [str(processed / "chains.parquet"), str(pilot / "parity_iv.parquet")],
        ).fetchone()[0]
    calendar = sessions(year)
    spots = {d: s for d, s, _ in raw}
    kept = {d for d, _, _ in sizes}
    missing = sorted(d.isoformat() for d in calendar - spots.keys())
    if not kept <= spots.keys() <= calendar or missing != manifest["missing_sessions"]:
        raise ValueError("Session mismatch")
    fits = svi["fits"]
    expected = {(str(d), str(e)): n for d, e, n in sizes}
    observed = {(x["date"], x["expiry"]): x["strikes"] for x in fits}
    if mismatches or expected != observed or len(fits) != len(sizes):
        raise ValueError("Calibration key mismatch")
    rows = sum(n for _, _, n in raw)
    pairs = sum(expected.values())
    closures = manifest.get("excluded_closures", {})
    if not (
        rows + sum(closures.values()) == manifest.get("raw_rows", rows)
        and rows == manifest["rows"] == quality["input_rows"] == sum(quality["decisions"].values())
        and pairs == quality["decisions"]["kept"] == iv["rows"] == iv["positive_ivs"]
        and len(kept) == quality["retained_sessions"]
        and len(spots) == manifest["sessions"]
        and len(sizes) == quality["retained_slices"] == iv["slices"] == stats["slices"]
        and sum("error" in x for x in fits) == stats["failed"]
        and sum("calendar_gap" in x for x in fits) == stats["adjacent_comparisons"]
        and sum(x.get("calendar_gap", 0) < -1e-8 for x in fits) == stats["negative_calendar_gap"]
        and sum(x.get("min_g", 0) < -1e-8 for x in fits) == stats["negative_density"]
    ):
        raise ValueError("Pipeline totals do not reconcile")
    return {
        "year": year,
        "expected_sessions": len(calendar),
        "sessions": len(spots),
        "missing": missing,
        "excluded_closures": closures,
        "input_rows": rows,
        "pairs": pairs,
        "retained": len(kept),
        "dropped": sorted(d.isoformat() for d in spots.keys() - kept),
        "moves": movement_counts(calendar, spots, kept),
        "rules_sha256": quality["rules_sha256"],
        "svi": stats,
    }


def compare(years, root: Path = ROOT):
    if not years or any(year not in YEARS for year in years):
        raise ValueError("Development only: select 2015–2018")
    reports = [audit(year, root) for year in sorted(set(years))]
    if len({r["rules_sha256"] for r in reports}) != 1:
        raise ValueError("Different screening rules across years")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, choices=YEARS, nargs="+")
    print(json.dumps(compare(parser.parse_args().years), indent=2))
