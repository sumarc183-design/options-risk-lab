"""Fit and check each expiry in a development-only parity pilot."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import duckdb
import numpy as np

from .ingest import ROOT, YEARS, digest
from .svi import calendar_gap, calibrate


def evaluate(rows):
    results = []
    previous = None
    for day, expiry, days, ks, vols in rows:
        k = np.asarray(ks)
        t = days / 365
        entry = {"date": str(day), "expiry": str(expiry), "strikes": len(k)}
        results.append(entry)
        try:
            smile = calibrate(k, vols, t)
        except RuntimeError as err:
            entry["error"] = str(err)
            previous = None
            continue
        rmse = np.sqrt(np.mean((np.sqrt(smile.variance(k) / t) - vols) ** 2))
        left, right = float(k.min()), float(k.max())
        entry.update(
            parameters=asdict(smile),
            iv_rmse=float(rmse),
            min_g=float(min(smile.density_factor(np.linspace(left, right, 201)))),
        )
        if previous is not None and previous[0] == day:
            _, prev, prev_left, prev_right = previous
            low, high = max(left, prev_left), min(right, prev_right)
            if low < high:
                entry["calendar_gap"] = calendar_gap(prev, smile, low, high)
        previous = day, smile, left, right
    return results


def near_bounds(params):
    """Flag shape parameters within 1e-5 of a search boundary."""
    return (
        abs(params["m"]) >= 0.11999
        or params["sigma"] >= 0.11999
        or abs(params["rho"]) >= 0.97999
        or params["sigma"] <= 0.00011
        or params["b"] >= 0.99999
        or params["b"] <= 0.00001
    )


def run(year: int, root: Path = ROOT):
    if year not in YEARS:
        raise ValueError("Development only: select 2015–2018")
    folder = root / "pilot" / str(year)
    path = folder / "parity_iv.parquet"
    with duckdb.connect() as db:
        rows = db.execute(
            """
            SELECT quote_date,expire_date,calendar_days,
                   list(ln(strike/forward_price) ORDER BY strike),list(iv ORDER BY strike)
            FROM read_parquet(?) GROUP BY 1,2,3 ORDER BY 1,2
        """,
            [str(path)],
        ).fetchall()
    if not rows or any(row[0].year != year for row in rows):
        raise ValueError("Unexpected pilot year or empty file")
    records = evaluate(rows)
    return save_diagnostics(folder, year, records, digest(path))


def save_diagnostics(folder, year, records, checksum):
    errors = [x["iv_rmse"] for x in records if "iv_rmse" in x]
    gaps = [x["calendar_gap"] for x in records if "calendar_gap" in x]
    summary = {
        "year": year,
        "input_sha256": checksum,
        "slices": len(records),
        "failed": len(records) - len(errors),
        "median_iv_rmse": float(np.median(errors)) if errors else None,
        "p95_iv_rmse": float(np.quantile(errors, 0.95)) if errors else None,
        "negative_density": sum(x.get("min_g", 0) < -1e-8 for x in records),
        "near_shape_bounds": sum(
            near_bounds(x["parameters"]) for x in records if "parameters" in x
        ),
        "adjacent_comparisons": len(gaps),
        "negative_calendar_gap": sum(x < -1e-8 for x in gaps),
    }
    output = json.dumps({"summary": summary, "fits": records}, indent=2, allow_nan=False)
    (folder / "svi.json").write_text(output, encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, choices=YEARS)
    print(run(parser.parse_args().year))
