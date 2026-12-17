"""Project daily raw SVI levels onto calendar inequalities on observed support."""

import argparse
import json
from dataclasses import asdict, replace
from itertools import groupby

import duckdb
import numpy as np
from scipy.optimize import isotonic_regression

from .ingest import ROOT, YEARS, digest
from .ssvi import Surface
from .svi import Smile


def _gap(left, right, points):
    earlier, lo, hi = left
    later, low, high = right
    start, stop = max(lo, low), min(hi, high)
    if start >= stop:
        raise ValueError("No common strike support")
    grid = np.linspace(start, stop, points)
    return float(np.min(later.variance(grid) - earlier.variance(grid)))


def project(curves, tenors):
    """Minimize the sum of squared shifts in annualized variance."""
    times = np.asarray(tenors, dtype=float)
    if (
        len(curves) != len(times)
        or not len(times)
        or not np.isfinite(times).all()
        or times[0] <= 0
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Expected ordered maturities")
    gaps = [_gap(a, b, 1001) for a, b in zip(curves[:-1], curves[1:], strict=True)]
    offsets = np.cumsum([0.0, *gaps])
    # z_i = shift_i + cumulative_gap_i must be nondecreasing.
    shifts = isotonic_regression(offsets, weights=1 / times**2).x - offsets
    return [
        (replace(smile, a=float(smile.a + change)), lo, hi)
        for (smile, lo, hi), change in zip(curves, shifts, strict=True)
    ]


def verify(curves):
    density = [float(np.min(s.density_factor(np.linspace(lo, hi, 2001)))) for s, lo, hi in curves]
    gaps = [_gap(a, b, 2001) for a, b in zip(curves[:-1], curves[1:], strict=True)]
    if not np.all(np.isfinite(density + gaps)) or min(density + gaps) < -1e-8:
        raise ValueError("Density or calendar breach on verification grid")
    return density, [None, *gaps]


def repair_day(rows, raw, joint):
    tenors = [r[2] / 365 for r in rows]
    if len(raw) != len(rows) or len(joint["fits"]) != len(rows):
        raise ValueError("Incomplete daily fit")
    for row, original, benchmark in zip(rows, raw, joint["fits"], strict=True):
        if not (
            str(row[0]) == original["date"] == joint["date"]
            and str(row[1]) == original["expiry"] == benchmark["expiry"]
            and len(row[3]) == original["strikes"] == benchmark["strikes"]
        ):
            raise ValueError("Mismatched expiry inputs")
    failure = None
    try:
        if any("error" in entry for entry in raw):
            raise ValueError("Missing raw SVI fit")
        curves = project(
            [
                (Smile(**entry["parameters"]), row[3][0], row[3][-1])
                for entry, row in zip(raw, rows, strict=True)
            ],
            tenors,
        )
        density, gaps = verify(curves)
    except ValueError as exc:
        # Keep the entire day on one coherent benchmark when projection is unsafe.
        failure = str(exc)
        s = Surface(**joint["surface"])
        curves = [(s.smile(t), r[3][0], r[3][-1]) for t, r in zip(tenors, rows, strict=True)]
        density, gaps = verify(curves)
    records = []
    for i, ((smile, _, _), row, t, entry) in enumerate(zip(curves, rows, tenors, raw, strict=True)):
        predicted = np.sqrt(smile.variance(row[3]) / t)
        rmse = float(np.sqrt(np.mean((predicted - row[4]) ** 2)))
        records.append(
            {
                "date": str(row[0]),
                "expiry": str(row[1]),
                "parameters": asdict(smile),
                "fallback": failure,
                "shift": None if failure else smile.a - entry["parameters"]["a"],
                "rmse": rmse,
                "raw_rmse": entry.get("iv_rmse"),
                "min_g": density[i],
                "gap": gaps[i],
            }
        )
    return records


def run(year, root=ROOT):
    if year not in YEARS:
        raise ValueError("Development only: select 2015–2018")
    folder = root / "pilot" / str(year)
    path = folder / "parity_iv.parquet"
    baseline = folder / "svi.json"
    joint_path = folder / "ssvi.json"
    raw = json.loads(baseline.read_text(encoding="utf-8"))
    joint = json.loads(joint_path.read_text(encoding="utf-8"))
    checksum = digest(path)
    if joint["summary"]["baseline_sha256"] != digest(baseline) or any(
        data["summary"]["input_sha256"] != checksum or data["summary"]["year"] != year
        for data in (raw, joint)
    ):
        raise ValueError("Stale surface inputs")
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
        raise ValueError("Unexpected pilot year")
    by_day = groupby(rows, key=lambda r: r[0])
    original = groupby(raw["fits"], key=lambda r: r["date"])
    records = []
    for (_, quotes), (_, fits), joint_day in zip(by_day, original, joint["days"], strict=True):
        records.extend(repair_day(list(quotes), list(fits), joint_day))
    common = [x for x in records if x["raw_rmse"] is not None]
    summary = {
        "year": year,
        "input_sha256": checksum,
        "joint_sha256": digest(joint_path),
        "slices": len(records),
        "matched": len(common),
        "fallback_days": len({x["date"] for x in records if x["fallback"]}),
        "fallback_slices": sum(x["fallback"] is not None for x in records),
        "shifted": sum(abs(x["shift"] or 0) > 1e-12 for x in records),
        "min_density": min(x["min_g"] for x in records),
        "min_calendar_gap": min(x["gap"] for x in records if x["gap"] is not None),
        "median_rmse": float(np.median([x["rmse"] for x in common])) if common else None,
        "p95_rmse": float(np.quantile([x["rmse"] for x in common], 0.95)) if common else None,
    }
    output = json.dumps({"summary": summary, "fits": records}, indent=2, allow_nan=False)
    (folder / "projected.json").write_text(output, encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, choices=YEARS, nargs="+")
    for year in sorted(set(parser.parse_args().years)):
        print(run(year), flush=True)
