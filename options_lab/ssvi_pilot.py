"""Measure the cost of fitting expiries jointly against the original SVI pilot."""

import argparse
import json
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

import duckdb
import numpy as np

from .ingest import ROOT, YEARS, digest
from .ssvi import fit_surface
from .svi import calendar_gap


def evaluate(rows, baseline):
    by_key = {(x["date"], x["expiry"]): x for x in baseline}
    if len(by_key) != len(baseline) or len(rows) != len(baseline):
        raise ValueError("Mismatched baseline size")
    days = []
    for day, group in groupby(rows, key=lambda row: row[0]):
        slices = list(group)
        chains = [
            (days_left / 365, np.asarray(k), np.asarray(iv)) for _, _, days_left, k, iv in slices
        ]
        old = [by_key.pop((str(day), str(row[1])), None) for row in slices]
        if any(
            b is None or b["strikes"] != len(row[3]) for row, b in zip(slices, old, strict=True)
        ):
            raise ValueError("Mismatched baseline keys or strikes")
        record = {"date": str(day), "expiries": len(chains), "fits": []}
        days.append(record)
        try:
            surface = fit_surface(chains)
        except RuntimeError as err:
            record["error"] = str(err)
            continue
        record["surface"] = asdict(surface)
        previous = None
        for row, (t, k, iv), before in zip(slices, chains, old, strict=True):
            smile = surface.smile(t)
            diff = np.sqrt(smile.variance(k) / t) - iv
            result = {
                "expiry": str(row[1]),
                "strikes": len(k),
                "rmse": float(np.sqrt(np.mean(diff**2))),
                "raw_rmse": before.get("iv_rmse"),
                "min_g": float(np.min(smile.density_factor(np.linspace(k[0], k[-1], 201)))),
            }
            if previous is not None:
                other, lo, hi = previous
                left, right = max(lo, k[0]), min(hi, k[-1])
                if left < right:
                    result["gap"] = calendar_gap(other, smile, left, right)
                    result["raw_gap"] = before.get("calendar_gap")
            previous = smile, k[0], k[-1]
            record["fits"].append(result)
    return days


def summarize(days):
    fits = [fit for day in days for fit in day["fits"]]
    common = [x for x in fits if x["raw_rmse"] is not None]
    gaps = [x for x in fits if x.get("raw_gap") is not None]
    summary = {
        "sessions": len(days),
        "failed_days": sum("error" in day for day in days),
        "total_slices": sum(d["expiries"] for d in days),
        "fitted_slices": len(fits),
        "negative_density": sum(x["min_g"] < -1e-8 for x in fits),
        "all_calendar_pairs": sum("gap" in x for x in fits),
        "calendar_crossings": sum(x.get("gap", 0) < -1e-8 for x in fits),
        "common_slices": len(common),
        "common_calendar_pairs": len(gaps),
        "raw_crossings_matched": sum(x["raw_gap"] < -1e-8 for x in gaps),
        "joint_crossings_matched": sum(x["gap"] < -1e-8 for x in gaps),
        "shape_at_limit": sum(
            abs(s["rho"]) >= 0.99499
            or s["gamma"] >= 0.49999
            or s["gamma"] <= 0.01001
            or s["eta"] >= 1.39999
            or s["eta"] <= 0.00002
            for s in (d["surface"] for d in days if "surface" in d)
        ),
    }
    for field in ("raw_rmse", "rmse"):
        errors = [x[field] for x in common]
        summary[f"median_{field}"] = float(np.median(errors)) if errors else None
        summary[f"p95_{field}"] = float(np.quantile(errors, 0.95)) if errors else None
    return summary


def run(year: int, root: Path = ROOT):
    if year not in YEARS:
        raise ValueError("Development only: select 2015–2018")
    folder = root / "pilot" / str(year)
    path = folder / "parity_iv.parquet"
    baseline = json.loads((folder / "svi.json").read_text(encoding="utf-8"))
    checksum = digest(path)
    if baseline["summary"]["input_sha256"] != checksum or baseline["summary"]["year"] != year:
        raise ValueError("Stale SVI baseline")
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
    days = evaluate(rows, baseline["fits"])
    summary = summarize(days)
    summary.update(year=year, input_sha256=checksum, baseline_sha256=digest(folder / "svi.json"))
    output = json.dumps({"summary": summary, "days": days}, allow_nan=False, indent=2)
    (folder / "ssvi.json").write_text(output, encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, choices=YEARS, nargs="+")
    for year in sorted(set(parser.parse_args().years)):
        print(run(year), flush=True)
