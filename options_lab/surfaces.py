"""Step 8 SSVI surfaces on snapshot dates, from the wide screen.

Snapshot dates: the first session of each month with wide data in 2015-2019, plus named stress
sessions. On each date, one expiry is kept per target tenor (the nearest, each expiry once) so
that the many short weeklies do not dominate the joint fit; the SSVI surface is then fitted with
the step 3 calibrator. Each expiry's forward and discount come from the step 1 parity inversion.
Output: data/wide/surfaces.json.
"""

import argparse
import json
from datetime import date
from pathlib import Path

import duckdb
import numpy as np

from .ingest import ROOT, digest
from .ssvi import fit_surface

TARGET_DAYS = (14, 30, 60, 90, 120, 180, 270, 365)
STRESS = (date(2015, 8, 24), date(2018, 2, 5), date(2020, 3, 16), date(2022, 6, 13))
MONTHLY_YEARS = range(2015, 2020)
MIN_STRIKES = 10


def ladder(expiries: list[tuple], targets=TARGET_DAYS) -> list[tuple]:
    """For each target tenor, the nearest expiry not yet taken, in tenor order."""
    chosen = {}
    for target in targets:
        free = [e for e in expiries if e[0] not in chosen]
        if not free:
            break
        best = min(free, key=lambda e: (abs(e[1] - target), e[1]))
        if abs(best[1] - target) <= 0.5 * target:
            chosen[best[0]] = best
    return sorted(chosen.values(), key=lambda e: e[1])


def snapshot_dates(db, path: str) -> list[date]:
    days = [
        r[0]
        for r in db.execute(
            "SELECT DISTINCT quote_date FROM read_parquet(?) ORDER BY 1", [path]
        ).fetchall()
    ]
    monthly = {}
    for d in days:
        if d.year in MONTHLY_YEARS:
            monthly.setdefault((d.year, d.month), d)
    return sorted(set(monthly.values()) | (set(STRESS) & set(days)))


def fit_day(rows) -> dict:
    """rows: (expiry, days, forward, discount, spot, [log K/F], [iv]) for one date."""
    expiries = [(r[0], r[1], r) for r in rows if len(r[5]) >= MIN_STRIKES]
    chosen = [e[2] for e in ladder([(e[0], e[1], e[2]) for e in expiries])]
    if len(chosen) < 3:
        raise ValueError("Fewer than three expiries on the ladder")
    chains = [(r[1] / 365, r[5], r[6]) for r in chosen]
    surface = fit_surface(chains)
    errors = []
    for t, ks, ivs in chains:
        smile = surface.smile(t)
        model = np.sqrt(smile.variance(np.asarray(ks)) / t)
        errors.append(float(np.sqrt(np.mean((model - np.asarray(ivs)) ** 2))))
    return {
        "spot": chosen[0][4],
        "expiries": [
            {
                "expiry": r[0].isoformat(),
                "days": r[1],
                "forward": r[2],
                "discount": r[3],
                "strikes": len(r[5]),
                "k_min": min(r[5]),
                "k_max": max(r[5]),
                "iv_rmse": e,
            }
            for r, e in zip(chosen, errors, strict=True)
        ],
        "tenors": list(surface.tenors),
        "theta": list(surface.theta),
        "rho": surface.rho,
        "eta": surface.eta,
        "gamma": surface.gamma,
    }


def run(years=range(2015, 2024), root: Path = ROOT) -> dict:
    out, failures, sources = {}, {}, {}
    with duckdb.connect() as db:
        for year in years:
            path = root / "wide" / str(year) / "parity_iv.parquet"
            quality = json.loads((path.parent / "quality.json").read_text(encoding="utf-8"))
            if quality["output_sha256"] != digest(path):
                raise ValueError(f"Stale wide inversion for {year}")
            sources[year] = quality["output_sha256"]
            for day in snapshot_dates(db, str(path)):
                rows = db.execute(
                    """SELECT expire_date, any_value(calendar_days), any_value(forward_price),
                              any_value(discount), any_value(spot),
                              list(ln(strike / forward_price) ORDER BY strike),
                              list(iv ORDER BY strike)
                       FROM read_parquet(?) WHERE quote_date = ? GROUP BY 1 ORDER BY 2""",
                    [str(path), day],
                ).fetchall()
                try:
                    out[day.isoformat()] = fit_day(rows)
                except (ValueError, RuntimeError) as error:
                    failures[day.isoformat()] = str(error)
    rmse = [e["iv_rmse"] for s in out.values() for e in s["expiries"]]
    summary = {
        "dates": len(out),
        "failures": failures,
        "median_iv_rmse": float(np.median(rmse)),
        "p95_iv_rmse": float(np.percentile(rmse, 95)),
        "median_longest_days": float(np.median([s["expiries"][-1]["days"] for s in out.values()])),
        "sources_sha256": sources,
    }
    result = {"summary": summary, "surfaces": out}
    (root / "wide" / "surfaces.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args()
    print(json.dumps(run(), indent=2))
