"""Check the native pricer on the monthly Heston development sample."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, median, stdev
from time import perf_counter

import numpy as np

from .heston import Heston
from .heston_fit import monthly_quotes, select
from .ingest import ROOT, YEARS, digest
from .monte_carlo import simulate


def load_cases(year, root=ROOT):
    if year not in YEARS:
        raise ValueError("Development only: select 2015–2018")
    folder = root / "pilot" / str(year)
    groups, source = monthly_quotes(year, root)
    fit_path = folder / "heston.json"
    baseline = json.loads(fit_path.read_text(encoding="utf-8"))
    summary = baseline["summary"]
    if summary["year"] != year or summary["input_sha256"] != source:
        raise ValueError("Stale Heston calibration")
    if not groups or groups.keys() != baseline["fits"].keys():
        raise ValueError("Incomplete monthly sample")
    cases = []
    for day, quotes in groups.items():
        fit = baseline["fits"][day]
        if not fit.get("integration_ok"):
            raise ValueError(f"No verified Fourier fit for {day}")
        chains = select(quotes)
        if [round(c.t * 365) for c in chains] != fit["tenors_days"] or sum(
            len(c.strikes) for c in chains
        ) != fit["contracts"]:
            raise ValueError(f"Contract selection changed for {day}")
        model = Heston(**fit["parameters"])
        order = fit["integration_checks"][-1]["reference"]
        for c in chains:
            reference = model.prices(1, c.strikes, c.t, order=order)
            cases.append((day, model, c, reference))
    return cases, digest(fit_path)


def measure(case, paths, steps, seed):
    day, model, chain, reference = case
    result = simulate(model, 1, chain.strikes, chain.t, paths=paths, steps=steps, seed=seed)
    diff = np.array(result.prices) - reference
    errors = np.asarray(result.errors)
    if not np.all(np.isfinite([diff, errors])) or np.any(errors < 0):
        raise ArithmeticError("Invalid price or standard error")
    return {
        "day": day,
        "tenor_days": round(365 * chain.t),
        "seed": seed,
        "strikes": chain.strikes.tolist(),
        "errors": diff.tolist(),
        "se": errors.tolist(),
        "forward_error": result.mean_ratio - 1,
        "forward_se": result.ratio_error,
        "zero_share": result.zero_share,
    }


def summarize(records, seconds, paths, steps):
    diff = np.concatenate([x["errors"] for x in records])
    se = np.concatenate([x["se"] for x in records])
    return {
        "contracts": len(diff),
        "expiries": len(records),
        "steps": steps,
        "paths": paths,
        "seconds": seconds,
        "paths_per_second": len(records) * paths / seconds,
        "mae_bps": float(np.mean(abs(diff)) * 1e4),
        "rmse_bps": float(np.sqrt(np.mean(diff**2)) * 1e4),
        "max_error_bps": float(np.max(abs(diff)) * 1e4),
        "median_se_bps": median(se.tolist()) * 1e4,
        "outside_95": int(np.count_nonzero(abs(diff) > 1.96 * se + 1e-12)),
        "outside_4se": int(np.count_nonzero(abs(diff) > 4 * se + 1e-12)),
        "zero_se": int(np.count_nonzero(se == 0)),
        "forward_outside_4se": sum(
            abs(x["forward_error"]) > 4 * x["forward_se"] + 1e-12 for x in records
        ),
    }


def recheck(cases, records, paths, levels, pool):
    """Repeat coarse-grid outliers with independent seeds, outside the timed run."""
    diagnostics = []
    for i, (case, record) in enumerate(zip(cases, records, strict=True)):
        indices = [
            j
            for j, (err, se) in enumerate(zip(record["errors"], record["se"], strict=True))
            if abs(err) > 4 * se + 1e-12
        ]
        if not indices:
            continue
        for steps in sorted(set(levels) | {2 * max(levels)}):
            start = 100000 * steps + 20 * i
            jobs = [
                pool.submit(measure, case, paths, steps, seed) for seed in range(start, start + 20)
            ]
            samples = [job.result()["errors"] for job in jobs]
            for j in indices:
                errors = [sample[j] for sample in samples]
                diagnostics.append(
                    {
                        "day": record["day"],
                        "tenor_days": record["tenor_days"],
                        "strike": record["strikes"][j],
                        "steps": steps,
                        "seed_start": start,
                        "replications": len(errors),
                        "mean_error": mean(errors),
                        "se": stdev(errors) / len(errors) ** 0.5,
                    }
                )
    return diagnostics


def run(year, root=ROOT, *, paths=32768, levels=(16, 64), workers=2):
    if not levels or len(set(levels)) != len(levels) or min(levels) < 1 or paths < 2 or workers < 1:
        raise ValueError("Invalid benchmark settings")
    cases, checksum = load_cases(year, root)
    measure(cases[0], 128, levels[0], 0)
    runs = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for steps in sorted(levels):
            start = perf_counter()
            jobs = [
                pool.submit(measure, case, paths, steps, year * 10**9 + steps * 10000 + i)
                for i, case in enumerate(cases)
            ]
            records = [job.result() for job in jobs]
            summary = summarize(records, perf_counter() - start, paths, steps)
            runs.append({"summary": summary, "records": records})
            print(year, summary, flush=True)
        repeats = recheck(cases, runs[0]["records"], paths, levels, pool)
    output = {
        "year": year,
        "workers": workers,
        "heston_sha256": checksum,
        "runs": runs,
        "coarse_rechecks": repeats,
    }
    dest = root / "pilot" / str(year) / "mc.json"
    dest.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, choices=YEARS, nargs="+")
    parser.add_argument("--paths", type=int, default=32768)
    parser.add_argument("--steps", type=int, nargs="+", default=[16, 64])
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for year in sorted(set(args.years)):
        run(year, paths=args.paths, levels=args.steps, workers=args.workers)
