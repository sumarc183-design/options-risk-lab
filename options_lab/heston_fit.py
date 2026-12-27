"""Monthly development pilot for bounded, multi-start Heston calibration."""

import argparse
import json
from dataclasses import asdict, dataclass
from math import exp, log, pi, sqrt

import duckdb
import numpy as np
from scipy.optimize import least_squares

from .heston import Heston
from .ingest import ROOT, YEARS, digest

LOW = np.array([0.001, 0.1, 0.001, 0.02, -0.98])
HIGH = np.array([0.5, 12, 0.5, 1.5, 0.8])
STARTS = ([0.02, 1.5, 0.04, 0.35, -0.6], [0.06, 5, 0.02, 0.8, -0.8])


@dataclass(frozen=True)
class Chain:
    t: float
    strikes: np.ndarray
    calls: np.ndarray
    vegas: np.ndarray


def fit(chains, starts=STARTS):
    """Fit normalized prices with a floor on the Black vega denominator.

    `starts` lists initial parameter vectors; a warm start is clipped inside the bounds.
    """
    if len(chains) < 3 or len({c.t for c in chains}) != len(chains):
        raise ValueError("Need distinct maturities")
    for chain in chains:
        k, c, v = chain.strikes, chain.calls, chain.vegas
        if (
            not np.isfinite(chain.t)
            or chain.t <= 0
            or k.ndim != 1
            or k.shape != c.shape
            or k.shape != v.shape
            or len(k) < 5
            or np.any(np.diff(k) <= 0)
            or not np.isfinite([k, c, v]).all()
            or min(k) <= 0
            or min(v) < 0
            or np.any(c < np.maximum(0, 1 - k) - 1e-12)
            or max(c) > 1
        ):
            raise ValueError("Invalid normalized chain")

    def errors(params, order):
        model = Heston(*params)
        return [model.prices(1, row.strikes, row.t, order=order) - row.calls for row in chains]

    def residual(params, order):
        return np.concatenate(
            [
                err / np.maximum(row.vegas, 0.02) / sqrt(len(err))
                for err, row in zip(errors(params, order), chains, strict=True)
            ]
        )

    margin = 1e-6 * (HIGH - LOW)
    starts = [np.clip(np.asarray(x, dtype=float), LOW + margin, HIGH - margin) for x in starts]
    history = []
    for order, reference in ((384, 1536), (768, 1536), (1536, 2048)):
        results = [
            least_squares(
                residual,
                start,
                args=(order,),
                bounds=(LOW, HIGH),
                x_scale="jac",
                max_nfev=100,
                ftol=1e-9,
                gtol=1e-9,
                xtol=1e-9,
            )
            for start in starts
        ]
        success = [r for r in results if r.success]
        if not success:
            raise RuntimeError(f"Both optimizations failed at order {order}")
        best = min(success, key=lambda r: r.cost)
        fine = np.concatenate(errors(best.x, reference))
        checks = [order, 768] if order == 384 else [order]
        stability = max(
            float(np.max(abs(np.concatenate(errors(best.x, n)) - fine))) for n in checks
        )
        history.append({"order": order, "reference": reference, "gap": stability})
        if stability < 1e-6:
            break
    model = Heston(*best.x.tolist())
    at_bound = bool(np.min(np.minimum(best.x - LOW, HIGH - best.x) / (HIGH - LOW)) < 1e-4)
    return {
        "parameters": asdict(model),
        "successful_starts": len(success),
        "weighted_objective": float(best.cost),
        "feller_margin": model.feller_margin,
        "near_bound": at_bound,
        "contracts": len(fine),
        "rmse_bps": float(np.sqrt(np.mean(fine**2)) * 1e4),
        "max_order_gap": stability,
        "integration_checks": history,
        "integration_ok": stability < 1e-6,
    }


def select(rows):
    """Sample three maturities and up to nine evenly ranked strikes per maturity."""
    groups = {}
    for days, strike, forward, discount, side, premium, iv in rows:
        k = strike / forward
        if abs(log(k)) > 0.06:
            continue
        t = days / 365
        d1 = -log(k) / (iv * sqrt(t)) + iv * sqrt(t) / 2
        call = premium / (discount * forward) + (1 - k if side == "put" else 0)
        vega = exp(-0.5 * d1**2) * sqrt(t / (2 * pi))
        groups.setdefault(t, []).append((k, call, vega))
    times = sorted(t for t, x in groups.items() if len(x) >= 5)
    if len(times) < 3:
        raise ValueError("Insufficient eligible expiries")
    result = []
    for t in (times[0], times[len(times) // 2], times[-1]):
        quotes = np.array(sorted(groups[t]))
        indices = np.linspace(0, len(quotes) - 1, min(len(quotes), 9)).round().astype(int)
        result.append(Chain(t, *quotes[indices].T))
    return result


def monthly_quotes(year, root=ROOT):
    """Use exactly the same development snapshots for calibration and validation."""
    if year not in YEARS:
        raise ValueError("Development only: select 2015–2018")
    folder = root / "pilot" / str(year)
    path = folder / "parity_iv.parquet"
    source = digest(path)
    if (
        json.loads((folder / "svi.json").read_text(encoding="utf-8"))["summary"]["input_sha256"]
        != source
    ):
        raise ValueError("Pilot input changed")
    with duckdb.connect() as db:
        rows = db.execute(
            """
           SELECT quote_date,calendar_days,strike,forward_price,discount,side,premium,iv
           FROM read_parquet(?)
           QUALIFY quote_date=min(quote_date) OVER (PARTITION BY date_trunc('month',quote_date))
           ORDER BY quote_date,calendar_days,strike
        """,
            [str(path)],
        ).fetchall()
    if not rows or any(row[0].year != year for row in rows):
        raise ValueError("Unexpected pilot year")
    groups = {}
    for day, *row in rows:
        groups.setdefault(str(day), []).append(row)
    return groups, source


def run(year, root=ROOT):
    groups, source = monthly_quotes(year, root)
    folder = root / "pilot" / str(year)
    results = {}
    for day, quotes in groups.items():
        try:
            chains = select(quotes)
            results[day] = {**fit(chains), "tenors_days": [round(c.t * 365) for c in chains]}
        except (ValueError, RuntimeError, ArithmeticError) as err:
            results[day] = {"error": str(err)}
    summary = {
        "year": year,
        "input_sha256": source,
        "sessions": len(results),
        "failed": sum("error" in x for x in results.values()),
        "refined": sum(len(x.get("integration_checks", [])) > 1 for x in results.values()),
        "integration_flags": sum(x.get("integration_ok") is False for x in results.values()),
        "near_bound": sum(x.get("near_bound", False) for x in results.values()),
    }
    output = json.dumps({"summary": summary, "fits": results}, indent=2, allow_nan=False)
    (folder / "heston.json").write_text(output, encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years", type=int, choices=YEARS, nargs="+")
    for year in sorted(set(parser.parse_args().years)):
        print(run(year), flush=True)
