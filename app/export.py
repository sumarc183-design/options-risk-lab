"""Export the frozen runs' results into app/bundle.json, the only input of the demo.

The bundle holds aggregate results and model outputs only: summaries, the daily VaR forecasts
and realised P&L of the two synthetic books, the daily Heston parameters, and the step 8
model prices of exotics and SSR on the snapshot dates, and the step 9 Greeks by model and the
estimator benchmark summary. No vendor quote is included, so the demo runs without the market data.
Run: `uv run --frozen python -m app.export`.
"""

import json
from pathlib import Path

import duckdb

from options_lab import freeze, greeks_bench
from options_lab.ingest import ROOT
from options_lab.surfaces import STRESS

BUNDLE = Path(__file__).resolve().parent / "bundle.json"
PERIODS = ("development", "validation", "test")


def rounded(rows, digits=2):
    return [[round(v, digits) if isinstance(v, float) else v for v in row] for row in rows]


def export(root: Path = ROOT) -> dict:
    manifest = freeze.check()
    bundle = {"frozen_on": manifest["frozen_on"], "periods": {}, "coverage": []}
    for year in range(2015, 2024):
        staged = json.loads((root / "staging" / str(year) / "manifest.json").read_text())
        quality = json.loads((root / "processed" / str(year) / "quality.json").read_text())
        bundle["coverage"].append(
            {
                "year": year,
                "sessions": staged["sessions"],
                "missing": len(staged["missing_sessions"]),
                "quotes": staged["rows"],
                "screened": quality["retained_sessions"],
            }
        )
    for period in PERIODS:
        folder = root / "hedging" / period

        def read(name, folder=folder):
            return json.loads((folder / name).read_text(encoding="utf-8"))

        backtest, risk, deltas = read("backtest.json"), read("risk.json"), read("deltas.json")
        with duckdb.connect() as db:
            series = db.execute(
                """SELECT strftime(quote_date, '%Y-%m-%d'), book, hedge, method,
                          var95, var99, es975, realised_loss
                   FROM read_parquet(?) WHERE reval = 'full'
                   ORDER BY quote_date, book, hedge, method""",
                [str(folder / "risk_forecasts.parquet")],
            ).fetchall()
            heston = db.execute(
                """SELECT strftime(quote_date, '%Y-%m-%d'), v0, kappa, theta, xi, rho,
                          rmse_bps, near_bound
                   FROM read_parquet(?) ORDER BY quote_date""",
                [str(folder / "heston_daily.parquet")],
            ).fetchall()
        bundle["periods"][period] = {
            "measures": backtest["measures"],
            "comparisons": backtest["comparisons"],
            "oos": read("oos.json")["summary"],
            "risk_backtests": risk["backtests"],
            "attribution": risk["attribution"],
            "stress": risk["stress"],
            "heston_summary": deltas["heston"],
            "risk_series": rounded(series),
            "heston_daily": rounded(heston, 6),
        }
    bundle["exotics"] = exotics(root)
    bundle["greeks"] = greeks(root)
    return bundle


def exotics(root: Path = ROOT) -> dict | None:
    """Step 8 aggregates: per-date model values, vanilla gaps and SSR; None if not run."""
    folder = root / "exotics"
    if not (folder / "prices.json").exists() or not (folder / "ssr.json").exists():
        return None
    prices = json.loads((folder / "prices.json").read_text(encoding="utf-8"))
    ssr = json.loads((folder / "ssr.json").read_text(encoding="utf-8"))
    stress = {d.isoformat() for d in STRESS}
    days = [
        {
            "date": d["date"],
            "stress": d["date"] in stress,
            "values": {m: {p: round(v[0], 6) for p, v in vals.items()}
                       for m, vals in d["models"].items()},
            "vanilla_gap_bps": {m: round(g, 2) for m, g in d["vanilla_gap_bps"].items()},
        }
        for d in prices["dates"]
    ]  # fmt: skip
    models = [
        {"date": m["date"], **{k: round(v["ssr"], 4) for k, v in m.items() if isinstance(v, dict)}}
        for m in ssr["models"]
    ]
    return {"days": days, "ssr_realised": ssr["realised_by_year"],
            "ssr_pooled": ssr["realised_pooled"], "ssr_decision": ssr["decision"],
            "ssr_models": models}  # fmt: skip


def greeks(root: Path = ROOT) -> dict | None:
    """Step 9 aggregates: Greeks by model per date and contract, benchmark summary; None if
    not run."""
    folder = root / "greeks"
    if not (folder / "model_risk.json").exists() or not (folder / "benchmark.json").exists():
        return None
    risk = json.loads((folder / "model_risk.json").read_text(encoding="utf-8"))
    bench = json.loads((folder / "benchmark.json").read_text(encoding="utf-8"))
    stress = {d.isoformat() for d in STRESS}
    cases = [
        {
            "date": c["date"],
            "product": c["product"],
            "stress": c["date"] in stress,
            "tenors": [round(t, 4) for t in c["tenors"]],
            "greeks": {m: {g: round(v[0], 6) for g, v in r.items() if g != "vega_buckets"}
                       for m, r in c["models"].items()},
            "buckets": {m: [round(b[0], 6) for b in r["vega_buckets"]]
                        for m, r in c["models"].items() if "vega_buckets" in r},
        }
        for c in risk["cases"]
    ]  # fmt: skip
    return {"cases": cases, "benchmark": greeks_bench.summary(bench)}


if __name__ == "__main__":
    data = export()
    BUNDLE.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {BUNDLE.name}: {BUNDLE.stat().st_size / 1e6:.1f} MB")
