"""Export the frozen runs' results into app/bundle.json, the only input of the demo.

The bundle holds aggregate results and model outputs only: summaries, the daily VaR forecasts
and realised P&L of the two synthetic books, the daily Heston parameters, and the step 8
model prices of exotics and SSR on the snapshot dates, the step 9 Greeks by model and the
estimator benchmark summary, and the step 10 rough Bergomi calibrations, H estimates, SSR
and exotic prices. No vendor quote is included, so the demo runs without the market data.
Run: `uv run --frozen python -m app.export`.
"""

import json
from pathlib import Path

import duckdb

from options_lab import freeze, greeks_bench, rough_report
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
    bundle["rough"] = rough(root)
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


def rough(root: Path = ROOT) -> dict | None:
    """Step 10 aggregates: calibration by date (parameters, fit errors, the three smiles on the
    network grid), the three H estimates, the SSR against step 8 and the exotic prices; None if
    not run."""
    folder = root / "rough"
    names = ("calibration", "roughness", "ssr", "exotics", "net_report")
    if not all((folder / f"{n}.json").exists() for n in names):
        return None

    def read(name, folder=folder):
        return json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))

    cal, rough_h, ssr, net = read("calibration"), read("roughness"), read("ssr"), read("net_report")
    ex = {d["date"]: d for d in read("exotics")["dates"]}
    step8_prices = {
        d["date"]: d
        for d in json.loads((root / "exotics" / "prices.json").read_text(encoding="utf-8"))["dates"]
    }
    step8_ssr = json.loads((root / "exotics" / "ssr.json").read_text(encoding="utf-8"))
    stress = {d.isoformat() for d in STRESS}

    def grid(v):
        return [[round(100 * x, 3) for x in row] for row in v]

    dates = [
        {"date": c["date"], "stress": c["date"] in stress,
         "params": [round(v, 4) for v in c["network"]["params"]],
         "rmse": {"rough": round(100 * c["rough_rmse"]["simulator"], 3),
                  "rough_short": round(100 * c["rough_rmse"]["simulator_short"], 3),
                  "heston": round(100 * c["heston_rmse"]["all"], 3),
                  "heston_short": round(100 * c["heston_rmse"]["short"], 3)},
         "target": grid(c["target"]), "rough_iv": grid(c["simulator_iv"]),
         "heston_iv": grid(c["heston_iv"])}
        for c in cal["dates"]
    ]  # fmt: skip
    d = ssr["decision"]
    models = [{"Model": "Rough Bergomi", "median": d["median_ssr"], "q1": d["iqr"][0],
               "q3": d["iqr"][1]}]  # fmt: skip
    models += [{"Model": name, "median": step8_ssr["decision"][k]["median_ssr"],
                "q1": step8_ssr["decision"][k]["iqr"][0], "q3": step8_ssr["decision"][k]["iqr"][1]}
               for k, name in rough_report.SSR_NAMES.items()]  # fmt: skip
    monthly = [c["date"] for c in cal["dates"] if c["date"] not in stress]
    exotics_rows = rough_report.exotic_rows(ex, step8_prices, monthly)
    r = rough_h["realised"]
    h_rows = [
        {"Estimate": "Realised, structure function of log ATM vol, 2015–2019",
         "H": r["2015-2019"]["H"], "Low": r["2015-2019"]["ci95"][0], "High": r["2015-2019"]["ci95"][1]},
        {"Estimate": "Skew term structure, H = 1/2 − γ", "H": rough_h["skew"]["median_H"],
         "Low": rough_h["skew"]["iqr"][0], "High": rough_h["skew"]["iqr"][1]},
    ]  # fmt: skip
    return {"maturities_weeks": [1, 2, 4, 8, 13, 26, 39, 52], "z": list(rough_report.Z),
            "dates": dates, "ssr": {"models": models, "interval": d["interval"],
                                    "network_skew": d["median_ssr_network_skew"]},
            "h_estimates": h_rows, "exotics": exotics_rows,
            "network": {"test": net["test"]["rmse"], "noise": net["test"]["label_noise"],
                        "sets": sum(net["sizes"])}}  # fmt: skip


if __name__ == "__main__":
    data = export()
    BUNDLE.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {BUNDLE.name}: {BUNDLE.stat().st_size / 1e6:.1f} MB")
