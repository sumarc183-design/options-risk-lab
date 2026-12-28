"""Export the frozen runs' results into app/bundle.json, the only input of the demo.

The bundle holds aggregate results and model outputs only: summaries, the daily VaR forecasts
and realised P&L of the two synthetic books, and the daily Heston parameters. No vendor quote
is included, so the demo runs without the market data.
Run: `uv run --frozen python -m app.export`.
"""

import json
from pathlib import Path

import duckdb

from options_lab import freeze
from options_lab.ingest import ROOT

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
    return bundle


if __name__ == "__main__":
    data = export()
    BUNDLE.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"Wrote {BUNDLE.name}: {BUNDLE.stat().st_size / 1e6:.1f} MB")
