"""Pure helpers for the demo: no Streamlit import, so they are unit-tested."""

import json
from math import exp
from pathlib import Path

import numpy as np

from options_lab.black_scholes import European
from options_lab.heston import Heston

BUNDLE = Path(__file__).resolve().parent / "bundle.json"
PERIOD_NAMES = {
    "development": "Development 2015–2018",
    "validation": "Validation 2019",
    "test": "Test 2020–2023",
}
MODEL_NAMES = {
    "m0": "M0 unhedged",
    "m1": "M1 Black ATM",
    "m2": "M2 Black smile",
    "m3": "M3 Heston dV/dF",
    "m4": "M4 Heston min-var",
}
SETTINGS = {
    "Net prices, 1 bp, daily (main)": ("net", 1.0, 1),
    "Net prices, 0 bp, daily": ("net", 0.0, 1),
    "Net prices, 5 bp, daily": ("net", 5.0, 1),
    "Mid prices, 1 bp, daily": ("mid", 1.0, 1),
    "Net prices, 1 bp, every 5 sessions": ("net", 1.0, 5),
}
# Reference palette (dataviz skill), light mode, categorical slots in fixed order.
SLOTS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
MUTED = "#666666"


def load_bundle(path: Path = BUNDLE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def setting_rows(rows: list[dict], setting: str) -> list[dict]:
    prices, cost, every = SETTINGS[setting]
    return [
        r for r in rows if r["prices"] == prices and r["hedge_bp"] == cost and r["every"] == every
    ]


def spans(rows: list[dict]) -> list:
    years = sorted({r["period"] for r in rows if r["period"] != "all"})
    return ["all", *years]


def series(rows: list[list], book: str, hedge: str, method: str) -> list[dict]:
    """Daily VaR forecasts and realised loss of one book, with an exceedance flag."""
    out = []
    for day, b, h, m, var95, var99, es975, loss in rows:
        if (b, h, m) == (book, hedge, method):
            out.append(
                {
                    "date": day,
                    "var95": var95,
                    "var99": var99,
                    "es975": es975,
                    "loss": loss,
                    "hit95": loss > var95,
                    "hit99": loss > var99,
                }
            )
    return out


def heston_smile(params: Heston, forward: float, t: float, strikes: np.ndarray) -> np.ndarray:
    """Black implied volatilities of Heston call prices (undiscounted, zero rate)."""
    prices = params.prices(forward, strikes, t, 1.0, side="call")
    vols = []
    for k, price in zip(strikes, prices, strict=True):
        option = European("call", forward, float(k), t, 0.0)
        try:
            vols.append(option.implied_volatility(float(price)))
        except ValueError:
            vols.append(float("nan"))
    return np.array(vols)


def black_greeks(side: str, spot: float, strike: float, t: float, rate: float, vol: float):
    v = European(side, spot, strike, t, rate).value(vol)
    return {
        "Price": v.price,
        "Delta": v.delta,
        "Gamma": v.gamma,
        "Vega (per vol point)": v.vega / 100,
        "Theta (per day)": v.theta / 365,
        "Rho (per bp)": v.rho / 1e4,
    }


def heston_price(side: str, spot: float, strike: float, t: float, rate: float, params: Heston):
    forward = spot * exp(rate * t)
    return float(params.prices(forward, [strike], t, exp(-rate * t), side=side)[0])


# ---------------------------------------------------------------- step 8, exotics
MIXES = (0.0, 0.25, 0.5, 0.75, 1.0)
LINE = tuple(f"lsv_{m:.2f}" for m in MIXES)
EXOTIC_MODELS = {"black_scholes": "Black–Scholes (ATM)", "lsv_0.00": "Local vol",
                 "lsv_0.25": "LSV 0.25", "lsv_0.50": "LSV 0.50", "lsv_0.75": "LSV 0.75",
                 "lsv_1.00": "LSV 1.00", "heston": "Heston"}  # fmt: skip
PRODUCTS = {
    "dip": ("Down-and-in put 100/80, 1 year", "% of spot"),
    "uoc": ("Up-and-out call 100/120, 6 months", "% of spot"),
    "dnt": ("Double no-touch 85–115%, 3 months", "% of notional"),
    "fs": ("Forward-start ATM call, 3 → 6 months", "% of spot"),
    "ac_coupon": ("Autocall 1 year, fair coupon", "% a year"),
}


def mixing_line(days: list[dict], product: str) -> list[dict]:
    """Median and quartiles over the monthly dates of (LSV mix - local vol), in bp."""
    monthly = [d for d in days if not d["stress"]]
    out = []
    for mix, key in zip(MIXES, LINE, strict=True):
        diff = [1e4 * (d["values"][key][product] - d["values"]["lsv_0.00"][product])
                for d in monthly]  # fmt: skip
        q1, med, q3 = np.quantile(diff, [0.25, 0.5, 0.75])
        out.append({"mix": mix, "median": float(med), "q1": float(q1), "q3": float(q3)})
    return out


def date_prices(day: dict) -> list[dict]:
    """One row per model for a date, values in percent, with the vanilla gap."""
    rows = []
    for key, name in EXOTIC_MODELS.items():
        row = {"Model": name}
        for p, (label, _) in PRODUCTS.items():
            row[label] = 100 * day["values"][key][p]
        row["Vanilla gap (bp)"] = day["vanilla_gap_bps"].get(key)
        rows.append(row)
    return rows


# ---------------------------------------------------------------- step 9, Greeks
GREEK_MODELS = {"lv": "Local vol", "lsv_0.50": "LSV 0.5", "lsv_1.00": "LSV 1",
                "heston": "Heston", "black_scholes": "Black–Scholes"}  # fmt: skip
GREEK_PRODUCTS = {
    "dip": "Down-and-in put 100/80, 1 year",
    "uoc": "Up-and-out call 100/120, 6 months",
    "dnt": "Double no-touch 85–115%, 3 months",
    "fs": "Forward-start ATM call, 3 → 6 months",
    "ac": "Autocall note 1 year (coupon fixed at the local-vol fair coupon)",
}
GREEK_COLUMNS = {"value": "Value", "delta": "Delta", "delta_1pct": "Delta, 1% move",
                 "dxx_1pct": "Gamma, 1% move", "vega_parallel": "Parallel vega"}  # fmt: skip
ESTIMATOR_NAMES = {"pathwise": "Pathwise", "adjoint": "Adjoint", "bump_smooth": "Bump, smooth",
                   "bump_raw": "Bump, raw", "likelihood_ratio": "Likelihood ratio",
                   "vibrato": "Vibrato (autocall)", "pathwise_gamma": "Pathwise gamma"}  # fmt: skip


def delta_by_model(cases: list[dict], product: str, greek: str = "delta") -> list[dict]:
    """Median and quartiles over the monthly dates of a Greek, one row per model."""
    monthly = [c for c in cases if c["product"] == product and not c["stress"]]
    out = []
    for key, name in GREEK_MODELS.items():
        v = [c["greeks"][key][greek] for c in monthly]
        q1, med, q3 = np.quantile(v, [0.25, 0.5, 0.75])
        out.append({"Model": name, "median": float(med), "q1": float(q1), "q3": float(q3)})
    return out


def date_greeks(cases: list[dict], date: str, product: str) -> list[dict]:
    """One row per model for a date and contract; parallel vega on the LSV line only."""
    case = next(c for c in cases if c["date"] == date and c["product"] == product)
    return [{"Model": name, **{label: case["greeks"][key].get(g)
                               for g, label in GREEK_COLUMNS.items()}}
            for key, name in GREEK_MODELS.items()]  # fmt: skip


def bucket_rows(cases: list[dict], date: str, product: str) -> list[dict]:
    """Long format: one row per SSVI tenor and LSV-line model."""
    case = next(c for c in cases if c["date"] == date and c["product"] == product)
    return [{"Tenor (years)": t, "Model": GREEK_MODELS[m], "Vega": v}
            for m, vs in case["buckets"].items() for t, v in zip(case["tenors"], vs, strict=True)]  # fmt: skip


def efficiency_rows(benchmark: dict) -> list[dict]:
    """Median variance x time relative to pathwise (delta, vega) or the smooth bump (gamma)."""
    rows = []
    for key, name in ESTIMATOR_NAMES.items():
        row = {"Estimator": name}
        for greek, label in (("delta", "Delta"), ("vega", "Vega"), ("dxx", "Gamma")):
            r = benchmark["estimators"].get(f"{key}/{greek}")
            row[label] = r["relative_efficiency"][0] if r else None
        rows.append(row)
    return rows


# ------------------------------------------------------------------- step 10, rough volatility

ROUGH_PRODUCTS = {"dip": "Down-and-in put 100/80, 1 year", "uoc": "Up-and-out call 100/120, 6 months",
                  "dnt": "Double no-touch 85–115%, 3 months",
                  "fs": "Forward-start ATM call 3→6 months", "ac_coupon": "Autocall 1 year, fair coupon"}  # fmt: skip
SMILE_CURVES = {"target": "SSVI target", "rough_iv": "Rough Bergomi", "heston_iv": "Heston"}


def rough_fit_rows(rough: dict, short: bool = False) -> list[dict]:
    """Implied-vol RMSE by monthly date, rough Bergomi against Heston, long format."""
    suffix = "_short" if short else ""
    return [{"Date": d["date"], "Model": name, "RMSE": d["rmse"][key + suffix]}
            for d in rough["dates"] if not d["stress"]
            for key, name in (("rough", "Rough Bergomi"), ("heston", "Heston"))]  # fmt: skip


def rough_smile_rows(rough: dict, date: str, maturity: int) -> list[dict]:
    """The three smiles of one date and one network maturity (index), in vol points."""
    d = next(x for x in rough["dates"] if x["date"] == date)
    return [{"z": z, "Curve": name, "Implied vol (%)": d[key][maturity][i]}
            for key, name in SMILE_CURVES.items() for i, z in enumerate(rough["z"])]  # fmt: skip


def rough_exotic_rows(rough: dict) -> list[dict]:
    return [{"Product": ROUGH_PRODUCTS[r["product"]], "Rough vs LV": 100 * r["vs_lv"],
             "Rough vs Heston": 100 * r["vs_heston"],
             "Inside step 8 range": f"{r['inside']} of {r['dates']}",
             "Step 8 spread (%)": 100 * r["spread"],
             "With rough (%)": 100 * r["spread_with_rough"]} for r in rough["exotics"]]  # fmt: skip
