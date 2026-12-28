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
