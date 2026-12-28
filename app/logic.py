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
