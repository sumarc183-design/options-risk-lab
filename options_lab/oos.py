"""Out-of-sample pricing: parameters of session t, quotes of sessions t+1 and t+5.
Horizon 0 prices session t itself, to separate the fit error from the move error.

Targets are the screened contracts of the later session (parity pilot rows, the
out-of-the-money side of each strike), at that session's forward, discount and maturity.
- M1: Black with session t's 30-day at-the-money volatility, for every contract.
- M2: Black with session t's SVI volatility at the same strike and expiry (sticky strike).
  The strike's log-moneyness at t uses the index move: k_t = ln(K / F) + ln(S / S_t).
- Heston (M3 and M4 share their prices): session t's parameters, variance unchanged.
Errors are model minus market mid, in basis points of the later forward.
"""

import argparse
import json
from collections import defaultdict
from math import log
from pathlib import Path

import duckdb
import numpy as np
from scipy.special import ndtr

from . import tables
from .deltas import atm_vol, load_smiles, strike_vol, validate
from .ingest import ROOT, YEARS

HORIZONS = (0, 1, 5)  # 0: same-session fit on all screened contracts, as a reference
ORDER = 768


def black(side, forward, strikes, t, discount, vols):
    k = np.asarray(strikes, dtype=float)
    width = np.asarray(vols) * np.sqrt(t)
    d1 = np.log(forward / k) / width + width / 2
    d2 = d1 - width
    sign = 1 if side == "call" else -1
    return discount * sign * (forward * ndtr(sign * d1) - k * ndtr(sign * d2))


def calendar(db, years, root: Path = ROOT) -> list:
    files = [str(root / "staging" / str(y) / "quotes.parquet") for y in years]
    return [
        r[0]
        for r in db.execute(
            "SELECT DISTINCT quote_date FROM read_parquet(?) WHERE NOT early_close ORDER BY 1",
            [files],
        ).fetchall()
    ]


def targets(db, years, root: Path = ROOT) -> dict:
    """{quote_date: {(expiry, side): (spot, forward, discount, days, strikes, mids)}}."""
    files = [str(root / "pilot" / str(y) / "parity_iv.parquet") for y in years]
    rows = db.execute(
        """
        SELECT quote_date, expire_date, side, any_value(spot), any_value(forward_price),
               any_value(discount), any_value(calendar_days),
               list(strike ORDER BY strike), list(premium ORDER BY strike)
        FROM read_parquet(?) GROUP BY ALL
        """,
        [files],
    ).fetchall()
    out = defaultdict(dict)
    for day, expiry, side, spot, forward, discount, days, strikes, mids in rows:
        out[day][(expiry, side)] = (
            spot,
            forward,
            discount,
            days,
            np.array(strikes),
            np.array(mids),
        )
    return out


def price_day(base_day, spot_t, later, smiles_t, model):
    """Rows (expiry, side, strike, days, log_moneyness, m1, m2, heston) of pricing errors."""
    vol1 = atm_vol(smiles_t)
    out = []
    for (expiry, side), (spot, forward, discount, days, strikes, mids) in later.items():
        t = days / 365
        t_base = (expiry - base_day).days / 365
        shift = log(spot / spot_t)
        key = np.datetime64(expiry, "D")
        vols2 = np.array(
            [strike_vol(smiles_t, key, t_base, log(k / forward) + shift)[0] for k in strikes]
        )
        p1 = black(side, forward, strikes, t, discount, np.full(strikes.size, vol1))
        p2 = black(side, forward, strikes, t, discount, vols2)
        if model is None:
            p3 = np.full(strikes.size, np.nan)
        else:
            p3 = model.prices(forward, strikes, t, discount, side=side, order=ORDER)
        scale = forward * 1e-4
        for i, k in enumerate(strikes):
            out.append(
                (
                    expiry,
                    side,
                    float(k),
                    days,
                    float(log(k / forward)),
                    float(p1[i] - mids[i]) / scale,
                    float(p2[i] - mids[i]) / scale,
                    float(p3[i] - mids[i]) / scale,
                )
            )
    return out


def run(years, root: Path = ROOT) -> dict:
    years = sorted(set(years))
    if not years or any(y not in YEARS for y in years):
        raise ValueError("Development only: select 2015–2018")
    folder = root / "hedging"
    with duckdb.connect() as db:
        sessions = calendar(db, years, root)
        quotes = targets(db, years, root)
        smiles = load_smiles(years, root)
        names = [
            d[0]
            for d in db.execute(
                f"SELECT * FROM '{(folder / 'heston_daily.parquet').as_posix()}' LIMIT 0"
            ).description
        ]
        records = [
            dict(zip(names, r, strict=True))
            for r in db.execute(
                f"SELECT * FROM '{(folder / 'heston_daily.parquet').as_posix()}' ORDER BY quote_date"
            ).fetchall()
        ]
        models = validate(records)
        rows, skipped = [], defaultdict(int)
        for i, day in enumerate(sessions):
            for h in HORIZONS:
                if i + h >= len(sessions):
                    skipped[f"h{h}_end"] += 1
                    continue
                later_day = sessions[i + h]
                key = np.datetime64(day, "D")
                if day not in quotes or key not in smiles:
                    skipped[f"h{h}_no_base"] += 1
                    continue
                if later_day not in quotes:
                    skipped[f"h{h}_no_target"] += 1
                    continue
                model, status = models.get(day, (None, "no_chain"))
                spot_t = next(iter(quotes[day].values()))[0]
                for r in price_day(day, spot_t, quotes[later_day], smiles[key], model):
                    rows.append((day, later_day, h, status, *r))
        tables.create(
            db,
            "oos",
            "base_date DATE, quote_date DATE, horizon INTEGER, heston_status VARCHAR, "
            "expire_date DATE, side VARCHAR, strike DOUBLE, days INTEGER, "
            "log_moneyness DOUBLE, m1 DOUBLE, m2 DOUBLE, heston DOUBLE",
            rows,
        )
        db.execute(f"COPY oos TO '{(folder / 'oos.parquet').as_posix()}' (FORMAT parquet)")
        report = {"years": years, "skipped": dict(skipped), "summary": summarize(db)}
    (folder / "oos.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return report


def summarize(db) -> list[dict]:
    out = []
    for period in (
        "all",
        *db.execute("SELECT DISTINCT year(base_date) FROM oos ORDER BY 1").fetchall(),
    ):
        where = "" if period == "all" else f"WHERE year(base_date) = {period[0]}"
        for h, n, *stats in db.execute(f"""
            SELECT horizon, count(*),
                   sqrt(avg(m1 * m1)), sqrt(avg(m2 * m2)), sqrt(avg(heston * heston)),
                   median(abs(m1)), median(abs(m2)), median(abs(heston)),
                   avg(m1), avg(m2), avg(heston)
            FROM oos {where} GROUP BY 1 ORDER BY 1
        """).fetchall():
            labels = ("rmse", "median_abs", "mean")
            out.append(
                {
                    "period": period if period == "all" else period[0],
                    "horizon": h,
                    "n": n,
                    **{
                        f"{lab}_{m}": stats[3 * j + i]
                        for j, lab in enumerate(labels)
                        for i, m in enumerate(("m1", "m2", "heston"))
                    },
                }
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("years", nargs="+", type=int)
    print(json.dumps(run(parser.parse_args().years)["summary"][:2], indent=2))
