"""Daily Heston calibration and the deltas M1–M4 of every held contract.

Each model uses only the data of day t:
- M1: Black with one volatility, the at-the-money SVI volatility interpolated to 30 days.
- M2: Black with the SVI volatility at the option's strike (sticky strike).
- M3: Heston dV/dF at fixed variance.
- M4: Heston minimum-variance delta, M3 + rho * xi * dV/dv / F.
Each row also keeps the M2 Black value, gamma and vega: step 6 uses the Greeks, and the
backtest values a position from them when its exit has no valid quote.

SVI smiles come from the pilot (svi.json). When the held expiry was screened out, its
total variance is interpolated linearly in maturity between the day's neighbouring
smiles at the same log-moneyness, or the nearest smile's volatility is held flat.
A session without a screened chain gets no delta ("no_chain"): the hedge is not reset.

Heston is calibrated each day with the monthly pilot's method, starting from the previous
day's fit and from the two fixed starts. A day whose fit fails, misses the integration
check or exceeds RMSE_LIMIT keeps the last valid parameters and is flagged. A fit at a
bound is the best fit of the bounded model: it is used and flagged "bound".
"""

import argparse
import json
import time
from bisect import bisect_left
from collections import defaultdict
from math import exp, log, pi, sqrt
from pathlib import Path

import duckdb
import numpy as np
from scipy.special import ndtr

from . import heston_fit
from .hedging import black_delta, heston_deltas
from .heston import Heston
from .ingest import ROOT, YEARS, digest
from .svi import Smile

TENOR = 30 / 365
RMSE_LIMIT = 15.0  # basis points of the forward, near the 2015–2018 99th percentile (14)
ORDER = 384
FIELDS = ("v0", "kappa", "theta", "xi", "rho")


def _check_years(years):
    years = sorted(set(years))
    if not years or any(y not in YEARS for y in years):
        raise ValueError("Development only: select 2015–2018")
    return years


def load_smiles(years, root: Path = ROOT) -> dict:
    """Return {quote_date: sorted [(t, expiry, Smile)]} from the pilot's SVI fits."""
    smiles = defaultdict(list)
    for year in _check_years(years):
        folder = root / "pilot" / str(year)
        report = json.loads((folder / "svi.json").read_text(encoding="utf-8"))
        if report["summary"]["input_sha256"] != digest(folder / "parity_iv.parquet"):
            raise ValueError(f"SVI fits of {year} do not match the parity pilot")
        for fit in report["fits"]:
            if "parameters" in fit:
                day = np.datetime64(fit["date"], "D")
                expiry = np.datetime64(fit["expiry"], "D")
                t = float((expiry - day).astype(int)) / 365
                smiles[day].append((t, expiry, Smile(**fit["parameters"])))
    return {day: sorted(rows, key=lambda x: x[0]) for day, rows in smiles.items()}


def _interpolated(rows, t, k):
    """Total variance at (t, k) from the day's smiles; flat volatility outside them."""
    times = [x[0] for x in rows]
    i = bisect_left(times, t)
    if i < len(times) and times[i] == t:
        return float(rows[i][2].variance(k))
    if i == 0 or i == len(times):
        near = rows[0] if i == 0 else rows[-1]
        return float(near[2].variance(k)) / near[0] * t
    (t1, _, s1), (t2, _, s2) = rows[i - 1], rows[i]
    w1, w2 = float(s1.variance(k)), float(s2.variance(k))
    return w1 + (w2 - w1) * (t - t1) / (t2 - t1)


def atm_vol(rows) -> float:
    """M1 volatility: at-the-money SVI total variance interpolated to 30 days."""
    return sqrt(_interpolated(rows, TENOR, 0.0) / TENOR)


def strike_vol(rows, expiry, t, k):
    """M2 volatility at log-moneyness k and its source: fitted, interpolated or flat."""
    for row_t, row_expiry, smile in rows:
        if row_expiry == expiry:
            return sqrt(float(smile.variance(k)) / row_t), "fitted"
    times = [x[0] for x in rows]
    source = "interpolated" if times[0] < t < times[-1] else "flat"
    return sqrt(_interpolated(rows, t, k) / t), source


def daily_quotes(year, root: Path = ROOT):
    path = root / "pilot" / str(year) / "parity_iv.parquet"
    with duckdb.connect() as db:
        rows = db.execute(
            """
            SELECT quote_date, calendar_days, strike, forward_price, discount, side, premium, iv
            FROM read_parquet(?) ORDER BY quote_date, calendar_days, strike
            """,
            [str(path)],
        ).fetchall()
    groups = defaultdict(list)
    for day, *row in rows:
        groups[day].append(row)
    return groups


def calibrate(years, root: Path = ROOT, log_every: int = 50) -> list[dict]:
    """Fit Heston on every session; warm start from the previous session's fit."""
    records, previous = [], None
    for year in _check_years(years):
        for n, (day, quotes) in enumerate(sorted(daily_quotes(year, root).items())):
            starts = ([previous] if previous is not None else []) + list(heston_fit.STARTS)
            clock = time.perf_counter()
            record = {"quote_date": day}
            try:
                fit = heston_fit.fit(heston_fit.select(quotes), starts)
                params = fit["parameters"]
                previous = [params[f] for f in FIELDS]
                record.update(
                    {f: params[f] for f in FIELDS},
                    rmse_bps=fit["rmse_bps"],
                    near_bound=fit["near_bound"],
                    integration_ok=fit["integration_ok"],
                    error=None,
                )
            except (ValueError, RuntimeError, ArithmeticError) as err:
                record.update(
                    dict.fromkeys(FIELDS),
                    rmse_bps=None,
                    near_bound=None,
                    integration_ok=None,
                    error=str(err),
                )
            record["seconds"] = time.perf_counter() - clock
            records.append(record)
            if log_every and n % log_every == 0:
                print(day, f"{record['seconds']:.2f}s", record["rmse_bps"], flush=True)
    return records


def validate(records, limit=RMSE_LIMIT) -> dict:
    """Return {quote_date: (Heston or None, status)} under the fallback rule."""
    used, last = {}, None
    for r in records:
        if r["error"]:
            status = "failed"
        elif not r["integration_ok"]:
            status = "integration"
        elif limit is not None and r["rmse_bps"] > limit:
            status = "high_error"
        else:
            status = "bound" if r["near_bound"] else "ok"
            last = Heston(*(r[f] for f in FIELDS))
        used[r["quote_date"]] = (last, status)
    return used


def compute(contracts, smiles, models) -> list[tuple]:
    """Deltas of each contract-day.

    `contracts` rows: (quote_date, expire_date, strike, side, forward, discount, rate).
    """
    groups = defaultdict(list)
    for day, expiry, strike, side, forward, discount, rate in contracts:
        groups[(day, expiry, side, forward, discount, rate)].append(strike)
    out = []
    for (day, expiry, side, forward, discount, rate), strikes in sorted(groups.items()):
        key = np.datetime64(day, "D")
        t = float((np.datetime64(expiry, "D") - key).astype(int)) / 365
        rows = smiles.get(key)
        if rows is None:
            nan = float("nan")
            out.extend(
                (
                    day,
                    expiry,
                    k,
                    side,
                    t,
                    forward,
                    discount,
                    rate,
                    nan,
                    nan,
                    "no_chain",
                    nan,
                    nan,
                    nan,
                    nan,
                    "no_chain",
                    nan,
                    nan,
                    nan,
                )
                for k in strikes
            )
            continue
        vol1 = atm_vol(rows)
        model, status = models.get(day, (None, "no_chain"))
        if model is not None:
            m3, m4 = heston_deltas(
                model, side, forward, np.array(strikes), t, discount, order=ORDER
            )
        else:
            m3 = m4 = [float("nan")] * len(strikes)
        for i, strike in enumerate(strikes):
            vol2, source = strike_vol(rows, np.datetime64(expiry, "D"), t, log(strike / forward))
            out.append(
                (
                    day,
                    expiry,
                    strike,
                    side,
                    t,
                    forward,
                    discount,
                    rate,
                    vol1,
                    vol2,
                    source,
                    black_delta(side, forward, strike, t, discount, vol1),
                    black_delta(side, forward, strike, t, discount, vol2),
                    float(m3[i]),
                    float(m4[i]),
                    status,
                    *black_greeks(side, forward, strike, t, discount, vol2),
                )
            )
    return out


def black_greeks(side, forward, strike, t, discount, vol):
    """Black value, forward gamma d2V/dF2 and vega dV/dsigma (per unit of volatility)."""
    width = vol * sqrt(t)
    d1 = log(forward / strike) / width + width / 2
    d2 = d1 - width
    sign = 1 if side == "call" else -1
    value = discount * sign * (forward * ndtr(sign * d1) - strike * ndtr(sign * d2))
    density = exp(-0.5 * d1 * d1) / sqrt(2 * pi)
    return (
        float(value),
        float(discount * density / (forward * width)),
        float(discount * forward * density * sqrt(t)),
    )


COLUMNS = (
    "quote_date DATE, expire_date DATE, strike DOUBLE, side VARCHAR, t DOUBLE, "
    "forward DOUBLE, discount DOUBLE, rate DOUBLE, vol_m1 DOUBLE, vol_m2 DOUBLE, "
    "svi_source VARCHAR, m1 DOUBLE, m2 DOUBLE, m3 DOUBLE, m4 DOUBLE, heston_status VARCHAR, "
    "value_m2 DOUBLE, gamma_m2 DOUBLE, vega_m2 DOUBLE"
)


def run(years, root: Path = ROOT, refit: bool = False) -> dict:
    years = _check_years(years)
    out = root / "hedging"
    fits = out / "heston_daily.parquet"
    with duckdb.connect() as db:
        if refit or not fits.exists():
            records = calibrate(years, root)
            db.execute(
                "CREATE TABLE fits (quote_date DATE, v0 DOUBLE, kappa DOUBLE, theta DOUBLE, "
                "xi DOUBLE, rho DOUBLE, rmse_bps DOUBLE, near_bound BOOLEAN, "
                "integration_ok BOOLEAN, error VARCHAR, seconds DOUBLE)"
            )
            cols = (
                "quote_date",
                *FIELDS,
                "rmse_bps",
                "near_bound",
                "integration_ok",
                "error",
                "seconds",
            )
            db.executemany(
                "INSERT INTO fits VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [tuple(r[c] for c in cols) for r in records],
            )
            db.execute(f"COPY fits TO '{fits.as_posix()}' (FORMAT parquet)")
        else:
            db.read_parquet(str(fits)).create_view("fits")
        names = [d[0] for d in db.execute("SELECT * FROM fits LIMIT 0").description]
        records = [
            dict(zip(names, r, strict=True))
            for r in db.execute("SELECT * FROM fits ORDER BY quote_date").fetchall()
        ]
        models = validate(records)
        contracts = db.execute(f"""
            SELECT DISTINCT m.quote_date, p.expire_date, p.strike, m.side,
                   f.forward, f.discount, f.rate
            FROM '{(out / "marks.parquet").as_posix()}' m
            JOIN '{(out / "positions.parquet").as_posix()}' p USING (position_id)
            JOIN '{(out / "forwards.parquet").as_posix()}' f
                ON f.quote_date = m.quote_date AND f.expire_date = p.expire_date
            WHERE m.quote_date < p.expire_date
        """).fetchall()
        smiles = load_smiles(years, root)
        db.execute(f"CREATE TABLE deltas ({COLUMNS})")
        db.executemany(
            f"INSERT INTO deltas VALUES ({','.join('?' * 19)})", compute(contracts, smiles, models)
        )
        db.execute(f"COPY deltas TO '{(out / 'deltas.parquet').as_posix()}' (FORMAT parquet)")
        report = summarize(db)
    report["years"] = years
    (out / "deltas.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def summarize(db) -> dict:
    fits = db.execute("""
        SELECT count(*), countif(error IS NOT NULL), countif(near_bound),
               countif(NOT integration_ok), median(rmse_bps), quantile_cont(rmse_bps, 0.95),
               quantile_cont(rmse_bps, 0.99), max(rmse_bps), median(seconds), sum(seconds)
        FROM fits
    """).fetchone()
    keys = (
        "sessions",
        "failed",
        "near_bound",
        "integration_flags",
        "median_rmse_bps",
        "p95_rmse_bps",
        "p99_rmse_bps",
        "max_rmse_bps",
        "median_seconds",
        "total_seconds",
    )
    deltas = db.execute("""
        SELECT count(*), countif(isnan(m3)), median(abs(m2 - m1)), median(abs(m3 - m2)),
               median(abs(m4 - m3)), median(m4 - m3)
        FROM deltas
    """).fetchone()
    return {
        "heston": dict(zip(keys, fits, strict=True)),
        "heston_status": dict(
            db.execute(
                "SELECT heston_status, count(*) FROM deltas GROUP BY 1 ORDER BY 1"
            ).fetchall()
        ),
        "svi_source": dict(
            db.execute("SELECT svi_source, count(*) FROM deltas GROUP BY 1 ORDER BY 1").fetchall()
        ),
        "contract_days": deltas[0],
        "missing_heston": deltas[1],
        "median_abs_m2_m1": deltas[2],
        "median_abs_m3_m2": deltas[3],
        "median_abs_m4_m3": deltas[4],
        "median_m4_minus_m3": deltas[5],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("years", nargs="+", type=int)
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.years, refit=args.refit), indent=2, default=str))
