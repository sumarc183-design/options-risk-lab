"""Step 6: one-day VaR and Expected Shortfall of the hedged short-option books.

Books: every short put (or short straddle) position open at session t that is still held
at the next session, each hedged with its M2 delta (M4 as a secondary book). The realised
P&L from t to the next session comes from the step 5 daily series.

Factors: log change of the spot index and change of the 30-day at-the-money SVI
volatility, between consecutive sessions with a smile. A scenario (x, y) multiplies every
forward by e^x and shifts every smile in parallel by y at fixed strike. Each leg is then
revalued with Black at its shifted smile volatility (full revaluation) or with its M2
delta, gamma, vega and theta (approximation); the forward hedge gains h * (e^x - 1) * F.
Losses are positive and in basis points of the spot index at t.
"""

import argparse
import json
from collections import defaultdict
from math import log
from pathlib import Path

import duckdb
import numpy as np
from scipy.stats import ks_2samp, spearmanr

from . import tables
from . import var_models as vm
from .deltas import atm_vol, load_smiles
from .ingest import PIPELINE, ROOT, hedging_folder, period
from .oos import black

BOOKS = ("put", "straddle")
MODELS = ("m2", "m4")
WARMUP, WINDOW, DRAWS, KEEP = 250, 500, 10_000, 2_000
LEVELS = (0.95, 0.99)
SHOCKS = [(x, y) for x in (-0.05, -0.10, 0.05) for y in (0.05, 0.10, -0.03)]
WORST = 5


def factors(years, root: Path = ROOT):
    """Sessions with a smile: (date, x, y) for each consecutive pair, plus the spot path."""
    files = [str(root / "staging" / str(y) / "quotes.parquet") for y in years]
    with duckdb.connect() as db:
        spot = dict(
            db.execute(
                "SELECT quote_date, any_value(spot) FROM read_parquet(?) WHERE NOT early_close "
                "GROUP BY 1",
                [files],
            ).fetchall()
        )
    atm = {}
    for year in years:
        for day, rows in load_smiles([year], root).items():
            atm[day.astype(object)] = atm_vol(rows)
    days = sorted(d for d in atm if d in spot)
    obs = [
        (b, log(spot[b] / spot[a]), atm[b] - atm[a])
        for a, b in zip(days[:-1], days[1:], strict=True)
    ]
    return obs, spot


def books(db) -> dict:
    """{(date, kind): dict} with legs, per-model hedges, realised P&L and the next date."""
    rows = db.execute("""
        WITH d AS (
            SELECT position_id, model, quote_date, delta,
                   lead(pnl_bps) OVER w AS next_pnl, lead(quote_date) OVER w AS next_date
            FROM daily WHERE model IN ('m2', 'm4')
            WINDOW w AS (PARTITION BY position_id, model ORDER BY quote_date)
        )
        SELECT d.quote_date, d.next_date, p.kind, d.model, d.position_id, d.delta,
               d.next_pnl * p.entry_forward * 1e-4 AS realised
        FROM d JOIN positions p USING (position_id)
        WHERE d.next_date IS NOT NULL AND p.kind IN ('put', 'straddle')
        ORDER BY 1, 3, 5, 4
    """).fetchall()
    legs = db.execute("""
        SELECT DISTINCT x.quote_date, x.position_id, l.side, l.strike, l.t, l.forward,
               l.discount, l.vol_m2, l.value_m2, l.m2, l.gamma_m2, l.vega_m2
        FROM daily x JOIN positions p USING (position_id)
        JOIN deltas l ON l.quote_date = x.quote_date AND l.expire_date = p.expire_date
            AND l.strike = p.strike
            AND (p.kind = 'straddle' OR l.side = p.kind)
        WHERE p.kind IN ('put', 'straddle')
    """).fetchall()
    by_leg = defaultdict(list)
    for day, pid, *leg in legs:
        by_leg[(day, pid)].append(leg)
    out = {}
    for day, nxt, kind, model, pid, hedge, realised in rows:
        book = out.setdefault(
            (day, kind),
            {
                "next": nxt,
                "legs": [],
                "owner": [],
                "pids": [],
                "hedge": defaultdict(dict),
                "realised": defaultdict(float),
            },
        )
        if pid not in book["pids"]:
            book["pids"].append(pid)
            for leg in sorted(by_leg[(day, pid)]):
                book["legs"].append(leg)
                book["owner"].append(pid)
        book["hedge"][model][pid] = hedge
        book["realised"][model] += realised
    return out


def revalue(book, x, y, dt):
    """Scenario losses in index points: {model: (full, approximate)} for vectors x, y."""
    side, k, t, f, d, vol, value, delta, gamma, vega = (
        np.array(c) for c in zip(*book["legs"], strict=True)
    )
    t1 = t - dt
    d1 = d ** (t1 / t)
    f1 = f[:, None] * np.exp(x)[None, :]
    v1 = np.maximum(vol[:, None] + y[None, :], 1e-4)
    full = np.zeros(x.size)
    theta = np.zeros(len(k))
    for i in range(len(k)):
        full += black(side[i], f1[i], k[i], t1[i], d1[i], v1[i]) - value[i]
        theta[i] = (
            black(side[i], f[i], np.array([k[i]]), t1[i], d1[i], np.array([vol[i]]))[0] - value[i]
        )
    df = f1 - f[:, None]
    approx = (
        delta[:, None] * df
        + 0.5 * gamma[:, None] * df**2
        + vega[:, None] * y[None, :]
        + theta[:, None]
    ).sum(axis=0)
    first = {pid: i for i, pid in reversed(list(enumerate(book["owner"])))}
    out = {}
    for model in MODELS:
        hedge = np.zeros(x.size)
        for pid, i in first.items():
            hedge += book["hedge"][model][pid] * df[i]
        out[model] = (full - hedge, approx - hedge)
    return out


def forecast(books_, obs, spot, years) -> tuple[list, dict, dict]:
    """Daily forecasts, kept scenario losses for the ES test, and skipped counts."""
    obs = sorted(obs)
    dates = [o[0] for o in obs]
    records, kept, skipped = [], defaultdict(list), defaultdict(int)
    start, cache = {"x": None, "y": None}, {}
    for (day, kind), book in sorted(books_.items()):
        if day.year not in years:
            continue
        if any(not np.isfinite(leg[5]) for leg in book["legs"]):
            skipped["no_smile"] += 1
            continue
        n = int(np.searchsorted(dates, day, side="right"))
        if n < WARMUP:
            skipped["warmup"] += 1
            continue
        if day not in cache:
            hist = obs[max(0, n - WINDOW) : n]
            hx, hy = np.array([o[1] for o in hist]), np.array([o[2] for o in hist])
            gx, start["x"] = vm.fit_garch(hx, start["x"])
            gy, start["y"] = vm.fit_garch(hy, start["y"])
            cache.clear()
            cache[day] = {
                "fhs": vm.fhs(hx, hy, gx, gy),
                "mc": vm.student(vm.ewma_cov(hx, hy), DRAWS, seed=day.toordinal()),
            }
        scen = cache[day]
        dt = (book["next"] - day).days / 365
        scale = spot[day] * 1e-4
        for method, (sx, sy) in scen.items():
            for model, pair in revalue(book, sx, sy, dt).items():
                realised = -book["realised"][model] / scale
                for reval, losses in zip(("full", "approx"), pair, strict=True):
                    losses = losses / scale
                    v, es = vm.var_es(losses)
                    key = (kind, model, method, reval)
                    records.append((day, *key, v[0.95], v[0.99], v[0.975], es, realised))
                    kept[key].append(losses[:KEEP].astype(np.float32))
    return records, kept, dict(skipped)


def backtest(records, kept) -> list[dict]:
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[r[1:5]].append(i)
    out = []
    for key, idx in sorted(groups.items()):
        rows = [records[i] for i in idx]
        years = sorted({r[0].year for r in rows})
        for span in ("all", *years):
            sel = [j for j, r in enumerate(rows) if span == "all" or r[0].year == span]
            loss = np.array([rows[j][9] for j in sel])
            entry = {
                "book": key[0],
                "hedge": key[1],
                "method": key[2],
                "reval": key[3],
                "period": span,
                "n": len(sel),
            }
            for q, col in zip(LEVELS, (5, 6), strict=True):
                hits = loss > np.array([rows[j][col] for j in sel])
                lr, p = vm.kupiec(hits, 1 - q)
                ch = vm.christoffersen(hits, 1 - q)
                entry[f"var{round(q * 100)}"] = {
                    "hits": int(hits.sum()),
                    "expected": (1 - q) * len(sel),
                    "p_kupiec": p,
                    "p_ind": ch["p_ind"],
                    "p_cc": ch["p_cc"],
                }
            z, p = vm.z2_test(
                loss,
                [rows[j][7] for j in sel],
                [rows[j][8] for j in sel],
                [kept[key][j] for j in sel],
                draws=1000,
            )
            entry["es975"] = {"z2": z, "p": p}
            out.append(entry)
    return out


def stress(books_, obs, spot, years) -> dict:
    """Hypothetical and worst historical shocks, full revaluation, M2 and M4 books."""
    in_period = [o for o in obs if o[0].year in years]
    worst = sorted(in_period, key=lambda o: abs(o[1]), reverse=True)[:WORST]
    shocks = {f"x{x:+.0%} y{y * 100:+.0f}pt": (x, y) for x, y in SHOCKS}
    shocks.update({f"hist {d}": (x, y) for d, x, y in worst})
    x = np.array([s[0] for s in shocks.values()])
    y = np.array([s[1] for s in shocks.values()])
    result = defaultdict(lambda: {"loss_bp": -np.inf, "date": None})
    for (day, kind), book in sorted(books_.items()):
        if day.year not in years or any(not np.isfinite(leg[5]) for leg in book["legs"]):
            continue
        dt = (book["next"] - day).days / 365
        for model, (full, _) in revalue(book, x, y, dt).items():
            for name, loss in zip(shocks, full / (spot[day] * 1e-4), strict=True):
                cell = result[f"{kind} {model} {name}"]
                if loss > cell["loss_bp"]:
                    cell.update(loss_bp=float(loss), date=str(day))
    return dict(result)


def attribution(books_, obs, spot, years) -> list[dict]:
    """Realised book P&L against the P&L the models give for the realised factor move.

    The FRTB P&L attribution idea: Spearman correlation and Kolmogorov-Smirnov distance
    between the two series, plus their correlation and residual RMSE (bp). A diagnostic,
    with no decision rule attached.
    """
    move = {o[0]: o for o in obs}
    pairs = defaultdict(list)
    for (day, kind), book in sorted(books_.items()):
        nxt = book["next"]
        if day.year not in years or nxt not in move:
            continue
        if any(not np.isfinite(leg[5]) for leg in book["legs"]):
            continue
        _, x, y = move[nxt]
        scale = spot[day] * 1e-4
        dt = (nxt - day).days / 365
        for model, (full, approx) in revalue(book, np.array([x]), np.array([y]), dt).items():
            pairs[(kind, model)].append(
                (-book["realised"][model] / scale, full[0] / scale, approx[0] / scale)
            )
    out = []
    for (kind, model), rows in sorted(pairs.items()):
        realised, full, approx = np.array(rows).T
        for reval, model_loss in (("full", full), ("approx", approx)):
            out.append(
                {
                    "book": kind,
                    "hedge": model,
                    "reval": reval,
                    "n": len(rows),
                    "spearman": float(spearmanr(realised, model_loss)[0]),
                    "ks": float(ks_2samp(realised, model_loss).statistic),
                    "correlation": float(np.corrcoef(realised, model_loss)[0, 1]),
                    "residual_rmse_bp": float(np.sqrt(np.mean((realised - model_loss) ** 2))),
                    "realised_sd_bp": float(realised.std()),
                    "model_sd_bp": float(model_loss.std()),
                }
            )
    return out


def run(years, root: Path = ROOT) -> dict:
    years = sorted(set(years))
    period(years)
    history = [y for y in PIPELINE if y <= years[-1]]
    obs, spot = factors(history, root)
    folder = hedging_folder(root, years)
    with duckdb.connect() as db:
        for table in ("daily", "positions", "deltas"):
            db.read_parquet(str(folder / f"{table}.parquet")).create_view(table)
        books_ = books(db)
        records, kept, skipped = forecast(books_, obs, spot, years)
        tables.create(
            db,
            "forecasts",
            "quote_date DATE, book VARCHAR, hedge VARCHAR, method VARCHAR, reval VARCHAR, "
            "var95 DOUBLE, var99 DOUBLE, var975 DOUBLE, es975 DOUBLE, realised_loss DOUBLE",
            records,
        )
        db.execute(
            f"COPY forecasts TO '{(folder / 'risk_forecasts.parquet').as_posix()}' (FORMAT parquet)"
        )
    report = {
        "years": years,
        "history_years": history,
        "skipped": skipped,
        "backtests": backtest(records, kept),
        "stress": stress(books_, obs, spot, years),
        "attribution": attribution(books_, obs, spot, years),
    }
    (folder / "risk.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def headline(report) -> list[str]:
    lines = [f"skipped {report['skipped']}"]
    for b in report["backtests"]:
        if b["period"] == "all":
            v95, v99, es = b["var95"], b["var99"], b["es975"]
            lines.append(
                f"{b['book']:8} {b['hedge']} {b['method']:3} {b['reval']:6} n={b['n']} "
                f"VaR95 {v95['hits']}/{v95['expected']:.0f} p={v95['p_kupiec']:.2f} "
                f"VaR99 {v99['hits']}/{v99['expected']:.0f} p={v99['p_kupiec']:.2f} "
                f"cc={v99['p_cc']:.2f}  Z2={es['z2']:+.2f} p={es['p']:.2f}"
            )
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("years", nargs="+", type=int)
    print("\n".join(headline(run(parser.parse_args().years))))
