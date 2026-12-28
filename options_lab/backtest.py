"""Run the hedging backtest: every position, model, cost and rebalancing setting.

Inputs come from data/hedging: positions, marks, exits, forwards and deltas.
A position sells its contract at the bid at entry and buys it back at the ask at exit
("net"), or trades both at mid ("mid"). Each session's delta of a straddle is the sum of
its legs. A session without a delta (no screened chain, or no valid Heston fit yet)
keeps the previous hedge; the first session falls back to no hedge and is counted.
Errors are in basis points of the entry forward. An exit without a valid quote within
the wait is valued with the M2 Black-SVI model plus half the entry's relative spread.
The daily table keeps, per position and session, the P&L (bp), the hedge's delta and
the long option's M2 gamma and vega; the position itself is short.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np

from . import tables
from .hedging import hedge
from .ingest import ROOT, hedging_folder

MODELS = ("m0", "m1", "m2", "m3", "m4")
MAIN = {"prices": "net", "hedge_bp": 1.0, "every": 1}
SETTINGS = (
    MAIN,
    {"prices": "mid", "hedge_bp": 1.0, "every": 1},
    {"prices": "net", "hedge_bp": 0.0, "every": 1},
    {"prices": "net", "hedge_bp": 5.0, "every": 1},
    {"prices": "net", "hedge_bp": 1.0, "every": 5},
)
PAIRS = (("m4", "m2"), ("m3", "m2"), ("m1", "m2"))
BLOCK, DRAWS, SEED = 20, 10_000, 20261227


def sessions(db) -> dict:
    """Return {position_id: dict of per-session vectors} from the hedging tables."""
    rows = db.execute("""
        WITH legs AS (
            SELECT m.position_id, m.sid, m.quote_date, m.side, m.bid, m.ask, m.valid,
                   d.m1, d.m2, d.m3, d.m4, d.value_m2, d.gamma_m2, d.vega_m2, e.fallback
            FROM marks m
            JOIN positions p USING (position_id)
            JOIN exits e USING (position_id)
            LEFT JOIN deltas d ON d.quote_date = m.quote_date
                AND d.expire_date = p.expire_date AND d.strike = p.strike AND d.side = m.side
            WHERE m.sid <= e.exit_sid
        )
        SELECT l.position_id, l.sid, l.quote_date, sum(l.bid), sum(l.ask), bool_and(l.valid),
               sum(l.m1), sum(l.m2), sum(l.m3), sum(l.m4), sum(l.value_m2), sum(l.gamma_m2),
               sum(l.vega_m2), f.forward, f.rate, bool_or(l.fallback)
        FROM legs l JOIN positions p USING (position_id)
        JOIN forwards f ON f.quote_date = l.quote_date AND f.expire_date = p.expire_date
        GROUP BY l.position_id, l.sid, l.quote_date, f.forward, f.rate
        ORDER BY l.position_id, l.sid
    """).fetchall()
    out = defaultdict(lambda: defaultdict(list))
    names = ("m1", "m2", "m3", "m4", "value", "gamma", "vega", "forward", "rate")
    for pid, _, day, bid, ask, valid, *rest, fallback in rows:
        p = out[pid]
        p["fallback"] = fallback
        p["day"].append(day)
        p["bid"].append(bid)
        p["ask"].append(ask)
        p["valid"].append(valid)
        for name, value in zip(names, rest, strict=True):
            p[name].append(np.nan if value is None else value)
    return {
        pid: {k: v if k == "fallback" else np.array(v) for k, v in p.items()}
        for pid, p in out.items()
    }


def carried(delta):
    """Hold the previous delta where it is missing; zero before the first one."""
    d = np.asarray(delta, dtype=float).copy()
    filled = 0
    for i in range(d.size):
        if np.isnan(d[i]):
            d[i] = d[i - 1] if i else 0.0
            filled += 1
    return d, filled


def simulate(p: dict, model: str, prices: str, hedge_bp: float, every: int):
    mid = (p["bid"] + p["ask"]) / 2
    marks = np.where(p["valid"], mid, np.nan)
    marks, _ = carried(marks)  # an unquoted session keeps the previous mid
    if p.get("fallback"):
        # No valid quote at exit: model value plus half the entry's relative spread.
        model_value = p["value"][-1]
        if not np.isfinite(model_value):
            raise ValueError("Model-valued exit without an SVI value")
        half = (p["ask"][0] - p["bid"][0]) / (2 * mid[0])
        exit_net, exit_mid = model_value * (1 + half), model_value
        marks[-1] = model_value
    else:
        exit_net, exit_mid = p["ask"][-1], mid[-1]
    if prices == "net":
        entry, exit_ = p["bid"][0], exit_net
    else:
        entry, exit_ = mid[0], exit_mid
    if model == "m0":
        d, filled = np.zeros(len(mid)), 0
    else:
        d, filled = carried(p[model])
    times = np.array([(x - p["day"][0]).days for x in p["day"]], dtype=float) / 365
    result = hedge(
        times=times,
        forwards=p["forward"],
        rates=p["rate"][:-1],
        deltas=d,
        entry=entry,
        exit=exit_,
        marks=marks,
        every=every,
        hedge_bp=hedge_bp,
    )
    return result, filled, d


def run_all(db) -> tuple[list[tuple], list[tuple]]:
    info = {
        r[0]: r[1:]
        for r in db.execute(
            "SELECT position_id, kind, entry_sid, entry_date, entry_forward FROM positions "
            "WHERE skipped IS NULL"
        ).fetchall()
    }
    results, daily = [], []
    for pid, p in sessions(db).items():
        kind, entry_sid, entry_date, forward = info[pid]
        if np.isnan(p["forward"]).any() or np.isnan(p["rate"]).any():
            raise ValueError(f"Position {pid} lacks a forward or rate")
        for model in MODELS:
            for s in SETTINGS:
                out, filled, d = simulate(p, model, **s)
                results.append(
                    (
                        pid,
                        kind,
                        entry_sid,
                        entry_date,
                        model,
                        s["prices"],
                        s["hedge_bp"],
                        s["every"],
                        out.pnl / (forward * 1e-4),
                        out.option / (forward * 1e-4),
                        out.hedge / (forward * 1e-4),
                        out.carry / (forward * 1e-4),
                        out.cost / (forward * 1e-4),
                        out.turnover,
                        filled,
                        len(p["day"]),
                    )
                )
                if s is MAIN:
                    daily.extend(
                        (
                            pid,
                            model,
                            day,
                            float(v) / (forward * 1e-4),
                            float(dd),
                            float(g),
                            float(vg),
                        )
                        for day, v, dd, g, vg in zip(
                            p["day"], out.daily, d, p["gamma"], p["vega"], strict=True
                        )
                    )
    return results, daily


RESULT_COLUMNS = (
    "position_id BIGINT, kind VARCHAR, entry_sid BIGINT, entry_date DATE, model VARCHAR, "
    "prices VARCHAR, hedge_bp DOUBLE, every INTEGER, pnl_bps DOUBLE, option_bps DOUBLE, "
    "hedge_bps DOUBLE, carry_bps DOUBLE, cost_bps DOUBLE, turnover DOUBLE, "
    "carried_deltas INTEGER, sessions INTEGER"
)


def block_bootstrap(sessions_idx, a, b, block=BLOCK, draws=DRAWS, seed=SEED):
    """95% interval for RMSE(a) - RMSE(b), resampling blocks of entry sessions."""
    order = np.unique(sessions_idx)
    pos = np.searchsorted(order, sessions_idx)
    n = order.size
    sa = np.bincount(pos, a * a, n)
    sb = np.bincount(pos, b * b, n)
    cnt = np.bincount(pos, None, n)
    rng = np.random.default_rng(seed)
    blocks = -(-n // block)
    starts = rng.integers(0, n, size=(draws, blocks))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n] % n
    diff = np.sqrt(sa[idx].sum(1) / cnt[idx].sum(1)) - np.sqrt(sb[idx].sum(1) / cnt[idx].sum(1))
    point = np.sqrt(a @ a / a.size) - np.sqrt(b @ b / b.size)
    low, high = np.quantile(diff, [0.025, 0.975])
    return float(point), float(low), float(high)


def measures(x) -> dict:
    x = np.sort(np.asarray(x))
    tail = x[: max(1, int(np.ceil(0.025 * x.size)))]
    return {
        "n": int(x.size),
        "rmse": float(np.sqrt(np.mean(x**2))),
        "mean": float(x.mean()),
        "q05": float(np.quantile(x, 0.05)),
        "q01": float(np.quantile(x, 0.01)),
        "es975": float(-tail.mean()),
    }


def summarize(db) -> dict:
    report = {"measures": [], "comparisons": []}
    groups = db.execute("""
        SELECT kind, prices, hedge_bp, every, model, list(pnl_bps ORDER BY position_id),
               list(entry_sid ORDER BY position_id), list(year(entry_date) ORDER BY position_id),
               avg(cost_bps), avg(turnover)
        FROM results GROUP BY ALL ORDER BY ALL
    """).fetchall()
    table = {}
    for kind, prices, bp, every, model, pnl, sids, years, cost, turnover in groups:
        pnl, sids, years = np.array(pnl), np.array(sids), np.array(years)
        table[(kind, prices, bp, every, model)] = (pnl, sids, years)
        for year in ("all", *sorted(set(years.tolist()))):
            sel = slice(None) if year == "all" else years == year
            report["measures"].append(
                {
                    "kind": kind,
                    "prices": prices,
                    "hedge_bp": bp,
                    "every": every,
                    "model": model,
                    "period": year,
                    **measures(pnl[sel]),
                    **({"mean_cost_bps": cost, "mean_turnover": turnover} if year == "all" else {}),
                }
            )
    for (kind, prices, bp, every, model), (pnl, sids, years) in table.items():
        for a, b in PAIRS:
            if model != a:
                continue
            other = table[(kind, prices, bp, every, b)][0]
            for year in ("all", *sorted(set(years.tolist()))):
                sel = np.ones(pnl.size, bool) if year == "all" else years == year
                point, low, high = block_bootstrap(sids[sel], pnl[sel], other[sel])
                report["comparisons"].append(
                    {
                        "kind": kind,
                        "prices": prices,
                        "hedge_bp": bp,
                        "every": every,
                        "pair": f"{a}-{b}",
                        "period": year,
                        "rmse_diff": point,
                        "low": low,
                        "high": high,
                        "significant": bool(low > 0 or high < 0),
                    }
                )
    return report


def run(years, root: Path = ROOT) -> dict:
    years = sorted(set(years))
    folder = hedging_folder(root, years)
    with duckdb.connect(config={"threads": 2}) as db:
        for table in ("positions", "marks", "exits", "forwards", "deltas"):
            db.read_parquet(str(folder / f"{table}.parquet")).create_view(table)
        results, daily = run_all(db)
        db.execute(f"CREATE TABLE results ({RESULT_COLUMNS})")
        db.executemany(f"INSERT INTO results VALUES ({','.join('?' * 16)})", results)
        tables.create(
            db,
            "daily",
            "position_id BIGINT, model VARCHAR, quote_date DATE, pnl_bps DOUBLE, "
            "delta DOUBLE, gamma DOUBLE, vega DOUBLE",
            daily,
        )
        for table in ("results", "daily"):
            db.execute(f"COPY {table} TO '{(folder / table).as_posix()}.parquet' (FORMAT parquet)")
        report = summarize(db)
        db.execute("""
            CREATE TABLE first_missing AS
            SELECT DISTINCT m.position_id FROM marks m JOIN positions p USING (position_id)
            JOIN deltas d ON d.quote_date = m.quote_date AND d.expire_date = p.expire_date
                AND d.strike = p.strike AND d.side = m.side
            WHERE m.sid = p.entry_sid AND (isnan(d.m3) OR isnan(d.m2))
        """)
        report["fallback_exits"] = db.execute(
            "SELECT count(*) FROM exits WHERE fallback"
        ).fetchone()[0]
        report["carried"] = dict(
            zip(
                ("results_with_carried_deltas", "first_delta_missing"),
                db.execute("""
                SELECT countif(carried_deltas > 0), count(DISTINCT position_id) FILTER (
                    WHERE position_id IN (SELECT position_id FROM first_missing))
                FROM results WHERE model <> 'm0'
            """).fetchone(),
                strict=True,
            )
        )
    (folder / "backtest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def headline(report) -> list[str]:
    lines = []
    for m in report["measures"]:
        if (m["prices"], m["hedge_bp"], m["every"], m["period"]) == ("net", 1.0, 1, "all"):
            lines.append(
                f"{m['kind']:9} {m['model']}  rmse {m['rmse']:7.2f}  mean {m['mean']:7.2f}"
                f"  es975 {m['es975']:7.2f}  cost {m['mean_cost_bps']:5.2f}"
            )
    for c in report["comparisons"]:
        if (c["prices"], c["hedge_bp"], c["every"], c["period"]) == ("net", 1.0, 1, "all"):
            lines.append(
                f"{c['kind']:9} {c['pair']}  {c['rmse_diff']:6.2f} "
                f"[{c['low']:6.2f}, {c['high']:6.2f}]"
            )
    return lines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("years", nargs="+", type=int)
    print("\n".join(headline(run(parser.parse_args().years))))
