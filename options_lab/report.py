"""Write the research report (docs/REPORT.md) and its figures from the frozen runs.

Reads the outputs of the frozen pipeline for the three periods. One analysis, made after reading
the test results, is computed here and labelled exploratory in the report.
Run: `uv run --frozen python -m options_lab.report`.
"""

import json
from pathlib import Path

import duckdb
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import freeze, risk  # noqa: E402
from . import var_models as vm  # noqa: E402
from .deltas import atm_vol, load_smiles  # noqa: E402
from .ingest import PIPELINE, ROOT, hedging_folder  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "REPORT.md"
FIGURES = REPO / "docs" / "figures"
PERIODS = (("development", "Development 2015–2018"), ("validation", "Validation 2019"))
TEST = ("test", "Test 2020–2023")
MAIN = {"prices": "net", "hedge_bp": 1.0, "every": 1}
SETTINGS = (
    ("net", 1.0, 1, "net, 1 bp, daily (main)"),
    ("net", 0.0, 1, "net, 0 bp, daily"),
    ("net", 5.0, 1, "net, 5 bp, daily"),
    ("mid", 1.0, 1, "mid, 1 bp, daily"),
    ("net", 1.0, 5, "net, 1 bp, every 5 sessions"),
)
MODELS = ("m0", "m1", "m2", "m3", "m4")
NAMES = {
    "m0": "M0 unhedged",
    "m1": "M1 Black ATM",
    "m2": "M2 Black smile",
    "m3": "M3 Heston dV/dF",
    "m4": "M4 Heston min-var",
}
# Reference palette (dataviz skill), light mode, slots in fixed order.
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def load(period: str, name: str, root: Path = ROOT) -> dict | list:
    return json.loads((root / "hedging" / period / name).read_text(encoding="utf-8"))


def table(header: list[str], rows: list[list], align: str | None = None) -> str:
    """Markdown table; `align` is one letter per column (l or r), right by default."""
    align = align or "l" + "r" * (len(header) - 1)
    rule = ["---:" if a == "r" else "---" for a in align]
    lines = [header, rule, *[[str(c) for c in row] for row in rows]]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def ci(row: dict) -> str:
    mark = " *" if row["significant"] else ""
    return f"{row['rmse_diff']:+.1f} [{row['low']:+.1f}, {row['high']:+.1f}]{mark}"


def pick(rows: list[dict], **keys) -> dict:
    found = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    if len(found) != 1:
        raise KeyError(f"{len(found)} rows for {keys}")
    return found[0]


def spans(period: str, rows: list[dict]) -> list:
    years = sorted({r["period"] for r in rows if r["period"] != "all"})
    return ["all", *years] if period == "test" else ["all"]


def label(period: str, span) -> str:
    names = dict((*PERIODS, TEST))
    return names[period] if span == "all" else f"  {span}"


# ---------------------------------------------------------------- data coverage


def coverage(root: Path = ROOT) -> str:
    rows = []
    for year in range(2015, 2024):
        staged = json.loads((root / "staging" / str(year) / "manifest.json").read_text())
        quality = json.loads((root / "processed" / str(year) / "quality.json").read_text())
        dropped = len(staged.get("excluded_closures", {})) + len(
            staged.get("excluded_holiday_snapshots", {})
        )
        rows.append(
            [
                year,
                staged["sessions"],
                len(staged["missing_sessions"]),
                dropped,
                f"{staged['rows']:,}",
                quality["retained_sessions"],
            ]
        )
    header = ["Year", "Sessions", "Missing", "Dropped dates", "Quotes", "Screened sessions"]
    return table(header, rows)


# --------------------------------------------------------------------- hedging


def hedging_tables() -> tuple[str, str, str]:
    rmse, diff, sens = [], [], []
    for period, _ in (*PERIODS, TEST):
        b = load(period, "backtest.json")
        for span in spans(period, b["measures"]):
            for kind in ("straddle", "put", "call"):
                cells = [
                    pick(b["measures"], kind=kind, model=m, period=span, **MAIN) for m in MODELS
                ]
                rmse.append(
                    [label(period, span), kind, cells[0]["n"], *(f"{c['rmse']:.0f}" for c in cells)]
                )
            row = [label(period, span)]
            for kind in ("straddle", "put", "call"):
                row.append(ci(pick(b["comparisons"], kind=kind, pair="m4-m2", period=span, **MAIN)))
            diff.append(row)
        row = [label(period, "all")]
        for prices, cost, every, _ in SETTINGS:
            c = pick(b["comparisons"], kind="straddle", pair="m4-m2", period="all",
                     prices=prices, hedge_bp=cost, every=every)  # fmt: skip
            row.append(ci(c))
        sens.append(row)
    t1 = table(["Period", "Book", "Positions", *(NAMES[m] for m in MODELS)], rmse, "llr" + "r" * 5)
    t2 = table(["Period", "Straddle", "Put", "Call"], diff, "lrrr")
    t3 = table(["Period", *(s[3] for s in SETTINGS)], sens, "l" + "r" * len(SETTINGS))
    return t1, t2, t3


def figure_hedging(path: Path) -> None:
    rows = []
    for period, _ in (*PERIODS, TEST):
        b = load(period, "backtest.json")
        for span in spans(period, b["measures"]):
            name = dict((*PERIODS, TEST))[period] if span == "all" else str(span)
            cells = {k: pick(b["comparisons"], kind=k, pair="m4-m2", period=span, **MAIN)
                     for k in ("straddle", "put")}  # fmt: skip
            rows.append((name, cells))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    ys = list(range(len(rows)))[::-1]
    for ax, kind in zip(axes, ("straddle", "put"), strict=True):
        for y, (_, cells) in zip(ys, rows, strict=True):
            c = cells[kind]
            ax.plot([c["low"], c["high"]], [y, y], color=BLUE, lw=2, solid_capstyle="round")
            face = BLUE if c["significant"] else "white"
            ax.plot(c["rmse_diff"], y, "o", ms=8, mfc=face, mec=BLUE, mew=2, zorder=3)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(f"Short {kind}", color=INK, loc="left", fontsize=11)
        ax.set_xlabel("RMSE of M4 minus RMSE of M2 (bp of the forward)", color=MUTED)
        style(ax, grid="x")
    axes[0].set_yticks(ys, [r[0] for r in rows])
    fig.suptitle(
        "Heston minimum-variance hedge (M4) against the smile Black hedge (M2), 95% block-bootstrap"
        " interval; filled dot: significant",
        color=INK,
        fontsize=10,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ valuation


def oos_table() -> str:
    rows = []
    for period, _ in (*PERIODS, TEST):
        summary = load(period, "oos.json")["summary"]
        for span in spans(period, summary):
            cells = [label(period, span)]
            for h in (0, 1, 5):
                r = pick(summary, period=span, horizon=h)
                cells.append(f"{r['rmse_m1']:.1f} / {r['rmse_m2']:.1f} / {r['rmse_heston']:.1f}")
            rows.append(cells)
    return table(["Period", "t+0", "t+1", "t+5"], rows, "lrrr")


def figure_oos(path: Path) -> None:
    summary = load("test", "oos.json")["summary"]
    horizons = (0, 1, 5)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for key, name, color in (
        ("rmse_m1", "M1 Black ATM", BLUE),
        ("rmse_heston", "Heston", ORANGE),
        ("rmse_m2", "M2 smile, sticky strike", AQUA),
    ):
        values = [pick(summary, period="all", horizon=h)[key] for h in horizons]
        ax.plot(horizons, values, color=color, lw=2, marker="o", ms=8)
        ax.annotate(name, (horizons[-1], values[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=9)  # fmt: skip
    ax.set_xticks(horizons, ["t+0", "t+1", "t+5"])
    ax.set_xlim(-0.3, 7.6)
    ax.set_ylim(0, None)
    ax.set_ylabel("Pricing RMSE (bp of the forward)", color=MUTED)
    ax.set_title("Test 2020–2023: out-of-sample pricing error by horizon", color=INK,
                 loc="left", fontsize=11)  # fmt: skip
    style(ax, grid="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------- risk


def pvalue(p: float) -> str:
    return "<0.01" if p < 0.01 else f"{p:.2f}"


def risk_tables() -> tuple[str, str, str, str]:
    backs, approx, attrib = [], [], []
    for period, _ in (*PERIODS, TEST):
        r = load(period, "risk.json")
        for b in r["backtests"]:
            if b["period"] != "all":
                continue
            v95, v99, es = b["var95"], b["var99"], b["es975"]
            if b["reval"] == "full":
                backs.append(
                    [
                        label(period, "all"),
                        f"{b['book']} {b['hedge'].upper()}",
                        b["method"].upper(),
                        b["n"],
                        f"{v95['hits']}/{v95['expected']:.0f} ({pvalue(v95['p_kupiec'])})",
                        f"{v99['hits']}/{v99['expected']:.0f} ({pvalue(v99['p_kupiec'])})",
                        pvalue(v95["p_cc"]),
                        f"{es['z2']:+.2f} ({pvalue(es['p'])})",
                    ]
                )
            elif b["method"] == "fhs":
                full = pick(r["backtests"], book=b["book"], hedge=b["hedge"], method="fhs",
                            reval="full", period="all")  # fmt: skip
                approx.append(
                    [
                        label(period, "all"),
                        f"{b['book']} {b['hedge'].upper()}",
                        f"{full['var95']['hits']} / {v95['hits']}",
                        f"{full['var99']['hits']} / {v99['hits']}",
                    ]
                )
        for a in r["attribution"]:
            if a["reval"] == "full":
                attrib.append(
                    [
                        label(period, "all"),
                        f"{a['book']} {a['hedge'].upper()}",
                        a["n"],
                        f"{a['correlation']:.2f}",
                        f"{a['spearman']:.2f}",
                        f"{a['ks']:.2f}",
                        f"{a['realised_sd_bp']:.0f}",
                        f"{a['model_sd_bp']:.0f}",
                    ]
                )
    test = load("test", "risk.json")
    years = []
    for b in test["backtests"]:
        if b["period"] != "all" and b["reval"] == "full" and b["method"] == "fhs":
            v95, v99 = b["var95"], b["var99"]
            years.append(
                [
                    f"{b['book']} {b['hedge'].upper()}",
                    b["period"],
                    b["n"],
                    f"{v95['hits']}/{v95['expected']:.0f}",
                    f"{v99['hits']}/{v99['expected']:.0f}",
                ]
            )
    t1 = table(
        [
            "Period",
            "Book",
            "Method",
            "n",
            "VaR 95% hits (Kupiec p)",
            "VaR 99% hits (Kupiec p)",
            "VaR 95% Christoffersen cc p",
            "ES 97.5% Z2 (p)",
        ],  # fmt: skip
        backs,
        "lllrrrrr",
    )
    t2 = table(["Period", "Book", "VaR 95% hits, full / approx", "VaR 99% hits, full / approx"],
               approx, "llrr")  # fmt: skip
    t3 = table(["Period", "Book", "Days", "Correlation", "Spearman", "KS", "Realised SD (bp)",
                "Model SD (bp)"], attrib, "llrrrrrr")  # fmt: skip
    t4 = table(["Book", "Year", "n", "VaR 95% hits", "VaR 99% hits"], years, "llrrr")
    return t1, t2, t3, t4


def stress_table() -> str:
    stress = load("test", "risk.json")["stress"]
    rows = []
    for name, cell in stress.items():
        kind, model, scenario = name.split(" ", 2)
        if model == "m2":
            rows.append([scenario, kind, f"{cell['loss_bp']:,.0f}", cell["date"]])
    rows.sort(key=lambda r: (r[1], r[0]))
    return table(["Scenario", "Book", "Worst loss (bp of spot)", "On the book of"], rows, "llrl")


def figure_var(path: Path, root: Path = ROOT) -> int:
    source = root / "hedging" / "test" / "risk_forecasts.parquet"
    rows = duckdb.execute(
        """SELECT quote_date, var99, realised_loss FROM read_parquet(?)
           WHERE book = 'straddle' AND hedge = 'm2' AND method = 'fhs' AND reval = 'full'
           ORDER BY quote_date""",
        [str(source)],
    ).fetchall()
    days = [r[0] for r in rows]
    var = [r[1] for r in rows]
    loss = [r[2] for r in rows]
    hits = [(d, x) for d, v, x in rows if x > v]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(days, loss, width=1.0, color=MUTED, alpha=0.55, label="Realised one-day loss")
    ax.plot(days, var, color=BLUE, lw=2, label="VaR 99%, FHS, full revaluation")
    if hits:
        ax.plot(*zip(*hits, strict=True), "o", ms=8, mfc=ORANGE, mec="white", mew=2,
                label="Exceedance", zorder=3)  # fmt: skip
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_ylabel("bp of the forward (loss > 0)", color=MUTED)
    ax.set_title("Test 2020–2023: hedged short straddle book (M2 hedge), one-day VaR 99%",
                 color=INK, loc="left", fontsize=11)  # fmt: skip
    ax.legend(frameon=False, loc="upper right", fontsize=9, labelcolor=INK)
    style(ax, grid="y")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return len(hits)


# ------------------------------------------------- exploratory, after the test


def decompose_var(root: Path = ROOT, years=(2020, 2021, 2022, 2023)) -> dict:
    """Split the VaR conservatism of the test period between scenarios and revaluation.

    Exploratory, written after reading the test results. For each M2 book and session with an
    FHS forecast, the book is revalued under the factor move actually observed the next session.
    If the scenarios were right, those model losses would exceed VaR at the nominal rate; the gap
    between them and the realised losses is then due to the two-factor revaluation. Also compares
    the GARCH volatility forecasts of the two factors with their realised size.
    """
    obs, spot = risk.factors([y for y in PIPELINE if y <= max(years)], root)
    obs = sorted(obs)
    dates, move = [o[0] for o in obs], {o[0]: o for o in obs}
    folder = hedging_folder(root, list(years))
    sigma, counts = {"x": [], "y": []}, {}
    with duckdb.connect() as db:
        for name in ("daily", "positions", "deltas"):
            db.read_parquet(str(folder / f"{name}.parquet")).create_view(name)
        books_ = risk.books(db)
        var = {
            (r[0], r[1]): r[2:]
            for r in db.execute(
                """SELECT quote_date, book, var95, var99 FROM read_parquet(?)
                   WHERE hedge = 'm2' AND method = 'fhs' AND reval = 'full'""",
                [str(folder / "risk_forecasts.parquet")],
            ).fetchall()
        }
    start, seen = {"x": None, "y": None}, set()
    for (day, kind), book in sorted(books_.items()):
        if (day, kind) not in var or book["next"] not in move:
            continue
        _, x, y = move[book["next"]]
        if day not in seen:
            seen.add(day)
            n = int(np.searchsorted(dates, day, side="right"))
            hist = obs[max(0, n - risk.WINDOW) : n]
            for key, column, realised in (("x", 1, x), ("y", 2, y)):
                h = np.array([o[column] for o in hist])
                fit, start[key] = vm.fit_garch(h, start[key])
                sigma[key].append((np.sqrt(fit.variances(h)[1]), abs(realised)))
        scale = spot[day] * 1e-4
        dt = (book["next"] - day).days / 365
        model = risk.revalue(book, np.array([x]), np.array([y]), dt)["m2"][0][0] / scale
        realised = -book["realised"]["m2"] / scale
        v95, v99 = var[(day, kind)]
        c = counts.setdefault(kind, {"n": 0, "model95": 0, "model99": 0, "real95": 0, "real99": 0})
        c["n"] += 1
        c["model95"] += int(model > v95)
        c["model99"] += int(model > v99)
        c["real95"] += int(realised > v95)
        c["real99"] += int(realised > v99)
    factor = {
        k: {"forecast_sd": float(np.mean([a for a, _ in v])),
            "realised_rms": float(np.sqrt(np.mean([b**2 for _, b in v])))}
        for k, v in sigma.items()
    }  # fmt: skip
    return {"books": counts, "factors": factor}


def decomposition_table(d: dict) -> str:
    rows = []
    for kind, c in sorted(d["books"].items()):
        rows.append(
            [
                f"{kind} M2",
                c["n"],
                f"{0.05 * c['n']:.0f} / {0.01 * c['n']:.0f}",
                f"{c['model95']} / {c['model99']}",
                f"{c['real95']} / {c['real99']}",
            ]
        )
    header = ["Book", "Sessions", "Expected (95% / 99%)", "Model loss on observed move",
              "Realised loss"]  # fmt: skip
    return table(header, rows, "lrrrr")


# ----------------------------------------------------------------- calibration


def spot_variance_cov(root: Path = ROOT, years=range(2015, 2019), tau=30 / 365) -> dict:
    """Daily covariance of the index log-return with the change of 30-day ATM implied variance:
    realised in development, and implied by each session's Heston fit (ρ ξ v0 dt times the
    response (1 - e^(-κτ)) / (κτ) of 30-day expected variance to v0)."""
    _, spot = risk.factors(years, root)
    atm = {}
    for year in years:
        for day, rows in load_smiles([year], root).items():
            atm[day.astype(object)] = atm_vol(rows)
    path = (root / "hedging" / "development" / "heston_daily.parquet").as_posix()
    fits = dict(duckdb.sql(f"SELECT quote_date, [v0, kappa, xi, rho] FROM '{path}' "
                           "WHERE kappa IS NOT NULL").fetchall())  # fmt: skip
    days = sorted(d for d in atm if d in spot)
    x, dw, model = [], [], []
    for a, b in zip(days[:-1], days[1:], strict=True):
        if a not in fits:
            continue
        v0, kappa, xi, rho = fits[a]
        x.append(np.log(spot[b] / spot[a]))
        dw.append(atm[b] ** 2 - atm[a] ** 2)
        model.append(
            rho * xi * v0 * (1 - np.exp(-kappa * tau)) / (kappa * tau) * (b - a).days / 365
        )
    return {"sessions": len(x), "realised": float(np.cov(x, dw)[0, 1]),
            "model": float(np.mean(model))}  # fmt: skip


def heston_table() -> str:
    rows = []
    for period, _ in (*PERIODS, TEST):
        d = load(period, "deltas.json")
        h = d["heston"]
        rows.append(
            [
                label(period, "all"),
                h["sessions"],
                h["failed"],
                f"{h['near_bound'] / h['sessions']:.0%}",
                f"{h['median_rmse_bps']:.1f}",
                f"{h['p99_rmse_bps']:.1f}",
                f"{d['missing_heston'] / d['contract_days']:.0%}",
            ]
        )
    header = ["Period", "Sessions", "Failed", "At a bound", "Median RMSE (bp)", "p99 RMSE (bp)",
              "Contract-days without a chain"]  # fmt: skip
    return table(header, rows)


def style(ax, grid: str) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------- report


def build(root: Path = ROOT) -> str:
    manifest = freeze.check()
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_hedging(FIGURES / "hedging-m4-m2.png")
    figure_oos(FIGURES / "oos-horizons.png")
    hits = figure_var(FIGURES / "var-straddle-test.png", root)
    rmse, diff, sens = hedging_tables()
    backs, approx, attrib, years = risk_tables()
    split = decompose_var(root)
    fx, fy = split["factors"]["x"], split["factors"]["y"]
    b = load("test", "backtest.json")["comparisons"]
    main = pick(b, kind="straddle", pair="m4-m2", period="all", **MAIN)
    oos = pick(load("test", "oos.json")["summary"], period="all", horizon=1)
    cov = spot_variance_cov(root)
    return TEXT.format(
        frozen_on=manifest["frozen_on"],
        files=len(manifest["files"]),
        main=ci(main),
        oos_m2=f"{oos['rmse_m2']:.1f}",
        oos_heston=f"{oos['rmse_heston']:.1f}",
        coverage=coverage(root),
        rmse=rmse,
        diff=diff,
        sens=sens,
        oos=oos_table(),
        heston=heston_table(),
        backs=backs,
        approx=approx,
        attrib=attrib,
        years=years,
        stress=stress_table(),
        split=decomposition_table(split),
        x_sd=f"{100 * fx['forecast_sd']:.2f}",
        x_rms=f"{100 * fx['realised_rms']:.2f}",
        y_sd=f"{100 * fy['forecast_sd']:.2f}",
        y_rms=f"{100 * fy['realised_rms']:.2f}",
        hits=hits,
        cov_model=1e5 * cov["model"],
        cov_real=1e5 * cov["realised"],
        cov_n=cov["sessions"],
    )


TEXT = """# SPX options: pricing, hedging and market risk — research report

*Generated by `options_lab/report.py` from the outputs of the frozen code. Frozen on {frozen_on}
({files} files fingerprinted in [FREEZE.json](plans/FREEZE.json), git tag `freeze-2026-12-28-r1`).
Every number below can be regenerated with `uv run --frozen python -m options_lab.report`.
The step 8 extension (local and local-stochastic volatility, exotics, smile dynamics) is
reported separately in [EXOTICS-REPORT.md](EXOTICS-REPORT.md), and step 9 (Monte Carlo
Greeks, adjoint differentiation, Greeks model risk) in [GREEKS-REPORT.md](GREEKS-REPORT.md),
and step 10 (rough volatility, neural calibration) in [ROUGH-REPORT.md](ROUGH-REPORT.md).
The review of each component, with findings and conditions of use, is in
[VALIDATION-REPORT.md](VALIDATION-REPORT.md).*

## Summary

The study asks whether a stochastic-volatility hedge (Heston minimum-variance delta, M4) beats the
practitioners' smile-adjusted Black-Scholes delta (M2) on SPX options, net of costs, and whether
one-day VaR and Expected Shortfall of the hedged books have the coverage they claim. All rules
were written and frozen on 2015–2019 before any 2020–2023 data were downloaded; the test period
was run once.

- **Hedging.** On the main hypothesis, short 30-day straddles hedged daily at 1 bp, the P&L RMSE
  of M4 minus that of M2 is {main} bp over 2020–2023 (negative favours M4). Development
  (2015–2018) and validation (2019) point the same way, but the 95% block-bootstrap interval
  includes zero in all three periods: **the hypothesis is not confirmed.** The ranking of the simpler models is clear and stable:
  the smile delta beats the at-the-money delta in every period and year, and the Heston dV/dF
  delta (M3) is the worst hedge on every period and book except the 2019 put.
- **Valuation.** Freezing the SVI smile at fixed strike prices the next day's options with an RMSE
  of {oos_m2} bp of the forward, against {oos_heston} bp for the daily-calibrated Heston model.
- **Risk.** For the M2-hedged books, filtered historical simulation gives correct coverage in
  development and validation. In the test period it is too conservative (too few exceedances,
  negative Z2), 2020 included.
  An exploratory decomposition traces most of it to the revaluation: the parallel
  shift of the smile at fixed strike overstates the hedged books' volatility exposure.

## 1. Data and design

SPX end-of-day option chains (OptionsDX, 4 pm snapshot), US Treasury bill curve for discounting,
forward implied by put-call parity on each expiry. No vendor data are stored in this repository;
only aggregate results are published.

| Period | Use |
|---|---|
| 2015–2018 | Development: engines, tests and numerical settings |
| 2019 | Validation: full run with frozen settings, bug fixes only |
| 2020–2023 | Test: one run after the joint freeze, results by year |

{coverage}

*Missing*: exchange sessions absent from the vendor files. *Dropped dates*: the Cboe closure of
5 December 2018, and nine vendor snapshots dated on the 2022 exchange holidays. *Screened
sessions*: sessions with at least one expiry passing every screening rule (parity, spreads,
no-arbitrage convexity and slope); the strict convexity screen drops whole sessions, notably in
2020, and was left unchanged after the freeze.

**Fixes logged after the freeze.** One data fix was made during the test run: the 2022 holiday
snapshots stopped ingestion, as designed, and were then dropped like the 2018 closure. It was made
before any 2020–2023 hedging, valuation or risk result had been computed, and a new freeze was
written. 2022 is therefore kept as an ordinary test year (decision of 28 December 2026). The
fixes made on 2019 are listed in the [hedging protocol](plans/HEDGING-PROTOCOL.md).

## 2. Hedging

Positions: a short put (strike 0.95 F), a short straddle (at the forward) and a short call
(1.03 F), opened each session with about 30 days to expiry and closed 7 days before expiry;
one contract each, self-financing, hedged with the forward. P&L in basis points of the forward
at entry. Full rules: [hedging protocol](plans/HEDGING-PROTOCOL.md).

P&L RMSE (bp), main setting (net prices, 1 bp hedge cost, daily rebalancing):

{rmse}

M4 minus M2 RMSE (bp), 95% block-bootstrap interval (20-session blocks, 10,000 draws);
negative favours M4; * marks an interval excluding zero:

{diff}

![M4 minus M2 by period](figures/hedging-m4-m2.png)

Straddle M4 minus M2 under the five frozen settings:

{sens}

Reading: over each whole period M4 is ahead on the straddle (by 7 to 15 bp of RMSE) and the put
(by 1 to 12 bp); only the put in development clears zero. With overlapping positions the intervals stay wide. The gain
is concentrated in stressed years (2020, 2022) and reverses in calm 2023. The Heston dV/dF delta
(M3) is consistently worse than M2: the calibrated model overstates the spot-variance covariance
(daily covariance of the index return with the change of 30-day at-the-money variance, about
{cov_model:.1f} × 10⁻⁵ implied by the fits against {cov_real:.1f} × 10⁻⁵ realised over
{cov_n} development sessions), so its smile dynamics over-correct.

## 3. Out-of-sample valuation

Option prices of day t+h predicted from day t, RMSE in bp of the forward, M1 (flat at-the-money
volatility) / M2 (SVI smile at fixed strike) / Heston (calibration of day t):

{oos}

![Pricing error by horizon](figures/oos-horizons.png)

Daily Heston calibration diagnostics (fallback to the last valid parameters when the fit fails or
its error exceeds 15 bp):

{heston}

A calibration at a parameter bound is still used and counted; the share is high, which is a
stated limitation of a five-parameter fit to one day's smile.

## 4. Market risk

Books: every hedged short put (resp. straddle) position open on a session, about 16 at a time,
M2 hedge as reference and M4 as secondary. One-day VaR 95% and 99% and ES 97.5% from two risk
factors (index log-return, change of 30-day at-the-money volatility applied as a parallel smile
shift), by filtered historical simulation (GARCH(1,1), 500 sessions) or a Student-t Monte Carlo
(5 degrees of freedom, EWMA covariance). Full rules: [risk protocol](plans/RISK-PROTOCOL.md).

Backtests, full revaluation (hits / expected; tests reject at 5%):

{backs}

Test period by year, FHS, full revaluation:

{years}

![VaR 99% and realised losses, test period](figures/var-straddle-test.png)

The straddle book shown has {hits} exceedances of its VaR 99% in the test period.

Full revaluation against the delta-gamma-vega-theta approximation, FHS (hits, full / approx):

{approx}

P&L attribution (FRTB-style diagnostic, no decision rule): realised daily P&L against the P&L
the two factors explain under full revaluation, on the observed factor moves:

{attrib}

Reading: rank correlation stays between about 0.7 and 0.8 in every period, but for the M2 books
the model's P&L is more volatile than the realised P&L: shifting the whole smile by the
at-the-money change overstates the moves of out-of-the-money volatilities. The M4 books carry a
residual delta that the factors explain less well (lower correlation), and their VaR had too
many exceedances in development.

**Exploratory analysis, made after reading the test results.** Where does the test-period
conservatism of the M2 books come from? Each book is revalued under the factor move actually
observed the next session. If the scenarios were right, these model losses would exceed the VaR
at the nominal rate; the remaining gap to the realised losses is due to the revaluation.

{split}

Exceedances of the FHS VaR, full revaluation, test sessions where the next move is observed.
The GARCH forecasts of daily factor size were {x_sd}% for the index (realised {x_rms}%) and
{y_sd} volatility points for the at-the-money volatility (realised {y_rms}). The scenarios are
somewhat too wide, mostly through the volatility factor, but most of the gap comes from the
two-factor revaluation: the realised P&L of the hedged books moves much less than the parallel
smile shift implies. For the M2 books FHS is therefore conservative: safe for a supervisor,
costly in capital. A sticky-delta or skew-aware volatility factor would be the next model to
test, on new data.

Stress tests, test period, M2 books (worst full-revaluation loss over all sessions; historical
scenarios replay the five largest index moves of the period):

{stress}

## 5. Limitations

- About 1,000 sessions per four years: a 99% VaR expects about ten exceedances, so the risk tests
  have little power, and a non-rejection is weak evidence.
- Overlapping positions make P&L series autocorrelated; the block bootstrap accounts for it, a
  simple t-test would not.
- Two risk factors only: skew and term-structure moves are not shocked.
- The strict convexity screen removes whole sessions; risk forecasts and Heston calibrations are
  missing on those days, and deltas are carried forward.
- End-of-day data: no intraday rebalancing, and costs are modelled, not observed.

## 6. Reproduce

```
uv sync
uv run --frozen python -m options_lab.freeze check
for y in 2015 ... 2023: ingest, clean, pilot, svi_pilot   (one year per command)
uv run --frozen python -m options_lab.rates 2015 2016 2017 2018 2019 2020 2021 2022 2023
for each period: positions, forwards, deltas, backtest, oos, risk   (years of the period)
uv run --frozen python -m options_lab.report
```
"""


if __name__ == "__main__":
    OUT.write_text(build(), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(REPO)} and {len(list(FIGURES.glob('*.png')))} figures")
