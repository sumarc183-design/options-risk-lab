"""Options Risk Lab demo. Run: `uv run --frozen streamlit run app/streamlit_app.py`."""

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import logic  # noqa: E402
from options_lab.heston import Heston  # noqa: E402

st.set_page_config(page_title="Options Risk Lab", layout="wide")


@st.cache_data
def bundle() -> dict:
    return logic.load_bundle()


def period_picker(key: str, default: str = "test") -> str:
    names = list(logic.PERIOD_NAMES)
    return st.selectbox(
        "Period",
        names,
        index=names.index(default),
        format_func=logic.PERIOD_NAMES.get,
        key=key,
    )


def span_name(span) -> str:
    return "Whole period" if span == "all" else str(span)


data = bundle()
periods = data["periods"]

st.title("Options Risk Lab")
st.caption(
    "SPX options, 2015–2023: pricing, dynamic hedging and market risk. Rules frozen on "
    f"{data['frozen_on']} before the 2020–2023 test data were opened; the test was run once."
)

overview, hedging, valuation, risk, calibration, exotics, greeks_tab, rough_tab, pricer = st.tabs(
    ["Overview", "Hedging", "Valuation", "Market risk", "Heston calibration",
     "Exotics and model risk", "Greeks and adjoint", "Rough volatility", "Pricer"]
)  # fmt: skip

# ------------------------------------------------------------------- overview
with overview:
    test = periods["test"]
    main = next(
        c
        for c in logic.setting_rows(test["comparisons"], "Net prices, 1 bp, daily (main)")
        if c["kind"] == "straddle" and c["pair"] == "m4-m2" and c["period"] == "all"
    )
    oos = next(r for r in test["oos"] if r["period"] == "all" and r["horizon"] == 1)
    fhs = next(
        b
        for b in test["risk_backtests"]
        if (b["book"], b["hedge"], b["method"], b["reval"], b["period"])
        == ("straddle", "m2", "fhs", "full", "all")
    )
    a, b, c = st.columns(3)
    a.metric(
        "Straddle hedge: RMSE of M4 minus M2 (test)",
        f"{main['rmse_diff']:+.1f} bp",
        help=f"95% block-bootstrap interval [{main['low']:+.1f}, {main['high']:+.1f}]",
        delta="not significant" if not main["significant"] else "significant",
        delta_color="off",
    )
    b.metric(
        "Next-day pricing RMSE: smile vs Heston",
        f"{oos['rmse_m2']:.1f} vs {oos['rmse_heston']:.1f} bp",
    )
    c.metric(
        "VaR 99% exceedances, straddle book (test)",
        f"{fhs['var99']['hits']} of {fhs['var99']['expected']:.0f} expected",
    )
    st.markdown(
        """
**Question.** Does a stochastic-volatility hedge (Heston minimum-variance delta, M4) beat the
practitioners' smile-adjusted Black–Scholes delta (M2) on SPX options, net of costs? And do
one-day VaR and Expected Shortfall of the hedged books have the coverage they claim?

**Answers on the untouched 2020–2023 test.**
- *Hedging*: M4 is ahead on straddles in every period, but the 95% interval includes zero:
  the main hypothesis is not confirmed.
- *Valuation*: freezing the SVI smile at fixed strike predicts tomorrow's prices about twice as
  well as the daily-calibrated Heston model.
- *Risk*: filtered historical simulation is correct on 2015–2019 but too conservative on
  2020–2023; most of it comes from the parallel smile shift used in revaluation (exploratory).

Full method and limitations: `docs/REPORT.md` and the two protocols in `docs/plans/`.
"""
    )
    st.subheader("Data coverage")
    cov = pd.DataFrame(data["coverage"]).rename(
        columns={
            "year": "Year",
            "sessions": "Sessions",
            "missing": "Missing sessions",
            "quotes": "Quotes kept",
            "screened": "Screened sessions",
        }
    )
    st.dataframe(cov, hide_index=True, width="stretch")

# -------------------------------------------------------------------- hedging
with hedging:
    left, mid, right = st.columns(3)
    with left:
        period = period_picker("hedge_period")
    with mid:
        kind = st.selectbox("Position", ["straddle", "put", "call"], key="hedge_kind")
    with right:
        setting = st.selectbox("Setting", list(logic.SETTINGS), key="hedge_setting")
    rows = logic.setting_rows(periods[period]["measures"], setting)
    table = pd.DataFrame(
        [
            {
                "Span": span_name(r["period"]),
                "Model": logic.MODEL_NAMES[r["model"]],
                "Positions": r["n"],
                "RMSE (bp)": round(r["rmse"], 1),
                "Mean (bp)": round(r["mean"], 1),
                "ES 97.5% (bp)": round(r["es975"], 1),
            }
            for r in rows
            if r["kind"] == kind
        ]
    )
    chart_data = table[table["Model"] != logic.MODEL_NAMES["m0"]]
    st.altair_chart(
        alt.Chart(chart_data)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("RMSE (bp):Q", title="P&L RMSE (bp of the forward)"),
            y=alt.Y("Model:N", title=None, sort=list(logic.MODEL_NAMES.values())),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(
                    domain=list(logic.MODEL_NAMES.values())[1:], range=list(logic.SLOTS[:4])
                ),
                legend=None,
            ),
            row=alt.Row("Span:N", title=None, sort=[span_name(s) for s in logic.spans(rows)]),
            tooltip=["Span", "Model", "RMSE (bp)", "Mean (bp)", "ES 97.5% (bp)", "Positions"],
        )
        .properties(height=110, width=560),
    )
    st.caption("Unhedged M0 is left out of the chart for scale; it is in the table below.")
    st.dataframe(table, hide_index=True, width="stretch")

    st.subheader("Model comparisons, 95% block-bootstrap intervals")
    comps = logic.setting_rows(periods[period]["comparisons"], setting)
    comp = pd.DataFrame(
        [
            {
                "Span": span_name(r["period"]),
                "Pair": r["pair"].upper().replace("-", " − "),
                "RMSE difference (bp)": round(r["rmse_diff"], 1),
                "Low": round(r["low"], 1),
                "High": round(r["high"], 1),
                "Significant": "yes" if r["significant"] else "no",
            }
            for r in comps
            if r["kind"] == kind
        ]
    )
    base = alt.Chart(comp).encode(
        y=alt.Y("Span:N", sort=[span_name(s) for s in logic.spans(comps)], title=None),
        tooltip=["Pair", "Span", "RMSE difference (bp)", "Low", "High", "Significant"],
    )
    forest = (
        base.mark_rule(strokeWidth=2, color=logic.SLOTS[0]).encode(
            x=alt.X("Low:Q", title="RMSE of first model minus second (bp); negative favours it"),
            x2="High:Q",
        )
        + base.mark_point(size=90, filled=True, color=logic.SLOTS[0]).encode(
            x="RMSE difference (bp):Q",
            opacity=alt.condition("datum.Significant == 'yes'", alt.value(1), alt.value(0.35)),
        )
        + alt.Chart(comp).mark_rule(color=logic.MUTED).encode(x=alt.datum(0))
    ).facet(column=alt.Column("Pair:N", title=None))
    st.altair_chart(forest)
    st.caption("Solid dot: the interval excludes zero.")

# ------------------------------------------------------------------ valuation
with valuation:
    period = period_picker("oos_period")
    oos_rows = periods[period]["oos"]
    long = pd.DataFrame(
        [
            {
                "Span": span_name(r["period"]),
                "Horizon": f"t+{r['horizon']}",
                "Model": name,
                "RMSE (bp)": round(r[key], 2),
                "Prices": r["n"],
            }
            for r in oos_rows
            for key, name in (
                ("rmse_m1", "M1 Black ATM"),
                ("rmse_heston", "Heston"),
                ("rmse_m2", "M2 smile, sticky strike"),
            )
        ]
    )
    span = st.selectbox(
        "Span",
        logic.spans(oos_rows),
        format_func=span_name,
        key=f"oos_span_{period}",
    )
    view = long[long["Span"] == span_name(span)]
    st.altair_chart(
        alt.Chart(view)
        .mark_line(point=alt.OverlayMarkDef(size=80, filled=True), strokeWidth=2)
        .encode(
            x=alt.X("Horizon:N", sort=["t+0", "t+1", "t+5"], title=None),
            y=alt.Y("RMSE (bp):Q", title="Pricing RMSE (bp of the forward)"),
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(
                    domain=["M1 Black ATM", "Heston", "M2 smile, sticky strike"],
                    range=list(logic.SLOTS[:3]),
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["Model", "Horizon", "RMSE (bp)", "Prices"],
        )
        .properties(height=360),
        width="stretch",
    )
    st.caption(
        "Prices of day t+h predicted from day t. t+0 is the in-sample fit; Heston is "
        "recalibrated each day on a few maturities and strikes."
    )
    st.dataframe(view, hide_index=True, width="stretch")

# ----------------------------------------------------------------------- risk
with risk:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        period = period_picker("risk_period")
    with c2:
        book = st.selectbox("Book", ["straddle", "put"], key="risk_book")
    with c3:
        hedge = st.selectbox(
            "Hedge", ["m2", "m4"], format_func=logic.MODEL_NAMES.get, key="risk_hedge"
        )
    with c4:
        method = st.selectbox(
            "Scenarios",
            ["fhs", "mc"],
            key="risk_method",
            format_func={"fhs": "Filtered historical (GARCH)", "mc": "Student-t Monte Carlo"}.get,
        )
    level = st.radio("VaR level", ["99%", "95%"], horizontal=True)
    key = "var99" if level == "99%" else "var95"
    daily = pd.DataFrame(logic.series(periods[period]["risk_series"], book, hedge, method))
    daily["date"] = pd.to_datetime(daily["date"])
    daily["hit"] = daily["hit99"] if key == "var99" else daily["hit95"]
    hover = alt.selection_point(fields=["date"], nearest=True, on="pointerover", empty=False)
    base = alt.Chart(daily).encode(x=alt.X("date:T", title=None))
    chart = alt.layer(
        base.mark_bar(color=logic.MUTED, opacity=0.5).encode(
            y=alt.Y("loss:Q", title="bp of the forward (loss > 0)")
        ),
        base.mark_line(color=logic.SLOTS[0], strokeWidth=2).encode(y=f"{key}:Q"),
        base.transform_filter("datum.hit")
        .mark_point(size=90, filled=True, color=logic.SLOTS[1], stroke="white", strokeWidth=2)
        .encode(y="loss:Q"),
        base.mark_rule(color=logic.MUTED)
        .encode(
            opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
            tooltip=[
                alt.Tooltip("date:T", title="Session"),
                alt.Tooltip(f"{key}:Q", title=f"VaR {level}", format=".0f"),
                alt.Tooltip("es975:Q", title="ES 97.5%", format=".0f"),
                alt.Tooltip("loss:Q", title="Realised loss", format=".0f"),
            ],
        )
        .add_params(hover),
    ).properties(height=380)
    st.altair_chart(chart, width="stretch")
    st.caption(
        f"Blue: one-day VaR {level} forecast at the 4 pm snapshot. Grey bars: realised loss to "
        "the next session. Orange: exceedances. Full revaluation."
    )
    tests = [
        b
        for b in periods[period]["risk_backtests"]
        if (b["book"], b["hedge"], b["method"]) == (book, hedge, method)
    ]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Span": span_name(b["period"]),
                    "Revaluation": b["reval"],
                    "Forecasts": b["n"],
                    "VaR 95% hits / expected": f"{b['var95']['hits']} / "
                    f"{b['var95']['expected']:.0f}",
                    "Kupiec p (95%)": round(b["var95"]["p_kupiec"], 3),
                    "VaR 99% hits / expected": f"{b['var99']['hits']} / "
                    f"{b['var99']['expected']:.0f}",
                    "Kupiec p (99%)": round(b["var99"]["p_kupiec"], 3),
                    "Christoffersen cc p (95%)": round(b["var95"]["p_cc"], 3),
                    "Z2 (ES 97.5%)": round(b["es975"]["z2"], 2),
                    "Z2 p": round(b["es975"]["p"], 3),
                }
                for b in tests
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Stress tests (full revaluation, worst session of the period)")
    stress = pd.DataFrame(
        [
            {
                "Scenario": name.split(" ", 2)[2],
                "Worst loss (bp)": round(v["loss_bp"]),
                "On the book of": v["date"],
            }  # fmt: skip
            for name, v in periods[period]["stress"].items()
            if name.startswith(f"{book} {hedge} ")
        ]
    )
    st.dataframe(stress, hide_index=True, width="stretch")

# -------------------------------------------------------------- calibration
with calibration:
    period = period_picker("cal_period")
    params = pd.DataFrame(
        periods[period]["heston_daily"],
        columns=["date", "v0", "kappa", "theta", "xi", "rho", "RMSE (bp)", "At a bound"],
    )
    params["date"] = pd.to_datetime(params["date"])
    s = periods[period]["heston_summary"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sessions calibrated", s["sessions"])
    m2.metric("Failed", s["failed"])
    m3.metric("At a parameter bound", f"{s['near_bound'] / s['sessions']:.0%}")
    m4.metric("Median fit RMSE", f"{s['median_rmse_bps']:.1f} bp")
    choice = st.selectbox(
        "Parameter",
        ["rho", "xi", "kappa", "theta", "v0", "RMSE (bp)"],
        format_func={
            "rho": "ρ, spot–variance correlation",
            "xi": "ξ, volatility of variance",
            "kappa": "κ, mean reversion",
            "theta": "θ, long-run variance",
            "v0": "v0, current variance",
            "RMSE (bp)": "Fit RMSE (bp)",
        }.get,
    )
    st.altair_chart(
        alt.Chart(params)
        .mark_line(color=logic.SLOTS[0], strokeWidth=2)
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y(f"{choice}:Q", title=choice),
            tooltip=[
                alt.Tooltip("date:T", title="Session"),
                alt.Tooltip(f"{choice}:Q", format=".4f"),
            ],
        )
        .properties(height=340),
        width="stretch",
    )
    st.caption("Daily calibration, warm-started from the previous session.")

# ------------------------------------------------------------------- exotics
with exotics:
    ex = data.get("exotics")
    if not ex:
        st.info("Step 8 outputs are not in the bundle: run options_lab.exotics and ssr, then "
                "app.export.")  # fmt: skip
    else:
        st.markdown(
            "Several models reprice the same SPX vanilla surface (SSVI, 64 snapshot dates) and "
            "still disagree on path-dependent products. The local-stochastic volatility (LSV) "
            "line runs from pure local volatility (mix 0) to full stochastic volatility (mix 1); "
            "every point is recalibrated by the particle method to reprice the vanillas. No "
            "exotic market prices are used: this is model disagreement, not accuracy."
        )
        product = st.selectbox("Product", list(logic.PRODUCTS),
                               format_func=lambda p: logic.PRODUCTS[p][0])  # fmt: skip
        line = pd.DataFrame(logic.mixing_line(ex["days"], product))
        band = (
            alt.Chart(line)
            .mark_area(color=logic.SLOTS[0], opacity=0.18)
            .encode(
                x=alt.X("mix:Q", title="Mixing factor (0 = local vol, 1 = full stochastic vol)"),
                y=alt.Y("q1:Q", title="Against local vol (bp; coupon: bp a year)"),
                y2="q3:Q",
            )
        )
        mid = alt.Chart(line).mark_line(color=logic.SLOTS[0], strokeWidth=2, point=True).encode(
            x="mix:Q", y="median:Q",
            tooltip=[alt.Tooltip("mix:Q", title="Mix"),
                     alt.Tooltip("median:Q", title="Median (bp)", format=".1f"),
                     alt.Tooltip("q1:Q", title="25th pct", format=".1f"),
                     alt.Tooltip("q3:Q", title="75th pct", format=".1f")])  # fmt: skip
        st.altair_chart((band + mid).properties(height=320), width="stretch")
        st.caption("Median and interquartile band over the 60 monthly snapshots of 2015–2019.")
        dates = [d["date"] for d in ex["days"]]
        day = st.selectbox("Snapshot date", dates, index=dates.index("2020-03-16"))
        chosen = next(d for d in ex["days"] if d["date"] == day)
        st.dataframe(pd.DataFrame(logic.date_prices(chosen)), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f")
                                    for c in [v[0] for v in logic.PRODUCTS.values()]})  # fmt: skip
        st.caption("Values in percent (units: " + "; ".join(
            f"{v[0]}: {v[1]}" for v in logic.PRODUCTS.values()) + ").")  # fmt: skip

        st.subheader("Smile dynamics: skew stickiness ratio (30-day)")
        pooled = ex["ssr_pooled"]["2015-2019"]
        c1, c2, c3 = st.columns(3)
        c1.metric(
            "Realised SSR 2015–2019",
            f"{pooled['ssr']:.2f}",
            help=f"95% interval [{pooled['ci95'][0]:.2f}, {pooled['ci95'][1]:.2f}]",
        )
        c2.metric("Heston (median)", f"{ex['ssr_decision']['heston']['median_ssr']:.2f}")
        c3.metric("Local vol (median)", f"{ex['ssr_decision']['lv_pde']['median_ssr']:.2f}")
        years = pd.DataFrame([{"year": y, "ssr": r["ssr"], "low": r["ci95"][0],
                               "high": r["ci95"][1],
                               "period": "2015–2019" if int(y) < 2020 else "already read"}
                              for y, r in ex["ssr_realised"].items()])  # fmt: skip
        colour = alt.Color("period:N", title=None,
                           scale=alt.Scale(domain=["2015–2019", "already read"],
                                           range=[logic.SLOTS[0], logic.MUTED]))  # fmt: skip
        bars = alt.Chart(years).mark_rule(strokeWidth=2).encode(
            x=alt.X("year:N", title=None), y=alt.Y("low:Q", title="Realised SSR, 95% interval"),
            y2="high:Q", color=colour)  # fmt: skip
        dots = (
            alt.Chart(years)
            .mark_point(filled=True, size=80)
            .encode(
                x="year:N",
                y="ssr:Q",
                color=colour,
                tooltip=[
                    alt.Tooltip("year:N"),
                    alt.Tooltip("ssr:Q", format=".2f"),
                    alt.Tooltip("low:Q", format=".2f"),
                    alt.Tooltip("high:Q", format=".2f"),
                ],
            )
        )
        st.altair_chart((bars + dots).properties(height=280), width="stretch")
        names = {"lv_pde": "Local vol (PDE)", "heston": "Heston"} | {
            k: v for k, v in logic.EXOTIC_MODELS.items() if k.startswith("lsv")
        }
        st.dataframe(pd.DataFrame([
            {"Model": names[k], "Median SSR": r["median_ssr"],
             "25th pct": r["iqr"][0], "75th pct": r["iqr"][1],
             "Inside the realised 95% interval": "yes" if r["passes"] else "no"}
            for k, r in ex["ssr_decision"].items()]), hide_index=True, width="stretch")  # fmt: skip
        st.caption(
            "Decision rule fixed before the reading: a model passes if its median SSR over the "
            "monthly 2015–2019 snapshots lies inside the realised 95% interval. No model passes: "
            "calibrated diffusive models move the ATM volatility too much with the index."
        )

# -------------------------------------------------------------------- Greeks
with greeks_tab:
    gk = data.get("greeks")
    if not gk:
        st.info("Step 9 outputs are not in the bundle: run options_lab.greeks_bench and "
                "greeks_risk, then app.export.")  # fmt: skip
    else:
        st.markdown(
            "Monte Carlo Greeks of the step 8 exotics. A smooth estimator (Brownian-bridge "
            "barrier survival, one-step survival for the autocall) makes pathwise derivatives "
            "valid; a hand-written adjoint gives the derivative in every node of the leverage "
            "grid for about 1.25 prices, chained to vega by SSVI maturity bucket. The models "
            "below reprice the same vanillas, and still hedge differently."
        )
        product = st.selectbox("Contract", list(logic.GREEK_PRODUCTS),
                               format_func=logic.GREEK_PRODUCTS.get, key="greeks_product")  # fmt: skip
        rows = pd.DataFrame(logic.delta_by_model(gk["cases"], product))
        order = list(logic.GREEK_MODELS.values())
        x = alt.X("Model:N", sort=order, title=None, axis=alt.Axis(labelAngle=0))
        colour = alt.condition(alt.datum.Model == "Black–Scholes", alt.value(logic.SLOTS[1]),
                               alt.value(logic.SLOTS[0]))  # fmt: skip
        band = alt.Chart(rows).mark_rule(strokeWidth=8, opacity=0.3).encode(
            x=x, y=alt.Y("q1:Q", title="Delta, dV/dlog S (fraction of spot)"), y2="q3:Q",
            color=colour)  # fmt: skip
        dots = alt.Chart(rows).mark_point(filled=True, size=90).encode(
            x=x, y="median:Q", color=colour,
            tooltip=[alt.Tooltip("Model:N"),
                     alt.Tooltip("median:Q", title="Median", format=".3f"),
                     alt.Tooltip("q1:Q", title="25th pct", format=".3f"),
                     alt.Tooltip("q3:Q", title="75th pct", format=".3f")])  # fmt: skip
        st.altair_chart((band + dots).properties(height=300), width="stretch")
        st.caption("Median and interquartile range over the 60 monthly snapshots of 2015–2019; "
                   "Black–Scholes (flat ATM volatility) is the reference apart.")  # fmt: skip
        dates = sorted({c["date"] for c in gk["cases"]})
        day = st.selectbox("Greeks date", dates, index=dates.index("2017-06-01"),
                           key="greeks_date")  # fmt: skip
        st.dataframe(pd.DataFrame(logic.date_greeks(gk["cases"], day, product)),
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.4f")
                                    for c in logic.GREEK_COLUMNS.values()})  # fmt: skip
        st.caption("Fractions of spot. Delta = dV/dlog S, gamma = d²V/d(log S)², parallel vega "
                   "= derivative in all SSVI ATM volatilities together (local vol and LSV, "
                   "leverage held fixed).")  # fmt: skip
        buckets = pd.DataFrame(logic.bucket_rows(gk["cases"], day, product))
        st.altair_chart(
            alt.Chart(buckets).mark_bar().encode(
                x=alt.X("Tenor (years):O", title="SSVI tenor (years)",
                        axis=alt.Axis(format=".2f", labelAngle=0)),
                xOffset=alt.XOffset("Model:N", sort=order[:3]),
                y=alt.Y("Vega:Q", title="Vega bucket"),
                color=alt.Color("Model:N", sort=order[:3], title=None,
                                scale=alt.Scale(range=list(logic.SLOTS[:3]))),
                tooltip=["Tenor (years):O", "Model:N", alt.Tooltip("Vega:Q", format=".4f")],
            ).properties(height=280),
            width="stretch",
        )  # fmt: skip
        st.subheader("Estimator benchmark")
        st.dataframe(pd.DataFrame(logic.efficiency_rows(gk["benchmark"])), hide_index=True,
                     width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3g")
                                    for c in ("Delta", "Vega", "Gamma")})  # fmt: skip
        cost = gk["benchmark"]["adjoint_over_price"]
        st.caption(
            "Variance × CPU time relative to pathwise (delta, vega) or to the smooth bump "
            "(gamma), median over 42 cases; above 1 is worse. Adjoint with the full leverage "
            f"grid: {cost['0'][0]:.2f} prices; with 64 projections: {cost['64'][0]:.1f}."
        )

# ------------------------------------------------------------------ rough volatility
with rough_tab:
    rv = data.get("rough")
    if not rv:
        st.info("Step 10 outputs are not in the bundle: run the step 10 modules (see "
                "docs/ROUGH-REPORT.md), then app.export.")  # fmt: skip
    else:
        monthly = [d for d in rv["dates"] if not d["stress"]]
        st.markdown(
            "Rough Bergomi (Hurst exponent H, vol-of-vol η, correlation ρ, forward variance "
            "from the SSVI variance swaps), simulated by the hybrid scheme in C++ and calibrated "
            f"to each SSVI surface through a neural network trained on {rv['network']['sets']:,} "
            f"simulated parameter sets (test error {100 * rv['network']['test']:.2f} vol point, "
            f"label noise {100 * rv['network']['noise']:.2f}). Every calibration is repriced by "
            "the simulator."
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Calibrated H, median", f"{np.median([d['params'][0] for d in monthly]):.3f}")
        m2.metric(
            "RMSE ≤ 4 weeks, rough", f"{np.median([d['rmse']['rough_short'] for d in monthly]):.2f}"
        )
        m3.metric(
            "RMSE ≤ 4 weeks, Heston",
            f"{np.median([d['rmse']['heston_short'] for d in monthly]):.2f}",
        )
        m4.metric("Model SSR, median", f"{rv['ssr']['models'][0]['median']:.2f}",
                  help="Realised 2015–2019: 95% interval "
                       "[{:.2f}, {:.2f}]".format(*rv["ssr"]["interval"]))  # fmt: skip
        short = st.radio("Fit error over", ["Maturities up to 4 weeks", "All 72 grid points"],
                         horizontal=True, key="rough_fit") == "Maturities up to 4 weeks"  # fmt: skip
        fit = pd.DataFrame(logic.rough_fit_rows(rv, short))
        colour = alt.Color("Model:N", title=None, sort=["Rough Bergomi", "Heston"],
                           scale=alt.Scale(range=list(logic.SLOTS[:2])))  # fmt: skip
        st.altair_chart(
            alt.Chart(fit).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("Date:T", title=None), y=alt.Y("RMSE:Q", title="Implied-vol RMSE (vol points)"),
                color=colour,
                tooltip=["Date:T", "Model:N", alt.Tooltip("RMSE:Q", format=".2f")],
            ).properties(height=280),
            width="stretch",
        )  # fmt: skip
        st.caption("Against the SSVI surface, 60 monthly snapshots of 2015–2019; rough Bergomi "
                   "repriced by the simulator at 400,000 paths, Heston with its step 8 parameters.")  # fmt: skip
        dates = [d["date"] for d in rv["dates"]]
        c1, c2 = st.columns(2)
        day = c1.selectbox("Snapshot", dates, index=dates.index("2017-06-01"), key="rough_date")
        weeks = rv["maturities_weeks"]
        mat = c2.selectbox("Maturity", range(len(weeks)), format_func=lambda i: f"{weeks[i]} weeks",
                           key="rough_maturity")  # fmt: skip
        smile = pd.DataFrame(logic.rough_smile_rows(rv, day, mat))
        st.altair_chart(
            alt.Chart(smile).mark_line(point=True, strokeWidth=2).encode(
                x=alt.X("z:Q", title="Standardized log-moneyness z = k / √w(T)"),
                y=alt.Y("Implied vol (%):Q", scale=alt.Scale(zero=False)),
                color=alt.Color("Curve:N", title=None, sort=list(logic.SMILE_CURVES.values()),
                                scale=alt.Scale(range=[logic.SLOTS[2], *logic.SLOTS[:2]])),
                tooltip=["Curve:N", "z:Q", alt.Tooltip("Implied vol (%):Q", format=".2f")],
            ).properties(height=280),
            width="stretch",
        )  # fmt: skip
        sel = next(d for d in rv["dates"] if d["date"] == day)
        st.caption("Calibrated H = {:.3f}, η = {:.2f}, ρ = {:.2f}; RMSE rough {:.2f}, Heston {:.2f} "
                   "vol points.".format(*sel["params"], sel["rmse"]["rough"], sel["rmse"]["heston"]))  # fmt: skip
        st.subheader("Smile dynamics: skew stickiness ratio")
        ssr_rows = pd.DataFrame(rv["ssr"]["models"])
        lo, hi = rv["ssr"]["interval"]
        y = alt.Y("Model:N", sort=list(ssr_rows["Model"]), title=None)
        band = alt.Chart(pd.DataFrame({"lo": [lo], "hi": [hi]})).mark_rect(
            color="#e5e5e5", opacity=0.8).encode(x="lo:Q", x2="hi:Q")  # fmt: skip
        ssr_colour = alt.condition(alt.datum.Model == "Rough Bergomi", alt.value(logic.SLOTS[0]),
                                   alt.value(logic.SLOTS[1]))  # fmt: skip
        iqr = alt.Chart(ssr_rows).mark_rule(strokeWidth=8, opacity=0.3).encode(
            y=y, x=alt.X("q1:Q", title="SSR (median and IQR over 60 monthly snapshots)"),
            x2="q3:Q", color=ssr_colour)  # fmt: skip
        dots = alt.Chart(ssr_rows).mark_point(filled=True, size=90).encode(
            y=y, x="median:Q", color=ssr_colour,
            tooltip=["Model:N", alt.Tooltip("median:Q", format=".2f"),
                     alt.Tooltip("q1:Q", format=".2f"), alt.Tooltip("q3:Q", format=".2f")])  # fmt: skip
        st.altair_chart((band + iqr + dots).properties(height=260), width="stretch")
        st.caption(
            f"Grey band: realised SSR 2015–2019, 95% interval [{lo:.2f}, {hi:.2f}]. Rule fixed "
            "before the reading (step 8): no model passes. Rough Bergomi is the closest; against "
            f"its own skew instead of the SSVI skew it gives {rv['ssr']['network_skew']:.2f}, "
            "which was not the rule."
        )
        st.subheader("Hurst exponent")
        h_rows = rv["h_estimates"] + [{
            "Estimate": "Calibration of rough Bergomi (median, IQR)",
            "H": float(np.median([d["params"][0] for d in monthly])),
            "Low": float(np.quantile([d["params"][0] for d in monthly], 0.25)),
            "High": float(np.quantile([d["params"][0] for d in monthly], 0.75))}]  # fmt: skip
        st.dataframe(pd.DataFrame(h_rows), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in ("H", "Low", "High")})  # fmt: skip
        st.caption("Realised: 95% block-bootstrap interval; skew and calibration: interquartile "
                   "range over the 60 monthly snapshots. H = 1/2 is Brownian volatility.")  # fmt: skip
        st.subheader("Exotics under rough Bergomi")
        st.dataframe(pd.DataFrame(logic.rough_exotic_rows(rv)), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%+.1f%%")
                                    for c in ("Rough vs LV", "Rough vs Heston")}
                     | {c: st.column_config.NumberColumn(format="%.1f")
                        for c in ("Step 8 spread (%)", "With rough (%)")})  # fmt: skip
        st.caption("Medians over the 60 monthly snapshots. Step 8 range: local volatility, the "
                   "four LSV mixes and Heston, relative to local volatility.")  # fmt: skip

# -------------------------------------------------------------------- pricer
with pricer:
    st.markdown("European option on an index, Black–Scholes and Heston (semi-analytical).")
    p1, p2 = st.columns(2)
    with p1:
        side = st.radio("Side", ["call", "put"], horizontal=True)
        spot = st.number_input("Index level", value=4500.0, min_value=1.0, step=50.0)
        strike = st.number_input("Strike", value=4500.0, min_value=1.0, step=50.0)
        days = st.slider("Days to expiry", 1, 365, 30)
        rate = st.slider("Rate (%)", 0.0, 6.0, 4.0, 0.1) / 100
        vol = st.slider("Black–Scholes volatility (%)", 5.0, 80.0, 18.0, 0.5) / 100
    with p2:
        v0 = st.slider("Heston v0 (current vol, %)", 5.0, 80.0, 18.0, 0.5) / 100
        theta = st.slider("Heston θ (long-run vol, %)", 5.0, 80.0, 22.0, 0.5) / 100
        kappa = st.slider("Heston κ", 0.1, 15.0, 3.0, 0.1)
        xi = st.slider("Heston ξ", 0.0, 3.0, 1.0, 0.05)
        rho = st.slider("Heston ρ", -0.99, 0.5, -0.7, 0.01)
    t = days / 365
    model = Heston(v0=v0**2, kappa=kappa, theta=theta**2, xi=xi, rho=rho)
    greeks = logic.black_greeks(side, spot, strike, t, rate, vol)
    q1, q2 = st.columns(2)
    q1.dataframe(pd.DataFrame({"Black–Scholes": greeks}).round(4), width="stretch")
    q2.metric("Heston price", f"{logic.heston_price(side, spot, strike, t, rate, model):.2f}")
    q2.metric("Black–Scholes price", f"{greeks['Price']:.2f}")
    q2.caption(f"Feller margin 2κθ − ξ²: {model.feller_margin:+.4f}")
    forward = spot * np.exp(rate * t)
    strikes = forward * np.linspace(0.8, 1.15, 36)
    smile = pd.DataFrame(
        {
            "Moneyness K/F": strikes / forward,
            "Implied volatility (%)": 100 * logic.heston_smile(model, forward, t, strikes),
        }
    ).dropna()
    st.altair_chart(
        alt.Chart(smile)
        .mark_line(color=logic.SLOTS[0], strokeWidth=2, point=alt.OverlayMarkDef(size=40))
        .encode(
            x=alt.X("Moneyness K/F:Q", scale=alt.Scale(zero=False)),
            y=alt.Y("Implied volatility (%):Q", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("Moneyness K/F:Q", format=".3f"),
                alt.Tooltip("Implied volatility (%):Q", format=".2f"),
            ],  # fmt: skip
        )
        .properties(height=320, title="Implied volatility smile of the Heston parameters"),
        width="stretch",
    )
