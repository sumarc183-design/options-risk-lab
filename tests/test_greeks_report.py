import pytest

from options_lab import greeks_report as gr


def case(date, product, scale=1.0):
    """Delta scale x (4, 3, 2, 1, 0) from local vol to Black-Scholes; two vega buckets."""
    models = {}
    for i, m in enumerate(gr.MODELS):
        v = scale * (4 - i)
        models[m] = {k: (v, 0.01) for k in ("value", "delta", "dxx", "delta_1pct", "dxx_1pct")}
        if m in gr.LINE:
            models[m]["vega_parallel"] = (v, 0.01)
            models[m]["vega_buckets"] = [(v / 2, 0.01), (v / 2, 0.01)]
    spread = {"delta": {"spread": 3 * scale, "relative": 0.75, "max_error": 0.01},
              "vega_buckets": {"relative_to_parallel": 0.5}}  # fmt: skip
    return {"date": date, "product": product, "models": models, "spread": spread,
            "tenors": [0.25, 0.5]}  # fmt: skip


def cases(dates=("2017-06-01", "2017-07-03")):
    return [case(d, p, 1 + i) for i, d in enumerate(dates) for p in gr.PRODUCTS]


def test_stress_dates_are_kept_apart():
    monthly, stress = gr.split(cases(("2017-06-01", "2020-03-16")))
    assert {c["date"] for c in monthly} == {"2017-06-01"}
    assert {c["date"] for c in stress} == {"2020-03-16"}


def test_line_spread_is_relative_to_local_vol():
    assert gr.line_spread(case("2017-06-01", "dip"), "delta") == pytest.approx(0.5)  # (4-2)/4


def test_tables_have_one_row_per_product():
    cs = cases()
    step8 = {d: {"spread": {gr.STEP8_KEY.get(p, p): {"all": 0.01} for p in gr.PRODUCTS},
                 "models": {"lsv_0.00": {gr.STEP8_KEY.get(p, p): [0.1, 0] for p in gr.PRODUCTS}}}
             for d in ("2017-06-01", "2017-07-03")}  # fmt: skip
    rows = gr.spread_table(cs, step8).splitlines()
    assert len(rows) == 2 + len(gr.PRODUCTS)
    assert "| 10.0% | 50% | 75% |" in rows[2]
    deltas = gr.delta_table(cs).splitlines()
    assert len(deltas) == 2 + len(gr.PRODUCTS)
    assert "| 6.000 |" in deltas[2]  # median of 4 and 8 under local vol
    assert len(gr.bucket_table(cs, "2017-06-01", "dnt").splitlines()) == 4


def test_delta_figure_is_written(tmp_path):
    gr.figure_deltas(cases(), tmp_path / "deltas.png")
    assert (tmp_path / "deltas.png").stat().st_size > 10_000


@pytest.mark.skipif(not (gr.ROOT / "greeks" / "model_risk.json").exists(), reason="not run")
def test_report_builds_from_the_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(gr, "FIGURES", tmp_path)
    text = gr.build()
    assert "{" not in text.split("## 1.")[0] and "Greeks model risk" in text
