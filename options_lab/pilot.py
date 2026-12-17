"""In-sample IV diagnostics using parity-implied carry. No forecasting."""

import argparse
import json
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .black_scholes import European
from .ingest import ROOT, YEARS, digest, export

# A - D*K must lie inside [call_bid - put_ask, call_ask - put_bid].
FIT = """
CREATE TEMP TABLE carry AS
WITH regressions AS (
    SELECT quote_date, expire_date, -regr_slope(c_mid-p_mid, strike) AS raw_d
    FROM quotes GROUP BY quote_date, expire_date
), discounts AS (
    SELECT quote_date, expire_date, raw_d,
           greatest(discount_min, least(discount_max, raw_d)) AS discount,
           discount_max-discount_min AS discount_width
    FROM regressions JOIN diagnostics USING (quote_date, expire_date)
), intercepts AS (
    SELECT quote_date, expire_date, discount, raw_d, discount_width,
        max(c_bid-p_ask+discount*strike) AS lower_a,
        min(c_ask-p_bid+discount*strike) AS upper_a,
        median(c_mid-p_mid+discount*strike) AS center_a
    FROM quotes JOIN discounts USING (quote_date, expire_date)
    GROUP BY quote_date, expire_date, discount, raw_d, discount_width
)
SELECT *, greatest(lower_a, least(upper_a,center_a)) AS prepaid
FROM intercepts;
"""


def invert(spot, strike, days, discount, prepaid, premium, side):
    t = days / 365.0
    contract = European(side, spot, strike, t, -log(discount) / t, -log(prepaid / spot) / t)
    return contract.implied_volatility(premium)


def fit(db) -> dict:
    db.execute(FIT)
    n, projected, width, invalid = db.execute("""
        SELECT count(*), countif(raw_d<>discount), median(discount_width),
            countif(discount<=0 OR prepaid<=0 OR lower_a>upper_a+1e-5)
        FROM carry
    """).fetchall()[0]
    if invalid or not n:
        raise ValueError("Invalid parity fit")
    db.create_function("otm_iv", invert, ["DOUBLE"] * 6 + ["VARCHAR"], "DOUBLE")
    db.execute("""
        CREATE TEMP TABLE pilot AS
        WITH selected AS (
            SELECT quote_date, expire_date, spot, strike, calendar_days,
                   discount, prepaid, prepaid/discount AS forward_price,
                   if(strike >= prepaid/discount, 'call', 'put') AS side,
                   if(side='call', c_mid, p_mid) AS premium,
                   if(side='call', vendor_call_iv, vendor_put_iv) AS vendor_iv
            FROM quotes JOIN carry USING (quote_date,expire_date)
        )
        SELECT *, otm_iv(spot,strike,calendar_days,discount,prepaid,premium,side) AS iv
        FROM selected
    """)
    total, valid, comparable, deviation = db.execute("""
        SELECT count(*), countif(isfinite(iv) AND iv>0),
            countif(isfinite(vendor_iv) AND vendor_iv>0),
            median(abs(iv-vendor_iv)) FILTER (WHERE isfinite(vendor_iv) AND vendor_iv>0)
        FROM pilot
    """).fetchall()[0]
    return {
        "slices": n,
        "discount_projections": projected,
        "median_discount_interval": width,
        "rows": total,
        "positive_ivs": valid,
        "vendor_comparisons": comparable,
        "median_abs_vendor_gap": deviation,
    }


def run(year: int, root: Path = ROOT) -> dict:
    if year not in YEARS:
        raise ValueError("Development only: select 2015–2018")
    folder = root / "processed" / str(year)
    quality = json.loads((folder / "quality.json").read_text(encoding="utf-8"))
    out = root / "pilot" / str(year)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp) / "parity_iv.parquet"
        with duckdb.connect(config={"threads": 2}) as db:
            for file, view, checksum in (
                ("chains", "quotes", "output_sha256"),
                ("slices", "diagnostics", "slices_sha256"),
            ):
                path = folder / f"{file}.parquet"
                if quality["year"] != year or digest(path) != quality[checksum]:
                    raise ValueError(f"{file} checksum or year mismatch")
                db.read_parquet(str(path)).create_view(view)
            report = fit(db)
            if (
                report["rows"] != quality["decisions"]["kept"]
                or report["slices"] != quality["retained_slices"]
            ):
                raise ValueError("Missing or repeated parity inputs")
            export(db, "pilot", temp)
        temp.replace(out / temp.name)
    report.update(
        year=year, method="parity_implied_in_sample", input_sha256=quality["output_sha256"]
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("year", type=int, choices=YEARS)
    print(run(parser.parse_args().year))
