"""Reproduce the full development path without vendor data."""

from datetime import timedelta

import pytest

from options_lab.black_scholes import European
from options_lab.clean import clean
from options_lab.coverage import compare
from options_lab.ingest import EARLY, ingest, sessions
from options_lab.pilot import run as invert
from options_lab.projection import run as project
from options_lab.ssvi_pilot import run as joint
from options_lab.svi_pilot import run as smiles


def test_synthetic_year(tmp_path):
    folder = tmp_path / "raw" / "spx_eod_2017"
    folder.mkdir(parents=True)
    days = sorted(sessions(2017))
    for month in range(1, 13):
        day = next(
            d for d in days if d.month == month and d.weekday() == 1 and d.isoformat() not in EARLY
        )
        path = folder / f"spx_eod_2017{month:02d}.txt"
        with path.open("w", encoding="utf-8") as file:
            print(
                "quote_date,quote_readtime,quote_unixtime,expire_date,strike,underlying_last,"
                "c_bid,c_ask,p_bid,p_ask,c_volume,p_volume,c_iv,p_iv",
                file=file,
            )
            for tenor in (28, 42, 56):
                expiry = day + timedelta(days=tenor)
                for strike in range(95, 106):
                    vol = 0.25 + 0.0003 * (strike - 100) ** 2
                    call, put = [
                        European(s, 100, strike, tenor / 365, 0.04, 0.02).price(vol)
                        for s in ("call", "put")
                    ]
                    print(
                        day,
                        f"{day} 16:00",
                        1,
                        expiry,
                        strike,
                        100,
                        call - 0.01,
                        call + 0.01,
                        put - 0.01,
                        put + 0.01,
                        0,
                        0,
                        vol,
                        vol,
                        sep=",",
                        file=file,
                    )
    ingest(2017, tmp_path)
    clean(2017, tmp_path)
    report = invert(2017, tmp_path)
    assert report["rows"] == report["positive_ivs"] == 396
    assert report["median_abs_vendor_gap"] < 1e-10
    result = smiles(2017, tmp_path)
    assert result["slices"] == 36
    assert result["failed"] == result["negative_density"] == result["negative_calendar_gap"] == 0
    assert result["adjacent_comparisons"] == 24
    surface = joint(2017, tmp_path)
    assert surface["sessions"] == 12
    assert surface["common_slices"] == surface["fitted_slices"] == 36
    assert surface["common_calendar_pairs"] == 24
    assert surface["calendar_crossings"] == surface["negative_density"] == 0
    correction = project(2017, tmp_path)
    assert correction["matched"] == 36
    assert correction["fallback_days"] == correction["shifted"] == 0
    report = compare([2017], tmp_path)[0]
    assert report["pairs"] == 396
    assert report["retained"] == 12
    (tmp_path / "pilot" / "2017" / "parity_iv.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Stale SVI"):
        joint(2017, tmp_path)
    with pytest.raises(ValueError, match="Stale inputs"):
        compare([2017], tmp_path)
