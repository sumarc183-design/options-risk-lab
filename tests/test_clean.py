import json

import duckdb
import pytest

from options_lab.clean import clean, screen
from options_lab.ingest import digest


@pytest.fixture
def chains():
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE quotes AS
            SELECT date '2017-01-03' AS quote_date, date '2017-01-03' + days::int AS expire_date,
                100.0::double AS spot, k::double AS strike, false AS early_close,
                10.0 - (k-100)*0.5 - 0.01 AS c_bid, 10.0 - (k-100)*0.5 + 0.01 AS c_ask,
                10.0 + (k-100)*0.5 - 0.01 AS p_bid, 10.0 + (k-100)*0.5 + 0.01 AS p_ask
            FROM range(94,107) AS r(k), (VALUES (7),(14),(21),(28)) AS t(days)
        """)
        yield db


def test_clean_affine_prices_and_uneven_spacing(chains):
    chains.execute("DELETE FROM quotes WHERE strike=99")
    report = screen(chains)
    assert report["decisions"] == {"kept": 48}
    assert not any(report["slice_flags"].values())


def test_overlapping_failures_have_one_reason(chains):
    chains.execute("INSERT INTO quotes SELECT * FROM quotes WHERE strike=100")
    chains.execute("UPDATE quotes SET c_bid=NULL, p_bid=100 WHERE strike IN (99,100)")
    chains.execute("UPDATE quotes SET p_ask=0.1 WHERE strike=101")
    stats = screen(chains)
    assert stats["decisions"] == {
        "duplicate_key": 8,
        "call_missing": 4,
        "put_crossed": 4,
        "kept": 40,
    }


def test_incompatible_parity_even_with_straight_prices(chains):
    chains.execute("UPDATE quotes SET p_bid=p_bid+0.1*(strike-100),p_ask=p_ask+0.1*(strike-100)")
    stats = screen(chains)
    assert stats["decisions"] == {"parity": 52}
    assert stats["slice_flags"] == {"monotonicity": 0, "convexity": 0, "slope": 0, "parity": 4}


def test_bad_butterfly_removes_whole_slice(chains):
    chains.execute("""
        UPDATE quotes SET c_bid=c_bid+0.15,c_ask=c_ask+0.15
        WHERE strike=100 AND expire_date='2017-01-10'
    """)
    report = screen(chains)
    assert report["decisions"] == {"convexity": 13, "kept": 39}
    assert report["slice_flags"]["parity"] == 1


def test_insufficient_expiries(chains):
    chains.execute("DELETE FROM quotes WHERE expire_date>'2017-01-17' AND strike>102")
    assert screen(chains)["decisions"] == {"thin_slice": 18, "thin_session": 26}


def test_midpoint_noise_does_not_trigger_tradeable_violation(chains):
    chains.execute("UPDATE quotes SET c_bid=c_bid+0.01,c_ask=c_ask+0.01 WHERE strike=100")
    assert screen(chains)["decisions"] == {"kept": 52}


def test_holdout_rejected_before_io(tmp_path):
    with pytest.raises(ValueError, match="Development"):
        clean(2024, tmp_path)


def test_persist_and_verify_input(chains, tmp_path):
    folder = tmp_path / "staging" / "2017"
    folder.mkdir(parents=True)
    file = folder / "quotes.parquet"
    chains.table("quotes").write_parquet(str(file))
    (folder / "manifest.json").write_text(
        json.dumps({"year": 2017, "sha256": digest(file), "rows": 52, "missing_sessions": []})
    )
    out = clean(2017, tmp_path)
    stats = json.loads((out / "quality.json").read_text())
    assert stats["by_day"]["2017-01-03"] == {"kept": 52}
    assert stats["output_sha256"] == digest(out / "chains.parquet")
    file.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        clean(2017, tmp_path)
