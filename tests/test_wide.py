import duckdb
import pytest

from options_lab import wide
from options_lab.clean import SQL
from options_lab.clean import screen as frozen_screen

QUOTES = """
            CREATE TABLE quotes AS
            SELECT date '2017-01-03' AS quote_date, date '2017-01-03' + days::int AS expire_date,
                100.0::double AS spot, k::double AS strike, false AS early_close,
                20.0 - (k-100)*0.5 - 0.01 AS c_bid, 20.0 - (k-100)*0.5 + 0.01 AS c_ask,
                20.0 + (k-100)*0.5 - 0.01 AS p_bid, 20.0 + (k-100)*0.5 + 0.01 AS p_ask
            FROM range(80,121) AS r(k), (VALUES (7),(14),(200),(380),(420)) AS t(days)
"""


@pytest.fixture
def chains():
    with duckdb.connect() as db:
        db.execute(QUOTES)
        yield db


def test_only_the_two_bounds_change():
    frozen = SQL.read_text(encoding="utf-8").splitlines()
    changed = [b for a, b in zip(frozen, wide.rules().splitlines(), strict=True) if a != b]
    assert [line.strip() for line in changed] == list(wide.WIDE_RULES)


def test_wide_bounds_keep_long_maturities_and_wings(chains):
    with duckdb.connect() as other:
        other.execute(QUOTES)
        frozen = frozen_screen(other)["decisions"]
    report = wide.screen(chains)
    # Frozen: two expiries within 7-90 days only, below the three a session needs.
    assert "kept" not in frozen and frozen["thin_session"] == 2 * 21
    assert report["decisions"]["kept"] == 4 * 41
    assert report["decisions"]["maturity"] == 41
    assert report["longest_kept_days"] == 380


def test_log_moneyness_bound(chains):
    chains.execute("UPDATE quotes SET strike = strike * 1.5 WHERE strike = 120")  # log 1.8 > 0.3
    assert wide.screen(chains)["decisions"]["moneyness"] == 4  # the 420-day row is "maturity"


def test_drift_in_the_frozen_rules_stops_the_screen(tmp_path, monkeypatch):
    path = tmp_path / "screen.sql"
    path.write_text(SQL.read_text(encoding="utf-8").replace("7 AND 90", "7 AND 91"))
    monkeypatch.setattr(wide, "SQL", path)
    with pytest.raises(ValueError, match="not found exactly once"):
        wide.rules()
