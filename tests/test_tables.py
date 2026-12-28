import math
from datetime import date

import duckdb
import pytest

from options_lab.tables import create


def test_create_keeps_types_and_maps_missing_values_to_null():
    db = duckdb.connect()
    rows = [(date(2017, 1, 2), 1, math.nan, "put", None), (date(2017, 1, 3), 2, 1.5, None, 2.0)]
    create(db, "t", "d DATE, a BIGINT, b DOUBLE, c VARCHAR, e DOUBLE", rows)
    assert db.execute("SELECT * FROM t ORDER BY a").fetchall()[1] == (
        date(2017, 1, 3),
        2,
        1.5,
        None,
        2.0,
    )
    assert db.execute(
        "SELECT countif(b IS NULL), countif(e IS NULL), countif(c IS NULL) FROM t"
    ).fetchone() == (1, 1, 1)
    assert [r[1] for r in db.execute("DESCRIBE t").fetchall()] == [
        "DATE",
        "BIGINT",
        "DOUBLE",
        "VARCHAR",
        "DOUBLE",
    ]


def test_create_empty_and_mismatched_rows():
    db = duckdb.connect()
    create(db, "t", "a BIGINT", [])
    assert db.execute("SELECT count(*) FROM t").fetchone() == (0,)
    with pytest.raises(ValueError, match="values per row"):
        create(db, "u", "a BIGINT, b DOUBLE", [(1,), (2,)])
