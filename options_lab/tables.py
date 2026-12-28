"""Fast creation of DuckDB tables from Python rows, through numpy column arrays.

DuckDB reads a NaN in a registered numpy array as NULL: missing values become NULL.
Use it for large tables where NULL is the intended missing value.
"""

import numpy as np


def create(db, name: str, schema: str, rows) -> None:
    """Create table `name` with `schema` ("col TYPE, ...") and fill it with `rows`."""
    fields = [c.strip().split() for c in schema.split(",")]
    columns = [f[0] for f in fields]
    db.execute(f"CREATE OR REPLACE TABLE {name} ({schema})")
    if not rows:
        return
    data = list(zip(*rows, strict=True))
    if len(data) != len(columns):
        raise ValueError(f"{name}: expected {len(columns)} values per row")
    frame = {c: _array(v, f[1].upper()) for c, v, f in zip(columns, data, fields, strict=True)}
    db.register("_rows", frame)
    try:
        db.execute(f"INSERT INTO {name} SELECT {', '.join(columns)} FROM _rows")
    finally:
        db.unregister("_rows")


def _array(values, kind: str):
    """DOUBLE as float64 (NaN and None become NULL); exact integers; others as objects."""
    if kind == "DOUBLE":
        return np.array([np.nan if v is None else v for v in values], dtype=np.float64)
    if kind in ("BIGINT", "INTEGER") and all(v is not None for v in values):
        return np.array(values, dtype=np.int64)
    return np.array(values, dtype=object)
