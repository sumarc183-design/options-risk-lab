"""Resumable parallel map: one JSON file per finished item, so a stopped run restarts where it
stopped.

`resumable_map(fn, items, keys, folder)` returns fn(item) for every item, in order. A result
already saved in folder/<key>.json is read back instead of being computed again; every new result
is written as soon as it is done, through a temporary file renamed in place, so a run cut in the
middle of a write leaves no broken file.
"""

import json
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


def _plain(o):
    """numpy values to Python, for json."""
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=_plain))
    os.replace(tmp, path)


def resumable_map(fn: Callable, items: Sequence, keys: Sequence[str], folder: Path,
                  workers: int = 16, log: Callable = print) -> list:  # fmt: skip
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{k}.json" for k in keys]
    out = [json.loads(p.read_text()) if p.exists() else None for p in paths]
    todo = [i for i, o in enumerate(out) if o is None]
    log(f"{len(items) - len(todo)} of {len(items)} already done in {folder.name}")
    if todo:
        with ProcessPoolExecutor(min(workers, len(todo))) as pool:
            futures = {pool.submit(fn, items[i]): i for i in todo}
            for n, f in enumerate(as_completed(futures), 1):
                i = futures[f]
                out[i] = json.loads(json.dumps(f.result(), default=_plain))
                save(paths[i], out[i])
                log(f"{keys[i]} done ({n}/{len(todo)})")
    return out
