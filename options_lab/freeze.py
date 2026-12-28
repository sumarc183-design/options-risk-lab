"""Joint freeze of the hedging and risk protocols and of the code, before the test period.

The manifest lists the SHA-256 of every frozen file, with line endings normalised so that a
Windows checkout gives the same fingerprint. The test years 2020-2023 open only while every
listed file still matches. New files may be added after the freeze (reports, demo): a frozen
module could only use them through an edit, which the check would catch.
"""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = Path("docs/plans/FREEZE.json")
PATTERNS = (
    "options_lab/*.py",
    "options_lab/*.sql",
    "cpp/*.cpp",
    "cpp/CMakeLists.txt",
    "docs/plans/HEDGING-PROTOCOL.md",
    "docs/plans/RISK-PROTOCOL.md",
)
RECORDED = ("pyproject.toml", "uv.lock")  # fingerprinted for the record, not enforced


class NotFrozen(ValueError):
    """The test period stays closed: no freeze, or a frozen file has changed."""


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def frozen_files(repo: Path = REPO) -> list[str]:
    found = {p.relative_to(repo).as_posix() for pattern in PATTERNS for p in repo.glob(pattern)}
    return sorted(found)


def write(repo: Path = REPO, on: date | None = None) -> dict:
    manifest = {
        "frozen_on": (on or date.today()).isoformat(),
        "files": {name: fingerprint(repo / name) for name in frozen_files(repo)},
        "recorded": {name: fingerprint(repo / name) for name in RECORDED if (repo / name).exists()},
    }
    path = repo / MANIFEST
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def check(repo: Path = REPO) -> dict:
    """Return the manifest if every frozen file is unchanged, else raise NotFrozen."""
    path = repo / MANIFEST
    if not path.exists():
        raise NotFrozen("test years 2020–2023 open only after the freeze: no manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    changed = [
        name
        for name, digest in manifest["files"].items()
        if not (repo / name).is_file() or fingerprint(repo / name) != digest
    ]
    if changed:
        raise NotFrozen(f"test years 2020–2023 closed: frozen files changed {changed}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("write", "check"))
    result = write() if parser.parse_args().action == "write" else check()
    print(f"{len(result['files'])} frozen files, frozen on {result['frozen_on']}")
