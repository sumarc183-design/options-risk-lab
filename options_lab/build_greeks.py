"""Configure, build and install the step 9 Greeks extension (cpp/greeks) into this checkout."""

import subprocess
import sys
from pathlib import Path

import pybind11


def build():
    root = Path(__file__).resolve().parents[1]
    build_dir = root / "build" / f"greeks-{sys.implementation.cache_tag}"
    for args in (
        [
            "-S",
            root / "cpp" / "greeks",
            "-B",
            build_dir,
            "-DCMAKE_BUILD_TYPE=Release",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
        ],
        ["--build", build_dir, "--config", "Release"],
        ["--install", build_dir, "--config", "Release", "--prefix", root],
    ):
        subprocess.run(["cmake", *args], cwd=root, check=True)


if __name__ == "__main__":
    build()
