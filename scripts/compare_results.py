"""Compare a new run with the reference results and plotted values."""

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def compare(expected, actual, key):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise ValueError(f"{key} has different fields")
        for tag, value in expected.items():
            compare(value, actual[tag], f"{key}.{tag}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise ValueError(f"{key} has a different number of entries")
        for i, value in enumerate(expected):
            compare(value, actual[i], f"{key}[{i}]")
    elif isinstance(expected, float) and type(actual) in (float, int):
        if not math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-10):
            raise ValueError(f"{key} differs. Expected {expected}, got {actual}")
    elif type(expected) is not type(actual) or expected != actual:
        raise ValueError(f"{key} differs. Expected {expected}, got {actual}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, nargs="?", default=ROOT / "build", help="Directory containing new results"
    )
    folder = parser.parse_args().folder
    reference = ROOT / "results"
    for name in ("analysis.json", "identities.json"):
        compare(json.loads((reference / name).read_text()), json.loads((folder / name).read_text()), name)
        print(f"{name} matches the reference")
    figures = sorted((reference / "figures").glob("*.csv"))
    for path in figures:
        if path.read_bytes() != (folder / "figures" / path.name).read_bytes():
            raise ValueError(f"Different plotted values in {path.name}")
    print(f"All {len(figures)} CSV files match byte for byte")


if __name__ == "__main__":
    main()
