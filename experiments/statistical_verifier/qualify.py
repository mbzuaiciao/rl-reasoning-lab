"""Compare the fixed CPU fixtures against independently executed base R t.test."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path

import numpy
import scipy

from .verifier import Summary, reference

HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(r_directory: Path) -> dict:
    metadata = json.loads((r_directory / "runtime.json").read_text())
    for key, path in (
        ("fixtures_sha256", HERE / "fixtures.json"),
        ("R_source_sha256", HERE / "reference.R"),
        ("bridge_sha256", HERE / "run_r.mjs"),
        ("reference_sha256", r_directory / "r_reference.tsv"),
    ):
        if metadata[key] != digest(path):
            raise ValueError(f"R input/source/output hash mismatch: {key}")
    fixtures = json.loads((HERE / "fixtures.json").read_text())["fixtures"]
    with (r_directory / "r_reference.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != len(fixtures) or {r["id"] for r in rows} != {f["id"] for f in fixtures}:
        raise ValueError("R fixture coverage mismatch")
    r_rows = {row["id"]: row for row in rows}
    results = []
    for fixture in fixtures:
        supplied = fixture["summary"]
        oracle = r_rows[fixture["id"]]
        inputs = {k: abs(float(oracle[k]) - supplied[k]) for k in supplied if k != "design"}
        truth = asdict(reference(Summary(**supplied)))
        errors = {
            k: abs(float(oracle[k]) - truth[k]) for k in ("effect", "se", "statistic", "df", "p")
        }
        if not all(
            numpy.isfinite(v) and v <= TOLERANCE for v in (*inputs.values(), *errors.values())
        ):
            raise ValueError(f"BLOCKED: R disagreement for {fixture['id']}: {inputs}, {errors}")
        if oracle["decision"] != truth["decision"]:
            raise ValueError(f"BLOCKED: decision disagreement for {fixture['id']}")
        results.append(
            {
                "id": fixture["id"],
                "input_errors": inputs,
                "reference_errors": errors,
                "reference": truth,
            }
        )
    return {
        "status": "PASS on constructed numerical fixtures only; not model/training feasibility",
        "tolerance_absolute": TOLERANCE,
        "fixture_count": len(results),
        "max_input_error": max(v for row in results for v in row["input_errors"].values()),
        "max_reference_error": max(v for row in results for v in row["reference_errors"].values()),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "R": (r_directory / "r_version.txt").read_text().strip(),
        "contract_sha256": digest(HERE / "contract.json"),
        "verifier_sha256": digest(HERE / "verifier.py"),
        "comparison_source_sha256": digest(Path(__file__)),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("r_directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.r_directory), indent=2, allow_nan=False))
