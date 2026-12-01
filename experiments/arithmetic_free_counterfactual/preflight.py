"""Fixture admission using retained independent base-R t.test outputs, never inference."""

import csv
import hashlib
import json
from dataclasses import asdict

from experiments.statistical_verifier.qualify import compare
from experiments.statistical_verifier.verifier import Summary, reference

from .fixture import HERE, build


def check():
    # Recheck the qualified machinery's original retained fixture evidence too.
    qualified = compare(HERE.parent / "statistical_verifier/qualification")
    fixture, raw = build()
    assert fixture == json.loads((HERE / "fixture.json").read_text())
    assert raw == json.loads((HERE / "reference-fixtures.json").read_text())
    directory = HERE / "reference-check"
    metadata = json.loads((directory / "runtime.json").read_text())
    for name, path in (
        ("fixtures_sha256", HERE / "reference-fixtures.json"),
        ("R_source_sha256", HERE.parent / "statistical_verifier/reference.R"),
        ("bridge_sha256", HERE / "check_reference.mjs"),
        ("raw_tsv_sha256", directory / "raw.tsv"),
        ("reference_sha256", directory / "r_reference.tsv"),
    ):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata[name]
    with (directory / "r_reference.tsv").open() as stream:
        oracle = {row["id"]: row for row in csv.DictReader(stream, delimiter="\t")}
    assert set(oracle) == {f["id"] for f in raw["fixtures"]}
    errors = []
    for f in raw["fixtures"]:
        row = oracle[f["id"]]
        summary = f["summary"]
        truth = asdict(reference(Summary(**summary)))
        for key, value in summary.items():
            if key != "design" and value is not None:
                errors.append(abs(value - float(row[key])))
        for key in ("effect", "se", "statistic", "p", "df"):
            errors.append(abs(truth[key] - float(row[key])))
        assert truth["decision"] == row["decision"]
    assert max(errors) <= 1e-8
    return dict(
        status="PASS",
        candidate_checks=len(oracle),
        max_absolute_error=max(errors),
        qualified_fixture_count=qualified["fixture_count"],
        qualified_max_error=qualified["max_reference_error"],
    )


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
