"""One-off CPU diagnosis of the unchanged 16-item bank against retained R results."""

import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import sys
from dataclasses import asdict
from pathlib import Path

from experiments.outcome_probe import probe
from experiments.statistical_verifier.verifier import Summary, reference

root = probe.HERE
qualified = json.loads(
    (root.parent / "statistical_verifier/qualification/comparison.json").read_text()
)
tolerance = qualified["tolerance_absolute"]
assert tolerance == 1e-8
assert platform.python_version() == "3.11.14"
assert importlib.metadata.version("numpy") == "2.2.6"
assert importlib.metadata.version("scipy") == "1.16.3"
freeze = json.loads((root / "freeze.json").read_text())
for name, expected in freeze["sha256"].items():
    expected = probe.OPERATIONS["amended_source_sha256"].get(name, expected)
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
for name, key in [("verifier.py", "verifier_sha256"), ("contract.json", "contract_sha256")]:
    assert (
        hashlib.sha256((root.parent / "statistical_verifier" / name).read_bytes()).hexdigest()
        == qualified[key]
    )
items = json.loads((root / "development.json").read_text())["items"]
with (root / "cpu_validation/development_r.tsv").open() as stream:
    r_rows = {row["id"]: row for row in csv.DictReader(stream, delimiter="\t")}
assert len(items) == len(r_rows) == 16
try:
    probe.load_bank()
    original_error = None
except ValueError as exc:
    original_error = str(exc)
rows, mismatches = [], []
for item in items:
    actual = asdict(reference(Summary(**item["summary"])))
    frozen, retained = item["reference"], r_rows[item["id"]]
    # The retained R table does not contain a test-label column; its test method
    # follows the frozen design passed to R t.test in check_development.mjs.
    r_test = "paired_t" if item["summary"]["design"] == "paired_gaussian" else "pooled_t"
    fields = {}
    for field in ["effect", "se", "statistic", "p", "df"]:
        a, f, r = actual[field], frozen[field], float(retained[field])
        assert all(math.isfinite(v) for v in (a, f, r))
        fields[field] = {
            "frozen": f,
            "recomputed": a,
            "R": r,
            "absolute_recomputed_frozen": abs(a - f),
            "absolute_recomputed_R": abs(a - r),
            "absolute_frozen_R": abs(f - r),
        }
        if a != f:
            mismatches.append({"id": item["id"], "field": field, **fields[field]})
    exact = {
        "test": actual["test"] == frozen["test"] == r_test,
        "decision": actual["decision"] == frozen["decision"] == retained["decision"],
        "df": actual["df"] == frozen["df"] == float(retained["df"]),
    }
    rows.append(
        {
            "id": item["id"],
            "fields": fields,
            "categorical": {
                "frozen_test": frozen["test"],
                "recomputed_test": actual["test"],
                "R_test_from_design": r_test,
                "frozen_decision": frozen["decision"],
                "recomputed_decision": actual["decision"],
                "R_decision": retained["decision"],
            },
            "exact_agreement": exact,
        }
    )
within = all(
    all(row["exact_agreement"].values())
    and all(
        field[key] <= tolerance
        for field in row["fields"].values()
        for key in ["absolute_recomputed_frozen", "absolute_recomputed_R", "absolute_frozen_R"]
    )
    for row in rows
)
result = {
    "status": "WITHIN_EXISTING_TOLERANCE" if within else "STOP_FOR_INVESTIGATOR_REVIEW",
    "original_load_bank_error": original_error,
    "tolerance_absolute": tolerance,
    "task_count": len(rows),
    "mismatches_recomputed_frozen": mismatches,
    "tasks": rows,
    "environment": {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in probe.CONFIG["packages"]},
    },
    "training_modules_imported": sorted(
        set(sys.modules) & {"torch", "transformers", "peft", "trl", "accelerate", "datasets"}
    ),
    "source_sha256": {
        str(p.relative_to(root.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            root / "probe.py",
            root / "development.json",
            root / "freeze.json",
            root / "cpu_validation/development_r.tsv",
            root.parent / "statistical_verifier/verifier.py",
        ]
    },
}
Path("/kaggle/working/reference-comparison.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n"
)
print(
    json.dumps({"status": result["status"], "mismatches": mismatches}, allow_nan=False), flush=True
)
if not within:
    raise SystemExit("STOP: reference disagreement beyond approved conditions")
