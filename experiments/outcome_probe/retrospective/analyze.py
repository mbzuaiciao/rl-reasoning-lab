"""Issue #55: retained-text CPU retrospective; one code-fence sensitivity only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

from experiments.statistical_verifier.verifier import (
    CONTRACT,
    PLACES,
    Reference,
    evaluate,
    fixed_precision,
    matches,
    parse_object,
)

HERE = Path(__file__).resolve().parent
PROBE = HERE.parent
INPUT = PROBE / "retry/receipts/remote/probe-output/probe.json"
# Full match only: one pair of triple-backtick fence lines, no prose/other marker.
FENCE = re.compile(r"\A[ \t\r\n]*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t\r\n]*\Z", re.S)
TOLERANCE = Decimal(CONTRACT["reference_tolerance"].split()[0])


def unwrap(text):
    match = FENCE.fullmatch(text)
    if match is None or re.search(r"(?m)^[ \t]*```", match[1]):
        return text, False
    return match[1], True


def enum_status(obj, key, expected, allowed):
    if key not in obj:
        return "missing"
    value = obj[key]
    if not isinstance(value, str) or value not in allowed:
        return "invalid"
    return "correct" if value == expected else "wrong"


def numeric_status(obj, key, target):
    if key not in obj:
        return {"kind": "missing", "qualified_correct": False}
    value = obj[key]
    if isinstance(value, str):
        return {"kind": "string", "qualified_correct": False}
    if not isinstance(value, Decimal) or not value.is_finite():
        return {"kind": "invalid", "qualified_correct": False}
    error = abs(value - Decimal(str(target)))
    return {
        "kind": "number",
        "value": str(value),
        "frozen_reference": str(target),
        "precision_ok": fixed_precision(value, PLACES[key]),
        "qualified_correct": matches(value, target, PLACES[key]),
        "absolute_error": str(error),
        "within_reference_1e8_descriptive": error <= TOLERANCE,
        "outside_mathematical_domain": (key == "se" and value <= 0)
        or (key == "p" and not 0 <= value <= 1),
    }


def summarize(rows, score_key):
    counts = {
        key: sum(row[score_key][key] for row in rows)
        for key in ("D", "E", "F", "J", "U", "json_valid", "truncated")
    }
    fields = {key: sum(row[score_key]["fields"][key] for row in rows) for key in ("test", *PLACES)}
    groups = []
    for task in dict.fromkeys(row["id"] for row in rows):
        group = [row for row in rows if row["id"] == task]
        if len(group) != 4:
            raise ValueError("Incomplete retained group")
        rewards = [row[score_key]["R_B"] for row in group]
        mean = sum(rewards) / 4
        groups.append(
            {
                "id": task,
                "rewards": rewards,
                "mixed": 0 < mean < 1,
                "advantages": [value - mean for value in rewards],
            }
        )
    base = {
        "observed_denominator": len(rows),
        "counts": counts,
        "qualified_field_counts": fields,
        "groups": groups,
        "mixed_groups": sum(group["mixed"] for group in groups),
        "all_zero_groups": sum(not any(group["rewards"]) for group in groups),
        "all_one_groups": sum(all(group["rewards"]) for group in groups),
    }
    if score_key == "official":
        return base
    parseable = [row for row in rows if row["diagnostic"]["json_valid"]]
    enum_counts = {
        key: {
            status: sum(row["categories"][key] == status for row in parseable)
            for status in ("correct", "missing", "invalid", "wrong")
        }
        for key in ("test", "decision")
    }
    numbers = {}
    for key in PLACES:
        fields_diagnostic = [row["categories"][key] for row in parseable]
        tokens = [value for value in fields_diagnostic if value["kind"] == "number"]
        numbers[key] = {
            "parseable_denominator": len(parseable),
            "types": {
                kind: sum(value["kind"] == kind for value in fields_diagnostic)
                for kind in ("number", "string", "missing", "invalid")
            },
            "numeric_denominator": len(tokens),
            "minimum_absolute_error": str(min(Decimal(value["absolute_error"]) for value in tokens))
            if tokens
            else None,
            "maximum_absolute_error": str(max(Decimal(value["absolute_error"]) for value in tokens))
            if tokens
            else None,
            "precision_ok": sum(value["precision_ok"] for value in tokens),
            "precision_violation": sum(not value["precision_ok"] for value in tokens),
            "qualified_correct": sum(value["qualified_correct"] for value in tokens),
            "within_reference_1e8_descriptive": sum(
                value["within_reference_1e8_descriptive"] for value in tokens
            ),
            "outside_reference_1e8_descriptive": sum(
                not value["within_reference_1e8_descriptive"] for value in tokens
            ),
            "within_reference_1e8_but_wrong_precision": sum(
                value["within_reference_1e8_descriptive"] and not value["precision_ok"]
                for value in tokens
            ),
            "qualified_correct_but_outside_reference_1e8": sum(
                value["qualified_correct"] and not value["within_reference_1e8_descriptive"]
                for value in tokens
            ),
            "outside_mathematical_domain": sum(
                value["outside_mathematical_domain"] for value in tokens
            ),
        }
    return {
        **base,
        "fences_removed": sum(row["fence_removed"] for row in rows),
        "diagnostic_parseable_denominator": len(parseable),
        "diagnostic_unparseable_not_attributed": len(rows) - len(parseable),
        "diagnostic_enum_counts": enum_counts,
        "diagnostic_numerical_fields": numbers,
    }


def analyze():
    raw = json.loads(INPUT.read_text())
    bank = json.loads((PROBE / "development.json").read_text())["items"]
    refs = {item["id"]: Reference(**item["reference"]) for item in bank}
    rows = []
    if raw["updates"] != 0 or len(raw["rows"]) != 48:
        raise ValueError("Expected PR #54 pre-update retained corpus")
    for index, retained in enumerate(raw["rows"], 1):
        truth = refs[retained["id"]]
        original = evaluate(retained["text"], truth, truncated=retained["truncated"])
        if any(retained[key] != value for key, value in original.items()):
            raise ValueError("Official score drift")
        text, fenced = unwrap(retained["text"])
        diagnostic = evaluate(text, truth, truncated=retained["truncated"])
        obj = parse_object(text)
        categories = (
            None
            if obj is None
            else {
                "test": enum_status(obj, "test", truth.test, CONTRACT["tests"]),
                "decision": enum_status(obj, "decision", truth.decision, CONTRACT["decisions"]),
                **{key: numeric_status(obj, key, getattr(truth, key)) for key in PLACES},
            }
        )
        rows.append(
            {
                "response": index,
                "id": retained["id"],
                "stage": retained["stage"],
                "method": truth.test,
                "fence_removed": fenced,
                "official": original,
                "diagnostic": diagnostic,
                "categories": categories,
            }
        )
    for group in raw["groups"]:
        responses = [row for row in rows if row["id"] == group["id"]]
        rewards = [row["official"]["R_B"] for row in responses]
        mean = sum(rewards) / 4
        if group["advantages"] != [value - mean for value in rewards] or group["mixed"] != (
            0 < mean < 1
        ):
            raise ValueError("Official reward-group drift")
    summary = {}
    for label, subset in [
        ("all", rows),
        *[(stage, [r for r in rows if r["stage"] == stage]) for stage in ("diagnostic", "train")],
        *[(method, [r for r in rows if r["method"] == method]) for method in CONTRACT["tests"]],
    ]:
        summary[label] = {score: summarize(subset, score) for score in ("official", "diagnostic")}
    return {
        "scope": "CPU retained-text retrospective; diagnostic scores never replace official results",
        "planned_completions": 64,
        "retained_completions": len(rows),
        "missing_completions": 16,
        "unique_observed_tasks": len({row["id"] for row in rows}),
        "missing_ids": [item["id"] for item in bank if item["id"] not in {r["id"] for r in rows}],
        "stage_denominators": {
            "diagnostic": {"observed": 32, "planned": 32, "missing": 0},
            "train": {"observed": 16, "planned": 32, "missing": 16},
        },
        "sha256": {
            str(p.relative_to(PROBE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                INPUT,
                PROBE / "development.json",
                HERE / "analyze.py",
                PROBE.parent / "statistical_verifier/verifier.py",
                PROBE.parent / "statistical_verifier/contract.json",
            )
        },
        "reference_tolerance_descriptive": str(TOLERANCE),
        "summary": summary,
        "responses": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze()
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
