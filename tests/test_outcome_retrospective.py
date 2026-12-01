"""CPU-only retained-text checks; no alternative scorer or model calls."""

import json
from decimal import Decimal

import pytest

from experiments.outcome_probe.retrospective.analyze import (
    HERE,
    analyze,
    enum_status,
    numeric_status,
    unwrap,
)
from experiments.statistical_verifier.verifier import parse_object


@pytest.mark.parametrize("marker", ["", "json"])
def test_only_enclosing_fence_is_removed(marker):
    body = '{"extra":"```", "p":0.050000}'
    text = f" \n```{marker}\n{body}\n```\n "
    assert unwrap(text) == (body, True)
    assert parse_object(unwrap(text)[0])["p"] == Decimal("0.050000")
    assert unwrap(body) == (body, False)


@pytest.mark.parametrize(
    "text",
    [
        "Before\n```json\n{}\n```",
        "```json\n{}\n```\nAfter",
        "```python\n{}\n```",
        "```json {} ```",
        "```json\n{}",
        "```json\n```\n{}\n```\n```",
        "```\n{}\n```\n```\n{}\n```",
    ],
)
def test_no_extraction_from_prose_or_repair_of_other_wrappers(text):
    assert unwrap(text) == (text, False)


@pytest.mark.parametrize(
    "body",
    [
        '{"p":0.5 / 2}',
        '{"p":1.8×10^-9}',
        '{"p":NaN}',
        '{"p":Infinity}',
        '{"p":0.2,"p":0.3}',
        '{"p":0.2} trailing',
    ],
)
def test_unwrap_still_uses_strict_qualified_parser(body):
    result, removed = unwrap(f"```json\n{body}\n```")
    assert removed and result == body
    assert parse_object(result) is None


def test_precision_is_separate_from_value_and_strings_are_not_coerced():
    assert numeric_status({"effect": "0.65"}, "effect", 0.65)["kind"] == "string"
    exact_wrong_precision = numeric_status(parse_object('{"effect":0.65}'), "effect", 0.65)
    assert exact_wrong_precision["within_reference_1e8_descriptive"]
    assert (
        not exact_wrong_precision["precision_ok"] and not exact_wrong_precision["qualified_correct"]
    )
    rounded = numeric_status(parse_object('{"se":0.4082}'), "se", 0.408248290463863)
    assert rounded["qualified_correct"] and not rounded["within_reference_1e8_descriptive"]
    wrong = numeric_status(parse_object('{"se":0.1414}'), "se", 0.4734624237113929)
    assert wrong["precision_ok"] and not wrong["qualified_correct"]
    assert not wrong["within_reference_1e8_descriptive"]
    assert numeric_status({}, "p", 0.1)["kind"] == "missing"
    assert numeric_status({"p": True}, "p", 0.1)["kind"] == "invalid"
    assert numeric_status({"p": None}, "p", 0.1)["kind"] == "invalid"


def test_missing_invalid_wrong_and_correct_enums_are_distinct():
    allowed = ["pooled_t", "paired_t"]
    for obj, status in [
        ({}, "missing"),
        ({"test": None}, "invalid"),
        ({"test": "Welch"}, "invalid"),
        ({"test": "paired_t"}, "wrong"),
        ({"test": "pooled_t"}, "correct"),
    ]:
        assert enum_status(obj, "test", "pooled_t", allowed) == status


def test_retained_corpus_reproduces_official_and_supplementary_counts():
    result = analyze()
    assert result["retained_completions"] == 48 and result["unique_observed_tasks"] == 12
    assert result["missing_completions"] == 16 and result["missing_ids"] == [
        "d05",
        "d06",
        "d07",
        "d08",
    ]
    official = result["summary"]["all"]["official"]
    assert official["counts"] == {
        "D": 2,
        "E": 0,
        "F": 0,
        "J": 0,
        "U": 2,
        "json_valid": 4,
        "truncated": 0,
    }
    assert (official["mixed_groups"], official["all_zero_groups"], official["all_one_groups"]) == (
        2,
        10,
        0,
    )
    diagnostic = result["summary"]["all"]["diagnostic"]
    assert diagnostic["fences_removed"] == 44
    assert diagnostic["counts"] == {
        "D": 11,
        "E": 0,
        "F": 0,
        "J": 0,
        "U": 11,
        "json_valid": 46,
        "truncated": 0,
    }
    assert diagnostic["qualified_field_counts"] == {
        "test": 24,
        "effect": 2,
        "se": 0,
        "statistic": 0,
        "p": 0,
    }
    assert diagnostic["diagnostic_enum_counts"] == {
        "test": {"correct": 24, "missing": 0, "invalid": 0, "wrong": 22},
        "decision": {"correct": 11, "missing": 25, "invalid": 0, "wrong": 10},
    }
    assert [row["response"] for row in result["responses"] if row["categories"] is None] == [7, 32]
    nums = diagnostic["diagnostic_numerical_fields"]
    assert nums["effect"]["within_reference_1e8_but_wrong_precision"] == 13
    for key in ("se", "statistic", "p"):
        assert nums[key]["within_reference_1e8_descriptive"] == 0
        assert nums[key]["numeric_denominator"] == 36
    assert result["summary"]["diagnostic"]["official"]["counts"]["D"] == 1
    assert result["summary"]["train"]["official"]["counts"]["D"] == 1
    assert result["summary"]["diagnostic"]["diagnostic"]["counts"]["D"] == 8
    assert result["summary"]["train"]["diagnostic"]["counts"]["D"] == 3


def test_versioned_counts_are_reproducible():
    assert analyze() == json.loads((HERE / "counts.json").read_text())
