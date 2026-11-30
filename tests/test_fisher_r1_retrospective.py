"""Focused tests of retrospective eligibility, gate preservation and pairing."""

import copy
import json
from pathlib import Path

import pytest

from experiments.fisher_r1_scored.retrospective_analysis import (
    classification,
    rounded_at_displayed_precision,
    summarize_outcomes,
    verify_inputs,
)


def annotation(**flags):
    return {
        "flags": dict(
            rounding=True,
            substantive=False,
            unsupported=False,
            software_reference=False,
            indeterminate=False,
            **flags,
        ),
        "rounding_comparisons": [{"displayed": ".0136", "existing_reference": ".0136341075"}],
        "all_identified_N_failures_accounted_for_as_rounding": True,
    }


def test_literal_rounding_cells_include_percent_and_scientific_precision():
    assert rounded_at_displayed_precision("67", "66.80572005269363")
    assert rounded_at_displayed_precision("-.177", "-.1767524835812772")
    assert rounded_at_displayed_precision("2.5e-3", ".00251")
    assert not rounded_at_displayed_precision(".372", ".37130581979987065")
    assert not rounded_at_displayed_precision("1.100", "1.098006")
    assert not rounded_at_displayed_precision(".13", ".139")  # truncation
    assert not rounded_at_displayed_precision("Infinity", "Infinity")


def test_rounding_alone_is_insufficient_when_any_concern_remains():
    base = annotation()
    assert classification(base) == "rounding_only"
    for flag in ("substantive", "unsupported", "software_reference", "indeterminate"):
        case = copy.deepcopy(base)
        case["flags"][flag] = True
        assert classification(case) != "rounding_only"
    base["all_identified_N_failures_accounted_for_as_rounding"] = False
    assert classification(base) == "indeterminate"


def test_declared_rounding_flag_must_match_every_existing_comparison():
    case = annotation()
    case["rounding_comparisons"].append({"displayed": ".372", "existing_reference": ".3713058"})
    with pytest.raises(ValueError, match="Rounding evidence"):
        classification(case)


def records():
    return [
        json.loads(line)
        for line in (
            Path(__file__).resolve().parents[1]
            / "experiments/fisher_r1_scored/adjudicated/unblinded-records.jsonl"
        )
        .read_text()
        .splitlines()
    ]


def test_hypothetical_rounding_pass_preserves_negative_validity_and_pending_gate():
    rows = records()
    before = copy.deepcopy(rows)
    # r079 retains V=false; r151 retains V=pending and C=false.
    baseline = summarize_outcomes(rows, set())
    hypothetical = summarize_outcomes(rows, {"r079", "r151"})
    assert rows == before
    with pytest.raises(AssertionError):
        summarize_outcomes(rows, {"r171"})  # Unknown N can never be upgraded.
    assert hypothetical["primary_outcome_counts"] == baseline["primary_outcome_counts"]
    assert (
        hypothetical["overall_Fisher_minus_Qwen_outer_bounds"][1]
        == baseline["overall_Fisher_minus_Qwen_outer_bounds"][1]
    )


def test_missing_or_duplicate_paired_task_is_rejected():
    rows = records()
    with pytest.raises(AssertionError):
        summarize_outcomes(rows[:-1], set())
    with pytest.raises(AssertionError, match="Duplicate paired cell"):
        summarize_outcomes(rows + [rows[0]], set())


def test_unchanged_baseline_and_archived_source_digests():
    verify_inputs()
    result = summarize_outcomes(records(), set())
    assert result["primary_outcome_counts"]["fisher"] == {"True": 10, "False": 58, "None": 28}
    assert result["primary_outcome_counts"]["qwen"] == {"True": 38, "False": 35, "None": 23}
    assert result["overall_Fisher_minus_Qwen_outer_bounds"] == pytest.approx([-0.5, -23 / 96])
