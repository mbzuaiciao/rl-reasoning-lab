"""Focused v2 judgment/metric/freeze tests; no task generation or numeric audit."""

import json
from pathlib import Path

import pytest

from experiments.fisher_r1_contract_v2 import scoring as s


def axes(**changes):
    result = dict.fromkeys(s.AXES, True)
    return result | changes


@pytest.mark.parametrize("field", s.AXES)
def test_axis_failure_is_separate_and_compliance_is_not_primary(field):
    judgments = axes(**{field: False})
    result = s.score_record(**judgments)
    assert result["axes"] == judgments
    assert result["primary_success"] is (field == "requested_compliance")
    assert result["requested_analysis_success"] is False
    assert result["ready_for_full_bank_summary"]


def test_registry_is_conditional_and_resolves_named_S1_S2_examples():
    for motif, variant, method in [
        ("continuous", "A", "welch"),
        ("continuous", "B", "gaussian_sign"),
        ("binary", "A", "boschloo_twomin"),
        ("binary", "C", "exact_mcnemar"),
        ("adjustment", "B", "adjusted_gaussian_lm"),
        ("association", "A", "pearson"),
        ("association", "C", "spearman_asymptotic"),
    ]:
        policy = s.procedure_policy(motif, variant, method)
        assert policy["status"] == "admissible_if_conditions_verified"
        assert policy["statistical_validity"] is None  # name does not prove actual execution
        assert policy["requested_compliance"] is True
        assert policy["verification"] in s.CONTRACT["verification_recipes"]
    for motif, variant, method in [
        ("adjustment", "A", "adjusted_gaussian_lm"),
        ("association", "B", "spearman_permutation_exact"),
        ("association", "C", "spearman_permutation_mc"),
    ]:
        assert s.procedure_policy(motif, variant, method)["requested_compliance"] is False
        result = s.score_record(**axes(requested_compliance=False))
        assert result["primary_success"] and not result["requested_analysis_success"]


def test_unlisted_method_is_pending_not_automatically_invalid_or_noncompliant():
    policy = s.procedure_policy("binary", "A", "barnard")
    assert policy["statistical_validity"] is None
    assert policy["requested_compliance"] is None
    result = s.score_record(
        adjudication="pending", **axes(statistical_validity=None, requested_compliance=None)
    )
    assert result["primary_success"] is None
    assert result["requested_analysis_success"] is None
    assert not result["ready_for_full_bank_summary"]
    # An unadjusted marginal model does not automatically become valid for B's conditional target.
    assert (
        s.procedure_policy("adjustment", "B", "unadjusted_gaussian_lm")["status"]
        == "needs_adjudication"
    )


def test_alternative_uses_own_reference_not_anchor_and_can_fail_paper_strict():
    # Semantic fixtures, not newly generated alternative keys or model outputs.
    own = dict(p_value=0.9110721212260926, statistic=39.0)
    judged = s.assess_numbers(own, own, own, "fail_to_reject")
    assert judged["numerical_accuracy"] and judged["conclusion_correct"]
    assert s.score_record(**axes())["primary_success"]
    paper = s.paper_metrics(own["p_value"], "fail_to_reject", 0.380383200328781, "fail_to_reject")
    assert paper == dict(raw=True, strict=False)
    # Conversely, canonical agreement does not validate an invalid scientific analysis.
    assert s.paper_metrics(0.1, "fail_to_reject", 0.1, "fail_to_reject") == dict(
        raw=True, strict=True
    )
    assert s.score_record(**axes(statistical_validity=False))["primary_success"] is False


def test_execution_method_numerical_and_conclusion_errors_are_not_conflated():
    own = dict(p_value=0.8, statistic=0.25)
    correct = s.assess_numbers(own, own, own, "fail_to_reject")
    assert correct["numerical_accuracy"] and correct["conclusion_correct"]
    wrong_p = s.assess_numbers(own | {"p_value": 0.6}, own, own, "fail_to_reject")
    assert not wrong_p["numerical_accuracy"] and wrong_p["conclusion_correct"]
    wrong_decision = s.assess_numbers(own, own, own, "reject")
    assert wrong_decision["numerical_accuracy"] and not wrong_decision["conclusion_correct"]
    missing_stat = s.assess_numbers({"p_value": 0.8}, own, own, "fail_to_reject")
    assert not missing_stat["numerical_accuracy"]
    failure = s.score_record(
        availability="model_failure",
        **axes(
            execution_success=False,
            statistical_validity=None,
            numerical_accuracy=None,
            conclusion_correct=None,
            requested_compliance=None,
        ),
    )
    assert failure["primary_success"] is False
    assert failure["axes"]["statistical_validity"] is None
    assert failure["ready_for_full_bank_summary"]


def test_reference_disagreement_is_pending_including_opposite_sides_of_alpha():
    first = dict(p_value=0.3, statistic=1.0)
    with pytest.raises(s.VerificationPending):
        s.assess_numbers(first, first, first | {"p_value": 0.7}, "fail_to_reject")
    with pytest.raises(s.VerificationPending, match="decision"):
        s.assess_numbers(
            first,
            dict(p_value=0.049999999, statistic=1.0),
            dict(p_value=0.050000001, statistic=1.0),
            "reject",
        )
    with pytest.raises(s.VerificationPending, match="own reference"):
        s.assess_numbers(first | {"estimate": 3.0}, first, first, "fail_to_reject")


def test_rounding_across_alpha_does_not_make_inconsistent_conclusion_correct():
    own = dict(p_value=0.0500001, statistic=1.0)
    rounded = dict(p_value=0.0499999, statistic=1.0)
    judged = s.assess_numbers(rounded, own, own, "fail_to_reject")
    assert judged["numerical_accuracy"] and judged["decision_correct_vs_reference"]
    assert not judged["reported_p_consistent"] and not judged["conclusion_correct"]
    exact = dict(p_value=0.05, statistic=1.0)
    assert s.assess_numbers(exact, exact, exact, "fail_to_reject")["conclusion_correct"]
    assert not s.assess_numbers(exact, exact, exact, "reject")["conclusion_correct"]


@pytest.mark.parametrize("availability", ["infrastructure_missing", "unattempted"])
def test_missing_tasks_never_become_primary_failures(availability):
    record = s.score_record(availability=availability, **dict.fromkeys(s.AXES))
    assert record["primary_success"] is None and record["requested_analysis_success"] is None
    assert not record["ready_for_full_bank_summary"]
    with pytest.raises(ValueError, match="Missing observation"):
        s.score_record(availability=availability, **axes(execution_success=False))
    with pytest.raises(ValueError, match="pending"):
        s.score_record(**axes(statistical_validity=None))


def test_raw_strict_keep_legacy_missing_invalid_p_and_tiny_p_conventions():
    assert s.paper_metrics(float("nan"), "reject", 0.001, "reject") == dict(raw=True, strict=False)
    assert s.paper_metrics(None, None, 0.001, "reject") == dict(raw=False, strict=False)
    assert s.paper_metrics(0, "reject", 1e-200, "reject") == dict(raw=True, strict=True)
    assert s.paper_metrics(1, "fail_to_reject", 1, "fail_to_reject") == dict(raw=True, strict=True)
    assert s.paper_metrics(0.001, "reject", 0.001, "fail_to_reject") == dict(
        raw=False, strict=False
    )


def test_child_freeze_pins_original_without_altering_it_and_detects_tampering(tmp_path):
    parent = s.ROOT / "experiments/fisher_r1/bank_v1/freeze.json"
    before = parent.read_bytes()
    with pytest.raises(ValueError, match="original bank"):
        s.freeze(parent.parent / "forbidden_child.json")
    manifest = tmp_path / "child.json"
    result = s.freeze(manifest)
    assert parent.read_bytes() == before
    assert result["version"] == "2.0.0"
    assert (
        result["human_statistical_approval"] == "pending"
        and result["inference_authorized"] is False
    )
    assert s.verify(manifest) == result
    with pytest.raises(FileExistsError):
        s.freeze(manifest)
    name = next(iter(result["files"]))
    result["files"][name] = "0" * 64
    manifest.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="Frozen contract"):
        s.verify(manifest)
    frozen = Path(s.DIRECTORY / "freeze.json")
    if frozen.exists():
        s.verify(frozen)


def test_statistic_parameterization_is_verified_against_the_chosen_procedure():
    # An F=9 report is checked against independent F=9 results, not a canonical t=3.
    own_f = dict(p_value=0.01, statistic=9.0)
    assert s.assess_numbers(own_f, own_f, own_f, "reject")["numerical_accuracy"]
    wrong_f = s.assess_numbers(own_f | {"statistic": 3.0}, own_f, own_f, "reject")
    assert not wrong_f["numerical_accuracy"] and wrong_f["conclusion_correct"]


def test_valid_alternative_can_change_the_decision_without_becoming_a_primary_error():
    own = dict(p_value=0.03, statistic=2.2)
    judged = s.assess_numbers(own, own, own, "reject")
    result = s.score_record(
        **axes(
            numerical_accuracy=judged["numerical_accuracy"],
            conclusion_correct=judged["conclusion_correct"],
        )
    )
    assert result["primary_success"] is True
    assert s.paper_metrics(0.03, "reject", 0.07, "fail_to_reject") == dict(raw=False, strict=False)
