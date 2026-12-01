"""Hand-authored report regression cases; no generation or statistical replay."""

import json

import pytest

from experiments.fisher_r1_phase2_v1.scoring import (
    NUMERIC,
    _finite_number,
    evaluate,
    numbers_match,
    parse_report,
)


@pytest.fixture
def sample():
    key = {
        "estimate": 1.0,
        "se": 1.0,
        "statistic": 1.0,
        "df": 39,
        "p_value": 0.5,
        "decision": "fail_to_reject",
        "procedure": "paired_t",
        "contrast": "after-before",
        "csv_sha256": "f" * 64,
        "independently_verified": True,
        "requested_procedure_key": True,
    }
    fields = {k: key[k] for k in ("procedure", "contrast", *NUMERIC)}
    task = {"design": "paired", "csv_sha256": "f" * 64}
    execution = {
        "origin": "trusted_host_record",
        "csv_sha256": "f" * 64,
        "completed": True,
        "procedure": "paired_t",
        "reported_contrast": "after-before",
        "numbers": {k: key[k] for k in NUMERIC},
    }
    return key, fields, task, execution


def report(fields):
    return "<answer>\n" + json.dumps(fields) + "\nDECISION: fail_to_reject\n</answer>"


def score(sample, text=None, execution=None):
    key, fields, task, original_execution = sample
    return evaluate(
        text or report(fields),
        task,
        key,
        {"T": True, "C": True, "E": True},
        execution=original_execution if execution is None else execution,
        own_key=key,
    )


@pytest.mark.parametrize("field", NUMERIC)
@pytest.mark.parametrize("sign", [-1, 1])
def test_large_integer_in_each_report_field_is_invalid_not_a_crash(sample, field, sign):
    key, fields, _, _ = sample
    bad = {**fields, field: sign * 10**400}
    parsed = parse_report(report(bad), "paired")
    assert parsed["decision"] == "fail_to_reject"
    assert not parsed["numeric_fields_valid"] and not parsed["F"]
    assert numbers_match(bad, key) is False
    result = score(sample, report(bad))
    assert result["D"] and not result["N_numeric"] and not result["F"]
    assert not result["R"] and not result["R_full"]
    if field == "p_value":
        assert not result["K"] and not result["Strict"]
    else:
        assert result["K"] and result["Strict"]


@pytest.mark.parametrize("sign", [-1, 1])
def test_p_value_guard_also_runs_safely_after_an_earlier_invalid_field(sample, sign):
    # The all-fields predicate stops at estimate; evaluate's independent p path
    # must still catch overflow rather than relying on parse_report to do so.
    fields = {**sample[1], "estimate": "invalid", "p_value": sign * 10**400}
    result = score(sample, report(fields))
    assert result["D"] and not result["N_numeric"] and not result["K"] and not result["Strict"]


@pytest.mark.parametrize("field", NUMERIC)
@pytest.mark.parametrize("sign", [-1, 1])
def test_large_integer_in_execution_numbers_is_invalid_not_a_crash(sample, field, sign):
    execution = {**sample[3], "numbers": {**sample[3]["numbers"], field: sign * 10**400}}
    result = score(sample, execution=execution)
    assert result["D"] and result["F"] and result["K"] and result["Strict"]
    assert not result["N_numeric"] and not result["R"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, True),
        (1, True),
        (-1, True),
        (10**308, True),
        (0.5, True),
        (True, False),
        (float("inf"), False),
        (float("nan"), False),
        ("1", False),
        (None, False),
    ],
)
def test_existing_type_and_finiteness_behavior_is_preserved(value, expected):
    assert _finite_number(value) is expected
