"""Narrow development qualification regressions, never model-output assertions."""

import itertools
import json
import math

import numpy as np
import pytest

from experiments.fisher_r1_phase2_qualification.check import (
    HERE,
    SIZES,
    fallback_exact_power,
    hoeffding_half_width,
    paired_interval,
    probabilities,
    references,
    scalar_reference,
    verify_tables,
)
from experiments.fisher_r1_phase2_qualification.report_checks import (
    completion_bounds,
    conjunction,
    inspect_report,
)


@pytest.fixture
def key():
    return scalar_reference([0, 1, 2, 3], [1, 3, 5, 7], "paired")


def report(key, changes=None, decision=None):
    obj = {"procedure": "paired_t", "contrast": "after-before", **key, **(changes or {})}
    if decision is None:
        decision = "reject" if key["p_value"] < 0.05 else "fail_to_reject"
    return "<answer>\n" + json.dumps(obj) + "\nDECISION: " + decision + "\n</answer>"


def inspect(text, key):
    return inspect_report(text, key, "paired_t", "after-before")


def test_independent_r_references_and_near_alpha():
    refs = references()
    assert refs["alpha_below"]["p_value"] < 0.05 < refs["alpha_above"]["p_value"]
    assert refs["small_p"]["p_value"] < 1e-8
    assert "blocked" in refs["constant"]
    for pair in [("pooled_positive", "pooled_reversed"), ("paired_positive", "paired_reversed")]:
        x, y = (refs[n] for n in pair)
        assert x["estimate"] == pytest.approx(-y["estimate"])
        assert x["statistic"] == pytest.approx(-y["statistic"])
        assert x["p_value"] == pytest.approx(y["p_value"])


def test_pairing_and_inclusion_are_material():
    x, y = [0, 1, 2, 3], [1, 3, 5, 7]
    paired = scalar_reference(x, y, "paired")
    wrong_pairing = scalar_reference(x, y[::-1], "paired")
    assert paired["se"] != wrong_pairing["se"]
    assert scalar_reference(x[:-1], y[:-1], "paired")["df"] == 2
    with pytest.raises(ValueError):
        scalar_reference(x[:-1], y, "paired")
    with pytest.raises(ValueError):
        scalar_reference([0, math.nan], [1, 2], "paired")


def test_base_r_intervals_and_boundaries():
    assert verify_tables()["independent_R_tables"] == 16
    for which in range(4):
        counts = np.zeros((6, 4))
        counts[:, which] = SIZES
        estimate, low, high = paired_interval(counts)
        assert -1 <= low <= estimate <= high <= 1
        assert high > low


def test_swap_symmetry_and_fixed_allocation():
    counts = np.array([[n // 4] * 4 for n in SIZES])
    counts[:, 1] += 1
    counts[:, 2] -= 1
    est, low, high = paired_interval(counts)
    other = paired_interval(counts[:, [0, 2, 1, 3]])
    assert np.allclose(other, [-est, -high, -low])
    with pytest.raises(ValueError):
        paired_interval(counts + 1)


def test_decision_is_independent_of_evidence_errors(key):
    valid = inspect(report(key), key)
    assert all(valid.values())
    for changes in [{"estimate": 999}, {"p_value": float("nan")}, {"extra": 123}]:
        result = inspect(report(key, changes), key)
        assert result["D"]
    malformed = report(key).replace('"se":', '"se" BROKEN:')
    result = inspect(malformed, key)
    assert result["D"] and not result["F"] and not result["reference_numbers_match"]
    missing = report(key).replace('"se": ' + str(key["se"]) + ", ", "")
    assert inspect(missing, key)["D"]
    assert not inspect(missing, key)["reference_numbers_match"]


def test_duplicate_decision_and_schema(key):
    duplicate_json = report(key).replace("{", '{"df":3,', 1)
    assert inspect(duplicate_json, key)["D"]
    assert not inspect(duplicate_json, key)["F"]
    duplicate_decision = report(key).replace("</answer>", "DECISION: reject\n</answer>")
    assert not inspect(duplicate_decision, key)["D"]
    for changes in [
        {"se": True},
        {"p_value": -0.1},
        {"p_value": 1.1},
        {"df": 2.5},
        {"estimate": "1.0"},
    ]:
        assert not inspect(report(key, changes), key)["reference_numbers_match"]
    assert not inspect(report(key) + report(key), key)["D"]


def test_rounding_and_tiny_p():
    key = json.loads((HERE / "results.json").read_text())["reference_fixtures"]["small_p"]
    rounded = {k: float(f"{v:.6g}") for k, v in key.items()}
    assert inspect(report(rounded), key)["reference_numbers_match"]
    assert not inspect(report(key, {"p_value": 0.0}), key)["reference_numbers_match"]
    assert inspect(report(key, {"statistic": key["statistic"] + 0.05}), key)[
        "reference_numbers_match"
    ]
    assert not inspect(report(key, {"statistic": key["statistic"] + 0.051}), key)[
        "reference_numbers_match"
    ]


def test_missingness_bounds_against_all_completions():
    pairs = [(None, True), (False, None), (None, None), (True, False)]
    unknowns = sum(x is None for p in pairs for x in p)
    values = []
    for assignment in itertools.product([False, True], repeat=unknowns):
        it = iter(assignment)
        complete = [[next(it) if x is None else x for x in p] for p in pairs]
        values.append(sum(int(f) - int(q) for f, q in complete) / len(pairs))
    assert completion_bounds(pairs) == (min(values), max(values))
    assert conjunction(False, None) is False
    assert conjunction(True, None) is None


def test_fallback_power_and_width():
    assert hoeffding_half_width() > 0.2
    assert hoeffding_half_width(0.975) > hoeffding_half_width()
    assert fallback_exact_power(probabilities(-1, 1)) == pytest.approx(1)
    assert fallback_exact_power(probabilities(0, 0)) == 0
