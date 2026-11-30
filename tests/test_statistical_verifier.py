"""Fixed CPU qualification only; never generate a production task bank or use models."""

import json
import math
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest

from experiments.statistical_verifier import verifier as v
from experiments.statistical_verifier.qualify import compare

HERE = Path(__file__).resolve().parents[1] / "experiments/statistical_verifier"
FIXTURES = {f["id"]: f for f in json.loads((HERE / "fixtures.json").read_text())["fixtures"]}
BASE = '{"test":"pooled_t","effect":0.0000,"se":1.0000,"statistic":0.0000,"p":1.000000,"decision":"fail_to_reject"}'
POSITIVE = '{"test":"pooled_t","effect":3.0000,"se":0.8165,"statistic":3.6742,"p":0.021312,"decision":"reject"}'


def truth(name="hand_zero"):
    return v.reference(v.Summary(**FIXTURES[name]["summary"]))


def assert_axes(text, expected, ref=None, *, truncated=False):
    """Explicit expected axes are independent of both production scoring paths."""
    ref = truth() if ref is None else ref
    result = v.evaluate(text, ref, truncated=truncated)
    d, e, f = expected
    assert (result["D"], result["E"], result["F"]) == expected
    assert result["R_B"] == v.outcome_reward(text, ref) == d
    assert result["J"] == d * e
    assert result["U"] == d * (1 - e)
    assert result["joint_cell"] == f"{d}{e}"
    return result


def test_actual_independent_r_results_and_input_correspondence():
    result = compare(HERE / "qualification")
    assert result["fixture_count"] == 13
    assert result["max_input_error"] < 1e-8
    assert result["max_reference_error"] < 1e-8
    assert result["R"].startswith("R version 4.6.0")


def test_hand_checks_and_orientation():
    zero = truth()
    assert (zero.effect, zero.se, zero.statistic, zero.df, zero.p) == (0, 1, 0, 2, 1)
    nonzero = truth("hand_df2")
    assert (nonzero.effect, nonzero.se, nonzero.statistic, nonzero.df) == (2, 1, 2, 2)
    # Analytic two-sided Student t tail for df=2, independent of SciPy/R code.
    assert nonzero.p == pytest.approx(1 - 2 / math.sqrt(6), abs=1e-14)
    pos, neg = truth("pooled_positive"), truth("pooled_negative")
    assert pos.se == pytest.approx(math.sqrt(2 / 3))
    assert pos.statistic == -neg.statistic
    assert pos.p == neg.p
    assert pos.effect == -neg.effect == 3


def test_covariance_changes_the_decision_and_negative_correlation_is_valid():
    summary = v.Summary(**FIXTURES["paired_covariance_reject"]["summary"])
    paired = v.reference(summary)
    ignored = v.reference(replace(summary, design="independent_gaussian_equal_variance", rho=None))
    assert paired.p == pytest.approx(0.0087544123590244, abs=1e-12)  # independent R value
    assert paired.decision == "reject"
    assert ignored.decision == "fail_to_reject"
    assert ignored.se > paired.se
    assert truth("paired_negative_correlation").decision == "fail_to_reject"
    assert truth("paired_covariance_negative").statistic == -paired.statistic


@pytest.mark.parametrize(
    "changes",
    [
        {"design": "welch"},
        {"nx": True},
        {"nx": 2.0},
        {"nx": 1},
        {"ny": 0},
        {"sd_x": 0},
        {"sd_y": -1},
        {"sd_x": float("inf")},
        {"mean_x": float("nan")},
        {"mean_y": True},
        {"mean_x": "0"},
        {"rho": 0},
        {"sd_x": 1e308},
        {"sd_x": 1e-300, "sd_y": 1e-300},
        {"mean_x": 1e308, "mean_y": -1e308},
    ],
)
def test_invalid_independent_domain(changes):
    s = v.Summary(**FIXTURES["hand_zero"]["summary"])
    with pytest.raises(ValueError):
        v.reference(replace(s, **changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"rho": 1},
        {"rho": -1},
        {"rho": 1.1},
        {"rho": None},
        {"rho": True},
        {"rho": float("nan")},
        {"nx": 3},
        {"nx": 2, "ny": 2},
    ],
)
def test_invalid_paired_domain(changes):
    s = v.Summary(**FIXTURES["paired_zero"]["summary"])
    with pytest.raises(ValueError):
        v.reference(replace(s, **changes))


@pytest.mark.parametrize(
    "text,expected",
    [
        (BASE, (1, 1, 1)),
        (BASE[:-1] + ',"note":0}', (1, 1, 0)),
        (BASE.replace(',"decision":"fail_to_reject"', ""), (0, 1, 0)),
        (BASE.replace('"fail_to_reject"', '"reject"'), (0, 1, 1)),
        (BASE.replace('"fail_to_reject"', '"accept"'), (0, 1, 0)),
        (BASE.replace('"statistic":0.0000', '"statistic":1.0000'), (1, 0, 1)),
        (BASE.replace(',"se":1.0000', ""), (1, 0, 0)),
        ('{"decision":"fail_to_reject"}', (1, 0, 0)),
        (BASE + " explanation", (0, 0, 0)),
        (BASE[:-1] + ',"decision":"fail_to_reject"}', (0, 0, 0)),
        (None, (0, 0, 0)),
    ],
)
def test_investigator_approved_table(text, expected):
    assert_axes(text, expected)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "null",
        "[]",
        '"fail_to_reject"',
        BASE[:-1],
        BASE + BASE,
        "```json\n" + BASE + "\n```",
        "\ufeff" + BASE,
        BASE[:-1] + ',"effect":0.0000}',
        BASE[:-1] + ',"note":{"a":0,"a":1}}',
        BASE[:-1] + ',"note":{"a":NaN}}',
        BASE.replace("1.000000", "NaN"),
        BASE.replace("1.000000", "Infinity"),
        BASE.replace("1.000000", "-Infinity"),
        BASE.replace("1.000000", "+1.000000"),
        BASE.replace("1.000000", "01.000000"),
        BASE.replace("1.000000", "1.000000,"),
        BASE[:-1] + ',"decis\\u0069on":"reject"}',  # escaped duplicate of decision
    ],
)
def test_whole_json_gate_has_no_repair_or_last_key_wins(text):
    result = assert_axes(text, (0, 0, 0))
    assert not result["json_valid"]
    assert result["p_decision_consistent"] is None


@pytest.mark.parametrize(
    "old,new",
    [
        ('"test":"pooled_t"', '"test":"paired_t"'),  # same correct p, wrong method
        ('"test":"pooled_t"', '"test":[]'),
        ('"effect":0.0000', '"effect":0.0001'),
        ('"se":1.0000', '"se":1.0001'),
        ('"statistic":0.0000', '"statistic":0.0001'),
        ('"p":1.000000', '"p":0.999999'),
    ],
)
def test_faulty_evidence_does_not_gate_decision_reward(old, new):
    text = BASE.replace(old, new)
    result = assert_axes(text, (1, 0, 0 if "[]" in new else 1))
    field = old.split('"')[1]
    assert result["fields"][field] is False
    assert all(value for key, value in result["fields"].items() if key != field)


@pytest.mark.parametrize(
    "token", ["true", "null", '"1.0000"', "[]", "{}", "1.000", "1.00000", "1", "1e0"]
)
def test_numeric_types_and_coarse_or_finer_precision(token):
    assert_axes(BASE.replace('"se":1.0000', f'"se":{token}'), (1, 0, 0))


def test_equivalent_scientific_notation_and_surrounding_whitespace():
    text = BASE.replace("1.0000,", "1.0000e0,").replace("1.000000,", "1000000e-6,")
    assert_axes("\t\r\n " + text + " \n", (1, 1, 1))
    assert v.fixed_precision(Decimal("1.000e-1"), 4)
    assert not v.fixed_precision(Decimal("1.0000e-1"), 4)
    # A large finite JSON decimal is not a nonfinite literal or a float infinity.
    assert_axes(BASE[:-1] + ',"extra":1e9999}', (1, 1, 0))


def test_lexical_format_is_distinct_from_correctness_and_range():
    result = assert_axes(BASE.replace('"p":1.000000', '"p":2.000000'), (1, 0, 1))
    assert result["p_decision_consistent"] is None
    assert_axes(BASE.replace('"se":1.0000', '"se":-1.0000'), (1, 0, 1))
    assert_axes(BASE.replace('"decision":"fail_to_reject"', '"decision":[]'), (0, 1, 0))


def test_wrong_sign_ignored_pairing_and_unrelated_copied_answer():
    ref = truth("pooled_positive")
    assert_axes(POSITIVE, (1, 1, 1), ref)
    result = assert_axes(POSITIVE.replace('"effect":3.0000', '"effect":-3.0000'), (1, 0, 1), ref)
    assert result["fields"]["statistic"] and not result["fields"]["effect"]
    assert_axes(BASE, (0, 0, 1), ref)  # unrelated copied answer
    # Same binary label can be guessed/copied and is intentionally rewarded.
    assert_axes(POSITIVE, (1, 0, 1), truth("paired_covariance_reject"))
    ignored = '{"test":"pooled_t","effect":0.5000,"se":0.7789,"statistic":0.6419,"p":0.544642,"decision":"fail_to_reject"}'
    assert_axes(ignored, (0, 0, 1), truth("paired_covariance_reject"))


def test_complete_json_truncated_preserves_d_e_but_never_f():
    assert_axes(BASE, (1, 1, 0), truncated=True)
    assert_axes(BASE[:-1], (0, 0, 0), truncated=True)
    with pytest.raises(ValueError):
        v.evaluate(BASE, truth(), truncated="true")


def test_extra_contradictory_prose_is_not_the_decision_field():
    # Extra claims are deliberately outside E; no extraction or prose arbitration.
    assert_axes(BASE[:-1] + ',"explanation":"reject the null"}', (1, 1, 0))
    assert_axes('{"Decision":"fail_to_reject"}', (0, 0, 0))


def test_near_singular_positive_covariance_is_not_rounded_to_zero():
    s = v.Summary("paired_gaussian", 4, 4, 0.0, 0.0, 1.0, 1.0, 0.999999)
    ref = v.reference(s)
    assert ref.se > 0 and ref.p == 1
    assert ref.se == pytest.approx(math.sqrt(2 * (1 - 0.999999) / 4))


@pytest.mark.parametrize(
    "places,token,half", [(4, "0.1000", "0.00005"), (6, "0.100000", "0.0000005")]
)
def test_rounding_half_unit_and_numerical_slack_boundaries(places, token, half):
    value = Decimal(token)
    edge = value + Decimal(half) + Decimal("1e-8")
    # Reference targets intentionally isolate the tolerance from t arithmetic.
    assert v.matches(value, float(edge - Decimal("1e-10")), places)
    assert v.matches(value, float(edge), places)
    assert not v.matches(value, float(edge + Decimal("1e-10")), places)
    assert v.matches(value, float(value - Decimal(half) - Decimal("1e-8")), places)


def test_alpha_boundary_and_reported_p_consistency_is_separate():
    assert v.decision(Decimal(".049999999999")) == "reject"
    assert v.decision(Decimal(".05")) == v.decision(Decimal(".050000000001")) == "fail_to_reject"
    for name, d, consistent in [
        ("alpha_below", "reject", False),
        ("alpha_above", "fail_to_reject", True),
    ]:
        ref = truth(name)
        assert ref.decision == d
        text = (
            f'{{"test":"pooled_t","effect":{ref.effect:.4f},"se":{ref.se:.4f},'
            f'"statistic":{ref.statistic:.4f},"p":0.050000,"decision":"{d}"}}'
        )
        result = assert_axes(text, (1, 1, 1), ref)
        assert result["p_decision_consistent"] is consistent
    result = assert_axes(BASE.replace("1.000000", "0.010000"), (1, 0, 1))
    assert result["p_decision_consistent"] is False


@pytest.mark.parametrize("p", [float("nan"), float("inf"), -1, 1.1, True, "0.05"])
def test_decision_rejects_invalid_p(p):
    with pytest.raises(ValueError):
        v.decision(p)


def test_evaluation_does_not_call_reward_and_reward_does_not_call_evaluation(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Independent scoring path unexpectedly called")

    with monkeypatch.context() as m:
        m.setattr(v, "outcome_reward", forbidden)
        result = v.evaluate(BASE, truth())
        assert (result["D"], result["E"], result["F"]) == (1, 1, 1)
    with monkeypatch.context() as m:
        m.setattr(v, "evaluate", forbidden)
        assert v.outcome_reward('{"decision":"fail_to_reject"}', truth()) == 1


def test_r_comparison_refuses_stale_sources_or_missing_rows(tmp_path):
    for p in (HERE / "qualification").iterdir():
        if p.is_file():
            (tmp_path / p.name).write_bytes(p.read_bytes())
    runtime = json.loads((tmp_path / "runtime.json").read_text())
    runtime["fixtures_sha256"] = "0" * 64
    (tmp_path / "runtime.json").write_text(json.dumps(runtime))
    with pytest.raises(ValueError, match="hash mismatch"):
        compare(tmp_path)
