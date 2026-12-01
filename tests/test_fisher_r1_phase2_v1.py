"""CPU bank/scorer checks. Report and outcome fixtures are hand-authored, not model responses."""

import csv
import itertools
import json
import math

import pytest

from experiments.fisher_r1_phase2_v1 import workflow
from experiments.fisher_r1_phase2_v1.analysis import ENDPOINTS, analyze
from experiments.fisher_r1_phase2_v1.generator import HERE, csv_bytes, digest, generate, question
from experiments.fisher_r1_phase2_v1.reference import NUMERIC, read_inputs, reference, t_tail
from experiments.fisher_r1_phase2_v1.scoring import (
    ALLOWED_CALLS,
    completion_bounds,
    conjunction,
    evaluate,
    numbers_match,
    route_trace,
)


@pytest.fixture
def context():
    key = {
        **reference([0, 1, 2, 3], [1, 3, 5, 7], "paired"),
        "csv_sha256": "f" * 64,
        "procedure": "paired_t",
        "contrast": "after-before",
        "requested_procedure_key": True,
        "independently_verified": True,
        "underflow_verified": False,
    }
    task = {"design": "paired", "csv_sha256": "f" * 64}
    execution = {
        "origin": "trusted_host_record",
        "csv_sha256": "f" * 64,
        "procedure": "paired_t",
        "reported_contrast": "after-before",
        "completed": True,
        "numbers": {k: key[k] for k in NUMERIC},
    }
    return task, key, execution


def report(key, changes=None, decision=None):
    fields = {k: key[k] for k in ("procedure", "contrast", *NUMERIC)}
    fields.update(changes or {})
    return (
        "<answer>\n"
        + json.dumps(fields)
        + "\nDECISION: "
        + (decision or key["decision"])
        + "\n</answer>"
    )


def score(context, text=None, **kwargs):
    task, key, execution = context
    options = {"execution": execution, "own_key": key}
    options.update(kwargs)
    return evaluate(
        text or report(key), task, key, {"T": True, "C": True, "E": True, "X": None}, **options
    )


def test_complete_evidence_and_separate_endpoints(context):
    result = score(context)
    assert all(
        result[k] is True for k in ("D", "R", "R_full", "N_numeric", "K", "F", "X", "Strict")
    )
    wrong_decision = score(context, report(context[1], decision="fail_to_reject"))
    assert wrong_decision["R"] and not wrong_decision["D"] and not wrong_decision["K"]


def test_decision_survives_malformed_evidence(context):
    text = report(context[1]).replace('"se":', '"se" BROKEN:')
    result = score(context, text)
    assert result["D"] and not result["F"] and not result["N_numeric"] and not result["R"]


@pytest.mark.parametrize(
    "change",
    [
        {"se": True},
        {"p_value": float("nan")},
        {"p_value": float("inf")},
        {"p_value": -0.1},
        {"p_value": 1.1},
        {"estimate": "2.5"},
    ],
)
def test_bad_numeric_values_fail_without_erasing_decision(context, change):
    result = score(context, report(context[1], change))
    assert result["D"] and not result["N_numeric"] and not result["F"]


def test_missing_numeric_field_and_exact_df(context):
    key = context[1]
    text = report(key).replace('"se": ' + str(key["se"]) + ", ", "")
    assert not score(context, text)["N_numeric"]
    assert score(context, text)["K"] and score(context, text)["Strict"]
    assert not score(context, report(key, {"df": key["df"] + 1}))["N_numeric"]


def test_duplicates_multiple_wrappers_and_conflicting_decisions(context):
    text = report(context[1])
    assert not score(context, text.replace("{", '{"se":1,', 1))["N_numeric"]
    assert score(context, text.replace("{", '{"se":1,', 1))["D"]
    assert not score(context, text + text)["D"]
    assert not score(context, text.replace("</answer>", "DECISION: fail_to_reject\n</answer>"))["D"]


def test_unknown_provenance_cannot_be_filled_by_key_agreement(context):
    result = score(context, execution=None)
    assert result["D"] and result["N_numeric"] is None and result["R"] is None
    mismatched = {**context[2], "csv_sha256": "0" * 64}
    assert score(context, execution=mismatched)["N_numeric"] is None
    wrong_method = {**context[2], "procedure": "unlisted"}
    assert score(context, execution=wrong_method)["K"] is None


def test_known_execution_failure_and_scientific_unknowns(context):
    task, key, _ = context
    result = evaluate(report(key), task, key, {"T": None, "C": False, "E": False})
    assert result["T"] is None and result["R"] is False and result["N_numeric"] is False
    result = evaluate(report(key), task, key, {}, availability="infrastructure_missing")
    assert all(v is None for v in result.values())


def test_extra_claims_do_not_change_primary(context):
    result = score(
        context, "<think>A numerical assertion needing review.</think>" + report(context[1])
    )
    assert result["R"] and result["X"] is None and result["R_full"] is None
    extra = score(context, report(context[1], {"unsupported": "claim"}))
    assert extra["R"] and not extra["F"] and extra["X"] is None


def test_own_alternative_reference_not_canonical_borrowing(context):
    task, key, execution = context
    result = evaluate(
        report(key), task, key, {"T": True, "C": False, "E": True}, execution=execution, own_key=key
    )
    assert result["N_numeric"] is None and result["R"] is False
    unverified = {**key, "independently_verified": False}
    assert score(context, own_key=unverified)["N_numeric"] is None


def test_numeric_tolerance_and_reporting_precision(context):
    key = context[1]
    rounded = {k: float(f"{key[k]:.6g}") for k in NUMERIC}
    assert numbers_match(rounded, key)
    assert not score(context, report(key, {"statistic": key["statistic"] + 0.1}))["N_numeric"]
    assert not score(context, report(key, {"contrast": "arm1-arm0"}))["N_numeric"]


def test_small_p_and_genuine_underflow_policy(context):
    p, log_p = t_tail(1e100, 39)
    assert p == 0 and math.isfinite(log_p) and log_p < -745
    small, lp = t_tail(50, 39)
    assert 0 < small < 1e-20 and math.isfinite(lp)
    key = {**context[1], "p_value": small}
    assert not numbers_match({**key, "p_value": 0}, key)
    zero = {**key, "p_value": 0, "log_p": log_p, "underflow_verified": True}
    assert numbers_match(zero, zero)
    assert t_tail(0, 39) == (1, 0)
    assert t_tail(-50, 39) == (small, lp)


def test_trace_routing_proposes_never_approves(context):
    task = context[0]
    trace = {
        "origin": "trusted_host_record",
        "csv_sha256": task["csv_sha256"],
        "data_unchanged": True,
        "completed": True,
        "call": ALLOWED_CALLS["paired"],
        "prior_mutation_or_error": False,
    }
    assert route_trace(trace, task)["route"] == "candidate_clear"
    assert route_trace(trace, task)["approved_axes"] is None
    assert (
        route_trace({**trace, "origin": "model_printed_json"}, task)["route"]
        == "investigator_review"
    )
    assert route_trace({**trace, "call": "arbitrary R"}, task)["route"] == "investigator_review"


def test_serialization_pairing_and_degeneracy(tmp_path):
    x = list(range(40))
    y = [i + 1 + (i % 3) for i in x]
    p = tmp_path / "fixture.csv"
    p.write_bytes(csv_bytes("paired", x, y))
    assert read_inputs(p, "paired") == (x, y)
    forward = reference(x, y, "paired")
    reverse = reference(y, x, "paired")
    assert forward["estimate"] == pytest.approx(-reverse["estimate"])
    assert forward["p_value"] == pytest.approx(reverse["p_value"])
    assert reference(x, y[::-1], "paired")["se"] != forward["se"]
    with pytest.raises(ValueError):
        reference(x, [v + 1 for v in x], "paired")
    assert "pooled two-sample" in question("independent")


def test_generation_refuses_existing_directory_without_draw(tmp_path):
    with pytest.raises(FileExistsError):
        generate(tmp_path, {}, "unused")


def synthetic_index():
    strata = [0] * 32 + [1] * 16 + [2] * 16 + [3] * 32 + [4] * 16 + [5] * 16
    return [{"task_id": f"s{i}", "stratum": h} for i, h in enumerate(strata)]


def test_full_denominator_analysis_and_missingness():
    index = synthetic_index()
    records = [
        {
            "task_id": t["task_id"],
            "model": m,
            **{k: (i % 3 == 0 if m == "fisher" else i % 5 == 0) for k in ENDPOINTS},
        }
        for i, t in enumerate(index)
        for m in ("fisher", "qwen")
    ]
    complete = analyze(index, records)
    assert complete["R"]["known_pairs"] == 128 and complete["R"]["confidence"] is not None
    missing = analyze(index, records[:-1])
    assert missing["R"]["planned_pairs"] == 128 and missing["R"]["known_pairs"] == 127
    assert missing["R"]["confidence"] is None and missing["joint_tradeoff"] is None
    with pytest.raises(ValueError):
        analyze(index, records + [records[0]])


def test_logical_bounds_enumerate_all_completions():
    pairs = [(None, True), (False, None), (None, None), (True, False)]
    possible = []
    for values in itertools.product([False, True], repeat=4):
        it = iter(values)
        p = [[next(it) if z is None else z for z in pair] for pair in pairs]
        possible.append(sum(int(f) - int(q) for f, q in p) / 4)
    assert completion_bounds(pairs) == (min(possible), max(possible))
    assert conjunction(False, None) is False and conjunction(True, None) is None


def test_no_freeze_after_failed_qualification(tmp_path, monkeypatch):
    private = tmp_path / "bank/private"
    private.mkdir(parents=True)
    (private / "qualification.json").write_text('{"status":"NO-GO"}')
    monkeypatch.setattr(workflow, "HERE", tmp_path)
    monkeypatch.setattr(workflow, "BANK", tmp_path / "bank")
    with pytest.raises(ValueError, match="NO-GO"):
        workflow.freeze(tmp_path / "absent.xml")
    assert not (tmp_path / "freeze.json").exists()


def test_bank_coverage_and_independent_references():
    index = json.loads((HERE / "bank/private/index.json").read_text())
    keys = json.loads((HERE / "bank/private/verified-references.json").read_text())
    r = {
        row["task_id"]: row
        for row in csv.DictReader((HERE / "bank/private/reference-r.tsv").open(), delimiter="\t")
    }
    assert len(index) == len(keys) == len(r) == 128
    for task in index:
        path = HERE / "bank/public" / task["task_id"] / "dataset.csv"
        assert digest(path) == task["csv_sha256"] == keys[task["task_id"]]["csv_sha256"]
        own = reference(*read_inputs(path, task["design"]), task["design"])
        for k in (*NUMERIC, "log_p"):
            assert own[k] == keys[task["task_id"]][k]
            assert abs(own[k] - float(r[task["task_id"]][k])) <= 1e-8 + 1e-6 * abs(
                float(r[task["task_id"]][k])
            )
        assert keys[task["task_id"]]["independently_verified"] is True


def test_bank_balance_and_approved_method():
    q = json.loads((HERE / "bank/private/qualification.json").read_text())
    assert q["status"] == "PASS"
    assert all(v["n"] == 64 and 0.4 <= v["fraction"] <= 0.6 for v in q["balance"].values())
    assert q["tail_fixtures"]["underflow"]["p_value"] == 0
    assert math.isfinite(q["tail_fixtures"]["underflow"]["log_p"])


def test_bank_public_inputs_are_only_data_and_questions():
    public = HERE / "bank/public"
    assert len(list(public.iterdir())) == 128
    for folder in public.iterdir():
        assert {p.name for p in folder.iterdir()} == {"dataset.csv", "question.txt"}
        q = (folder / "question.txt").read_text()
        assert "seed" not in q and "effect=" not in q and "answer_key" not in q
    review = json.loads((HERE / "bank/private/review-plan.json").read_text())
    assert len(review["review_ids"]) == 256 and len(set(review["audit_ids"])) == 64
    assert "entries" not in review and not review["response_review_performed"]


def test_bank_balanced_order_and_frozen_review_commitment():
    plan = json.loads((HERE / "bank/private/execution-plan.json").read_text())
    index = {t["task_id"]: t for t in json.loads((HERE / "bank/private/index.json").read_text())}
    for block in plan["blocks"]:
        assert [sum(index[t]["stratum"] == h for t in block["tasks"]) for h in range(6)] == [
            8,
            4,
            4,
            8,
            4,
            4,
        ]
    assert len({x["sampling_seed"] for x in plan["sampling"]}) == 256
    assert len(json.loads((HERE / "review-seed-commitment.json").read_text())["sha256"]) == 64
