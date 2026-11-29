"""Scientific contracts for the CPU-only frozen candidate, with no model loading."""

import importlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

stats = pytest.importorskip("scipy.stats", reason="Install fisher_r1/requirements-cpu.txt")
if np.__version__ != "2.2.6":
    pytest.skip("Reproducibility checks require the pinned CPU NumPy", allow_module_level=True)
analysis = importlib.import_module("experiments.fisher_r1_analysis")
dataset = importlib.import_module("experiments.fisher_r1_dataset")

BANK = Path(__file__).resolve().parents[1] / "experiments/fisher_r1/bank_v1"
TASKS = json.loads((BANK / "private/tasks.json").read_text())


def test_generation_is_byte_reproducible_and_has_independent_named_streams(tmp_path):
    regenerated = tmp_path / "regenerated"
    dataset.generate(regenerated)
    for p in regenerated.rglob("*"):
        if p.is_file():
            assert p.read_bytes() == (BANK / p.relative_to(regenerated)).read_bytes()
    with pytest.raises(FileExistsError):
        dataset.generate(regenerated)
    assert len(TASKS) == 96
    assert len({t["instance_id"] for t in TASKS}) == 32
    assert len({tuple(t["seed_entropy"]) for t in TASKS}) == 64
    assert sum(t["generating_null"] for t in TASKS) == 48
    for motif in dataset.MOTIFS:
        assert sum(t["motif"] == motif for t in TASKS) == 24


def test_public_inputs_have_no_private_method_or_variant_labels_and_C_is_exact_transform():
    assert {p.name for p in (BANK / "public").iterdir()} == {t["task_id"] for t in TASKS}
    for t in TASKS:
        directory = BANK / "public" / t["task_id"]
        assert {p.name for p in directory.iterdir()} == {"question.txt", "dataset.csv"}
        question = (directory / "question.txt").read_text()
        for forbidden in (
            "Fisher",
            "Qwen",
            "Welch",
            "McNemar",
            "Spearman",
            "variant",
            "p_value_correct",
        ):
            assert forbidden not in question
        if t["variant"] == "C":
            b = next(
                k for k in TASKS if k["instance_id"] == t["instance_id"] and k["variant"] == "B"
            )
            bd, cd = dataset.load_data(BANK, b), dataset.load_data(BANK, t)
            assert all(
                np.array_equal(bd[k], cd[v][::-1]) for k, v in dataset.c_mapping(t["motif"]).items()
            )


def test_references_agree_with_R_and_valid_equivalences_and_decisions_use_realized_p():
    references = json.loads((BANK / "private/references.json").read_text())
    for t in TASKS:
        r = references[t["task_id"]]
        p = r["canonical_R"]["p_value"]
        assert dataset.close(p, r["independent_python"]["p_value"])
        assert dataset.close(p, r["canonical_R"]["alternative_p"])
        assert r["decision"] == ("reject" if p < 0.05 else "fail_to_reject")
        assert r["human_review"] == "pending"
    # Nonzero DGP effect is not a ground-truth rejection label.
    assert any(
        not t["generating_null"] and references[t["task_id"]]["decision"] == "fail_to_reject"
        for t in TASKS
    )
    # Reject the tempting but invalid independent-sample analysis of paired measurements.
    differences = []
    for t in TASKS:
        if t["method"] == "paired_t" and t["variant"] == "B":
            d = dataset.load_data(BANK, t)
            wrong = stats.ttest_ind(d["after"], d["before"], equal_var=False).pvalue
            differences.append(abs(wrong - references[t["task_id"]]["canonical_R"]["p_value"]))
    assert max(differences) > 0.01


def test_null_calibration_and_frozen_integrity_detect_content_and_source_tampering(
    tmp_path, monkeypatch
):
    validation = json.loads((BANK / "private/validation.json").read_text())
    assert validation["human_statistician_signoff"] is False
    assert all(
        r["replicates"] == 10000 and r["interval_95"][1] <= 0.06
        for r in validation["null_calibration"].values()
    )
    assert dataset.calibrate() == validation["null_calibration"]
    if (BANK / "freeze.json").exists():
        dataset.verify(BANK)
    copied = tmp_path / "bank"
    shutil.copytree(BANK, copied)
    if not (copied / "freeze.json").exists():
        dataset.freeze(copied)
    with pytest.raises(ValueError, match="Frozen"):
        dataset.validate(copied)
    changed = copied / "public" / TASKS[0]["task_id"] / "dataset.csv"
    changed.write_text(changed.read_text() + "\n")
    with pytest.raises(ValueError, match="Frozen content"):
        dataset.verify(copied)
    # Pointing verification at a different generator must also fail closed.
    source_bank = tmp_path / "source_bank"
    shutil.copytree(BANK, source_bank)
    if not (source_bank / "freeze.json").exists():
        dataset.freeze(source_bank)
    monkeypatch.setattr(dataset, "SOURCE", tmp_path / "fisher_r1_dataset.py")
    (tmp_path / "fisher_r1_dataset.py").write_text("altered source")
    with pytest.raises(ValueError, match="Frozen source"):
        dataset.verify(source_bank)


def test_failure_axes_do_not_conflate_execution_method_numerics_and_conclusion():
    args = dict(
        execution_ok=True, method_valid=True, numeric_ok=True, conclusion_ok=True, format_ok=True
    )
    assert analysis.adjudicated_success(**args) is True
    for axis in args:
        assert analysis.adjudicated_success(**(args | {axis: False})) is False
    assert analysis.adjudicated_success(**(args | {"method_valid": None})) is None
    assert (
        analysis.adjudicated_success(**(args | {"execution_ok": False, "method_valid": None}))
        is False
    )
    r = analysis.numeric_judgment(0.8, 0.8, "reject")
    assert r["numeric_ok"] and not r["conclusion_ok"]
    r = analysis.numeric_judgment(0.001, 0.8, "fail_to_reject")
    assert (
        not r["numeric_ok"] and r["reference_decision_ok"] and not r["reported_decision_consistent"]
    )
    r = analysis.numeric_judgment(0.0499999, 0.0500001, "reject")
    assert r["numeric_ok"] and not r["conclusion_ok"]
    assert not analysis.numeric_judgment(float("nan"), 0.3, "fail_to_reject")["numeric_ok"]


def outcomes(fisher, qwen):
    return {
        "Fisher": {t["task_id"]: fisher(t) for t in TASKS},
        "Qwen": {t["task_id"]: qwen(t) for t in TASKS},
    }


def test_attenuation_is_the_paired_interaction_not_shifted_point_estimate():
    data = outcomes(lambda t: t["variant"] == "A", lambda t: t["variant"] != "A")
    report = analysis.summarize(TASKS, data)
    assert report["familiar_advantage"]["estimate"] == 1
    assert report["shifted_advantage"]["estimate"] == -1
    assert report["attenuation"] == {
        "estimate": 2.0,
        "ci95": [2.0, 2.0],
        "motif_estimates": dict.fromkeys(dataset.MOTIFS, 2.0),
    }
    assert report["original_B_minus_A"]["estimate"] == -2
    assert report["C_minus_B"]["estimate"] == 0
    assert report["interpretation"].startswith("Evidence of attenuation")
    # A negative shifted point estimate with an uncertain interaction is inconclusive.
    data = outcomes(
        lambda t: False,
        lambda t: t["instance"] == 0 and t["motif"] == "binary" and t["variant"] != "A",
    )
    report = analysis.summarize(TASKS, data)
    assert report["shifted_advantage"]["estimate"] < 0
    assert report["attenuation"]["ci95"][0] == 0
    assert report["interpretation"].startswith("Inconclusive")
    # No difference, including a nonpositive point, is not evidence of specialization.
    zero = analysis.summarize(TASKS, outcomes(lambda t: False, lambda t: False))
    assert zero["interpretation"].startswith("Inconclusive")
    # Missing / not-yet-adjudicated rows cannot masquerade as incorrect outcomes.
    data["Fisher"][TASKS[0]["task_id"]] = None
    assert analysis.summarize(TASKS, data)["status"] == "incomplete_or_unadjudicated"


def test_averaged_shift_preserves_the_paraphrase_dependency():
    report = analysis.summarize(TASKS, outcomes(lambda t: t["variant"] == "B", lambda t: False))
    assert report["shifted_advantage"]["estimate"] == 0.5
    assert report["C_minus_B"]["estimate"] == -1
    assert report["attenuation"]["estimate"] == -0.5


def test_review_gates_and_omitted_confounder_probe_are_explicit():
    import csv

    with (BANK / "private/human_review.csv").open() as f:
        reviews = list(csv.DictReader(f))
    assert len(reviews) == 32
    assert all(r["status"] == "pending" and not r["reviewer"] for r in reviews)
    spec = json.loads((BANK.parent / "scoring.json").read_text())
    assert spec["review"]["statistician_signoff"] is False
    differences = []
    for task in TASKS:
        if task["method"] == "ols_adjusted" and task["variant"] == "B":
            data = dataset.load_data(BANK, task)
            wrong_task = task | {"method": "ols_marginal"}
            intended = dataset.python_reference(data, task)["estimate"]
            unadjusted = dataset.python_reference(data, wrong_task)["estimate"]
            differences.append(abs(intended - unadjusted))
    assert min(differences) > 0.05
