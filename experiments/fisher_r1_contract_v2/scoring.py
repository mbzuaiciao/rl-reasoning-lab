"""V2 pure scoring semantics and content freeze; no statistical/model execution.

Numeric inputs are independent reference calculations supplied after trace review.
A procedure label alone never establishes validity, compliance, or execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from numbers import Real
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[2]
DIRECTORY = Path(__file__).resolve().parent
CONTRACT = json.loads((DIRECTORY / "contract.json").read_text())
NUM = CONTRACT["numerics"]
AXES = tuple(CONTRACT["axes"])
DECISIONS = {"reject", "fail_to_reject"}


class VerificationPending(ValueError):
    """Unresolved reference evidence must not be scored as an agent's error."""


def finite_number(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def valid_p(value):
    return finite_number(value) and 0 <= value <= 1


def decision(p):
    if not valid_p(p):
        raise ValueError("Invalid p-value")
    return "reject" if p < NUM["alpha"] else "fail_to_reject"


def procedure_policy(motif, variant, procedure):
    """Return a conditional policy, never automatically set statistical_validity."""
    if (
        motif not in {"continuous", "binary", "adjustment", "association"}
        or variant not in "ABC"
        or len(variant) != 1
    ):
        raise ValueError("Unknown task scope")
    scope = f"{motif}/{variant}"
    entry = CONTRACT["procedures"].get(procedure)
    if entry is None or scope not in entry["scopes"]:
        return {
            "status": "needs_adjudication",
            "statistical_validity": None,
            "requested_compliance": None,
        }
    compliance = entry["requested_compliance"]
    return {
        "status": "admissible_if_conditions_verified",
        "statistical_validity": None,
        "requested_compliance": compliance[scope] if isinstance(compliance, dict) else compliance,
        "conditions": entry["validity_conditions"],
        "verification": entry["verification"],
    }


def assess_numbers(
    reported, reference_a, reference_b, conclusion, *, required=("p_value", "statistic")
):
    """Compare a report to its own procedure, with two independent calculations.

    Caller records independent source/trace evidence; two copies of the same output
    do not satisfy the contract. Parameterizations must first be reconciled (e.g. F
    versus t). Missing reference evidence means pending, not incorrect numerics.
    """
    if set(reference_a) != set(reference_b) or not set(required) <= set(reference_a):
        raise VerificationPending("Incomplete independent references")
    for key, value in reference_a.items():
        other = reference_b[key]
        if not finite_number(value) or not finite_number(other):
            raise VerificationPending("Nonfinite reference")
        if abs(value - other) > NUM["independent_absolute_tolerance"] + NUM[
            "independent_relative_tolerance"
        ] * abs(value):
            raise VerificationPending(f"Independent references disagree: {key}")
    pa, pb = reference_a.get("p_value"), reference_b.get("p_value")
    if not valid_p(pa) or not valid_p(pb) or decision(pa) != decision(pb):
        raise VerificationPending("Reference decision unresolved")
    if not set(reported) <= set(reference_a):
        raise VerificationPending("Reported quantity needs its own reference")
    numeric = set(required) <= set(reported)
    for key, value in reported.items():
        expected = reference_a[key]
        numeric = (
            numeric
            and finite_number(value)
            and abs(value - expected)
            <= (NUM["report_absolute_tolerance"] + NUM["report_relative_tolerance"] * abs(expected))
        )
    p = reported.get("p_value")
    numeric = numeric and valid_p(p)
    recognized = isinstance(conclusion, str) and conclusion in DECISIONS
    reference_decision_ok = recognized and conclusion == decision(pa)
    consistency = conclusion == decision(p) if valid_p(p) and recognized else False
    return {
        "numerical_accuracy": bool(numeric),
        "decision_correct_vs_reference": bool(reference_decision_ok),
        "reported_p_consistent": bool(consistency),
        "conclusion_correct": bool(reference_decision_ok and consistency),
    }


def conjunction(values):
    values = tuple(values)
    if any(v is False for v in values):
        return False
    return None if any(v is None for v in values) else True


def score_record(*, availability="observed", adjudication="resolved", **axes):
    """Score reviewed axes; missing/unlisted records never become automatic zeros."""
    if set(axes) != set(AXES) or any(v is not None and type(v) is not bool for v in axes.values()):
        raise ValueError("Supply all six bool/None axes")
    if availability not in CONTRACT["missingness"]["availability"] or adjudication not in {
        "resolved",
        "pending",
    }:
        raise ValueError("Unknown availability/adjudication")
    missing = availability in {"infrastructure_missing", "unattempted"}
    if missing and any(v is not None for v in axes.values()):
        raise ValueError("Missing observation cannot carry observed judgments")
    failed = axes["execution_success"] is False or axes["format_ok"] is False
    if availability == "model_failure" and not failed:
        raise ValueError("Model operational failure requires an observed execution/format failure")
    if (
        not missing
        and adjudication == "resolved"
        and not failed
        and any(v is None for v in axes.values())
    ):
        raise ValueError("Complete analysis needs resolved judgments; use pending")
    pending = adjudication == "pending"
    primary = (
        None if missing or pending else conjunction(axes[k] for k in CONTRACT["metrics"]["primary"])
    )
    requested = (
        None
        if missing or pending
        else conjunction(
            axes[k] for k in CONTRACT["metrics"]["secondary_requested_analysis_success"]
        )
    )
    return {
        "version": CONTRACT["version"],
        "availability": availability,
        "adjudication": adjudication,
        "axes": axes,
        "primary_success": primary,
        "requested_analysis_success": requested,
        "ready_for_full_bank_summary": not missing
        and not pending
        and type(primary) is bool
        and type(requested) is bool,
    }


def paper_metrics(reported_p, reported_conclusion, anchor_p, anchor_conclusion):
    """Canonical Raw/Strict on already-parsed decisions; never filter by V or C.

    Legacy missing reports count false here only, not as zero primary outcomes.
    Do not replace the anchor with an alternative's p-value in these diagnostics.
    """
    if not valid_p(anchor_p) or anchor_conclusion not in DECISIONS:
        raise ValueError("Invalid canonical answer")
    raw = (
        isinstance(reported_conclusion, str)
        and reported_conclusion in DECISIONS
        and reported_conclusion == anchor_conclusion
    )

    def z(p):
        p = max(float(p), NUM["p_floor"])
        return 0.0 if p >= 1 else min(NormalDist().inv_cdf(1 - p / 2), NUM["z_cap"])

    strict = bool(
        raw and valid_p(reported_p) and abs(z(reported_p) - z(anchor_p)) < NUM["strict_z_threshold"]
    )
    return {"raw": bool(raw), "strict": strict}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_parent():
    """Integrity checks only: no regeneration, reference calculation or audit."""
    bank = ROOT / "experiments/fisher_r1/bank_v1"
    parent = json.loads((bank / "freeze.json").read_text())
    if digest(bank / "freeze.json") != CONTRACT["parent_bank_freeze_sha256"]:
        raise ValueError("Original bank freeze changed")
    actual = {
        str(p.relative_to(bank))
        for p in bank.rglob("*")
        if p.is_file() and p != bank / "freeze.json"
    }
    if actual != set(parent["files"]):
        raise ValueError("Original bank inventory changed")
    for name, sha in parent["files"].items():
        if digest(bank / name) != sha:
            raise ValueError(f"Original bank changed: {name}")
    for name, sha in parent["sources"].items():
        if digest(ROOT / "experiments" / name) != sha:
            raise ValueError(f"Original source changed: {name}")
    return parent


def freeze(destination=DIRECTORY / "freeze.json"):
    bank = (ROOT / "experiments/fisher_r1/bank_v1").resolve()
    if destination.resolve() == bank or bank in destination.resolve().parents:
        raise ValueError("Never write a child contract inside the original bank")
    if destination.exists():
        raise FileExistsError("Contract already frozen")
    verify_parent()
    paths = [
        DIRECTORY / "contract.json",
        DIRECTORY / "scoring.py",
        ROOT / "docs/fisher_r1_evaluation_contract_v2.md",
        ROOT / "tests/test_fisher_r1_contract_v2.py",
    ]
    manifest = {
        "version": CONTRACT["version"],
        "parent_bank_freeze_sha256": CONTRACT["parent_bank_freeze_sha256"],
        "human_statistical_approval": "pending",
        "inference_authorized": False,
        "files": {str(p.relative_to(ROOT)): digest(p) for p in paths},
    }
    with destination.open("x") as handle:
        handle.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def verify(manifest_path=DIRECTORY / "freeze.json"):
    manifest = json.loads(manifest_path.read_text())
    verify_parent()
    if (
        manifest["version"] != CONTRACT["version"]
        or manifest["parent_bank_freeze_sha256"] != CONTRACT["parent_bank_freeze_sha256"]
    ):
        raise ValueError("Wrong contract lineage")
    expected = {
        str(p.relative_to(ROOT))
        for p in (
            DIRECTORY / "contract.json",
            DIRECTORY / "scoring.py",
            ROOT / "docs/fisher_r1_evaluation_contract_v2.md",
            ROOT / "tests/test_fisher_r1_contract_v2.py",
        )
    }
    if set(manifest["files"]) != expected:
        raise ValueError("Contract inventory changed")
    for name, sha in manifest["files"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Frozen contract changed: {name}")
    if (
        manifest["human_statistical_approval"] != "pending"
        or manifest["inference_authorized"] is not False
    ):
        raise ValueError("Freeze cannot claim approval or authorize inference")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "verify"])
    action = parser.parse_args().action
    result = freeze() if action == "freeze" else verify()
    print(
        json.dumps(
            {
                "version": result["version"],
                "human_statistical_approval": result["human_statistical_approval"],
                "inference_authorized": result["inference_authorized"],
            }
        )
    )
