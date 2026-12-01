"""Prospective pure evaluation criteria; no response execution or judgment approval."""

import json
import math
import re

from scipy import special

from experiments.fisher_r1_phase2_qualification.report_checks import (
    completion_bounds,
    conjunction,
    invalid_constant,
    unique_object,
)

NUMERIC = ("estimate", "se", "statistic", "df", "p_value")
FIELDS = {"procedure", "contrast", *NUMERIC}
ENUMS = {"independent": ("pooled_t", "arm1-arm0"), "paired": ("paired_t", "after-before")}
ALLOWED_CALLS = {
    "independent": 't.test(data$value[data$arm==1],data$value[data$arm==0],var.equal=TRUE,alternative="two.sided",mu=0)',
    "paired": 't.test(data$after,data$before,paired=TRUE,alternative="two.sided",mu=0)',
}


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def parse_report(text, design):
    wrappers = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    result = {
        "decision": None,
        "fields": None,
        "numeric_fields_valid": False,
        "F": False,
        "extras_present": True,
    }
    if len(wrappers) != 1 or text.count("<answer>") != 1 or text.count("</answer>") != 1:
        return result
    body = wrappers[0]
    declarations = [s for s in body.splitlines() if s.startswith("DECISION:")]
    if len(declarations) == 1:
        match = re.fullmatch(r"DECISION: (reject|fail_to_reject)", declarations[0])
        if match:
            result["decision"] = match.group(1)
    evidence = "\n".join(s for s in body.splitlines() if not s.startswith("DECISION:")).strip()
    try:
        fields = json.loads(
            evidence, object_pairs_hook=unique_object, parse_constant=invalid_constant
        )
    except (ValueError, TypeError):
        return result
    if not isinstance(fields, dict):
        return result
    result["fields"] = fields
    numeric = all(_finite_number(fields.get(k)) for k in NUMERIC)
    numeric = numeric and fields["se"] > 0 and fields["df"] > 0 and 0 <= fields["p_value"] <= 1
    result["numeric_fields_valid"] = bool(numeric)
    procedure, contrast = ENUMS[design]
    result["F"] = bool(
        set(fields) == FIELDS
        and numeric
        and result["decision"] is not None
        and fields.get("procedure") == procedure
        and fields.get("contrast") == contrast
        and body.rstrip().endswith(declarations[0])
    )
    outside = re.sub(r"<answer>.*?</answer>", "", text, flags=re.S).strip()
    # Empty native reasoning tags contain no extra claims; nonempty reasoning is reviewable.
    outside = re.sub(r"<think>\s*</think>", "", outside).strip()
    result["extras_present"] = bool(outside or set(fields) - FIELDS)
    return result


def numbers_match(fields, key):
    if not all(_finite_number(fields.get(k)) for k in NUMERIC):
        return False
    if fields["se"] <= 0 or fields["df"] <= 0 or not 0 <= fields["p_value"] <= 1:
        return False
    if fields["p_value"] == 0 and not key.get("underflow_verified", False):
        return False
    return fields["df"] == key["df"] and all(
        abs(fields[k] - key[k]) <= 1e-6 + 1e-3 * abs(key[k]) for k in NUMERIC if k != "df"
    )


def route_trace(observation, task):
    """A proposal only. Trusted host provenance must be supplied by a later runtime.

    Printed/model-supplied JSON is never a trusted host observation. No R parser
    or interpreter is implemented; anything beyond these literal calls is review.
    """
    clear = (
        observation.get("origin") == "trusted_host_record"
        and observation.get("csv_sha256") == task["csv_sha256"]
        and observation.get("data_unchanged") is True
        and observation.get("completed") is True
        and observation.get("call") == ALLOWED_CALLS[task["design"]]
        and observation.get("prior_mutation_or_error") is False
    )
    return {
        "route": "candidate_clear" if clear else "investigator_review",
        "approved_axes": None,
        "reason": "Literal supported call and host lineage"
        if clear
        else "Nontrivial or unavailable code/data/provenance evidence",
    }


def evaluate(
    text, task, canonical_key, judgments, *, execution=None, own_key=None, availability="observed"
):
    """Evaluate approved/unknown axes, never create substantive reviewer approval.

    execution/own_key are technical review inputs from protected artifacts, not
    model-visible self-attestations. Correct numbers alone do not supply E/N.
    All keys and bank files must be verified against the freeze before use.
    """
    if availability not in ("observed", "infrastructure_missing", "unattempted"):
        raise ValueError("Availability classification required")
    for k in ("T", "C", "E", "X"):
        if judgments.get(k) is not None and type(judgments[k]) is not bool:
            raise ValueError("Judgments must be bool or unknown")
    if availability != "observed":
        return {
            k: None
            for k in ("D", "T", "C", "E", "N_numeric", "K", "F", "X", "R", "R_full", "Strict")
        }
    parsed = parse_report(text, task["design"])
    fields = parsed["fields"]
    D = parsed["decision"] == canonical_key["decision"]
    verified_key = own_key is not None and own_key.get("independently_verified") is True
    context = (
        verified_key
        and execution is not None
        and execution.get("origin") == "trusted_host_record"
        and execution.get("csv_sha256") == task["csv_sha256"]
        and own_key.get("csv_sha256") == task["csv_sha256"]
        and own_key.get("procedure") == execution.get("procedure")
        and own_key.get("contrast") == execution.get("reported_contrast")
        and (not own_key.get("requested_procedure_key", False) or judgments.get("C") is True)
    )
    provenance = context and execution.get("completed") is True and judgments.get("E") is True
    if not parsed["numeric_fields_valid"]:
        N = False
    elif judgments.get("E") is False:
        N = False  # Known no usable execution cannot support claimed executed evidence.
    elif provenance:
        output = execution.get("numbers", {})
        N = (
            fields.get("contrast") == own_key.get("contrast")
            and numbers_match(fields, own_key)
            and numbers_match(output, own_key)
            and numbers_match(
                fields, {**output, "underflow_verified": own_key.get("underflow_verified", False)}
            )
        )
    else:
        N = None
    valid_p = (
        isinstance(fields, dict)
        and _finite_number(fields.get("p_value"))
        and 0 <= fields["p_value"] <= 1
    )
    if parsed["decision"] is None or not valid_p:
        K = False
    elif not context:
        K = None
    else:
        reported = "reject" if fields["p_value"] < 0.05 else "fail_to_reject"
        K = parsed["decision"] == reported == own_key["decision"]
    X = judgments.get("X") if parsed["extras_present"] else True
    axes = {
        "D": D,
        "T": judgments.get("T"),
        "C": judgments.get("C"),
        "E": judgments.get("E"),
        "N_numeric": N,
        "K": K,
        "F": parsed["F"],
        "X": X,
    }
    axes["R"] = conjunction(*(axes[k] for k in ("T", "C", "E", "N_numeric")))
    axes["R_full"] = conjunction(*(axes[k] for k in ("R", "K", "F", "X")))

    def z(p):
        return min(float(special.ndtri(1 - max(p, 2.2e-16) / 2)), 10.0) if p < 1 else 0.0

    axes["Strict"] = bool(
        D and valid_p and abs(z(fields["p_value"]) - z(canonical_key["p_value"])) < 0.5
    )
    return axes


__all__ = [
    "evaluate",
    "parse_report",
    "numbers_match",
    "route_trace",
    "completion_bounds",
    "conjunction",
]
