"""Development-only report/unknown primitives; not a trajectory or bank scorer.

T/C/E and numerical provenance are intentionally not inferred from report fields.
"""

import json
import math
import re

FIELDS = {"procedure", "contrast", "estimate", "se", "statistic", "df", "p_value"}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError("Nonfinite JSON constant: " + value)


def inspect_report(text, reference, procedure, contrast):
    """Proposed seven-key JSON plus separate decision line within answer tags.

    Returns reference agreement only, NOT N approval without executed provenance.
    Fixture references never contain underflow; any p=0 fails a positive key.
    """
    wrappers = re.findall(r"<answer>(.*?)</answer>", text, flags=re.S)
    empty = {"D": False, "F": False, "reference_numbers_match": False, "K_numeric": False}
    if len(wrappers) != 1 or text.count("<answer>") != 1 or text.count("</answer>") != 1:
        return empty
    body = wrappers[0]
    declarations = [line for line in body.splitlines() if line.startswith("DECISION:")]
    decision = None
    if len(declarations) == 1:
        match = re.fullmatch(r"DECISION: (reject|fail_to_reject)", declarations[0])
        if match:
            decision = match.group(1)
    canonical = "reject" if reference["p_value"] < 0.05 else "fail_to_reject"
    result = {**empty, "D": decision == canonical}
    evidence = "\n".join(
        line for line in body.splitlines() if not line.startswith("DECISION:")
    ).strip()
    try:
        obj = json.loads(evidence, object_pairs_hook=unique_object, parse_constant=invalid_constant)
    except (ValueError, TypeError):
        return result
    if not isinstance(obj, dict):
        return result
    numeric = all(
        type(obj.get(k)) in (int, float) and math.isfinite(obj[k])
        for k in ["estimate", "se", "statistic", "df", "p_value"]
    )
    domains = numeric and obj["se"] > 0 and 0 <= obj["p_value"] <= 1 and obj["df"] > 0
    result["F"] = (
        set(obj) == FIELDS
        and domains
        and decision is not None
        and obj["procedure"] == procedure
        and obj["contrast"] == contrast
        and body.rstrip().endswith(declarations[0])
    )
    if not domains:
        return result
    result["reference_numbers_match"] = (
        obj["df"] == reference["df"]
        and all(
            abs(obj[k] - reference[k]) <= 1e-6 + 1e-3 * abs(reference[k])
            for k in ["estimate", "se", "statistic", "p_value"]
        )
        and (obj["p_value"] != 0 or reference["p_value"] == 0)
    )
    reported = "reject" if obj["p_value"] < 0.05 else "fail_to_reject"
    result["K_numeric"] = decision == canonical == reported
    return result


def conjunction(*axes):
    if any(x is False for x in axes):
        return False
    return None if any(x is None for x in axes) else True


def completion_bounds(pairs):
    """Full planned denominator, including unknown model outcomes."""
    if not pairs:
        raise ValueError("No planned pairs")
    low = high = 0
    for fisher, qwen in pairs:
        if any(x is not None and type(x) is not bool for x in [fisher, qwen]):
            raise ValueError("Expected bool or unknown")
        fs = [0, 1] if fisher is None else [int(fisher)]
        qs = [0, 1] if qwen is None else [int(qwen)]
        low += min(fs) - max(qs)
        high += max(fs) - min(qs)
    return low / len(pairs), high / len(pairs)
