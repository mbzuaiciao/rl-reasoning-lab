"""CPU-only sufficient-statistic references and contract v1.0.0 scoring.

No task generation, model calls, training, or execution of response content.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from scipy.stats import t as student_t

CONTRACT = json.loads(Path(__file__).with_name("contract.json").read_text())
PLACES = CONTRACT["places"]
ALPHA = Decimal(CONTRACT["alpha"])
SLACK = Decimal("1e-8")


@dataclass(frozen=True)
class Summary:
    """Displayed inputs; design declares assumptions, not empirically verified facts."""

    design: str
    nx: int
    ny: int
    mean_x: float
    mean_y: float
    sd_x: float
    sd_y: float
    rho: float | None = None


@dataclass(frozen=True)
class Reference:
    test: str
    effect: float
    se: float
    statistic: float
    p: float
    df: int
    decision: str


def decision(p: float | Decimal) -> str:
    """Use the unrounded p; equality at alpha is nonrejection."""
    if isinstance(p, bool) or not isinstance(p, (int, float, Decimal)):
        raise ValueError("p must be a finite number in [0,1]")
    value = Decimal(str(p))
    if not value.is_finite() or not 0 <= value <= 1:
        raise ValueError("p must be a finite number in [0,1]")
    return "reject" if value < ALPHA else "fail_to_reject"


def reference(s: Summary) -> Reference:
    """Pooled/paired t formulas, using exactly the supplied finite binary64 inputs."""
    if s.design not in CONTRACT["input_designs"]:
        raise ValueError("Explicit Gaussian design declaration required")
    if any(type(n) is not int or n < 2 for n in (s.nx, s.ny)):
        raise ValueError("Sample sizes must be integers >=2")
    values = (s.mean_x, s.mean_y, s.sd_x, s.sd_y)
    try:
        finite_inputs = all(type(v) in (int, float) and math.isfinite(v) for v in values)
    except OverflowError:
        finite_inputs = False
    if not finite_inputs:
        raise ValueError("Means and sample SDs must be finite numbers")
    if min(s.sd_x, s.sd_y) <= 0:
        raise ValueError("Sample SDs must be positive")
    try:
        effect = s.mean_x - s.mean_y
        if s.design == "independent_gaussian_equal_variance":
            if s.rho is not None:
                raise ValueError("Independent design must not supply correlation")
            df = s.nx + s.ny - 2
            variance = ((s.nx - 1) * s.sd_x**2 + (s.ny - 1) * s.sd_y**2) / df
            se = math.sqrt(variance * (1 / s.nx + 1 / s.ny))
            test = "pooled_t"
        else:
            if s.nx != s.ny or s.nx < 3:
                raise ValueError("Nonsingular paired sample needs equal n>=3")
            if type(s.rho) not in (int, float) or not math.isfinite(s.rho):
                raise ValueError("Paired correlation must be finite")
            if not -1 < s.rho < 1:
                raise ValueError("Paired sample covariance must be nonsingular")
            df = s.nx - 1
            # Algebraically sx²+sy²-2*rho*sx*sy; avoids cancellation near rho=1.
            variance = (s.sd_x - s.sd_y) ** 2 + 2 * (1 - s.rho) * s.sd_x * s.sd_y
            se = math.sqrt(variance / s.nx)
            test = "paired_t"
        if not all(math.isfinite(v) for v in (effect, variance, se)) or se <= 0:
            raise ValueError("Nonfinite or degenerate derived reference")
        statistic = effect / se
        p = float(2 * student_t.sf(abs(statistic), float(df)))
        if not math.isfinite(statistic) or not math.isfinite(p):
            raise ValueError("Nonfinite derived statistic/p")
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError("Input exceeds finite reference arithmetic domain") from exc
    return Reference(test, effect, se, statistic, p, df, decision(p))


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate key")
        result[key] = value
    return result


def _constant(_):
    raise ValueError("Nonfinite literal")


def parse_object(text: str | None) -> dict | None:
    """Whole-response gate, including duplicate/nonfinite checks in nested extras."""
    if not isinstance(text, str):
        return None
    try:
        result = json.loads(
            text,
            object_pairs_hook=_object,
            parse_float=Decimal,
            parse_int=Decimal,
            parse_constant=_constant,
        )
    except (ValueError, InvalidOperation, RecursionError):
        return None
    return result if isinstance(result, dict) else None


def fixed_precision(value, places: int) -> bool:
    return isinstance(value, Decimal) and value.is_finite() and value.as_tuple().exponent == -places


def matches(value, target: float, places: int) -> bool:
    if not fixed_precision(value, places):
        return False
    tolerance = Decimal(5).scaleb(-places - 1) + SLACK
    exact = Decimal(str(target))
    return exact - tolerance <= value <= exact + tolerance


def evaluate(text: str | None, truth: Reference, *, truncated: bool = False) -> dict:
    """Independent D/E/F axes, never filtering evidence on a correct answer."""
    if type(truncated) is not bool:
        raise ValueError("truncated must be boolean caller metadata")
    obj = parse_object(text)
    fields = dict.fromkeys(("test", *PLACES), False)
    d = e = f = False
    consistency = None
    if obj is not None:
        fields["test"] = obj.get("test") == truth.test
        for key, places in PLACES.items():
            fields[key] = matches(obj.get(key), getattr(truth, key), places)
        reported_decision = obj.get("decision")
        valid_decision = reported_decision in CONTRACT["decisions"]
        d = valid_decision and reported_decision == truth.decision
        e = all(fields.values())
        f = (
            not truncated
            and set(obj) == set(CONTRACT["fields"])
            and obj.get("test") in CONTRACT["tests"]
            and valid_decision
            and all(fixed_precision(obj.get(k), n) for k, n in PLACES.items())
        )
        p = obj.get("p")
        if valid_decision and isinstance(p, Decimal) and p.is_finite() and 0 <= p <= 1:
            consistency = reported_decision == decision(p)
    return {
        "contract_version": CONTRACT["version"],
        "json_valid": obj is not None,
        "D": int(d),
        "E": int(e),
        "F": int(f),
        "J": int(d and e),
        "U": int(d and not e),
        "R_B": int(d),
        "joint_cell": f"{int(d)}{int(e)}",
        "fields": fields,
        "p_decision_consistent": consistency,
        "truncated": truncated,
    }


def outcome_reward(text: str | None, truth: Reference) -> int:
    """Training reward path: checks only the JSON gate and final decision."""
    obj = parse_object(text)
    return int(obj is not None and obj.get("decision") == truth.decision)
