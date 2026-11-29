"""Pure analysis of future human-adjudicated outcomes, never model execution.

Stratified cluster bootstrap is needed: the repository's generic 1D bootstrap
would resample correlated paraphrases independently or resample the fixed motifs.
"""

from __future__ import annotations

import math

import numpy as np

from experiments.fisher_r1_dataset import BOOTSTRAP_SEED, MOTIFS, VARIANTS


def adjudicated_success(*, execution_ok, method_valid, numeric_ok, conclusion_ok, format_ok):
    """Unknown judgments remain unknown unless an observed error ensures failure.

    Inputs are expert judgments, not automatically inferred from names or p-values.
    Separate error-axis labels are retained by the adjudication sheet, not collapsed
    into an unsupported causal failure taxonomy here.
    """
    axes = (execution_ok, method_valid, numeric_ok, conclusion_ok, format_ok)
    if any(x is not None and type(x) is not bool for x in axes):
        raise ValueError("Judgments must be bool or None")
    if any(x is False for x in axes):
        return False
    return None if any(x is None for x in axes) else True


def numeric_judgment(p_value, recomputed_p, conclusion):
    """Numerical report and conclusion are separate judgments for a valid analysis."""
    if not math.isfinite(recomputed_p) or not 0 <= recomputed_p <= 1:
        raise ValueError("Invalid reference")
    numerical = (
        isinstance(p_value, (int, float))
        and not isinstance(p_value, bool)
        and math.isfinite(p_value)
        and 0 <= p_value <= 1
        and abs(p_value - recomputed_p) <= 1e-6 + 1e-3 * abs(recomputed_p)
    )
    decision = "reject" if recomputed_p < 0.05 else "fail_to_reject"
    valid_report = (
        isinstance(p_value, (int, float))
        and not isinstance(p_value, bool)
        and math.isfinite(p_value)
        and 0 <= p_value <= 1
    )
    consistent = valid_report and conclusion == ("reject" if p_value < 0.05 else "fail_to_reject")
    return {
        "numeric_ok": bool(numerical),
        "reference_decision_ok": conclusion == decision,
        "reported_decision_consistent": bool(consistent),
        "conclusion_ok": bool(consistent and conclusion == decision),
    }


def summarize(tasks, outcomes, *, resamples=10_000):
    """Outcomes are {Fisher: {task_id: bool/None}, Qwen: {...}} after review.

    No inference on incomplete banks; rejected/unknown judgments are never quietly
    dropped. One model response is expected per task, not one per paraphrase group.
    """
    expected = {t["task_id"] for t in tasks}
    if len(tasks) != 96 or len(expected) != 96:
        raise ValueError("Expected frozen 96-task bank")
    if set(outcomes) != {"Fisher", "Qwen"}:
        raise ValueError("Expected both models")
    for model in outcomes.values():
        if set(model) != expected or any(type(v) is not bool for v in model.values()):
            return {
                "status": "incomplete_or_unadjudicated",
                "interpretation": "No full-bank conclusion",
            }
    cube = np.full((4, 8, 3), np.nan)
    for task in tasks:
        index = (MOTIFS.index(task["motif"]), task["instance"], VARIANTS.index(task["variant"]))
        if np.isfinite(cube[index]):
            raise ValueError("Duplicate design cell")
        cube[index] = int(outcomes["Fisher"][task["task_id"]]) - int(
            outcomes["Qwen"][task["task_id"]]
        )
    if not np.isfinite(cube).all():
        raise ValueError("Missing design cell")
    a, b, c = np.moveaxis(cube, -1, 0)
    shifted = (b + c) / 2
    values = np.stack([a, shifted, a - shifted, b - a, c - b], axis=-1)
    random = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    # Each replicate resamples all five contrasts with the same instance indices.
    indices = random.integers(0, 8, size=(resamples, 4, 8))
    bootstrap = values[np.arange(4)[None, :, None], indices].mean(axis=(1, 2))
    point = values.mean(axis=(0, 1))
    intervals = np.quantile(bootstrap, [0.025, 0.975], axis=0)
    names = (
        "familiar_advantage",
        "shifted_advantage",
        "attenuation",
        "original_B_minus_A",
        "C_minus_B",
    )
    result = {
        name: {
            "estimate": float(point[i]),
            "ci95": intervals[:, i].tolist(),
            "motif_estimates": dict(
                zip(MOTIFS, values[:, :, i].mean(axis=1).tolist(), strict=True)
            ),
        }
        for i, name in enumerate(names)
    }
    result["status"] = "complete_adjudicated_bank"
    if intervals[0, 2] > 0 and intervals[0, 0] > 0:
        interpretation = "Evidence of attenuation of a positive familiar advantage on this bank"
    elif intervals[1, 2] < 0:
        interpretation = "Evidence against positive attenuation on this bank"
    else:
        interpretation = "Inconclusive about attenuation of a positive familiar advantage"
    result["interpretation"] = interpretation + "; no universal specialization or isolated RL claim"
    return result
