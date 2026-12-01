"""Pure paired analysis on future locked outcomes; missingness fails closed."""

import numpy as np

from experiments.fisher_r1_phase2_final_method.check import interval
from experiments.fisher_r1_phase2_qualification.report_checks import completion_bounds

ENDPOINTS = ("R", "D", "T", "C", "E", "N_numeric", "K", "F", "X", "R_full", "Strict")


def analyze(index, records):
    if len(index) != 128 or len({t["task_id"] for t in index}) != 128:
        raise ValueError("All 128 fixed task coordinates required")
    if [sum(t["stratum"] == h for t in index) for h in range(6)] != [32, 16, 16, 32, 16, 16]:
        raise ValueError("Fixed stratum allocation")
    expected = {(t["task_id"], m) for t in index for m in ("fisher", "qwen")}
    outcomes = {}
    for row in records:
        key = (row["task_id"], row["model"])
        if key not in expected or key in outcomes:
            raise ValueError("Unexpected/duplicate outcome coordinate")
        if any(row.get(k) is not None and type(row[k]) is not bool for k in ENDPOINTS):
            raise ValueError("Binary or unknown outcomes required")
        outcomes[key] = row
    result = {}
    for endpoint in ENDPOINTS:
        pairs = [
            (
                outcomes.get((t["task_id"], "fisher"), {}).get(endpoint),
                outcomes.get((t["task_id"], "qwen"), {}).get(endpoint),
            )
            for t in index
        ]
        bounds = completion_bounds(pairs)
        known = all(f is not None and q is not None for f, q in pairs)
        entry = {
            "planned_pairs": 128,
            "logical_bounds": list(bounds),
            "confidence": None,
            "known_pairs": sum(f is not None and q is not None for f, q in pairs),
        }
        if known:
            counts = np.zeros((6, 4), dtype=int)
            for task, (f, q) in zip(index, pairs, strict=True):
                counts[task["stratum"], 2 * int(f) + int(q)] += 1
            entry["paired_tables"] = counts.tolist()
            entry["confidence"] = {}
            for level in (0.95, 0.975):
                values = interval(counts, level)
                entry["confidence"][str(level)] = {
                    "estimate": float(values["estimate"]),
                    "low": float(values["low"]),
                    "high": float(values["high"]),
                    "estimable": bool(values["estimable"]),
                }
        else:
            entry["withheld_reason"] = (
                "Unknown outcomes: no verified all-completions confidence optimizer"
            )
        result[endpoint] = entry
    r, d = result["R"]["confidence"], result["D"]["confidence"]
    result["joint_tradeoff"] = (
        None
        if r is None or d is None
        else bool(
            r["0.975"]["estimable"]
            and d["0.975"]["estimable"]
            and r["0.975"]["high"] < 0
            and d["0.975"]["low"] > 0
        )
    )
    return result
