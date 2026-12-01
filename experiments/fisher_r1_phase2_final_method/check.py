"""One final, fixed 128-pair Welch–Satterthwaite qualification, no bank/model work."""

import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy import special

from experiments.fisher_r1_phase2_qualification.check import (
    SIZES,
    WEIGHTS,
    draw,
    mc_summary,
    probabilities,
)

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "fisher_r1_phase2_qualification"


def interval(counts, confidence=0.95):
    """Fixed-weight stratified paired means, unbiased variances, effective df.

    The total-variance-zero case is non-estimable and returns [-1,1].
    No correction/floor, optimizer, alternative method or fitted coefficient.
    """
    counts = np.asarray(counts, dtype=float)
    if counts.shape[-2:] != (6, 4) or not np.all(np.isfinite(counts)):
        raise ValueError("Expected six finite paired tables")
    if np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("Expected nonnegative integer counts")
    if not np.all(counts.sum(axis=-1) == SIZES):
        raise ValueError("Fixed allocation is 32/16/16/32/16/16")
    if confidence not in (0.95, 0.975):
        raise ValueError("Only the prespecified confidence levels")
    minus, plus = counts[..., 1], counts[..., 2]
    means = (plus - minus) / SIZES
    sample_var = np.maximum(0, (plus + minus - SIZES * means**2) / (SIZES - 1))
    components = WEIGHTS**2 * sample_var / SIZES
    variance = components.sum(axis=-1)
    denominator = np.sum(components**2 / (SIZES - 1), axis=-1)
    estimable = variance > 0
    df = np.divide(variance**2, denominator, out=np.zeros_like(variance), where=estimable)
    critical = np.zeros_like(df)
    critical[estimable] = special.stdtrit(df[estimable], (1 + confidence) / 2)
    estimate = np.sum(WEIGHTS * means, axis=-1)
    half = critical * np.sqrt(variance)
    low = np.where(estimable, np.maximum(-1, estimate - half), -1)
    high = np.where(estimable, np.minimum(1, estimate + half), 1)
    return {
        "estimate": estimate,
        "variance": variance,
        "df": df,
        "low": low,
        "high": high,
        "estimable": estimable,
    }


def verify_r():
    profiles = {}
    for row in csv.DictReader((PREVIOUS / "paired-tables.csv").open()):
        profiles.setdefault(row["fixture"], []).append(
            [int(row[k]) for k in ["n00", "n01", "n10", "n11"]]
        )
    records = []
    for row in csv.DictReader((HERE / "r-intervals.tsv").open(), delimiter="\t"):
        result = interval(profiles[row["fixture"]], float(row["confidence"]))
        assert bool(result["estimable"]) == (row["estimable"] == "TRUE")
        for name in ["estimate", "variance", "low", "high"]:
            assert np.isclose(result[name], float(row[name]), atol=1e-10, rtol=1e-10), (
                row["fixture"],
                name,
            )
        if result["estimable"]:
            assert np.isclose(result["df"], float(row["df"]), atol=1e-10, rtol=1e-10)
        records.append(
            {
                "fixture": row["fixture"],
                "confidence": float(row["confidence"]),
                **{
                    k: bool(v)
                    if k == "estimable"
                    else float(v)
                    if k != "df" or result["estimable"]
                    else None
                    for k, v in result.items()
                },
            }
        )
    assert len(records) == 16
    return records


def main():
    plan = json.loads((PREVIOUS / "plan.json").read_text())
    comparisons = verify_r()
    rng = np.random.Generator(np.random.PCG64(plan["seed"]))
    reps = plan["replicates_per_scenario"]
    scenarios = []
    for spec in plan["scenarios"]:
        probs = probabilities(spec["delta"], spec["q"], spec.get("concordant_success_share", 0.5))
        truth = float(WEIGHTS @ (probs[:, 2] - probs[:, 1]))
        counts = draw(rng, reps, probs)
        record = {"name": spec["name"], "true_delta": truth}
        for level in [0.95, 0.975]:
            result = interval(counts, level)
            record[str(level)] = {
                "coverage": mc_summary(
                    (result["low"] <= truth + 1e-14) & (result["high"] >= truth - 1e-14)
                ),
                "negative_claim": mc_summary(result["high"] < 0),
                "non_estimable": mc_summary(~result["estimable"]),
                "mean_width": float(np.mean(result["high"] - result["low"])),
            }
        scenarios.append(record)
    joint = []
    for spec in plan["joint_scenarios"]:
        pr, pd = (
            probabilities(spec["R_delta"], spec["R_q"]),
            probabilities(spec["D_delta"], spec["D_q"]),
        )
        if spec.get("coupling") == "shared_uniform":
            cr, cd = [], []
            for h, n in enumerate(SIZES):
                u = rng.random((reps, int(n)))
                cr.append(
                    np.stack(
                        [(np.searchsorted(pr[h].cumsum(), u) == k).sum(axis=1) for k in range(4)],
                        axis=1,
                    )
                )
                cd.append(
                    np.stack(
                        [(np.searchsorted(pd[h].cumsum(), u) == k).sum(axis=1) for k in range(4)],
                        axis=1,
                    )
                )
            r_counts, d_counts = np.stack(cr, axis=1), np.stack(cd, axis=1)
        else:
            r_counts, d_counts = draw(rng, reps, pr), draw(rng, reps, pd)
        rhigh = interval(r_counts, 0.975)["high"]
        dlow = interval(d_counts, 0.975)["low"]
        joint.append(
            {
                "name": spec["name"],
                "evidence_sign": mc_summary(rhigh < 0),
                "decision_sign": mc_summary(dlow > 0),
                "tradeoff": mc_summary((rhigh < 0) & (dlow > 0)),
            }
        )
    failures = []
    for row in scenarios:
        for level, threshold in [(0.95, 0.94), (0.975, 0.965)]:
            if row[str(level)]["coverage"]["MC_95_Wilson"][0] < threshold:
                failures.append({"gate": "coverage", "scenario": row["name"], "confidence": level})
        if (
            row["name"] in ["deficit_q02", "deficit_q05", "deficit_q065"]
            and row["0.95"]["negative_claim"]["MC_95_Wilson"][0] < 0.8
        ):
            failures.append({"gate": "power", "scenario": row["name"]})
    sources = [
        HERE / "plan.md",
        HERE / "check.py",
        HERE / "reference.R",
        HERE / "run_r.mjs",
        HERE / "r-intervals.tsv",
        HERE / "r-runtime.json",
        PREVIOUS / "plan.json",
        PREVIOUS / "paired-tables.csv",
        PREVIOUS / "check.py",
    ]
    result = {
        "method": "Fixed stratified paired-difference Welch-Satterthwaite t interval",
        "pre_calculation_plan_commit": "6e0e39d",
        "seed": plan["seed"],
        "replicates_per_scenario": reps,
        "stratum_sizes": SIZES.tolist(),
        "primary_planning_deficit": -0.2,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "independent_R_comparisons": comparisons,
        "scenarios": scenarios,
        "joint_diagnostics": joint,
        "gates": {
            "coverage": not any(x["gate"] == "coverage" for x in failures),
            "power": not any(x["gate"] == "power" for x in failures),
            "overall": "NO-GO" if failures else "GO",
            "failures": failures,
        },
        "scope": "Final bounded CPU method qualification; no final-bank, model or resource work",
        "sources_sha256": {
            str(p.relative_to(HERE.parent.parent.parent)): hashlib.sha256(
                p.read_bytes()
            ).hexdigest()
            for p in sources
        },
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "gates": result["gates"],
                "summary": [
                    {
                        "name": x["name"],
                        "coverage95": x["0.95"]["coverage"],
                        "coverage975": x["0.975"]["coverage"],
                        "power95": x["0.95"]["negative_claim"],
                    }
                    for x in scenarios
                ],
                "joint": joint,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
