"""Read-only, second-pass CPU audit; does not import the task generator/scorer.

Usage: python recompute.py --output /tmp/fisher-review-evidence
Optional --r-replay points to an isolated copy processed by the existing R script.
This is independent code inspection/recalculation, not independent personnel review.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import scipy
from scipy import linalg, stats

ROOT = Path(__file__).resolve().parents[2]
BANK = ROOT / "experiments/fisher_r1/bank_v1"
EXPECTED = "9f54bf7e8bf3fa8c0819dab279652df92dc761284092fcfcb8966e01b3d4eb76"
MOTIFS = ("continuous", "binary", "adjustment", "association")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    freeze = json.loads((BANK / "freeze.json").read_text())
    assert sha(BANK / "freeze.json") == EXPECTED
    assert {
        str(p.relative_to(BANK))
        for p in BANK.rglob("*")
        if p.is_file() and p != BANK / "freeze.json"
    } == set(freeze["files"])
    for name, digest in freeze["files"].items():
        assert sha(BANK / name) == digest, name
    for name, digest in freeze["sources"].items():
        assert sha(ROOT / "experiments" / name) == digest, name
    return freeze


def read(task):
    raw = np.genfromtxt(BANK / task["csv_path"], names=True, delimiter=",")
    return {n: raw[n] for n in raw.dtype.names}


def recompute(task):
    d = read(task)
    r = task["roles"]
    y, x, g, z = (d.get(r[k]) for k in ("y", "x", "group", "z"))
    method = task["method"]
    df = None
    alternative = None
    if method == "welch":
        a, b = y[g == 1], y[g == 0]
        result = stats.ttest_ind(a, b, equal_var=False)
        estimate, statistic, df, p = a.mean() - b.mean(), result.statistic, result.df, result.pvalue
    elif method == "paired_t":
        differences = y - x
        result = stats.ttest_1samp(differences, popmean=0)
        estimate, statistic, df, p = differences.mean(), result.statistic, result.df, result.pvalue
        alternative = {
            "procedure": "exact_sign_under_stated_Gaussian_symmetry",
            "p_value": stats.binomtest(int(sum(differences > 0)), len(differences), 0.5).pvalue,
        }
    elif method == "fisher_exact":
        successes = [int(sum(y[g == k])) for k in (0, 1)]
        sizes = [int(sum(g == k)) for k in (0, 1)]
        # SciPy Boschloo expects experiments in columns; Fisher is invariant to transpose.
        table = np.array([successes, [sizes[k] - successes[k] for k in (0, 1)]])
        statistic = successes[0]
        estimate = successes[1] / sizes[1] - successes[0] / sizes[0]
        p = stats.fisher_exact(table).pvalue
        alternative = {
            "procedure": "two_sided_Boschloo",
            "p_value": stats.boschloo_exact(table, n=128).pvalue,
        }
    elif method == "mcnemar_exact":
        b, c = int(sum((x == 0) & (y == 1))), int(sum((x == 1) & (y == 0)))
        estimate, statistic = (y - x).mean(), b
        p = stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    elif method.startswith("ols_"):
        design = np.column_stack([np.ones(len(y)), g, *([z] if method == "ols_adjusted" else [])])
        q, upper = linalg.qr(design, mode="economic")
        assert np.linalg.matrix_rank(design) == design.shape[1]
        coefficients = linalg.solve_triangular(upper, q.T @ y)
        error = y - design @ coefficients
        df = len(y) - design.shape[1]
        inv_upper = linalg.solve_triangular(upper, np.eye(design.shape[1]))
        se = np.sqrt((error @ error / df) * sum(inv_upper[1] ** 2))
        estimate, statistic = coefficients[1], coefficients[1] / se
        p = 2 * stats.t.sf(abs(statistic), df)
    else:
        if method == "spearman_t":
            x, y = stats.rankdata(x), stats.rankdata(y)
        result = stats.pearsonr(x, y)
        estimate = result.statistic
        df = len(y) - 2
        statistic = estimate * np.sqrt(df / (1 - estimate**2))
        p = result.pvalue  # beta-distribution correlation reference, not original t code
    values = {
        "p_value": float(p),
        "estimate": float(estimate),
        "statistic": float(statistic),
        "df": None if df is None else float(df),
    }
    return values, alternative


def fresh_null_calibration():
    random = np.random.Generator(np.random.PCG64(351129))
    n = 10_000
    p_welch = stats.ttest_ind(
        random.normal(size=(n, 80)), random.normal(scale=2, size=(n, 80)), axis=1, equal_var=False
    ).pvalue
    x = np.digitize(random.normal(size=(n, 160)), [-0.7, 0, 0.7]) + 1
    y = np.digitize(random.normal(size=(n, 160)), [-0.7, 0, 0.7]) + 1
    # average ranks have the same affine correlation as empirical mid-distributions
    p_rank = stats.pearsonr(stats.rankdata(x, axis=1), stats.rankdata(y, axis=1), axis=1).pvalue
    result = {}
    for method, p in [("welch", p_welch), ("spearman_t", p_rank)]:
        count = int(sum(p < 0.05))
        ci = stats.binomtest(count, n).proportion_ci(method="exact")
        result[method] = {
            "seed": 351129,
            "n": n,
            "rejections": count,
            "ci95": [ci.low, ci.high],
            "passes_original_gate": bool(ci.high <= 0.06),
        }
    return result


def main(output, replay):
    assert output.resolve() != BANK.resolve() and BANK.resolve() not in output.resolve().parents
    assert not output.exists(), "Refuse evidence overwrite"
    before = inventory()
    tasks = json.loads((BANK / "private/tasks.json").read_text())
    references = json.loads((BANK / "private/references.json").read_text())
    rows, alternatives, errors, question_groups = [], {}, [], {}
    for task in tasks:
        question = (BANK / "public" / task["task_id"] / "question.txt").read_text()
        group = (task["motif"], task["variant"])
        question_groups.setdefault(group, set()).add(question)
        raw = read(task)
        assert len(next(iter(raw.values()))) == task["n_rows"]
        assert all(np.isfinite(v).all() for v in raw.values())
        assert len(set(raw["record" if task["variant"] == "C" else "unit"])) == task["n_rows"]
        values, alternative = recompute(task)
        saved = references[task["task_id"]]["canonical_R"]
        for field, value in values.items():
            if value is not None:
                assert abs(value - saved[field]) <= 1e-8 + 1e-6 * abs(saved[field]), (
                    task["task_id"],
                    field,
                )
        errors.append(abs(values["p_value"] - saved["p_value"]))
        assert references[task["task_id"]]["decision"] == (
            "reject" if values["p_value"] < 0.05 else "fail_to_reject"
        )
        if alternative:
            alternatives[task["task_id"]] = alternative | {"anchor_p": saved["p_value"]}
        codes = {
            "continuous": "L1;S1" if task["variant"] != "A" else "L1",
            "binary": "L1;L2;S1" if task["variant"] == "A" else "L1",
            "adjustment": "L1;S2" if task["variant"] == "A" else "L1",
            "association": "L1;L3;S2" if task["variant"] != "A" else "L1",
        }[task["motif"]]
        rows.append(
            {
                "instance_id": task["instance_id"],
                "task_id": task["task_id"],
                "variant": task["variant"],
                "motif": task["motif"],
                "n": task["n_rows"],
                "effect_parameter": task["generating_effect"],
                "generating_null": task["generating_null"],
                "reference_method": task["method"],
                "anchor_p": saved["p_value"],
                "audit_p": values["p_value"],
                "numeric_status": "PASS",
                "question_DGP_alignment": "GO_with_scope_notes",
                "BC_invariance": "not_applicable" if task["variant"] == "A" else "PASS",
                "finding_codes": codes,
                "human_expert_approval": "not_provided",
            }
        )
    assert len(tasks) == 96 and len({t["instance_id"] for t in tasks}) == 32
    assert len(question_groups) == 12 and all(len(v) == 1 for v in question_groups.values())
    max_bc = 0.0
    for instance in sorted({t["instance_id"] for t in tasks}):
        b, c = [
            next(t for t in tasks if t["instance_id"] == instance and t["variant"] == v)
            for v in ("B", "C")
        ]
        bd, cd = read(b), read(c)
        assert all(
            np.array_equal(bd[old], cd[new][::-1])
            for old, new in c["C_transform"]["columns"].items()
        )
        max_bc = max(max_bc, abs(recompute(b)[0]["p_value"] - recompute(c)[0]["p_value"]))
    replay_delta = None
    if replay:
        with (replay / "private/r_reference.tsv").open() as handle:
            rr = list(csv.DictReader(handle, delimiter="\t"))
        assert len(rr) == 96
        replay_delta = max(
            abs(float(r["p_value"]) - references[r["task_id"]]["canonical_R"]["p_value"])
            for r in rr
        )
        assert replay_delta <= 1e-8
    summary = {
        "audit_type": "AI-assisted second-pass, same assistant as author; not human approval",
        "bank_sha256": EXPECTED,
        "audit_source_sha256": sha(Path(__file__)),
        "bank_files_checked": len(before["files"]),
        "sources_checked": len(before["sources"]),
        "tasks": len(tasks),
        "instances": 32,
        "unique_question_templates": 12,
        "max_p_difference": max(errors),
        "max_BC_p_difference": max_bc,
        "canonical_R_replay_max_p_difference": replay_delta,
        "fresh_null_calibration": fresh_null_calibration(),
        "illustrative_valid_alternatives": alternatives,
        "decision_rejections_by_motif_variant": {
            f"{m}/{v}": sum(
                r["audit_p"] < 0.05 for r in rows if r["motif"] == m and r["variant"] == v
            )
            for m in MOTIFS
            for v in ("A", "B", "C")
        },
        "numeric_status_counts": dict(Counter(r["numeric_status"] for r in rows)),
        "runtime": {"numpy": np.__version__, "scipy": scipy.__version__},
        "recommendation": "REVISE_evaluation_contract_no_dataset_redraw",
        "bank_unchanged": inventory() == before,
    }
    output.mkdir(parents=True)
    with (output / "tasks.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["instance_id"], r["variant"])))
    (output / "evidence.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "tasks",
                    "instances",
                    "max_p_difference",
                    "max_BC_p_difference",
                    "fresh_null_calibration",
                    "bank_unchanged",
                )
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--r-replay", type=Path)
    args = parser.parse_args()
    main(args.output, args.r_replay)
