"""Issue #43: one retrospective rounding-only sensitivity, no statistical replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np

from experiments.fisher_r1_contract_v2.scoring import CONTRACT, score_record
from experiments.fisher_r1_scored.adjudicated_analysis import (
    MODELS,
    MOTIFS,
    contrast_bounds,
    outcome_bounds,
)

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/fisher_r1_scored"
DESTINATION = HERE / "retrospective"
FLAGS = ("rounding", "substantive", "unsupported", "software_reference", "indeterminate")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rounded_at_displayed_precision(displayed, reference):
    """Communication rounding cell only; no reference/test/tolerance recomputation."""
    value, existing = Decimal(displayed), Decimal(reference)
    if not value.is_finite() or not existing.is_finite():
        return False
    half_unit = Decimal(10) ** value.as_tuple().exponent / 2
    return abs(existing - value) <= half_unit


def classification(record):
    flags = record["flags"]
    if set(flags) != set(FLAGS) or any(type(v) is not bool for v in flags.values()):
        raise ValueError("Supply all five explicit overlapping flags")
    comparisons = record["rounding_comparisons"]
    if flags["rounding"]:
        if not comparisons or not all(
            rounded_at_displayed_precision(x["displayed"], x["existing_reference"])
            for x in comparisons
        ):
            raise ValueError("Rounding evidence does not support the declared flag")
    if (
        flags["rounding"]
        and not any(flags[k] for k in FLAGS[1:])
        and record["all_identified_N_failures_accounted_for_as_rounding"]
    ):
        return "rounding_only"
    definite = [k for k in FLAGS[:4] if flags[k]]
    if len(definite) >= 2:
        return "mixed"
    if flags["indeterminate"] or not definite or definite == ["rounding"]:
        return "indeterminate"
    return definite[0]


def measure_summary(values):
    return dict(
        zip(("q25", "median", "q75"), np.quantile(values, [0.25, 0.5, 0.75]).tolist(), strict=True)
    )


def summarize_outcomes(rows, eligible):
    """Frozen pending gates stay closed in both baseline and hypothetical copies."""
    fields = CONTRACT["metrics"]["primary"]
    cube = np.full((2, 4, 8, 3, 2), np.nan)
    counts = {m: Counter() for m in MODELS}
    for row in rows:
        axes = dict(row["axes"])
        if row["review_id"] in eligible:
            assert axes["numerical_accuracy"] is False
            axes["numerical_accuracy"] = True
        value = score_record(
            availability=row["availability_unchanged"],
            adjudication="pending" if row["status"] == "adjudication_pending" else "resolved",
            **axes,
        )["primary_success"]
        counts[row["model"]][str(value)] += 1
        index = (
            MODELS.index(row["model"]),
            MOTIFS.index(row["motif"]),
            row["instance"],
            "ABC".index(row["variant"]),
        )
        assert np.isnan(cube[index]).all(), "Duplicate paired cell"
        cube[index] = outcome_bounds(value, axes, fields)
    assert np.isfinite(cube).all()
    differences = np.stack(
        [cube[0, ..., 0] - cube[1, ..., 1], cube[0, ..., 1] - cube[1, ..., 0]], axis=-1
    )
    lower, upper = contrast_bounds(differences, np.ones(3) / 3)
    return {
        "primary_outcome_counts": {
            m: {str(v): counts[m][str(v)] for v in (True, False, None)} for m in MODELS
        },
        "success_rate_outer_bounds": {
            m: cube[i].mean(axis=(0, 1, 2)).tolist() for i, m in enumerate(MODELS)
        },
        "overall_Fisher_minus_Qwen_outer_bounds": [float(lower.mean()), float(upper.mean())],
        "motif_advantage_outer_bounds": {
            m: [float(lower[i].mean()), float(upper[i].mean())] for i, m in enumerate(MOTIFS)
        },
    }


def verify_inputs(archive=None):
    source = read(DESTINATION / "sources.json")
    for name, path in [
        ("rules", DESTINATION / "rules.md"),
        ("PR42_records", HERE / "adjudicated/unblinded-records.jsonl"),
        ("PR42_analysis", HERE / "adjudicated/analysis.json"),
        ("trajectories", HERE / "trajectory-records.json"),
    ]:
        assert digest(path) == source["sources_sha256"][name], name
    assert digest(DESTINATION / "classifications.jsonl") == source["classification_sha256"]
    if archive is not None:
        for name, relative in [
            ("first_review", "first-review-2026-11-30/judgments-first-review.jsonl"),
            (
                "numerical_sidecar",
                "numerical-verification-2026-11-30/proposed-numerical-axis-sidecar.json",
            ),
            (
                "investigator_lock",
                "case-adjudication-2026-11-30/locked/adjudication-lock-manifest.json",
            ),
        ]:
            assert digest(archive / relative) == source["sources_sha256"][name], name
        base = archive / "case-adjudication-2026-11-30"
        for name, expected in read(base / "locked/adjudication-lock-manifest.json")[
            "files_sha256"
        ].items():
            assert digest(base / name) == expected, name
        plan = read(base / "review-plan.json")
        for folder, filename, key in [
            ("first-review-2026-11-30", "lock-manifest.json", "first_review"),
            ("numerical-verification-2026-11-30", "evidence-manifest.json", "numerical_manifest"),
        ]:
            directory = archive / folder
            manifest = directory / filename
            assert digest(manifest) == plan["source_locks"][key]
            for name, metadata in read(manifest)["files"].items():
                assert digest(directory / name) == (
                    metadata["sha256"] if isinstance(metadata, dict) else metadata
                )
    return source


def analyze(archive=None):
    source = verify_inputs(archive)
    rows = list(
        map(json.loads, (HERE / "adjudicated/unblinded-records.jsonl").read_text().splitlines())
    )
    annotations = list(
        map(json.loads, (DESTINATION / "classifications.jsonl").read_text().splitlines())
    )
    assert len(rows) == len({x["review_id"] for x in rows}) == 192
    known_false = {x["review_id"] for x in rows if x["axes"]["numerical_accuracy"] is False}
    assert len(annotations) == len({x["review_id"] for x in annotations})
    assert {x["review_id"] for x in annotations} == known_false
    categories = {x["review_id"]: classification(x) for x in annotations}
    eligible = {rid for rid, category in categories.items() if category == "rounding_only"}
    trajectories = read(HERE / "trajectory-records.json")
    traces = {(m["model"], x["task"]): x for m in trajectories["models"] for x in m["trajectories"]}
    assert len(traces) == 192 and set(traces) == {(r["model"], r["task"]) for r in rows}
    metrics = []
    for row in rows:
        trace = traces[row["model"], row["task"]]
        tokens = [t["usage"]["completion_tokens"] for t in trace["turns"]]
        assert sum(tokens) == trace["generated_tokens"]
        metrics.append(
            {
                "review_id": row["review_id"],
                "model": row["model"],
                "task": row["task"],
                "N": str(row["axes"]["numerical_accuracy"]),
                "category": categories.get(row["review_id"], "not_a_known_N_failure"),
                "generated_tokens": trace["generated_tokens"],
                "terminal_turn_tokens": tokens[-1],
                "assistant_turns": len(trace["turns"]),
                "R_calls": sum("tool" in t for t in trace["turns"]),
            }
        )
    output = {
        "label": "Post-unblinding exploratory classification and one hypothetical sensitivity; not primary scoring",
        "rule_sha256": source["sources_sha256"]["rules"],
        "rule_commit": source["rule_commit"],
        "model_labels_known": True,
        "models": {},
        "baseline": summarize_outcomes(rows, set()),
        "rounding_only_sensitivity": summarize_outcomes(rows, eligible),
        "hypothetical_N_pass_ids": sorted(eligible),
        "full_bank_primary_available": False,
        "original_judgments_modified": False,
        "claim_level_denominator": None,
        "claim_level_limitation": "No exhaustive numerical-claim inventory; response-level denominators only.",
        "uncertainty": "No imputation, new reference calculations, confidence intervals, extra sensitivities or causal verbosity test. Preserve 32 instance clusters, both models/task and all A/B/C cells.",
    }
    for model in MODELS:
        model_rows = [x for x in rows if x["model"] == model]
        ids = {x["review_id"] for x in model_rows}
        model_annotations = [x for x in annotations if x["review_id"] in ids]
        model_metrics = [x for x in metrics if x["model"] == model]
        assert len(model_rows) == 96
        operational = read(HERE / "summary.json")["models"][model]
        assert sum(x["generated_tokens"] for x in model_metrics) == operational["generated_tokens"]
        assert sum(x["R_calls"] for x in model_metrics) == operational["r_calls"]
        assert len({(x["motif"], x["instance"]) for x in model_rows}) == 32
        cutoff = float(np.median([x["generated_tokens"] for x in model_metrics]))
        strata = {}
        for name in ("True", "False", "None"):
            selected = [x for x in model_metrics if x["N"] == name]
            strata[name] = {
                "n": len(selected),
                "measures": {
                    measure: measure_summary([x[measure] for x in selected])
                    for measure in (
                        "generated_tokens",
                        "terminal_turn_tokens",
                        "assistant_turns",
                        "R_calls",
                    )
                },
            }
        bands = {}
        for band in ("low", "high"):
            selected = [
                x for x in model_metrics if (x["generated_tokens"] <= cutoff) == (band == "low")
            ]
            counts = Counter(x["N"] for x in selected)
            known = counts["True"] + counts["False"]
            bands[band] = {
                "n": len(selected),
                "N_false": counts["False"],
                "N_true": counts["True"],
                "N_unknown": counts["None"],
                "known_N_denominator": known,
                "observed_failure_fraction_all": counts["False"] / len(selected),
                "failure_fraction_known_N": counts["False"] / known if known else None,
            }
        output["models"][model] = {
            "n": 96,
            "known_N_failures": len(model_annotations),
            "categories": dict(Counter(categories[x["review_id"]] for x in model_annotations)),
            "overlapping_flags": {
                flag: sum(x["flags"][flag] for x in model_annotations) for flag in FLAGS
            },
            "flag_overlap_patterns": dict(
                Counter("+".join(f for f in FLAGS if x["flags"][f]) for x in model_annotations)
            ),
            "N_strata_length": strata,
            "median_generated_token_cutoff": cutoff,
            "length_bands": bands,
            "canonical": read(HERE / "adjudicated/analysis.json")["models"][model]["canonical"],
        }
    upper = output["rounding_only_sensitivity"]["overall_Fisher_minus_Qwen_outer_bounds"][1]
    lower = output["rounding_only_sensitivity"]["overall_Fisher_minus_Qwen_outer_bounds"][0]
    output["ranking_reversal"] = (
        "persists" if upper < 0 else ("reverses_direction" if lower > 0 else "becomes_unidentified")
    )
    output["software"] = {"python": platform.python_version(), "numpy": np.__version__}
    baseline = read(HERE / "adjudicated/analysis.json")["supplementary_partial_identification"][
        "primary"
    ]
    assert np.allclose(
        output["baseline"]["overall_Fisher_minus_Qwen_outer_bounds"],
        baseline["overall_advantage"]["identification_bounds"],
        atol=1e-15,
        rtol=0,
    )
    (DESTINATION / "results.json").write_text(json.dumps(output, indent=2) + "\n")
    with (DESTINATION / "response-measures.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(metrics[0]))
        writer.writeheader()
        writer.writerows(metrics)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Verify retained local source archive; never exported or executed",
    )
    args = parser.parse_args()
    result = analyze(args.archive)
    print(
        json.dumps(
            {k: result[k] for k in ("baseline", "rounding_only_sensitivity", "ranking_reversal")},
            indent=2,
        )
    )
