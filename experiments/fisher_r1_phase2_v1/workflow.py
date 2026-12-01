"""One-shot CPU generation/qualification/freeze. No runtime or resource actions."""

import argparse
import csv
import json
import math
import platform
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import scipy

from experiments.fisher_r1_phase2_v1.generator import HERE, ROOT, digest, dump, generate, question
from experiments.fisher_r1_phase2_v1.reference import (
    NUMERIC,
    TAIL_CASES,
    read_inputs,
    reference,
    t_tail,
)
from experiments.fisher_r1_phase2_v1.scoring import ENUMS

BANK = HERE / "bank"
SOURCES = [
    "docs/fisher_r1_phase2_protocol_v1.md",
    *[
        "experiments/fisher_r1_phase2_v1/" + n
        for n in (
            ".gitignore",
            "protocol.json",
            "system-prompt.txt",
            "review-seed-commitment.json",
            "generator.py",
            "reference.py",
            "scoring.py",
            "analysis.py",
            "workflow.py",
            "reference.R",
            "run_r.mjs",
        )
    ],
    "tests/test_fisher_r1_phase2_v1.py",
    "experiments/fisher_r1_phase2_final_method/check.py",
    "experiments/fisher_r1_phase2_final_method/results.json",
    "experiments/fisher_r1_phase2_qualification/check.py",
    "experiments/fisher_r1_phase2_qualification/report_checks.py",
]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text())


def source_digests():
    return {name: digest(ROOT / name) for name in SOURCES}


def make_bank():
    require(Path.cwd().resolve() == ROOT.resolve(), "Use dedicated worktree root")
    require(platform.python_version() == "3.13.12", "Pinned existing CPython 3.13.12 required")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    # All scientific rules/source files must already be committed, before any draw.
    for name in SOURCES:
        committed = subprocess.check_output(["git", "show", f"{commit}:{name}"], cwd=ROOT)
        require(committed == (ROOT / name).read_bytes(), "Uncommitted scientific source: " + name)
    generate(BANK, source_digests(), commit)
    keys = {}
    for task in read(BANK / "private/index.json"):
        x, y = read_inputs(BANK / "public" / task["task_id"] / "dataset.csv", task["design"])
        keys[task["task_id"]] = {
            **reference(x, y, task["design"]),
            "csv_sha256": task["csv_sha256"],
            "procedure": ENUMS[task["design"]][0],
            "contrast": ENUMS[task["design"]][1],
            "requested_procedure_key": True,
            "independently_verified": False,
            "underflow_verified": False,
        }
    dump(BANK / "private/references-python.json", keys)
    with (BANK / "private/tail-fixtures.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["name", "t", "df"])
        for name, t, df in TAIL_CASES:
            writer.writerow([name, format(t, ".17g"), df])
    print("One bank generated: 128 datasets; independent reference qualification still pending.")


def qualify():
    target = BANK / "private/qualification.json"
    require(not target.exists(), "Qualification attempt already recorded; preserve it")
    report = {"status": "NO-GO", "checks": [], "datasets": 128, "runtime_authorized": False}
    try:
        generation = read(BANK / "private/generation.json")
        require(
            source_digests() == generation["source_digests"],
            "Scientific source changed after generation",
        )
        require(generation["status"] == "generated_once_not_qualified", "Generation not complete")
        index = read(BANK / "private/index.json")
        require(len(index) == len({t["task_id"] for t in index}) == 128, "Task coverage")
        require(
            [sum(t["stratum"] == h for t in index) for h in range(6)] == [32, 16, 16, 32, 16, 16],
            "Strata",
        )
        keys = read(BANK / "private/references-python.json")
        with (BANK / "private/reference-r.tsv").open() as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        rkeys = {r["task_id"]: r for r in rows}
        require(
            len(rows) == len(rkeys) == 128 and set(keys) == set(rkeys), "Independent R coverage"
        )
        runtime = read(BANK / "private/r-runtime.json")
        previous = read(ROOT / "experiments/fisher_r1/bank_v1/freeze.json")
        old_hashes = {
            v
            for k, v in previous["files"].items()
            if k.startswith("public/") and k.endswith("/dataset.csv")
        }
        require(len({t["csv_sha256"] for t in index}) == 128, "Duplicate new inputs")
        require(not old_hashes.intersection(t["csv_sha256"] for t in index), "Phase I input reuse")
        maximum_errors = {k: 0.0 for k in (*NUMERIC, "log_p")}
        verified = {}
        for task in index:
            tid = task["task_id"]
            folder = BANK / "public" / tid
            require(
                digest(folder / "dataset.csv")
                == task["csv_sha256"]
                == runtime["inputs_sha256"][tid],
                tid + " input digest",
            )
            require(
                digest(folder / "question.txt") == task["question_sha256"], tid + " question digest"
            )
            require(
                (folder / "question.txt").read_text() == question(task["design"]),
                tid + " question/roles",
            )
            x, y = read_inputs(folder / "dataset.csv", task["design"])
            current = reference(x, y, task["design"])
            py, r = keys[tid], rkeys[tid]
            require(current == {k: py[k] for k in current}, tid + " serialized reproduction")
            require(
                r["csv_sha256"] == task["csv_sha256"] and int(r["n0"]) == int(r["n1"]) == 40,
                tid + " R inclusion",
            )
            for k in (*NUMERIC, "log_p"):
                a, b = py[k], float(r[k])
                error = abs(a - b)
                maximum_errors[k] = max(maximum_errors[k], error)
                require(
                    math.isfinite(a) and math.isfinite(b) and error <= 1e-8 + 1e-6 * abs(b),
                    tid + " reference " + k,
                )
            require(
                py["df"] == float(r["df"]) == (78 if task["design"] == "independent" else 39),
                tid + " df",
            )
            require((py["p_value"] < 0.05) == (float(r["p_value"]) < 0.05), tid + " alpha straddle")
            underflow = py["p_value"] == float(r["p_value"]) == 0 and math.isfinite(py["log_p"])
            require(py["p_value"] > 0 or underflow, tid + " unverified underflow")
            verified[tid] = {**py, "independently_verified": True, "underflow_verified": underflow}
        report["checks"].append(
            "128 serialized datasets: inclusion/roles/df/sign/numerical/decision agreement and unique fresh input hashes"
        )
        tails = {}
        for row in csv.DictReader((BANK / "private/tails-r.tsv").open(), delimiter="\t"):
            tails[row["name"]] = row
        require(set(tails) == {x[0] for x in TAIL_CASES}, "Tail-fixture coverage")
        tail_results = {}
        for name, t, df in TAIL_CASES:
            row = tails[name]
            require(float(row["t"]) == t and float(row["df"]) == df, "Tail fixture input")
            p, lp = t_tail(t, df)
            rp, rlp = float(row["p_value"]), float(row["log_p"])
            require(
                abs(p - rp) <= 1e-8 + 1e-6 * abs(rp) and abs(lp - rlp) <= 1e-8 + 1e-6 * abs(rlp),
                "Independent tail " + name,
            )
            require((p < 0.05) == (rp < 0.05), "Tail decision " + name)
            if name == "underflow":
                require(
                    p == rp == 0 and math.isfinite(lp) and lp < -745,
                    "Genuine underflow/log-tail fixture",
                )
            tail_results[name] = {"p_value": p, "log_p": lp, "R_p_value": rp, "R_log_p": rlp}
        report["checks"].append(
            "Six independent tail fixtures: zero, near alpha, small p, signed symmetry and genuine underflow with finite log-p"
        )
        execution = read(BANK / "private/execution-plan.json")
        seen = []
        lookup = {t["task_id"]: t for t in index}
        for block in execution["blocks"]:
            require(len(block["tasks"]) == 32, "Execution block size")
            counts = [sum(lookup[t]["stratum"] == h for t in block["tasks"]) for h in range(6)]
            require(counts == [8, 4, 4, 8, 4, 4], "Balanced execution block")
            seen.extend(block["tasks"])
        require(len(seen) == len(set(seen)) == 128, "Execution order coverage")
        require(
            len({x["sampling_seed"] for x in execution["sampling"]}) == 256,
            "Distinct sampling seeds",
        )
        review = read(BANK / "private/review-plan.json")
        mapping = HERE / "private-review/unblinding.json"
        require(digest(mapping) == review["mapping_sha256"], "Private review mapping digest")
        entries = read(mapping)["entries"]
        require(
            len(entries) == len({(x["task_id"], x["model"]) for x in entries}) == 256,
            "Review coordinate coverage",
        )
        require(len(review["audit_ids"]) == len(set(review["audit_ids"])) == 64, "Fixed audit")
        report["checks"].append(
            "Four balanced blocks, distinct sampling seeds, private blinded 256-response mapping and fixed 64-slot audit"
        )
        balance = {}
        for design in ("independent", "paired"):
            chosen = [t for t in index if t["design"] == design]
            rejects = sum(verified[t["task_id"]]["p_value"] < 0.05 for t in chosen)
            balance[design] = {
                "n": len(chosen),
                "reject": rejects,
                "fraction": rejects / len(chosen),
            }
        report["balance"] = balance
        require(
            all(v["n"] == 64 and 0.4 <= v["fraction"] <= 0.6 for v in balance.values()),
            "40–60% rejection balance; no redraw authorized",
        )
        report["checks"].append("40–60% reference-decision balance in each design")
        method = read(ROOT / "experiments/fisher_r1_phase2_final_method/results.json")
        require(
            method["gates"]["overall"] == "GO"
            and method["gates"]["coverage"]
            and method["gates"]["power"],
            "Approved method qualification",
        )
        for name, expected in method["sources_sha256"].items():
            require(
                digest(ROOT / Path(*Path(name).parts[1:])) == expected,
                "Approved method source digest",
            )
        report["checks"].append(
            "Approved fixed-method qualification/source hashes retained; no new method or simulation sweep"
        )
        report.update(
            status="PASS",
            maximum_absolute_reference_errors=maximum_errors,
            tail_fixtures=tail_results,
            source_commit=generation["source_commit"],
            source_digests=generation["source_digests"],
            R=runtime["R"],
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
        )
        dump(BANK / "private/verified-references.json", verified)
    except (ValueError, KeyError, OSError, AssertionError) as error:
        report["failure"] = str(error)
    dump(target, report)
    print(
        json.dumps(
            {k: report[k] for k in ("status", "balance", "failure") if k in report}, indent=2
        )
    )
    return report["status"] == "PASS"


def verify():
    manifest = read(HERE / "freeze.json")
    for name, expected in manifest["files_sha256"].items():
        path = (ROOT / name).resolve()
        require(
            path.is_relative_to(ROOT.resolve()) and digest(path) == expected,
            "Freeze integrity: " + name,
        )
    public = manifest["model_visible_files"]
    require(
        len(public) == 257
        and all("/bank/public/" in n or n.endswith("/system-prompt.txt") for n in public),
        "Model-visible allowlist",
    )
    return manifest


def freeze(junit):
    require(not (HERE / "freeze.json").exists(), "Already frozen")
    qualification = read(BANK / "private/qualification.json")
    require(qualification["status"] == "PASS", "NO-GO: CPU qualification failed")
    require(
        source_digests() == qualification["source_digests"],
        "Scientific source changed after generation",
    )
    suite = ET.parse(junit).getroot()
    cases = list(suite.iter("testcase"))
    require(
        len(cases) >= 15 and not any(list(suite.iter(x)) for x in ("failure", "error", "skipped")),
        "Focused tests not all passed",
    )
    require(
        all("test_fisher_r1_phase2_v1" in c.attrib.get("classname", "") for c in cases),
        "Unexpected test scope",
    )
    dump(
        BANK / "private/tests.json",
        {
            "passed": len(cases),
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "junit_sha256": digest(junit),
            "cases": [c.attrib["name"] for c in cases],
        },
    )
    files = sorted(
        set(SOURCES + [str(p.relative_to(ROOT)) for p in BANK.rglob("*") if p.is_file()])
    )
    model_files = [n for n in files if "/bank/public/" in n] + [
        "experiments/fisher_r1_phase2_v1/system-prompt.txt"
    ]
    manifest = {
        "study": "Fisher-R1 Phase II",
        "version": "1.0.0",
        "status": "CPU-qualified content freeze",
        "authorization": "https://github.com/mbzuaiciao/rl-reasoning-lab/issues/76",
        "runtime_authorized": False,
        "source_commit_before_generation": qualification["source_commit"],
        "files_sha256": {n: digest(ROOT / n) for n in files},
        "model_visible_files": sorted(model_files),
        "private_review_mapping_sha256": read(BANK / "private/review-plan.json")["mapping_sha256"],
    }
    with (HERE / "freeze.json").open("x") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    verify()
    print("CPU freeze SHA-256: " + digest(HERE / "freeze.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["generate", "qualify", "freeze", "verify"])
    parser.add_argument("--junit", type=Path)
    args = parser.parse_args()
    if args.mode == "generate":
        make_bank()
    elif args.mode == "qualify":
        if not qualify():
            raise SystemExit(1)
    elif args.mode == "freeze":
        if args.junit is None:
            parser.error("--junit from focused tests required")
        freeze(args.junit)
    else:
        verify()
        print("Freeze integrity PASS; runtime remains unauthorized.")
