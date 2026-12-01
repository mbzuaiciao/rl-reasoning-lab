"""Read-only CPU retrospective of exactly the PR #83 retained responses.

Print reproducible Markdown tables; never rewrite historical evidence or score text repairs.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from statistics import mean, pvariance

from experiments.statistical_verifier.verifier import (
    PLACES,
    SLACK,
    Reference,
    Summary,
    evaluate,
    fixed_precision,
    parse_object,
    reference,
)

ROOT = Path(__file__).resolve().parents[2]
RUN = Path("experiments/qwen3_baseline_readiness/execution/issue78_run")
RESULTS = RUN / "receipts/remote/probe-output/results.json"
BANK = Path("experiments/outcome_probe/development.json")
FIELDS = ("test", *PLACES)


def read(path):
    return json.loads((ROOT / path).read_text())


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def diagnostic(obj, key, truth):
    """Descriptive only: original tokens, existing tolerance, no alternative credit."""
    value = obj.get(key)
    if not isinstance(value, Decimal) or not value.is_finite():
        return "invalid"
    flags = []
    places = PLACES[key]
    if not fixed_precision(value, places):
        flags.append("precision")
    tolerance = Decimal(5).scaleb(-places - 1) + SLACK
    if abs(value - Decimal(str(getattr(truth, key)))) > tolerance:
        flags.append("value")
    return "+".join(flags) or "ok"


def main():
    # Bind every historical artifact, plus the qualified executed source/input bytes.
    for manifest in (
        read(RUN / "evidence-manifest.json"),
        read(RUN / "receipts/executed-source-sha256.json"),
    ):
        for path, expected in manifest["sha256"].items():
            if path == "checkpoint-manifest.json":
                continue  # Worker-only manifest; not an analysis input.
            assert sha(path) == expected, path
    plan = read(Path("experiments/field_reward_retrospective/plan.json"))
    assert plan["recorded_before_new_group_computation"]
    data = read(RESULTS)
    bank = {item["id"]: item for item in read(BANK)["items"]}
    rows = data["rows"]
    ids = [f"d{i:02}" for i in range(1, 5)]
    assert [(r["id"], r["slot"]) for r in rows] == [
        (key, slot) for key in ids for slot in range(1, 5)
    ]
    assert [g["id"] for g in data["groups"]] == ids
    assert all(g["completed"] for g in data["groups"])
    scores = []
    print("| Response | D | test/effect/SE/t/p | E | F | V | H | p/decision |")
    print("|---|---:|---|---:|---:|---:|---:|---|")
    for row in rows:
        truth = Reference(**bank[row["id"]]["reference"])
        calculated = asdict(reference(Summary(**bank[row["id"]]["summary"])))
        assert calculated["decision"] == truth.decision
        assert calculated["test"] == truth.test
        assert all(abs(calculated[k] - getattr(truth, k)) <= 1e-8 for k in (*PLACES, "df"))
        assert row["completed"] and not row["truncated"]
        assert row["stop_reason"] == "native_eos"
        score = evaluate(row["text"], truth, truncated=False)
        assert score == row["score"], (row["id"], row["slot"])
        v = sum(score["fields"].values()) / 5
        scores.append(dict(score, V=v, H=(score["D"] + v) / 2))
        bits = "/".join(str(int(score["fields"][k])) for k in FIELDS)
        consistent = (
            "null"
            if score["p_decision_consistent"] is None
            else str(score["p_decision_consistent"]).lower()
        )
        print(
            f"| {row['id']}.{row['slot']} | {score['D']} | {bits} | {score['E']} | "
            f"{score['F']} | {v:.1f} | {scores[-1]['H']:.1f} | {consistent} |"
        )
    totals = [sum(s[k] for s in scores) for k in ("D", "E", "F")]
    assert totals == [15, 0, 9]
    assert [sum(s["fields"][k] for s in scores) for k in FIELDS] == [16, 15, 3, 2, 0]
    print(
        "\n| Group | Reward | Vector (slots 1–4) | Range | Population variance | Standardized advantages |"
    )
    print("|---|---|---|---:|---:|---|")
    nonconstant = dict.fromkeys(("D", "V", "H"), 0)
    saturated_variable = []
    for i, key in enumerate(ids):
        group = scores[i * 4 : (i + 1) * 4]
        assert data["groups"][i]["rewards"] == [s["D"] for s in group]
        for reward in nonconstant:
            vector = [s[reward] for s in group]
            # Exact constant check avoids tiny floating residual variance.
            spread = max(vector) - min(vector)
            variance = pvariance(vector) if spread else 0
            advantages = (
                [(x - mean(vector)) / math.sqrt(variance) for x in vector] if spread else [0] * 4
            )
            nonconstant[reward] += bool(spread)

            def fmt(values):
                return ", ".join(f"{v:.6f}".rstrip("0").rstrip(".") or "0" for v in values)

            print(
                f"| {key} | {reward} | {fmt(vector)} | {spread:.3f} | {variance:.6f} | {fmt(advantages)} |"
            )
        if len({s["D"] for s in group}) == 1 and all(
            len({s[k] for s in group}) > 1 for k in ("V", "H")
        ):
            saturated_variable.append(key)
    print(
        f"\nNonconstant groups (out of four): {nonconstant}. "
        f"D-saturated groups with both V/H variation: {saturated_variable} (1/3)."
    )
    assert saturated_variable == ["d02"]
    print("\n| Response | SE | t | p | Field diagnosis (effect; SE; t; p) |")
    print("|---|---:|---:|---:|---|")
    for row in rows:
        obj = parse_object(row["text"])
        assert obj is not None
        truth = Reference(**bank[row["id"]]["reference"])
        diagnoses = "; ".join(diagnostic(obj, k, truth) for k in PLACES)
        values = [
            json.dumps(obj[k]) if isinstance(obj[k], str) else str(obj[k])
            for k in ("se", "statistic", "p")
        ]
        print(f"| {row['id']}.{row['slot']} | {' | '.join(values)} | {diagnoses} |")
    print("\n| Frozen reference | SE | t | p | df |")
    print("|---|---:|---:|---:|---:|")
    for key in ids:
        r = bank[key]["reference"]
        print(f"| {key} | {r['se']:.12f} | {r['statistic']:.12f} | {r['p']:.12f} | {r['df']} |")
    print("\nInput SHA-256 (all historical manifest entries verified):")
    for path in (
        RESULTS,
        BANK,
        Path("experiments/statistical_verifier/verifier.py"),
        Path("experiments/statistical_verifier/contract.json"),
        Path("experiments/field_reward_retrospective/plan.json"),
    ):
        print(f"\n- `{path}`: `{sha(path)}`")


if __name__ == "__main__":
    main()
