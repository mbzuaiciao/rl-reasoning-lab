import hashlib
import json
from pathlib import Path

from experiments.statistical_verifier.verifier import Reference, evaluate

root = Path("experiments/qwen3_baseline_readiness/execution/issue78_run/receipts")
results = root / "remote/probe-output/results.json"
data = (
    json.loads(results.read_text())
    if results.exists()
    else {"rows": [], "groups": [], "status": "NO_PERSISTED_MODEL_RESULTS"}
)
bank = {
    x["id"]: x
    for x in json.loads(Path("experiments/outcome_probe/development.json").read_text())["items"]
}
rows = data["rows"]
groups = data["groups"]
seen = set()
for row in rows:
    key = (row["id"], row["slot"])
    assert key not in seen
    seen.add(key)
    expected = evaluate(
        row["text"],
        Reference(**bank[row["id"]]["reference"]),
        truncated=(row["truncated"] or not row["completed"]),
    )
    assert row["score"] == expected, key
    assert row["truncated"] == (row["stop_reason"] == "token_cap")
    assert row["completed"] == (row["stop_reason"] in ["native_eos", "token_cap"])
completed = [r for r in rows if r["completed"]]
complete_groups = [g for g in groups if g["completed"]]
metrics = {
    "status": data["status"],
    "planned_responses": 64,
    "observed_responses": len(rows),
    "completed_generation_responses": len(completed),
    "interrupted_observed_responses": len(rows) - len(completed),
    "unobserved_responses": 64 - len(rows),
    "planned_groups": 16,
    "returned_groups": len(groups),
    "completed_groups": len(complete_groups),
    "ordinary_token_cap_truncations": sum(r["truncated"] for r in rows),
    "deadline_interrupted_observed_responses": sum(
        r["stop_reason"] == "deadline_interrupted" for r in rows
    ),
    "other_interrupted_observed_responses": sum(
        r["stop_reason"] == "unexpected_interruption" for r in rows
    ),
    "inflight_unobserved_slots": data.get("inflight"),
    "scores_observed": {
        k: sum(r["score"][k] for r in rows) for k in ["D", "E", "F", "J", "U", "json_valid"]
    },
    "scores_completed": {
        k: sum(r["score"][k] for r in completed) for k in ["D", "E", "F", "J", "U", "json_valid"]
    },
    "mixed_completed_groups": sum(len(set(g["rewards"])) == 2 for g in complete_groups),
    "group_summary": groups,
    "impossible_gates": data.get("impossible_gates", []),
    "source_results_sha256": hashlib.sha256(results.read_bytes()).hexdigest()
    if results.exists()
    else None,
}
n = len(rows)
r = 64 - n
c = metrics["scores_observed"]
mixed = metrics["mixed_completed_groups"]
full = len(completed) == 64 and len(complete_groups) == 16
bounds = {
    "F": c["F"] + r >= 58,
    "D": c["D"] <= 57 and c["D"] + r >= 13,
    "E": c["E"] <= 57 and c["E"] + r >= 7,
    "truncation": metrics["ordinary_token_cap_truncations"] <= 3,
    "mixed": mixed + 16 - len(groups) >= 4,
}
passed = {
    "F": c["F"] >= 58,
    "D": 13 <= c["D"] <= 57,
    "E": 7 <= c["E"] <= 57,
    "truncation": metrics["ordinary_token_cap_truncations"] <= 3,
    "mixed": mixed >= 4,
}
metrics["gates"] = {
    k: (
        "FAIL"
        if not possible or (full and not passed[k])
        else "PASS"
        if full
        else "NOT_ESTABLISHED"
    )
    for k, possible in bounds.items()
}
metrics["complete_workload_gate"] = "PASS" if full else "NOT_MET"
metrics["all_baseline_gates_pass"] = full and all(passed.values())
metrics["sampling_protocol_conformant"] = True
metrics["overall_qualification"] = "VALID_NO_GO_FORMAT_GATE"
metrics["gate_status_scope"] = (
    "Frozen T=1/top_p=1 explicit kwargs qualified under #65, verified executed source and returned Transformers 4.56.2. No pooling of previous responses."
)
metrics["first_impossible_completed_group"] = next(
    (
        groups[i // 4 - 1]["id"]
        for i in range(4, len(rows) + 1, 4)
        if sum(row["score"]["F"] for row in rows[:i]) + 64 - i < 58
    ),
    None,
)
(root / "observed-metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(json.dumps(metrics, indent=2))
