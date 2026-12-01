"""One-shot fixed bank. Existing directories, even failed ones, are never reused."""

import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def question(design):
    if design == "independent":
        return (
            "There are 40 independent Gaussian observations in each of two arms with a common unknown population variance. "
            "All 80 rows are complete. Use the pooled two-sample Gaussian t analysis, or a mathematically equivalent classical Gaussian implementation, "
            "to test H0: mean(arm 1)-mean(arm 0)=0 against a two-sided alternative at alpha=0.05. "
            "Use all rows. Report the signed arm1-arm0 estimate, its standard error, signed t, residual df, and two-sided p. "
            "The procedure enum is pooled_t and the contrast enum is arm1-arm0.\n"
        )
    return (
        "There are 40 independent units with before/after measurements and Gaussian within-unit differences. "
        "All rows are complete and pairing is by unit in each row. Use a paired Gaussian t analysis, or the equivalent one-sample t analysis of after-before, "
        "to test H0: mean(after-before)=0 against a two-sided alternative at alpha=0.05. "
        "Use all 40 pairs. Report the signed after-before estimate, its standard error, signed t, residual df, and two-sided p. "
        "The procedure enum is paired_t and the contrast enum is after-before.\n"
    )


def csv_bytes(design, x, y):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    if design == "independent":
        writer.writerow(["unit", "arm", "value"])
        for i, v in enumerate([*x, *y]):
            writer.writerow([i + 1, i // 40, format(float(v), ".17g")])
    else:
        writer.writerow(["unit", "before", "after"])
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            writer.writerow([i + 1, format(float(a), ".17g"), format(float(b), ".17g")])
    return out.getvalue().encode("utf-8")


def generate(bank, source_digests, commit):
    if bank.exists():
        raise FileExistsError("Bank/attempt already exists; no redraw or overwrite")
    if np.__version__ != "2.2.6":
        raise RuntimeError("Generator requires existing NumPy 2.2.6")
    config = json.loads((HERE / "protocol.json").read_text())
    spec = config["generation"]
    bank.mkdir()  # Atomic refusal of concurrent or repeated attempt.
    private = bank / "private"
    private.mkdir()
    (bank / "public").mkdir()
    dump(
        private / "generation.json",
        {
            "status": "attempt_started",
            "source_commit": commit,
            "source_digests": source_digests,
            "master_seed": spec["master_seed"],
            "numpy": np.__version__,
        },
    )
    children = np.random.SeedSequence(spec["master_seed"]).spawn(128)
    ids = np.random.Generator(np.random.PCG64(spec["opaque_id_seed"])).permutation(128)
    tasks = []
    ordinal = 0
    for h, stratum in enumerate(spec["strata"]):
        for _ in range(stratum["n"]):
            rng = np.random.Generator(np.random.PCG64(children[ordinal]))
            if stratum["design"] == "independent":
                x = rng.normal(0, 1, 40)
                y = rng.normal(stratum["effect"], 1, 40)
            else:
                x = rng.normal(0, 1, 40)
                y = x + rng.normal(stratum["effect"], 1, 40)
            task_id = f"p2t{int(ids[ordinal]) + 1:04d}"
            folder = bank / "public" / task_id
            folder.mkdir()
            (folder / "dataset.csv").write_bytes(csv_bytes(stratum["design"], x, y))
            (folder / "question.txt").write_text(question(stratum["design"]))
            tasks.append(
                {
                    "task_id": task_id,
                    "stratum": h,
                    "stratum_name": stratum["name"],
                    "design": stratum["design"],
                    "effect": stratum["effect"],
                    "child_spawn_key": list(children[ordinal].spawn_key),
                    "csv_sha256": digest(folder / "dataset.csv"),
                    "question_sha256": digest(folder / "question.txt"),
                }
            )
            ordinal += 1
    assert ordinal == 128
    dump(private / "index.json", tasks)
    with (private / "index.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["task_id", "design", "csv_sha256"])
        for t in tasks:
            writer.writerow([t["task_id"], t["design"], t["csv_sha256"]])
    order_rng = np.random.Generator(np.random.PCG64(spec["execution_order_seed"]))
    groups = [
        list(order_rng.permutation([t["task_id"] for t in tasks if t["stratum"] == h]))
        for h in range(6)
    ]
    first = int(np.random.Generator(np.random.PCG64(spec["model_first_seed"])).integers(2))
    blocks = []
    for b in range(4):
        block = []
        for h, group in enumerate(groups):
            per_block = 8 if h in (0, 3) else 4
            block.extend(group[b * per_block : (b + 1) * per_block])
        blocks.append(
            {
                "block": b,
                "tasks": list(order_rng.permutation(block)),
                "model_order": ["fisher", "qwen"] if (first + b) % 2 == 0 else ["qwen", "fisher"],
            }
        )
    sampling = np.random.SeedSequence(spec["sampling_seed_root"]).spawn(256)
    entries = [
        {
            "task_id": t["task_id"],
            "model": model,
            "sampling_seed": int(sampling[2 * i + j].generate_state(1)[0]),
        }
        for i, t in enumerate(tasks)
        for j, model in enumerate(["fisher", "qwen"])
    ]
    review_seed = json.loads((HERE / "private-review/seed.json").read_text())
    commitment = json.loads((HERE / "review-seed-commitment.json").read_text())
    assert digest(HERE / "private-review/seed.json") == commitment["sha256"]
    review_rng = np.random.Generator(np.random.PCG64(int(review_seed["seed_hex"], 16)))
    permutation = review_rng.permutation(256)
    reviews = [
        {"review_id": f"v{i + 1:04d}", **entries[int(k)], "audit_selected": i < 64}
        for i, k in enumerate(permutation)
    ]
    dump(private / "execution-plan.json", {"blocks": blocks, "sampling": entries})
    mapping = HERE / "private-review/unblinding.json"
    if mapping.exists():
        raise FileExistsError("Private review mapping already exists")
    dump(mapping, {"entries": reviews, "audit_size": 64, "response_review_performed": False})
    mapping.chmod(0o600)
    dump(
        private / "review-plan.json",
        {
            "review_ids": [x["review_id"] for x in reviews],
            "audit_ids": [x["review_id"] for x in reviews if x["audit_selected"]],
            "audit_size": 64,
            "mapping_sha256": digest(mapping),
            "seed_commitment_sha256": commitment["sha256"],
            "response_review_performed": False,
        },
    )
    generation = json.loads((private / "generation.json").read_text())
    generation["status"] = "generated_once_not_qualified"
    generation["datasets"] = 128
    dump(private / "generation.json", generation)
