"""EXP-020 Stage 1 offline preflight and reward diagnostics. No training or downloads.

Sampling is intentionally unavailable at the blocked preflight endpoint. Complete the
model approval/freeze described in the protocol before adding an inference command.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import platform
import random
from collections import deque
from dataclasses import asdict, replace
from pathlib import Path

from rl_reasoning_lab.environments.reasoning_tasks import GraphTraversalTask, ReasoningExample

if __package__:
    from . import exp11_preflight as prior
else:
    import exp11_preflight as prior

ROOT = Path(__file__).resolve().parent.parent
DIRECTORY = ROOT / "experiments/exp20"
MODEL = "HuggingFaceTB/SmolLM3-3B"
REVISION = "a07cc9a04f16550a088caea529712d1d335b0ac1"
DEPTHS = (2, 4, 6)
SAMPLES = 8
CAP = 256
PROMPT = (
    "Find a directed path from Start to Goal using only the listed edges. "
    "Output exactly two lines: R: with every traversed edge in order separated "
    "by semicolons, then A: with the final node. No explanation.\n"
    "Example: edges X->Y; Y->Z; X->W, Start X, Goal Z.\n"
    "R: X->Y; Y->Z\nA: Z\n"
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def historical_identities():
    """Reserve identities mechanically; never decode or evaluate historical tests."""
    examples = [ex for split in prior.make_splits().values() for ex in split]
    seen_graphs, seen_paths = set(), set()
    for depth in (2, 3, 4):
        for batch in (1, 2, 3):
            rng = random.Random(12000 + 10 * depth + batch)
            batch_examples = []
            while len(batch_examples) < 16:
                ex = prior.graph_example(depth, rng)
                graph, path = tuple(sorted(ex.edges + ex.distractor_edges)), tuple(ex.path)
                if graph in seen_graphs or path in seen_paths:
                    continue
                seen_graphs.add(graph)
                seen_paths.add(path)
                batch_examples.append(ex)
            examples.extend(batch_examples)
    return {tuple(ex.path) for ex in examples}


def make_fixture():
    reserved = historical_identities()
    rows = []
    for depth in DEPTHS:
        rng = random.Random(20000 + depth)
        for slot in range(8):
            while True:
                ex = GraphTraversalTask(shuffle_rules=True).generate_example(depth, 1, rng)
                if tuple(ex.path) not in reserved:
                    break
            reserved.add(tuple(ex.path))
            spare = [
                n
                for n in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                if n not in ex.path and all(n not in edge for edge in ex.distractor_edges)
            ]
            rng.shuffle(spare)
            # Each backbone decision has a two-edge dead-end alternative.
            branches = [(node, spare[2 * i]) for i, node in enumerate(ex.path[:-1])]
            branches += [(spare[2 * i], spare[2 * i + 1]) for i in range(depth)]
            ex = replace(ex, distractor_edges=ex.distractor_edges + branches)
            edges = ex.edges + ex.distractor_edges
            rng.shuffle(edges)
            ex = replace(
                ex, prompt="; ".join(f"{a}->{b}" for a, b in edges) + f"; Q: {ex.start_node}->?"
            )
            rows.append(
                dict(
                    id=f"d{depth}-{slot + 1:02d}",
                    depth=depth,
                    graph_seed=20000 + depth,
                    example=asdict(ex),
                    messages=[
                        {
                            "role": "user",
                            "content": PROMPT
                            + "Edges: "
                            + "; ".join(f"{a}->{b}" for a, b in edges)
                            + f"\nStart: {ex.start_node}\nGoal: {ex.target_node}",
                        }
                    ],
                    seeds=[200000 + len(rows) * SAMPLES + sample for sample in range(SAMPLES)],
                )
            )
    return json.loads(json.dumps(rows))


def example(row):
    data = dict(row["example"])
    for key in ("edges", "distractor_edges"):
        data[key] = [tuple(edge) for edge in data[key]]
    return ReasoningExample(**data)


def evaluate(text, ex):
    """Reuse EXP-011's anchored grammar and strict complete-path verifier."""
    strict = prior.score(text, ex)
    lines = text.strip().splitlines()
    trace = prior.TRACE.fullmatch(lines[0].strip()) if strict.formatted_trace else None
    steps = (
        [
            tuple(part.strip().replace(" ", "").replace("\t", "").split("->"))
            for part in trace[1].split(";")
        ]
        if trace
        else []
    )
    path = [steps[0][0], *(edge[1] for edge in steps)] if steps else None
    current, prefix = ex.start_node, 0
    legal = set(ex.edges + ex.distractor_edges)
    for a, b in steps:
        if a != current or (a, b) not in legal:
            break
        prefix += 1
        current = b
    failure = (
        "success"
        if strict.complete_path
        else "malformed"
        if not trace
        else "wrong_start"
        if steps[0][0] != ex.start_node
        else "illegal_or_disconnected"
        if prefix < len(steps)
        else "incomplete_path"
        if current != ex.target_node
        else "wrong_answer"
    )
    return dict(
        reward=int(strict.complete_path),
        parseable=strict.formatted_trace,
        parsed_edges=steps,
        parsed_path=path,
        final_answer_correct=strict.answer,
        valid_prefix_length=prefix,
        failure=failure,
    )


def group_statistics(rewards):
    if not rewards or any(type(r) is not int or r not in (0, 1) for r in rewards):
        raise ValueError("Expected nonempty binary rewards")
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    return dict(
        n=len(rewards),
        successes=sum(rewards),
        variance=variance,
        mixed=0 < sum(rewards) < len(rewards),
        advantages=[
            (r - mean) / (math.sqrt(variance) + 1e-8) if variance else 0.0 for r in rewards
        ],
    )


def summarize(rows, fixture):
    """Only complete groups contribute to the gate; partial rows remain diagnostic."""
    plan = [(g["id"], seed) for g in fixture for seed in g["seeds"]]
    if len(rows) > len(plan) or [(r["graph"], r["seed"]) for r in rows] != plan[: len(rows)]:
        raise ValueError("Rows must be the unique frozen sampling prefix")
    groups = []
    for graph in fixture:
        group = [r for r in rows if r["graph"] == graph["id"]]
        if group:
            groups.append(
                dict(
                    id=graph["id"],
                    depth=graph["depth"],
                    **group_statistics([r["reward"] for r in group]),
                )
            )
    complete = [g for g in groups if g["n"] == SAMPLES]
    mixed = sum(g["mixed"] for g in complete)
    bands = []
    for depth in DEPTHS:
        band = [g for g in complete if g["depth"] == depth]
        count = sum(g["mixed"] for g in band)
        bands.append(
            dict(
                depth=depth,
                completed_groups=len(band),
                planned_groups=8,
                mixed_groups=count if band else None,
                mixed_fraction=count / len(band) if band else None,
            )
        )
    parseable = sum(r["parseable"] for r in rows)
    status = (
        "INCONCLUSIVE"
        if len(complete) != 24
        else "GO"
        if mixed >= 8 and any(b["mixed_groups"] >= 4 for b in bands) and parseable >= 144
        else "NO-GO"
    )
    return dict(
        status=status,
        completed_completions=len(rows),
        planned_completions=192,
        completed_groups=len(complete),
        planned_groups=24,
        mixed_groups=mixed if complete else None,
        mixed_fraction=mixed / len(complete) if complete else None,
        successes=sum(r["reward"] for r in rows) if rows else None,
        success_fraction=sum(r["reward"] for r in rows) / len(rows) if rows else None,
        parseable=parseable if rows else None,
        malformed=sum(not r["parseable"] for r in rows) if rows else None,
        truncated=sum(r["stop_reason"] == "limit" for r in rows) if rows else None,
        difficulty=bands,
        groups=groups,
    )


def check_fixture(fixture):
    if fixture != make_fixture():
        raise ValueError("Fixture does not regenerate")
    for row in fixture:
        ex = example(row)
        edges = ex.edges + ex.distractor_edges
        queue, seen = deque([(ex.start_node, 0)]), set()
        distance = None
        while queue:
            node, depth = queue.popleft()
            if node == ex.target_node:
                distance = depth
                break
            if node not in seen:
                seen.add(node)
                queue.extend((b, depth + 1) for a, b in edges if a == node)
        oracle = "R: " + "; ".join(f"{a}->{b}" for a, b in ex.edges) + f"\nA: {ex.answer}"
        if (
            distance != ex.depth
            or not evaluate(oracle, ex)["reward"]
            or any(sum(a == n for a, _ in edges) != 2 for n in ex.path[:-1])
        ):
            raise ValueError("Oracle, shortest depth, or branching check failed")
    return dict(
        graphs=24,
        oracle_valid=24,
        shortest_depths=list(DEPTHS),
        backbone_out_degree=2,
        shortcut_free=True,
    )


def inventory(home):
    hub = home / ".cache/huggingface/hub"
    rows = []
    for model in sorted(hub.glob("models--*")):
        if "lorahub" in model.name:
            continue
        for snapshot in sorted((model / "snapshots").glob("*")):
            if not (snapshot / "config.json").is_file():
                continue
            config = json.loads((snapshot / "config.json").read_text())
            indices = list(snapshot.glob("*.safetensors.index.json"))
            required = (
                sorted(set(json.loads(indices[0].read_text())["weight_map"].values()))
                if indices
                else ["model.safetensors"]
            )
            rows.append(
                dict(
                    model=model.name.removeprefix("models--").replace("--", "/"),
                    revision=snapshot.name,
                    architectures=config.get("architectures"),
                    present=[n for n in required if (snapshot / n).is_file()],
                    missing=[n for n in required if not (snapshot / n).is_file()],
                )
            )
    return rows


def preflight(home):
    snapshot = (
        home
        / ".cache/huggingface/hub"
        / ("models--" + MODEL.replace("/", "--"))
        / "snapshots"
        / REVISION
    )
    pins = {
        p.name: sha256(p)
        for p in sorted(snapshot.glob("*"))
        if p.is_file() and p.suffix in {".json", ".jinja"}
    }
    packages = {}
    for name in ("torch", "transformers", "peft", "trl", "pytest", "ruff"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    fixture = json.loads((DIRECTORY / "graphs.json").read_text())
    summary = summarize([], fixture)
    summary["status"] = "BLOCKED"
    other_weights = []
    for location in (home / ".lmstudio/models", home / ".cache/huggingface/hub"):
        for path in sorted(location.rglob("*.gguf")):
            other_weights.append(dict(format="GGUF", file=path.name, bytes=path.stat().st_size))
    for config in sorted((home / ".lmstudio/models").rglob("config.json")):
        data = json.loads(config.read_text())
        quantization = data.get("quantization", {})
        other_weights.append(
            dict(
                model=config.parent.name,
                format="MLX",
                quantization={
                    key: quantization[key]
                    for key in ("bits", "group_size", "mode")
                    if key in quantization
                },
                per_module_overrides=sum(isinstance(v, dict) for v in quantization.values()),
            )
        )
    for manifest in sorted((home / ".ollama/models/manifests").rglob("*")):
        if manifest.is_file():
            other_weights.append(
                dict(
                    model=str(manifest.relative_to(home / ".ollama/models/manifests")),
                    format="Ollama manifest",
                )
            )
    index = snapshot / "model.safetensors.index.json"
    total = json.loads(index.read_text())["metadata"]["total_size"] if index.is_file() else None
    return dict(
        experiment="EXP-020",
        status="BLOCKED",
        selected_model=None,
        reason="SmolLM3-3B approval and complete weight/runtime freeze pending; no selected complete 1–4B trainable instruction snapshot at the recorded preflight.",
        recommendation=dict(
            model=MODEL, revision=REVISION, cached_metadata_sha256=pins, indexed_weight_bytes=total
        ),
        inventory=inventory(home),
        other_local_formats=other_weights,
        runtime=dict(
            python=platform.python_version(), platform=platform.platform(), packages=packages
        ),
        fixture_checks=check_fixture(fixture),
        frozen=verify_freeze(),
        rows=[],
        summary=summary,
        training_steps=0,
        inference_calls=0,
    )


def verify_freeze():
    frozen = json.loads((DIRECTORY / "freeze.json").read_text())
    for name, expected in frozen.items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Frozen file mismatch: {name}")
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    # No inference entry point: approval and a complete model manifest are pending.
    report = preflight(Path.home())
    with args.output.open("x") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(report["status"] + ": " + report["reason"])


if __name__ == "__main__":
    main()
